"""Block scorer aligned with the v9 quantile head.

Labels are frame-wise relative RMSE. The head predicts the empirical-CDF
score of that error, in ``(0, 1)``, and a chunk is accepted when its worst
frame stays at or above the threshold. Fixed ``K`` still caps how many drafts
may follow a target chunk.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


SCORER_CHECKPOINT_FORMAT = "h3_wan_scorer_checkpoint_v3"
SCORE_VARIANT = "quantile_score_delta"


def latent_rmse(candidate: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """RMSE over every element of one latent block. Supports a batch."""
    error = (candidate.float() - reference.float()).square()
    reduce_dims = tuple(range(1, error.ndim))
    return error.mean(dim=reduce_dims).sqrt()


def relative_rmse(candidate: torch.Tensor, reference: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Frame-wise relative RMSE, shape ``[B, T]``, matching the v9 definition."""
    if candidate.shape != reference.shape or candidate.ndim != 5:
        raise ValueError(
            f"expected equally shaped [B, T, C, H, W] tensors, got {tuple(candidate.shape)} "
            f"and {tuple(reference.shape)}"
        )
    numerator = (candidate.float() - reference.float()).square().mean(dim=(2, 3, 4))
    denominator = reference.float().square().mean(dim=(2, 3, 4)) + float(eps)
    return torch.sqrt(numerator / denominator)


def chunk_score(scores: torch.Tensor | list[float] | float) -> float:
    """Worst-frame score. v9 accepts a chunk only when every frame passes."""
    values = torch.as_tensor(scores, dtype=torch.float32).flatten()
    if values.numel() == 0 or not torch.isfinite(values).all():
        raise ValueError("chunk score requires finite per-frame scores")
    return float(values.min())


def pool_history(layers: torch.Tensor) -> torch.Tensor:
    """Mean-pool layer tokens, or return an already pooled ``[dim]`` / ``[batch, dim]``."""
    if layers.ndim == 1 or layers.ndim == 2:
        return layers.float()
    if layers.ndim == 3:
        return layers.float().mean(dim=(0, 1))
    if layers.ndim == 4:
        return layers.float().mean(dim=(1, 2))
    raise ValueError("history must be pooled, [layers, tokens, dim], or a batch of those")


# The CDF, attention head and score objective are the original v9 implementation.
from v9_reference import head_reference, latest_scorer_reference
_DiscrepancyHead, _HeadConfig, EmpiricalCDF = head_reference()
ANCHOR_ARCHITECTURE = latest_scorer_reference("anchor_history").ANCHOR_ARCHITECTURE


class BlockScorer(_DiscrepancyHead):
    """Latest v9 Anchor Gap head with H3/Wan spatial and temporal pooling.

    Explicit legacy v1 configs remain loadable; new training selects Anchor Gap.
    """

    def __init__(self, cfg: dict) -> None:
        from geometry import geometry_from_config
        if cfg.get("score_variant", SCORE_VARIANT) != SCORE_VARIANT:
            raise ValueError("on-policy v4 requires quantile_score_delta")
        config = _HeadConfig(
            target_layers=tuple(int(x) for x in cfg["target_layers"]),
            draft_layer=int(cfg.get("scorer_draft_layer", -1)),
            target_dim=int(cfg["target_dim"]), draft_dim=int(cfg["draft_dim"]),
            hidden_dim=int(cfg.get("scorer_hidden", 256)),
            num_heads=int(cfg.get("scorer_num_heads", 8)),
            pooled_height=int(cfg.get("scorer_pooled_height", 5)),
            pooled_width=int(cfg.get("scorer_pooled_width", 8)),
            eps=float(cfg.get("scorer_eps", 1e-6)),
            score_variant=SCORE_VARIANT,
            score_delta_loss_weight=float(cfg.get("score_delta_loss_weight", 0.0)),
            score_accept_threshold=float(cfg.get("score_accept_threshold", 0.5)),
            scorer_architecture=cfg.get("scorer_architecture", "v1"), current_input_type="hidden_state",
        )
        super().__init__(config)
        self.geometry = geometry_from_config(cfg)
        self.score_calibration = None

    def _pool_spatial(self, tokens: torch.Tensor) -> torch.Tensor:
        frames = self.geometry.full_chunk_latents
        spatial = self.config.pooled_height * self.config.pooled_width
        if tokens.ndim == 4:
            if tuple(tokens.shape[1:3]) != (frames, spatial):
                raise ValueError("invalid pooled scorer features")
            return tokens.float()
        if tokens.ndim != 3:
            raise ValueError("scorer hidden must be [B,tokens,dim]")
        height, width = (self.geometry.target_patch_hw if tokens.shape[-1] == self.config.target_dim
                         else self.geometry.wan_patch_hw)
        batch, count, dim = tokens.shape
        if count != frames * height * width:
            raise ValueError(f"scorer needs one chunk ({frames * height * width} tokens), got {count}")
        image = tokens.float().reshape(batch, frames, height, width, dim)
        image = image.permute(0, 1, 4, 2, 3).reshape(batch * frames, dim, height, width)
        image = F.adaptive_avg_pool2d(image, (self.config.pooled_height, self.config.pooled_width))
        return image.reshape(batch, frames, dim, spatial).permute(0, 1, 3, 2)

    def previous_history(self, hidden: dict[int, torch.Tensor], device) -> dict[int, torch.Tensor]:
        # Last clean-committed chunk only, preserving all selected layers/spatial tokens.
        return {layer: self._pool_spatial(hidden[layer][-1:].to(device)).detach()
                for layer in self.config.target_layers}


def score_loss(prediction, target_score, delta_weight=0.0):
    total, absolute, delta = _DiscrepancyHead._score_loss(prediction, target_score, delta_weight)
    return total, absolute.detach(), delta.detach()


def decide_block(
    predicted_score: torch.Tensor | list[float] | float, threshold: float,
    consecutive: int, max_blocks: int | None,
) -> bool:
    """Accept while the worst-frame score stays at or above the threshold and under K."""
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("scorer threshold must lie in [0, 1]")
    if max_blocks is not None and consecutive >= max_blocks:
        return False
    return chunk_score(predicted_score) >= float(threshold)


def decide_fixed(consecutive: int, max_blocks: int) -> bool:
    if max_blocks < 1:
        raise ValueError("fixed K must be a positive number of H3 chunks")
    return consecutive < max_blocks


def fixed_k_proposal_indices(full_chunks: int, max_blocks: int) -> list[int]:
    """Draftable chunk indices where fixed-K inference actually runs the draft.

    Opening chunk 0 and the tail are never draftable. After K accepts, the next
    draftable chunk is a target anchor and is not a proposal.
    """
    if full_chunks < 1:
        raise ValueError("full_chunks must be positive")
    consecutive = 0
    indices: list[int] = []
    for block in range(full_chunks + 1):
        draftable = 0 < block < full_chunks
        if draftable and consecutive < max_blocks:
            indices.append(block)
            consecutive += 1
        else:
            consecutive = 0
    return indices


def parse_block_limit(value: int | str | None) -> int | None:
    """``None`` and ``\"all\"`` mean every draftable chunk can be accepted."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"", "all", "none"}:
        return None
    limit = int(text)
    if limit < 1:
        raise ValueError("draft block limit must be a positive integer or 'all'")
    return limit

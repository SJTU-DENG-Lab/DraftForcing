"""Feature capture and the Anchor Gap discrepancy predictor.

The Krea/Self-Forcing backbones deliberately stay untouched.  This module
attaches optional forward hooks to their Transformer blocks and trains only a
small FP32 head on the captured tensors.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any, Iterator

import torch
import torch.nn.functional as F
from torch import nn


MOTION_SCORE_VARIANTS = frozenset({
    "motion_quantile_score_delta",
    "motion_multibranch_quantile_score_delta",
})
MULTIBRANCH_MOTION_SCORE_VARIANT = "motion_multibranch_quantile_score_delta"
MOTION_COMPONENT_NAMES = ("local", "global", "smooth")


@dataclass(frozen=True)
class DiscrepancyHeadConfig:
    """Architecture stored with every head checkpoint."""

    target_layers: tuple[int, ...] = (9, 19, 29, 39)
    draft_layer: int = 29
    target_dim: int = 5120
    draft_dim: int = 1536
    hidden_dim: int = 256
    num_heads: int = 8
    pooled_height: int = 5
    pooled_width: int = 8
    eps: float = 1e-6
    # ``motion_quantile_score_delta`` is the original two-output rec/motion
    # design. ``motion_multibranch_quantile_score_delta`` has independent
    # reconstruction/local/global/smooth branches. Legacy variants retain
    # their checkpoint layouts.
    score_variant: str = "quantile_score_delta"
    score_target_rmse: float = 0.10
    score_temperature: float = 0.02
    score_delta_loss_weight: float = 1.0
    score_accept_threshold: float | None = 0.5
    # v1 is the original hidden-state/cross-attention scorer. v2 consumes the
    # final clean draft latent plus the last draft block's complete already-
    # fused target history. v3 consumes the final Draft block's contextualized
    # hidden state plus a low-rank embedding of the preceding clean latent.
    scorer_architecture: str = "v1"
    # v5 keeps v1 target-history fusion but uses the final clean Draft latent
    # as the current-chunk input; older checkpoints default to hidden states.
    current_input_type: str = "hidden_state"

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["target_layers"] = list(self.target_layers)
        return result

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "DiscrepancyHeadConfig":
        value = dict(value)
        value["target_layers"] = tuple(int(x) for x in value["target_layers"])
        # Checkpoints written before the calibrated-score variant stored no
        # selector; they must retain their original positive-RMSE semantics.
        if "score_variant" not in value:
            value["score_variant"] = "rmse_log"
            # The old checkpoint format had no calibrated default threshold;
            # require an explicit CLI threshold when it is deployed.
            value.setdefault("score_accept_threshold", None)
        return cls(**value)


class RMSNorm(nn.Module):
    """FP32 RMSNorm used by the trainable predictor, independent of Wan dtype."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.eps = float(eps)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = value.float()
        return value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + self.eps) * self.weight


@dataclass(frozen=True)
class FrozenEmpiricalCDF:
    """A portable, immutable RMSE reference distribution.

    Values are collected globally during the initial normal training steps.
    Each immutable snapshot supplies that step's labels; after the configured
    update period the final snapshot is frozen.  Mid-ranks avoid exact zero/one
    score targets and handle duplicate RMSE values deterministically.
    """

    sorted_rmse: torch.Tensor

    def __post_init__(self) -> None:
        values = self.sorted_rmse
        if values.ndim != 1 or values.numel() < 2:
            raise ValueError("empirical RMSE CDF requires at least two samples")
        if values.dtype != torch.float32 or values.device.type != "cpu":
            raise ValueError("empirical RMSE CDF must be a CPU float32 tensor")
        if not torch.isfinite(values).all():
            raise ValueError("empirical RMSE CDF contains non-finite values")
        if bool((values[1:] < values[:-1]).any()):
            raise ValueError("empirical RMSE CDF values must be sorted")

    @classmethod
    def from_samples(cls, values: torch.Tensor) -> "FrozenEmpiricalCDF":
        values = values.detach().to(device="cpu", dtype=torch.float32).flatten()
        return cls(torch.sort(values).values.contiguous())

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "FrozenEmpiricalCDF":
        if not isinstance(state, dict) or state.get("format") != "frozen_empirical_rmse_cdf_v1":
            raise ValueError("invalid frozen empirical RMSE CDF state")
        return cls.from_samples(state["sorted_rmse"])

    def state_dict(self) -> dict[str, Any]:
        return {
            "format": "frozen_empirical_rmse_cdf_v1",
            "sorted_rmse": self.sorted_rmse,
            "num_samples": int(self.sorted_rmse.numel()),
        }

    def score(
        self, relative_rmse: torch.Tensor, reference: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return ``1 - F(e)`` using tie-aware empirical mid-ranks."""
        values = relative_rmse.float()
        if reference is None:
            reference = self.sorted_rmse.to(device=values.device)
        elif reference.device != values.device:
            raise ValueError("CDF reference and scored values must be on the same device")
        elif reference.dtype != torch.float32:
            reference = reference.float()
        left = torch.searchsorted(reference, values.contiguous(), right=False)
        right = torch.searchsorted(reference, values.contiguous(), right=True)
        count = float(reference.numel())
        cdf = (left.float() + right.float()) / (2.0 * count)
        half_step = 0.5 / count
        return 1.0 - cdf.clamp(min=half_step, max=1.0 - half_step)

    def rmse_at_score_threshold(self, threshold: float) -> float:
        """Approximate the RMSE boundary represented by a score threshold."""
        if not 0 <= threshold <= 1:
            raise ValueError("score threshold must lie in [0,1]")
        quantile = min(max(1.0 - float(threshold), 0.0), 1.0)
        return float(torch.quantile(self.sorted_rmse, quantile).item())


class _FeatureProjection(nn.Module):
    def __init__(self, source_dim: int, hidden_dim: int, eps: float) -> None:
        super().__init__()
        self.norm = RMSNorm(source_dim, eps)
        self.proj = nn.Linear(source_dim, hidden_dim, dtype=torch.float32)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(value))


class _ScoreBranch(nn.Module):
    """One document-specified FP32 score branch for [B,3,H] features."""

    def __init__(self, hidden_dim: int, eps: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            RMSNorm(hidden_dim, eps),
            nn.Linear(hidden_dim, hidden_dim, dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(hidden_dim, 128, dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(128, 1, dtype=torch.float32),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(value).squeeze(-1))


class _CausalTemporalBlock(nn.Module):
    """Small residual causal Conv1D over a [B,T,D] trajectory."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.norm = RMSNorm(dim, eps)
        self.conv = nn.Conv1d(dim, dim, kernel_size=3, dtype=torch.float32)
        self.activation = nn.SiLU()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        normalized = self.norm(value).transpose(1, 2)
        update = self.conv(F.pad(normalized, (2, 0))).transpose(1, 2)
        return value + self.activation(update)


class _V2ScoreBranch(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.norm = RMSNorm(dim, eps)
        self.net = nn.Sequential(
            nn.Linear(dim, 32, dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(32, 1, dtype=torch.float32),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(self.norm(value)).squeeze(-1))


class DiscrepancyHead(nn.Module):
    """Predict frame-wise relative latent RMSE for one draft chunk.

    Inputs are post-block hidden states with shape ``[B, 3*1560, D]``.  The
    1560 tokens/frame are the 30x52 Wan patch grid and are adaptively pooled to
    the 5x8 (=40) spatial tokens described in the design document.
    """

    def __init__(self, config: DiscrepancyHeadConfig) -> None:
        super().__init__()
        if config.scorer_architecture not in {"v1", "v2", "v3", "v4_anchor_gap"}:
            raise ValueError("unsupported scorer_architecture")
        if config.scorer_architecture == "v4_anchor_gap" and (
            config.current_input_type != "hidden_state"
            or config.score_variant != "quantile_score_delta"
        ):
            raise ValueError("v4_anchor_gap requires hidden_state and quantile_score_delta")
        if config.current_input_type not in {"hidden_state", "clean_latent"}:
            raise ValueError("current_input_type must be hidden_state or clean_latent")
        if config.current_input_type == "clean_latent" and config.scorer_architecture != "v1":
            raise ValueError("clean_latent current input requires v1 architecture")
        if config.scorer_architecture == "v2" and config.score_variant != "motion_quantile_score_delta":
            raise ValueError(
                "scorer_architecture=v2 requires score_variant=motion_quantile_score_delta"
            )
        if config.scorer_architecture == "v3" and config.score_variant != "motion_quantile_score_delta":
            raise ValueError(
                "scorer_architecture=v3 requires score_variant=motion_quantile_score_delta"
            )
        if config.hidden_dim % config.num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if not config.target_layers:
            raise ValueError("at least one target layer is required")
        if config.score_variant not in {
            "rmse_log", "bounded_score_delta", "quantile_score_delta",
            *MOTION_SCORE_VARIANTS,
        }:
            raise ValueError(
                "unsupported score_variant: "
                f"{config.score_variant!r}"
            )
        if config.score_temperature <= 0:
            raise ValueError("score_temperature must be positive")
        if config.score_delta_loss_weight < 0:
            raise ValueError("score_delta_loss_weight must be non-negative")
        if config.score_accept_threshold is not None:
            if config.score_variant != "rmse_log" and not 0 <= config.score_accept_threshold <= 1:
                raise ValueError("bounded-score accept threshold must lie in [0,1]")
            if config.score_variant == "rmse_log" and config.score_accept_threshold < 0:
                raise ValueError("RMSE accept threshold must be non-negative")
        self.config = config
        if config.scorer_architecture == "v3":
            markov_dim = 256
            self.v3_markov_projection = nn.Linear(16, markov_dim, bias=False, dtype=torch.float32)
            self.v3_reconstruction_head = nn.Linear(
                config.draft_dim + markov_dim, 1, dtype=torch.float32,
            )
            self.v3_motion_head = nn.Linear(
                config.draft_dim + markov_dim, 1, dtype=torch.float32,
            )
            return
        if config.scorer_architecture == "v2":
            # Preserve local spatiotemporal changes until after the temporal
            # convolutions; pooling each frame before this point loses motion.
            self.v2_latent_encoder = nn.Sequential(
                nn.Conv3d(16, 32, kernel_size=(1, 3, 3), stride=(1, 2, 2),
                          padding=(0, 1, 1), dtype=torch.float32),
                nn.GroupNorm(8, 32, dtype=torch.float32), nn.SiLU(),
                nn.Conv3d(32, 64, kernel_size=3, stride=(1, 2, 2),
                          padding=1, dtype=torch.float32),
                nn.GroupNorm(8, 64, dtype=torch.float32), nn.SiLU(),
                nn.Conv3d(64, 96, kernel_size=3, stride=(1, 2, 2),
                          padding=1, dtype=torch.float32),
                nn.GroupNorm(8, 96, dtype=torch.float32), nn.SiLU(),
            )
            self.v2_history_norm = RMSNorm(config.draft_dim, config.eps)
            self.v2_history_projection = nn.Linear(
                config.draft_dim, 96, dtype=torch.float32
            )
            self.v2_history_summary = nn.Sequential(
                nn.Linear(192, 96, dtype=torch.float32),
                nn.SiLU(),
            )
            self.v2_temporal = nn.Sequential(
                _CausalTemporalBlock(96, config.eps),
                _CausalTemporalBlock(96, config.eps),
            )
            self.v2_reconstruction_head = _V2ScoreBranch(96, config.eps)
            self.v2_motion_head = _V2ScoreBranch(96, config.eps)
            return
        self.target_projection = nn.ModuleList([
            _FeatureProjection(config.target_dim, config.hidden_dim, config.eps)
            for _ in config.target_layers
        ])
        self.target_fusion = nn.Linear(
            len(config.target_layers) * config.hidden_dim, config.hidden_dim, dtype=torch.float32
        )
        current_dim = 16 if config.current_input_type == "clean_latent" else config.draft_dim
        self.draft_projection = _FeatureProjection(current_dim, config.hidden_dim, config.eps)
        self.cross_attention = nn.MultiheadAttention(
            config.hidden_dim, config.num_heads, batch_first=True, dtype=torch.float32
        )
        if config.scorer_architecture == "v4_anchor_gap":
            # Independent Q/K/V/output projections; the Target feature encoder
            # above is shared by previous-chunk and anchor memories.
            self.anchor_attention = nn.MultiheadAttention(
                config.hidden_dim, config.num_heads, batch_first=True, dtype=torch.float32
            )
            self.gap_encoder = nn.Sequential(
                nn.Linear(1, 64, dtype=torch.float32), nn.SiLU(),
                nn.Linear(64, config.hidden_dim, dtype=torch.float32),
            )
            self.context_fusion = nn.Linear(
                2 * config.hidden_dim, config.hidden_dim, dtype=torch.float32
            )
        self.fusion_norm = RMSNorm(config.hidden_dim, config.eps)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim * 2, dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(config.hidden_dim * 2, config.hidden_dim, dtype=torch.float32),
        )
        self.output_norm = None
        self.output = None
        self.motion_output = None
        if config.score_variant != MULTIBRANCH_MOTION_SCORE_VARIANT:
            self.output_norm = RMSNorm(config.hidden_dim, config.eps)
            self.output = nn.Sequential(
                nn.Linear(config.hidden_dim, 128, dtype=torch.float32),
                nn.SiLU(),
                nn.Linear(128, 1, dtype=torch.float32),
            )
        if config.score_variant == "motion_quantile_score_delta":
            self.motion_output = nn.Sequential(
                nn.Linear(config.hidden_dim, 128, dtype=torch.float32),
                nn.SiLU(),
                nn.Linear(128, 1, dtype=torch.float32),
            )
        self.reconstruction_branch = None
        self.local_attention_norm = None
        self.local_attention_logits = None
        self.local_branch = None
        self.global_branch = None
        self.smooth_temporal_position = None
        self.smooth_temporal_attention = None
        self.smooth_branch = None
        if config.score_variant == MULTIBRANCH_MOTION_SCORE_VARIANT:
            # Four independent tasks after the shared target/draft fusion.
            # Local uses learnable attention over the 5x8 spatial tokens;
            # smooth uses a lightweight three-frame temporal self-attention.
            self.reconstruction_branch = _ScoreBranch(config.hidden_dim, config.eps)
            self.local_attention_norm = RMSNorm(config.hidden_dim, config.eps)
            self.local_attention_logits = nn.Linear(config.hidden_dim, 1, dtype=torch.float32)
            self.local_branch = _ScoreBranch(config.hidden_dim, config.eps)
            self.global_branch = _ScoreBranch(config.hidden_dim, config.eps)
            self.smooth_temporal_position = nn.Parameter(
                torch.zeros(1, 3, config.hidden_dim, dtype=torch.float32)
            )
            self.smooth_temporal_attention = nn.MultiheadAttention(
                config.hidden_dim, config.num_heads, batch_first=True, dtype=torch.float32
            )
            self.smooth_branch = _ScoreBranch(config.hidden_dim, config.eps)

    def _pool_spatial(self, tokens: torch.Tensor) -> torch.Tensor:
        """Pool raw Wan tokens, or validate already-pooled offline features."""
        if tokens.ndim == 4:
            expected = self.config.pooled_height * self.config.pooled_width
            if tokens.shape[1:3] != (3, expected):
                raise ValueError(
                    f"expected pre-pooled [B,3,{expected},D], got {tuple(tokens.shape)}"
                )
            return tokens.float()
        if tokens.ndim != 3:
            raise ValueError(f"expected [B,L,D] hidden states, got {tuple(tokens.shape)}")
        frames = 3
        source_height, source_width = 30, 52
        expected = frames * source_height * source_width
        if tokens.shape[1] != expected:
            raise ValueError(
                f"expected {expected} tokens (3 x 30 x 52), got {tokens.shape[1]}; "
                "this head is only compatible with the fixed 480x832 inference layout"
            )
        batch, _, dim = tokens.shape
        image = tokens.float().reshape(batch, frames, source_height, source_width, dim)
        image = image.permute(0, 1, 4, 2, 3).reshape(batch * frames, dim, source_height, source_width)
        image = F.adaptive_avg_pool2d(image, (self.config.pooled_height, self.config.pooled_width))
        return image.reshape(
            batch, frames, dim, self.config.pooled_height, self.config.pooled_width
        ).permute(0, 1, 3, 4, 2).reshape(batch, frames, -1, dim)

    def _pool_current(self, value: torch.Tensor) -> torch.Tensor:
        if self.config.current_input_type == "hidden_state":
            return self._pool_spatial(value)
        if value.ndim != 5 or value.shape[1:3] != (3, 16):
            raise ValueError(f"expected clean latent [B,3,16,H,W], got {tuple(value.shape)}")
        batch, frames, channels, height, width = value.shape
        pooled = F.adaptive_avg_pool2d(
            value.float().reshape(batch * frames, channels, height, width),
            (self.config.pooled_height, self.config.pooled_width),
        )
        return pooled.reshape(batch, frames, channels, -1).permute(0, 1, 3, 2)

    @staticmethod
    def pool_for_offline_dataset(
        tokens: torch.Tensor, pooled_height: int, pooled_width: int
    ) -> torch.Tensor:
        """Pool frozen target hidden states before writing an offline sample."""
        if tokens.ndim != 3 or tokens.shape[1] != 3 * 30 * 52:
            raise ValueError(f"expected raw [B,4680,D] target hidden, got {tuple(tokens.shape)}")
        batch, _, dim = tokens.shape
        image = tokens.float().reshape(batch, 3, 30, 52, dim).permute(0, 1, 4, 2, 3)
        image = image.reshape(batch * 3, dim, 30, 52)
        image = F.adaptive_avg_pool2d(image, (pooled_height, pooled_width))
        return image.reshape(batch, 3, dim, pooled_height, pooled_width).permute(0, 1, 3, 4, 2).reshape(
            batch, 3, pooled_height * pooled_width, dim
        )

    def forward(
        self, target_hidden: dict[int, torch.Tensor] | torch.Tensor,
        draft_hidden: torch.Tensor,
        *, anchor_hidden: dict[int, torch.Tensor] | None = None,
        anchor_gap: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        """Return legacy scores, rec/motion [B,3,2], or four branches [B,3,4]."""
        if self.config.scorer_architecture == "v3":
            # For v3 these positional inputs are current Draft hidden and the
            # aligned previous clean latent, respectively.
            return self._forward_v3(target_hidden, draft_hidden)
        if self.config.scorer_architecture == "v2":
            return self._forward_v2(target_hidden, draft_hidden)
        try:
            target_values = [target_hidden[layer] for layer in self.config.target_layers]
        except KeyError as error:
            raise KeyError(f"target feature missing configured layer {error.args[0]}") from error
        target = torch.cat([
            projection(self._pool_spatial(value))
            for projection, value in zip(self.target_projection, target_values)
        ], dim=-1)
        target = self.target_fusion(target)
        draft = self.draft_projection(self._pool_current(draft_hidden))
        batch, frames, spatial, dim = draft.shape
        query = draft.reshape(batch, frames * spatial, dim)
        memory = target.reshape(batch, frames * spatial, dim)
        attended, _ = self.cross_attention(query, memory, memory, need_weights=False)
        if self.config.scorer_architecture == "v4_anchor_gap":
            if anchor_hidden is None or anchor_gap is None:
                raise ValueError("v4_anchor_gap requires anchor_hidden and anchor_gap")
            anchor = self.target_fusion(torch.cat([
                projection(self._pool_spatial(anchor_hidden[layer]))
                for layer, projection in zip(self.config.target_layers, self.target_projection)
            ], dim=-1))
            if anchor.shape != target.shape:
                raise ValueError("anchor and previous history must have matching shapes")
            gap = torch.as_tensor(anchor_gap, device=query.device, dtype=torch.float32)
            if gap.ndim == 0:
                gap = gap.expand(batch)
            if gap.shape != (batch,):
                raise ValueError("anchor_gap must be a scalar or [B] chunk distances")
            if not bool(torch.isfinite(gap).all() & (gap >= 1).all() & (gap == gap.floor()).all()):
                raise ValueError("anchor_gap must contain positive integer chunk distances")
            gap_embedding = self.gap_encoder(torch.log1p(gap).unsqueeze(-1)).unsqueeze(1)
            anchor_memory = anchor.reshape(batch, frames * spatial, dim)
            anchor_attended, _ = self.anchor_attention(
                query + gap_embedding, anchor_memory, anchor_memory, need_weights=False
            )
            attended = self.context_fusion(torch.cat((attended, anchor_attended), dim=-1))
        fused = query + attended
        fused = fused + self.fusion_mlp(self.fusion_norm(fused))
        fused_tokens = fused.reshape(batch, frames, spatial, dim)
        frame_features = fused_tokens.mean(dim=2)
        if self.config.score_variant == MULTIBRANCH_MOTION_SCORE_VARIANT:
            assert self.reconstruction_branch is not None
            assert self.local_attention_norm is not None and self.local_attention_logits is not None
            assert self.local_branch is not None and self.global_branch is not None
            assert self.smooth_temporal_position is not None
            assert self.smooth_temporal_attention is not None and self.smooth_branch is not None
            local_weights = torch.softmax(
                self.local_attention_logits(self.local_attention_norm(fused_tokens)).squeeze(-1), dim=2
            )
            local_features = (fused_tokens * local_weights.unsqueeze(-1)).sum(dim=2)
            temporal_input = frame_features + self.smooth_temporal_position
            temporal, _ = self.smooth_temporal_attention(
                temporal_input, temporal_input, temporal_input, need_weights=False
            )
            smooth_features = frame_features + temporal
            return torch.stack((
                self.reconstruction_branch(frame_features),
                self.local_branch(local_features),
                self.global_branch(frame_features),
                self.smooth_branch(smooth_features),
            ), dim=-1)
        assert self.output_norm is not None and self.output is not None
        normalized = self.output_norm(frame_features)
        raw = self.output(normalized).squeeze(-1)
        if self.config.score_variant == "rmse_log":
            # Original head: positive, interpretable relative-RMSE estimate.
            return F.softplus(raw) + self.config.eps
        reconstruction = torch.sigmoid(raw)
        if self.config.score_variant == "motion_quantile_score_delta":
            assert self.motion_output is not None
            motion = torch.sigmoid(self.motion_output(normalized).squeeze(-1))
            return torch.stack((reconstruction, motion), dim=-1)
        return reconstruction

    def _forward_v2(
        self, fused_history: dict[int, torch.Tensor] | torch.Tensor,
        clean_latent: torch.Tensor,
    ) -> torch.Tensor:
        """Score clean frames against the final v9 block's fused history."""
        if not isinstance(fused_history, torch.Tensor) or fused_history.ndim != 3:
            raise ValueError("v2 fused_history must be [B,3,draft_dim]")
        if fused_history.shape[1] < 1 or fused_history.shape[2] != self.config.draft_dim:
            raise ValueError(
                f"v2 expected fused_history [B,history_frames,{self.config.draft_dim}], "
                f"got {tuple(fused_history.shape)}"
            )
        if clean_latent.ndim != 5 or clean_latent.shape[1:3] != (3, 16):
            raise ValueError(
                f"v2 clean_latent must be [B,3,16,H,W], got {tuple(clean_latent.shape)}"
            )
        latent = self.v2_latent_encoder(clean_latent.float().transpose(1, 2))
        latent = F.adaptive_avg_pool3d(latent, (3, 1, 1)).flatten(3).squeeze(-1)
        latent = latent.transpose(1, 2)
        history = self.v2_history_projection(self.v2_history_norm(fused_history))
        # The causal convolutions model the recent boundary in detail. This
        # residual summary additionally makes every accepted history frame
        # influence all three current-frame scores, rather than silently
        # limiting the effective receptive field to the last few frames.
        history_summary = self.v2_history_summary(torch.cat((
            history.mean(dim=1), history[:, -1],
        ), dim=-1))
        trajectory = self.v2_temporal(torch.cat((history, latent), dim=1))[:, -3:]
        trajectory = trajectory + history_summary.unsqueeze(1)
        return torch.stack((
            self.v2_reconstruction_head(trajectory),
            self.v2_motion_head(trajectory),
        ), dim=-1)

    def _forward_v3(
        self, current_hidden: dict[int, torch.Tensor] | torch.Tensor,
        previous_clean_latent: torch.Tensor,
    ) -> torch.Tensor:
        """Score each frame from contextual Draft features and prior latents."""
        if isinstance(current_hidden, dict):
            if self.config.draft_layer not in current_hidden:
                raise KeyError(f"v3 Draft hidden missing final block {self.config.draft_layer}")
            current_hidden = current_hidden[self.config.draft_layer]
        current = self._pool_spatial(current_hidden)
        if current.shape[-1] != self.config.draft_dim:
            raise ValueError(
                f"v3 expected hidden width {self.config.draft_dim}, got {current.shape[-1]}"
            )
        if (previous_clean_latent.ndim != 5
                or previous_clean_latent.shape[:3] != (current.shape[0], 3, 16)):
            raise ValueError(
                "v3 previous_clean_latent must be [B,3,16,H,W] aligned to the 3 proposal frames; "
                f"got {tuple(previous_clean_latent.shape)}"
            )
        batch, frames, _, height, width = previous_clean_latent.shape
        latent = previous_clean_latent.float().reshape(batch * frames, 16, height, width)
        latent = F.adaptive_avg_pool2d(
            latent, (self.config.pooled_height, self.config.pooled_width),
        )
        latent = latent.flatten(2).transpose(1, 2).reshape(
            batch, frames, self.config.pooled_height * self.config.pooled_width, 16,
        )
        markov = self.v3_markov_projection(latent)
        features = torch.cat((current.float(), markov), dim=-1)
        reconstruction_logits = self.v3_reconstruction_head(features).squeeze(-1).mean(dim=-1)
        motion_logits = self.v3_motion_head(features).squeeze(-1).mean(dim=-1)
        return torch.stack((
            torch.sigmoid(reconstruction_logits), torch.sigmoid(motion_logits),
        ), dim=-1)

    @staticmethod
    def relative_rmse(draft: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Frame-wise ``[B,3]`` relative RMSE in FP32."""
        if draft.shape != target.shape or draft.ndim != 5:
            raise ValueError(
                f"expected equally-shaped [B,3,C,H,W] tensors, got {tuple(draft.shape)} and {tuple(target.shape)}"
            )
        numerator = (draft.float() - target.float()).square().mean(dim=(2, 3, 4))
        denominator = target.float().square().mean(dim=(2, 3, 4)) + eps
        return torch.sqrt(numerator / denominator)

    def rmse_to_score(
        self,
        relative_rmse: torch.Tensor,
        score_calibration: FrozenEmpiricalCDF | None = None,
        score_reference: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Map relative RMSE to the calibrated target score in ``[0,1]``."""
        if self.config.score_variant in {"quantile_score_delta", *MOTION_SCORE_VARIANTS}:
            if score_calibration is None:
                raise ValueError("quantile_score_delta requires a frozen empirical RMSE CDF")
            return score_calibration.score(relative_rmse, score_reference)
        return torch.sigmoid(
            (self.config.score_target_rmse - relative_rmse.float()) / self.config.score_temperature
        )

    @staticmethod
    def _score_loss(
        prediction: torch.Tensor, target: torch.Tensor, delta_weight: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        absolute = F.smooth_l1_loss(prediction.float(), target.float())
        if prediction.shape[1] < 2:
            delta = absolute.new_zeros(())
        else:
            delta = F.smooth_l1_loss(
                prediction[:, 1:].float() - prediction[:, :-1].float(),
                target[:, 1:].float() - target[:, :-1].float(),
            )
        return absolute + delta_weight * delta, absolute, delta

    def loss(
        self,
        prediction: torch.Tensor,
        relative_rmse: torch.Tensor,
        score_calibration: FrozenEmpiricalCDF | None = None,
        motion_errors: torch.Tensor | None = None,
        motion_calibrations: dict[str, FrozenEmpiricalCDF] | None = None,
        score_reference: torch.Tensor | None = None,
        motion_references: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return the configured training objective plus detached diagnostics."""
        if self.config.score_variant == "rmse_log":
            absolute = F.smooth_l1_loss(
                torch.log(prediction.float() + self.config.eps),
                torch.log(relative_rmse.float() + self.config.eps),
            )
            return absolute, {
                "absolute_loss": absolute.detach(),
                "delta_loss": absolute.detach().new_zeros(()),
                "target_score": relative_rmse.detach().new_zeros(()),
            }
        target_score = self.rmse_to_score(
            relative_rmse, score_calibration, score_reference,
        )
        if self.config.score_variant in MOTION_SCORE_VARIANTS:
            expected_outputs = 4 if self.config.score_variant == MULTIBRANCH_MOTION_SCORE_VARIANT else 2
            if prediction.ndim != 3 or prediction.shape[-1] != expected_outputs:
                raise ValueError(
                    f"motion head prediction must be [B,3,{expected_outputs}], got {tuple(prediction.shape)}"
                )
            if motion_errors is None or motion_errors.shape != (*relative_rmse.shape, 3):
                raise ValueError(
                    "motion_errors must be [B,3,3] ordered local/global/smooth"
                )
            required = MOTION_COMPONENT_NAMES
            if motion_calibrations is None or any(name not in motion_calibrations for name in required):
                raise ValueError("motion variant requires local/global/smooth empirical CDFs")
            component_scores = torch.stack([
                motion_calibrations[name].score(
                    motion_errors[..., index],
                    None if motion_references is None else motion_references.get(name),
                )
                for index, name in enumerate(required)
            ], dim=-1)
            rec_total, rec_absolute, rec_delta = self._score_loss(
                prediction[..., 0], target_score, self.config.score_delta_loss_weight
            )
            if self.config.score_variant == MULTIBRANCH_MOTION_SCORE_VARIANT:
                branch_totals: dict[str, torch.Tensor] = {"reconstruction": rec_total}
                branch_absolute: dict[str, torch.Tensor] = {"reconstruction": rec_absolute}
                branch_delta: dict[str, torch.Tensor] = {"reconstruction": rec_delta}
                branch_targets: dict[str, torch.Tensor] = {"reconstruction": target_score}
                for index, name in enumerate(required, start=1):
                    total, absolute, delta = self._score_loss(
                        prediction[..., index], component_scores[..., index - 1],
                        self.config.score_delta_loss_weight,
                    )
                    branch_totals[name] = total
                    branch_absolute[name] = absolute
                    branch_delta[name] = delta
                    branch_targets[name] = component_scores[..., index - 1]
                total = sum(branch_totals.values())
                diagnostics: dict[str, torch.Tensor] = {
                    "absolute_loss": sum(branch_absolute.values()).detach(),
                    "delta_loss": sum(branch_delta.values()).detach(),
                }
                for name in ("reconstruction", *required):
                    diagnostics[f"{name}_absolute_loss"] = branch_absolute[name].detach()
                    diagnostics[f"{name}_delta_loss"] = branch_delta[name].detach()
                    diagnostics[f"{name}_target_score"] = branch_targets[name].detach().mean()
                diagnostics["target_score"] = diagnostics["reconstruction_target_score"]
                diagnostics["motion_target_score"] = torch.stack([
                    diagnostics[f"{name}_target_score"] for name in required
                ]).mean()
                return total, diagnostics
            motion_target = component_scores.mean(dim=-1)
            motion_total, motion_absolute, motion_delta = self._score_loss(
                prediction[..., 1], motion_target, self.config.score_delta_loss_weight
            )
            total = rec_total + motion_total
            return total, {
                "absolute_loss": (rec_absolute + motion_absolute).detach(),
                "delta_loss": (rec_delta + motion_delta).detach(),
                "reconstruction_absolute_loss": rec_absolute.detach(),
                "reconstruction_delta_loss": rec_delta.detach(),
                "motion_absolute_loss": motion_absolute.detach(),
                "motion_delta_loss": motion_delta.detach(),
                "target_score": target_score.detach().mean(),
                "motion_target_score": motion_target.detach().mean(),
            }
        total, absolute, delta = self._score_loss(
            prediction, target_score, self.config.score_delta_loss_weight
        )
        return total, {
            "absolute_loss": absolute.detach(),
            "delta_loss": delta.detach(),
            "target_score": target_score.detach().mean(),
        }


class HiddenStateCapture:
    """Capture selected *post-block* tensors for one explicitly armed forward.

    The hooks are inert unless ``record`` is active, so normal baseline
    inference has no hook copies, allocations, or numerical changes.
    """

    def __init__(self, transformer: nn.Module, layers: list[int] | tuple[int, ...]) -> None:
        blocks = transformer.model.blocks
        self.layers = tuple(int(layer) for layer in layers)
        if len(set(self.layers)) != len(self.layers):
            raise ValueError("captured layers must be unique")
        if any(layer < 0 or layer >= len(blocks) for layer in self.layers):
            raise ValueError(f"invalid capture layers {self.layers}; model has {len(blocks)} blocks")
        self._enabled = False
        self._values: dict[int, torch.Tensor] = {}
        self._handles = [blocks[layer].register_forward_hook(self._make_hook(layer)) for layer in self.layers]

    def _make_hook(self, layer: int):
        def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
            if not self._enabled:
                return
            if not isinstance(output, torch.Tensor):
                raise TypeError(f"block {layer} returned {type(output)}, expected Tensor")
            # Backbones are frozen; detach prevents retaining the very large
            # transformer graph even if a caller forgot inference_mode.  A
            # clone made with inference mode disabled is essential: an
            # inference tensor cannot be saved as the FP32 Linear input needed
            # to compute the head's weight gradients.
            with torch.inference_mode(False):
                self._values[layer] = output.detach().clone()
        return hook

    @contextmanager
    def record(self) -> Iterator[None]:
        if self._enabled:
            raise RuntimeError("nested hidden-state capture is not supported")
        self._values = {}
        self._enabled = True
        try:
            yield
        finally:
            self._enabled = False

    def pop(self) -> dict[int, torch.Tensor]:
        missing = [layer for layer in self.layers if layer not in self._values]
        if missing:
            raise RuntimeError(f"hidden capture missed layers: {missing}")
        values, self._values = self._values, {}
        return values

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

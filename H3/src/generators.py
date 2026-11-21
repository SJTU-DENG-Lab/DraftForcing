"""Rank-0 Wan generators used by every H3 rollout."""
from __future__ import annotations

from pathlib import Path

import torch

from draft import load_draft_checkpoint
from scorer import parse_block_limit
from wan_runtime import load_paired_mapper, load_scorer_checkpoint, load_text_encoder, make_draft_pipeline


def prepare_generators(
    session, cfg: dict, checkpoint: str, mapper_path: str, scorer_path: str, threshold: str,
):
    """Load Wan on rank 0, then meet the other ranks at a barrier."""
    import torch.distributed as dist

    model = pipeline = mapper = scorer = encoder = None
    resolved_threshold = float(threshold) if str(threshold).strip() else None
    layers = [int(value) for value in cfg["target_layers"]]
    if session.rank == 0:
        device = torch.device("cuda")
        impl, runtime, encoder = load_text_encoder(device)
        model, payload = load_draft_checkpoint(checkpoint, cfg, device)
        saved_layers = [int(value) for value in payload["config"]["target_layers"]]
        if saved_layers != layers:
            raise ValueError(f"draft layers {saved_layers} do not match config {layers}")
        pipeline = make_draft_pipeline(impl, runtime, model, payload["config"], device)
        mapper, _mapper_payload = load_paired_mapper(payload, device, mapper_path)
        if scorer_path:
            scorer, scorer_payload = load_scorer_checkpoint(scorer_path, device)
            from model_identity import draft_identity, validate_scorer_identity
            validate_scorer_identity(
                scorer_payload.get("draft_identity"), draft_identity(checkpoint, payload, cfg, model=model),
                checkpoint=checkpoint, scorer_path=scorer_path, cfg=cfg,
            )
            if not 0 <= scorer.config.draft_layer < len(model.blocks):
                raise ValueError("scorer draft layer is outside loaded draft topology")
            if resolved_threshold is None:
                if scorer_payload.get("suggested_threshold") is None:
                    raise ValueError("pass --scorer-threshold or train a checkpoint that stores one")
                resolved_threshold = float(scorer_payload["suggested_threshold"])
        elif resolved_threshold is not None:
            raise ValueError("a scorer threshold requires --scorer-checkpoint")
    if dist.is_initialized():
        dist.barrier()
    return model, pipeline, mapper, scorer, encoder, resolved_threshold


def policy_name(max_blocks: int | None, scorer_path: str, threshold: float | None,
                rmse_budget: float = 0, budget_mode: str = "next_target") -> str:
    limit = "all" if max_blocks is None else str(max_blocks)
    if not scorer_path:
        return f"fixed_k{limit}"
    shown = "saved" if threshold is None else f"{threshold:g}"
    suffix = f"_rmse{rmse_budget:g}_{budget_mode}" if rmse_budget else ""
    return f"scorer_{Path(scorer_path).stem}_k{limit}_th{shown}{suffix}"


def resolved_limit(value: str, cfg: dict) -> int | None:
    text = value.strip() if value else str(cfg.get("max_draft_blocks", 1))
    return parse_block_limit(text)

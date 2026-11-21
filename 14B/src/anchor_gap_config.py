"""Experiment-owned head config and portable project-relative metadata."""
from pathlib import Path
from typing import Any
import os
from anchor_gap_head import DiscrepancyHeadConfig
from runtime import REPO_ROOT

def project_relative(value: str | Path) -> str:
    path = Path(value)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return Path(os.path.relpath(path, REPO_ROOT)).as_posix()

def head_config(cfg: Any) -> DiscrepancyHeadConfig:
    threshold = getattr(cfg, "score_accept_threshold", 0.5)
    return DiscrepancyHeadConfig(
        target_layers=tuple(int(x) for x in getattr(cfg, "target_layers", [9, 19, 29, 39])),
        draft_layer=int(getattr(cfg, "draft_layer", 29)), target_dim=int(getattr(cfg, "target_dim", 5120)),
        draft_dim=int(getattr(cfg, "draft_dim", 1536)), hidden_dim=int(getattr(cfg, "hidden_dim", 256)),
        num_heads=int(getattr(cfg, "num_heads", 8)), pooled_height=int(getattr(cfg, "pooled_height", 5)),
        pooled_width=int(getattr(cfg, "pooled_width", 8)), eps=float(getattr(cfg, "eps", 1e-6)),
        score_variant=str(getattr(cfg, "score_variant", "quantile_score_delta")),
        score_target_rmse=float(getattr(cfg, "score_target_rmse", .10)),
        score_temperature=float(getattr(cfg, "score_temperature", .02)),
        score_delta_loss_weight=float(getattr(cfg, "score_delta_loss_weight", 1.0)),
        score_accept_threshold=None if threshold is None else float(threshold),
        scorer_architecture=str(getattr(cfg, "scorer_architecture", "v1")),
        current_input_type=str(getattr(cfg, "current_input_type", "hidden_state")),
    )

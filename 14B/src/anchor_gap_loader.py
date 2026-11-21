"""Experiment-owned scorer loader; never constructs the shared head."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import torch
from anchor_gap_head import (
    DiscrepancyHead, DiscrepancyHeadConfig, FrozenEmpiricalCDF,
    MULTIBRANCH_MOTION_SCORE_VARIANT, MOTION_SCORE_VARIANTS, MOTION_COMPONENT_NAMES,
)
from runtime import speculative as impl

NUM_FRAME_PER_BLOCK = impl.NUM_FRAME_PER_BLOCK

@dataclass
class DiscrepancyScorer:
    """A loaded FP32 head and its calibrated deployment threshold."""

    head: DiscrepancyHead
    threshold: float
    score_calibration: FrozenEmpiricalCDF | None = None
    score_calibrations: dict[str, FrozenEmpiricalCDF] | None = None

    @property
    def config(self) -> DiscrepancyHeadConfig:
        return self.head.config

    def predict(
        self, target_history: Any, draft_current: Any,
        previous_clean_latent: Any | None = None,
        *, anchor_hidden: Any | None = None, anchor_gap: Any | None = None,
    ) -> Any:
        if self.config.scorer_architecture == "v4_anchor_gap":
            if self.config.draft_layer not in draft_current:
                raise KeyError(f"draft feature missing layer {self.config.draft_layer}")
            return self.head(target_history, draft_current[self.config.draft_layer],
                             anchor_hidden=anchor_hidden, anchor_gap=anchor_gap)
        if self.config.scorer_architecture == "v2":
            return self.head(target_history, draft_current)
        if self.config.scorer_architecture == "v3":
            if previous_clean_latent is None:
                raise ValueError("v3 scorer requires the previous clean latent for all proposal frames")
            return self.head(draft_current, previous_clean_latent)
        if self.config.current_input_type == "clean_latent":
            return self.head(target_history, draft_current)
        if self.config.draft_layer not in draft_current:
            raise KeyError(f"draft feature missing layer {self.config.draft_layer}")
        return self.head(target_history, draft_current[self.config.draft_layer])

    def score_details(self, prediction: Any) -> dict[str, list[float]]:
        """Expose final and branch scores without changing legacy checkpoints."""
        value = prediction.detach()
        if self.config.score_variant == MULTIBRANCH_MOTION_SCORE_VARIANT:
            if value.ndim != 3 or value.shape[0] != 1 or value.shape[-1] != 4:
                raise RuntimeError(f"multibranch scorer returned {tuple(value.shape)}, expected [1,3,4]")
            reconstruction, local, global_score, smooth = (value[0, :, index] for index in range(4))
            motion = (local + global_score + smooth) / 3.0
            # All four branch outputs are independently CDF-normalized scores.
            # Deployment uses their requested arithmetic mean, while chunkwise
            # acceptance still takes the worst temporal frame below.
            final = (reconstruction + local + global_score + smooth) / 4.0
            return {
                "frame_scores": [float(item) for item in final.tolist()],
                "reconstruction_scores": [float(item) for item in reconstruction.tolist()],
                "local_scores": [float(item) for item in local.tolist()],
                "global_scores": [float(item) for item in global_score.tolist()],
                "smooth_scores": [float(item) for item in smooth.tolist()],
                "motion_scores": [float(item) for item in motion.tolist()],
            }
        if self.config.score_variant == "motion_quantile_score_delta":
            if value.ndim != 3 or value.shape[0] != 1 or value.shape[-1] != 2:
                raise RuntimeError(f"motion scorer returned {tuple(value.shape)}, expected [1,3,2]")
            reconstruction = value[0, :, 0]
            motion = value[0, :, 1]
            final = reconstruction.minimum(motion)
            return {
                "frame_scores": [float(item) for item in final.tolist()],
                "reconstruction_scores": [float(item) for item in reconstruction.tolist()],
                "motion_scores": [float(item) for item in motion.tolist()],
            }
        return {"frame_scores": [float(item) for item in value.flatten().tolist()]}

    @staticmethod
    def format_score_details(details: dict[str, list[float]], valid_frames: int | None = None) -> str:
        """Human-readable branch values for interactive and evaluation logs."""
        suffix = slice(None, valid_frames)
        names = (
            ("reconstruction_scores", "rec"),
            ("local_scores", "local"),
            ("global_scores", "global"),
            ("smooth_scores", "smooth"),
            ("motion_scores", "motion"),
        )
        values = [f"{label}={details[key][suffix]}" for key, label in names if key in details]
        return "" if not values else ", " + ", ".join(values)

    @staticmethod
    def branch_score_record(
        details: dict[str, list[float]], valid_frames: int | None = None,
    ) -> dict[str, list[float] | None]:
        """Stable JSONL fields for all available per-frame head branches."""
        suffix = slice(None, valid_frames)
        return {
            key: (details[key][suffix] if key in details else None)
            for key in (
                "reconstruction_scores", "local_scores", "global_scores",
                "smooth_scores", "motion_scores",
            )
        }

    def accepts(self, frame_prediction: Any) -> tuple[bool, float, str]:
        """Apply the checkpoint's prediction semantics to the worst frame."""
        if self.config.score_variant == "rmse_log":
            worst = float(frame_prediction.max().item())
            return worst <= self.threshold, worst, "predicted_relative_rmse"
        scores = self.score_details(frame_prediction)["frame_scores"]
        worst = min(scores)
        score_name = (
            "predicted_min_mean_four_branch_score"
            if self.config.score_variant == MULTIBRANCH_MOTION_SCORE_VARIANT
            else "predicted_min_reconstruction_motion_score"
            if self.config.score_variant == "motion_quantile_score_delta"
            else "predicted_accept_score"
        )
        return worst >= self.threshold, worst, score_name

    def accepts_frame_prefix(self, frame_prediction: Any, valid_frames: int) -> tuple[int, list[float], list[bool], str]:
        """Accept the longest consecutive prefix of the valid draft frames."""
        if not 1 <= valid_frames <= NUM_FRAME_PER_BLOCK:
            raise ValueError(f"valid_frames must be in [1, {NUM_FRAME_PER_BLOCK}]")
        scores = self.score_details(frame_prediction)["frame_scores"]
        if len(scores) != NUM_FRAME_PER_BLOCK:
            raise RuntimeError(f"scorer returned {len(scores)} scores, expected {NUM_FRAME_PER_BLOCK}")
        if self.config.score_variant == "rmse_log":
            accepted = [score <= self.threshold for score in scores[:valid_frames]]
            score_name = "predicted_relative_rmse"
        else:
            accepted = [score >= self.threshold for score in scores[:valid_frames]]
            score_name = (
                "predicted_min_mean_four_branch_score"
                if self.config.score_variant == MULTIBRANCH_MOTION_SCORE_VARIANT
                else "predicted_min_reconstruction_motion_score"
                if self.config.score_variant == "motion_quantile_score_delta"
                else "predicted_accept_score"
            )
        prefix = 0
        for value in accepted:
            if not value: break
            prefix += 1
        return prefix, scores, accepted, score_name

def load_discrepancy_scorer(
    checkpoint_path: str | Path, threshold: float | None, device: Any
) -> DiscrepancyScorer:
    """Load the portable checkpoint emitted by ``train_discrepancy_head.py``."""
    import torch

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or state.get("format") != "self_forcing_discrepancy_head_v1":
        raise ValueError(f"not a self-forcing discrepancy-head checkpoint: {checkpoint_path}")
    config = DiscrepancyHeadConfig.from_dict(state["head_config"])
    if threshold is None:
        threshold = config.score_accept_threshold
    if threshold is None:
        raise ValueError(
            "这个旧 rmse_log checkpoint 未保存接受阈值；请显式传入 --draft-accept-threshold"
        )
    if config.score_variant != "rmse_log" and not 0 <= threshold <= 1:
        raise ValueError("score head 的接受阈值必须在 [0,1]")
    if config.score_variant == "rmse_log" and threshold < 0:
        raise ValueError("rmse_log 的接受阈值必须 >= 0")
    head = DiscrepancyHead(config).to(device=device, dtype=torch.float32)
    print(f"Anchor Gap inference head: {DiscrepancyHead.__module__}", flush=True)
    head.load_state_dict(state["head"])
    head.eval().requires_grad_(False)
    score_calibration = None
    score_calibrations = None
    if config.score_variant in {"quantile_score_delta", *MOTION_SCORE_VARIANTS}:
        calibration_states = state.get("score_calibrations")
        if calibration_states is None:
            legacy = state.get("score_calibration")
            calibration_states = None if legacy is None else {"reconstruction": legacy}
        if not isinstance(calibration_states, dict):
            raise ValueError("quantile-score checkpoint 缺少冻结的 CDF")
        if state.get("score_calibration_frozen") is False:
            raise ValueError("quantile-score checkpoint 的 CDF 仍在更新，不能用于正式推理")
        score_calibrations = {
            name: FrozenEmpiricalCDF.from_state_dict(value)
            for name, value in calibration_states.items()
        }
        required = {"reconstruction"}
        if config.score_variant in MOTION_SCORE_VARIANTS:
            required.update(MOTION_COMPONENT_NAMES)
        if not required.issubset(score_calibrations):
            raise ValueError(f"checkpoint 缺少 CDF: {sorted(required - score_calibrations.keys())}")
        score_calibration = score_calibrations["reconstruction"]
    return DiscrepancyScorer(
        head=head, threshold=float(threshold), score_calibration=score_calibration,
        score_calibrations=score_calibrations,
    )

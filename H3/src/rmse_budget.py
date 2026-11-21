"""v9-new RMSE budget, shared by H3 on-policy training and inference.

Copied from self_forcing_v9_draft-final-new/rmse_budget.py. Only the fixed
three-frame check is generalized to H3's full-chunk frame count; quantile
inversion, sum, threshold timing and reset rules retain the original algorithm.
"""
from __future__ import annotations

import math


DEFAULT_RMSE_BUDGET = 1.0  # Initial experiment value, not a calibrated quality bound.


def budget_threshold(value: str | float) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("scorer RMSE budget must be finite and >= 0 (0 disables it)")
    return value


def add_budget_argument(parser) -> None:
    parser.add_argument("--scorer-rmse-budget-mode", choices=("candidate", "next_target"),
                        default="candidate", help="candidate=B; next_target=A (check committed sum before proposal)")
    parser.add_argument(
        "--scorer-rmse-budget", type=budget_threshold, default=0,
        help="Sum of estimated frame relative-RMSE since the last full Target chunk; "
             "0 keeps fixed K only. Eval scripts default to 1.6 with next_target.",
    )


class RMSEBudget:
    def __init__(self, sorted_rmse, threshold: float, mode: str = "candidate", *, num_frames: int = 5):
        if mode not in ("candidate", "next_target"):
            raise ValueError("unknown RMSE budget mode")
        self.mode = mode
        self.num_frames = int(num_frames)
        if self.num_frames < 1:
            raise ValueError("RMSE budget frame count must be positive")
        self.threshold = budget_threshold(threshold)
        if self.threshold == 0 or len(sorted_rmse) < 2:
            raise ValueError("enabled budget requires a positive threshold and a CDF with >= 2 samples")
        # Keep the already validated, sorted CPU tensor; do not copy or sort the
        # potentially large warehouse on every proposal or video.
        self.reference = sorted_rmse
        if float(sorted_rmse[0]) < 0:
            raise ValueError("relative-RMSE CDF cannot contain negative errors")
        self.total = 0.0

    def should_force_target(self) -> bool:
        return self.mode == "next_target" and self.total >= self.threshold

    def estimate(self, score: float) -> float:
        score = float(score)
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("CDF scores must be finite and in [0,1]")
        # Same linear sample quantile as FrozenEmpiricalCDF.rmse_at_score_threshold,
        # but only read two entries of its already sorted reference (O(1)).
        position = (1.0 - score) * (len(self.reference) - 1)
        lower = int(position)
        upper = min(lower + 1, len(self.reference) - 1)
        weight = position - lower
        return float(self.reference[lower]) * (1.0 - weight) + float(self.reference[upper]) * weight

    def consider(self, frame_scores, score_passed: bool) -> tuple[bool, dict]:
        """Check one full chunk without mutating the committed budget."""
        if len(frame_scores) != self.num_frames:
            raise ValueError(f"chunkwise RMSE budget requires exactly {self.num_frames} frame scores")
        estimates = [self.estimate(score) for score in frame_scores]
        increment = math.fsum(estimates)
        candidate = self.total + increment
        budget_passed = candidate <= self.threshold if self.mode == "candidate" else not self.should_force_target()
        accepted = bool(score_passed and budget_passed)
        reasons = ([] if score_passed else ["score_threshold"]) + ([] if budget_passed else ["rmse_budget"])
        return accepted, {
            "rmse_budget_mode": self.mode,
            "rmse_budget_candidate_within_threshold": candidate <= self.threshold,
            "estimated_frame_relative_rmse": estimates,
            "estimated_chunk_relative_rmse_sum": increment,
            "rmse_budget_threshold": self.threshold,
            "rmse_budget_before": self.total,
            "rmse_budget_candidate": candidate,
            "rmse_budget_after": candidate if accepted else 0.0,
            "score_threshold_passed": bool(score_passed),
            "rmse_budget_passed": budget_passed,
            "rejection_reasons": reasons,
        }

    def commit(self, accepted: bool, record: dict) -> None:
        """Call after successfully committing the selected chunk to history."""
        self.total = record["rmse_budget_candidate"] if accepted else 0.0

    def reset(self) -> dict:
        record = {
            "rmse_budget_mode": self.mode,
            "rmse_budget_forced_target": self.should_force_target(),
            "rmse_budget_threshold": self.threshold,
            "rmse_budget_before": self.total,
            "rmse_budget_after": 0.0,
            "rmse_budget_reset_reason": "target_chunk",
        }
        self.total = 0.0
        return record


def make_rmse_budget(scorer, threshold: float, *, framewise=False, oracle=False, mode="candidate"):
    threshold = budget_threshold(threshold)
    if threshold == 0 or scorer is None or oracle:
        return None
    if framewise:
        raise ValueError("RMSE budget uses whole chunks; disable --framewise-scorer "
                         "or set --scorer-rmse-budget 0 for the legacy prefix policy")
    if scorer.config.score_variant != "quantile_score_delta":
        raise ValueError("RMSE budget requires the v4 single reconstruction CDF score; "
                         "set --scorer-rmse-budget 0 for other score variants")
    if scorer.score_calibration is None:
        raise ValueError("RMSE budget requires the checkpoint's reconstruction CDF")
    return RMSEBudget(scorer.score_calibration.sorted_rmse, threshold, mode)

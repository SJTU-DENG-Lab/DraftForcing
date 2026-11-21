"""One acceptance/anchor/budget state machine for training and deployment."""
from __future__ import annotations

import torch

from rmse_budget import RMSEBudget, budget_threshold
from scorer import ANCHOR_ARCHITECTURE, chunk_score, decide_block
from v9_reference import latest_scorer_reference

TargetAnchorState = latest_scorer_reference("anchor_history").TargetAnchorState


def add_policy_arguments(parser):
    parser.add_argument("--scorer-rmse-budget", type=budget_threshold, default=None,
                        help="Sum of predicted frame relative RMSE; 0 disables the budget")
    parser.add_argument("--scorer-rmse-budget-mode", choices=("candidate", "next_target"), default=None)


def configure_policy(cfg, args, *, enabled):
    """Resolve CLI/config once, including values used in generation cache IDs."""
    value = getattr(args, "scorer_rmse_budget", None)
    cfg["scorer_rmse_budget"] = budget_threshold(
        (cfg.get("scorer_rmse_budget", 3.0) if value is None else value) if enabled else 0)
    cfg["scorer_rmse_budget_mode"] = (getattr(args, "scorer_rmse_budget_mode", None)
                                     or cfg.get("scorer_rmse_budget_mode", "next_target"))
    if cfg["scorer_rmse_budget_mode"] not in {"candidate", "next_target"}:
        raise ValueError("invalid scorer RMSE budget mode")
    if enabled and not getattr(args, "max_blocks", ""):
        cfg["max_draft_blocks"] = cfg.get("draft_chunks_after_target", "all")
    return cfg


class ScorerPolicy:
    def __init__(self, scorer, threshold, max_blocks, *, budget=0, mode="next_target"):
        self.scorer, self.threshold, self.max_blocks = scorer, float(threshold), max_blocks
        if not 0 <= self.threshold <= 1:
            raise ValueError("scorer threshold must lie in [0,1]")
        self.anchor = TargetAnchorState()
        self.anchor_mode = getattr(getattr(scorer, "config", None), "scorer_architecture", None) == ANCHOR_ARCHITECTURE
        self.budget_threshold = budget_threshold(budget)
        if mode not in {"candidate", "next_target"}:
            raise ValueError("invalid scorer RMSE budget mode")
        if self.budget_threshold and scorer is None:
            raise ValueError("a predicted-error budget requires a scorer checkpoint")
        self.mode, self.budget = mode, None
        self.consecutive = 0
        self.decision = {}
        self._budget_record = None

    def _refresh_budget(self):
        calibration = getattr(self.scorer, "score_calibration", None)
        if not self.budget_threshold or calibration is None:
            return
        if self.budget is None:
            self.budget = RMSEBudget(calibration.sorted_rmse, self.budget_threshold, self.mode,
                                     num_frames=self.scorer.geometry.full_chunk_latents)
        else:
            # Training uses the CDF available before this proposal, never its
            # oracle label. Past accepted increments retain their original value.
            self.budget.reference = calibration.sorted_rmse

    def can_propose(self):
        self._refresh_budget()
        return ((self.max_blocks is None or self.consecutive < self.max_blocks)
                and not (self.budget is not None and self.budget.should_force_target()))

    def inputs(self, block, device=None):
        return self.anchor.inputs(block, device) if self.anchor_mode else {}

    def decide(self, scores, block):
        self._refresh_budget()
        accepted = decide_block(scores, self.threshold, self.consecutive, self.max_blocks)
        self._budget_record = None
        self.decision = {"frame_scores": scores.tolist(), "block_score": chunk_score(scores),
                         "threshold": self.threshold}
        if self.anchor_mode:
            self.decision.update(self.anchor.metadata(block))
        if self.budget is not None:
            accepted, self._budget_record = self.budget.consider(scores.tolist(), accepted)
            self.decision.update(self._budget_record)
        elif self.budget_threshold:
            # A fresh head has no CDF until its first global optimizer update.
            # This explicit bootstrap never uses the current oracle for a decision.
            self.decision["rmse_budget_bootstrap"] = True
        return accepted

    def commit(self, block, producer, history=None):
        """Call only after the selected chunk actually entered H3 history."""
        is_target = producer in {"target", "target(fallback)"}
        self.consecutive = 0 if is_target else self.consecutive + 1
        if self.budget is not None:
            if is_target:
                reset = self.budget.reset()
                # A rejected proposal already records before/candidate/after;
                # preserve those fields and only mark the reason for resetting.
                self.decision.setdefault("rmse_budget_reset_reason", reset["rmse_budget_reset_reason"])
                if self._budget_record is None:
                    self.decision.update(reset)
            elif self._budget_record is not None:
                self.budget.commit(True, self._budget_record)
        if self.anchor_mode and is_target and history is not None:
            with torch.inference_mode(False), torch.no_grad():
                snapshot = {k: value.detach().cpu().clone() for k, value in history.items()}
            self.anchor.commit(snapshot, block, producer)
        elif self.anchor_mode:
            self.anchor.prev_producer = producer
        self._budget_record = None

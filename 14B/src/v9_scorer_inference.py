"""Deploy the original discrepancy-head acceptance rule on a final v9 draft.

The scorer architecture, branch aggregation and chunk-minimum acceptance are
the unchanged implementations in ``self_forcing_speculative/inference.py``.
Only its frozen draft hidden-state source is adapted to the v9 final model.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from anchor_history import ANCHOR_ARCHITECTURE
from anchor_gap_loader import load_discrepancy_scorer as load_anchor_discrepancy_scorer
from runtime import speculative as impl


FOUR_BRANCHES = ("reconstruction", "local", "global", "smooth")
BRANCH_SCORE_FIELDS = {
    "reconstruction": "reconstruction_scores",
    "local": "local_scores",
    "global": "global_scores",
    "smooth": "smooth_scores",
}
BRANCH_ALIASES = {"rmse": "reconstruction", "rec": "reconstruction"}
def v2_fused_history(model: Any) -> torch.Tensor:
    """Pop the complete per-frame context pooled inside final Draft fusion."""
    return model.pop_scorer_history()


def v3_previous_latents(proposal: torch.Tensor, last_committed: torch.Tensor) -> torch.Tensor:
    """Align each proposal frame with the clean latent immediately before it."""
    if proposal.ndim != 5 or proposal.shape[1:3] != (3, 16):
        raise ValueError(f"v3 expected proposal [B,3,16,H,W], got {tuple(proposal.shape)}")
    if last_committed.ndim == 4:
        last_committed = last_committed.unsqueeze(1)
    if (last_committed.ndim != 5 or last_committed.shape[1] < 1
            or last_committed.shape[0] != proposal.shape[0]
            or last_committed.shape[2:] != proposal.shape[2:]):
        raise ValueError("v3 last_committed must contain an aligned clean latent frame")
    first_previous = last_committed[:, -1:]
    return torch.cat((first_previous, proposal[:, :2]), dim=1)


def parse_scorer_branches(value: str, score_variant: str) -> tuple[str, ...] | None:
    """Choose deployment branches; ``all`` keeps the checkpoint's own rule."""
    if value.strip().lower() == "all":
        return FOUR_BRANCHES if score_variant == impl.MULTIBRANCH_MOTION_SCORE_VARIANT else None
    if score_variant in {"quantile_score_delta", "bounded_score_delta", "rmse_log"} and value.strip().lower() in {"rmse", "rec", "reconstruction"}:
        # v4 exports the original v1 single-RMSE architecture and needs no
        # motion-branch selection or four-branch aggregation.
        return None
    if score_variant != impl.MULTIBRANCH_MOTION_SCORE_VARIANT:
        raise ValueError("selecting scorer branches requires the four-branch motion head checkpoint")
    requested = tuple(
        BRANCH_ALIASES.get(item.strip().lower(), item.strip().lower())
        for item in value.split(",")
    )
    if not requested or any(item not in FOUR_BRANCHES for item in requested):
        raise ValueError("scorer branches must be all or comma-separated rmse/reconstruction,local,global,smooth")
    if len(set(requested)) != len(requested):
        raise ValueError("scorer branches must not contain duplicates")
    return requested


def _checkpoint_path(value: str | Path) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else impl.REPO_ROOT / path).resolve()


def load_v9_scorer(
    path: str | Path, threshold: float | None, device: torch.device,
    model: Any, cfg: dict[str, Any], draft_checkpoint: str | Path,
    *, draft_payload: dict[str, Any] | None = None,
) -> impl.DiscrepancyScorer:
    preview = torch.load(path, map_location="cpu", weights_only=False)
    architecture = str(preview.get("head_config", {}).get("scorer_architecture", "v1"))
    # v4_anchor_gap is the new head. Older v1/v2/v3 checkpoints, including the
    # v4-training single-RMSE head, still load through the original scorer.
    if architecture == ANCHOR_ARCHITECTURE:
        scorer = load_anchor_discrepancy_scorer(path, threshold, device)
    else:
        scorer = impl.load_discrepancy_scorer(path, threshold, device)
    if list(scorer.config.target_layers) != [int(value) for value in cfg["target_layers"]]:
        raise ValueError("scorer target_layers differ from final v9 target context layers")
    if scorer.config.target_dim != int(cfg["target_dim"]) or scorer.config.draft_dim != int(cfg["draft_dim"]):
        raise ValueError("scorer target/draft dimensions differ from final v9 config")
    if scorer.config.scorer_architecture in {"v1", "v3", ANCHOR_ARCHITECTURE}:
        if not 0 <= scorer.config.draft_layer < len(model.blocks):
            raise ValueError("scorer draft_layer is outside the final v9 draft topology")
        if scorer.config.scorer_architecture == "v3" and scorer.config.draft_layer != len(model.blocks) - 1:
            raise ValueError("v3 scorer must use the final retained Draft block")
    state = preview
    metadata = state.get("v9_final_draft")
    if not isinstance(metadata, dict) or not metadata.get("checkpoint"):
        raise ValueError("scorer checkpoint has no final-v9-draft identity")
    if _checkpoint_path(metadata["checkpoint"]) != _checkpoint_path(draft_checkpoint):
        # Final exports record the exact training checkpoint they materialized.
        # The head saves that provenance too, so its original base-backed LoRA
        # (or full training checkpoint) can supply the same hidden-state source.
        # Do not accept arbitrary adapters merely because their topology matches.
        source = metadata.get("source_training_checkpoint")
        scorer_path = Path(path)
        release_name = (scorer_path.name == "SelfForcing14B_Verifier.pt"
                        or (scorer_path.stem.startswith("discrepancy_head_step_0000699_")
                            and scorer_path.suffix == ".pt"))
        released_head = (architecture == ANCHOR_ARCHITECTURE and preview.get("step") == 699
                         and release_name
                         and Path(metadata["checkpoint"]).name == "draft_step_0022500_final.pt")
        if source and (_checkpoint_path(source) == _checkpoint_path(draft_checkpoint)
                       or (released_head and Path(source).name == Path(draft_checkpoint).name == "draft_step_0022500.pt")):
            if draft_payload is None:
                draft_payload = torch.load(draft_checkpoint, map_location="cpu", weights_only=False)
            if draft_payload.get("format") != "self_forcing_v9_draft_checkpoint_v1":
                raise ValueError("scorer source_training_checkpoint must be a regular v9 training checkpoint")
            print(
                "Scorer draft identity matched via source_training_checkpoint; "
                "using base-backed training weights instead of the final export. "
                "LoRA and merged BF16 forwards can differ numerically.",
                flush=True,
            )
        elif released_head and Path(draft_checkpoint).name in {"draft_step_0022500_final.pt", "SelfForcing14B_Draft.pt"}:
            # The released pair records the original training directory.
            print("Scorer draft identity matched the published checkpoint names.", flush=True)
        else:
            raise ValueError(
                "scorer was trained against a different final v9 draft checkpoint: "
                f"expected final={metadata['checkpoint']}, "
                f"source_training_checkpoint={source!r}; got={draft_checkpoint}"
            )
    if int(metadata.get("num_blocks", -1)) != len(model.blocks):
        raise ValueError("scorer final-v9 block count differs from loaded draft")
    return scorer


def score_v9_proposal(
    scorer: impl.DiscrepancyScorer,
    history_input: dict[int, torch.Tensor] | torch.Tensor,
    current_input: dict[int, torch.Tensor] | torch.Tensor,
    branches: tuple[str, ...] | None = None,
    previous_clean_latent: torch.Tensor | None = None,
    *,
    anchor_hidden: dict[int, torch.Tensor] | None = None,
    anchor_gap: torch.Tensor | int | None = None,
) -> tuple[bool, float, str, dict[str, list[float]]]:
    if scorer.config.scorer_architecture == ANCHOR_ARCHITECTURE:
        prediction = scorer.predict(
            history_input, current_input, previous_clean_latent,
            anchor_hidden=anchor_hidden, anchor_gap=anchor_gap,
        )
    else:
        prediction = scorer.predict(history_input, current_input, previous_clean_latent)
    details = scorer.score_details(prediction)
    if branches is None or len(branches) == len(FOUR_BRANCHES):
        accepted, value, name = scorer.accepts(prediction)
        return accepted, value, name, details
    # Every four-branch output is already independently CDF-normalized in
    # [0,1]. Only acceptance aggregation changes; the trained head and its
    # predicted branch values remain untouched. Apply the original temporal
    # worst-frame rule after averaging the selected branch scores.
    full_frame_scores = details["frame_scores"]
    selected = [
        sum(details[BRANCH_SCORE_FIELDS[name]][frame] for name in branches) / len(branches)
        for frame in range(len(full_frame_scores))
    ]
    details["all_frame_scores"] = full_frame_scores
    details["frame_scores"] = selected
    value = min(selected)
    return value >= scorer.threshold, value, "predicted_min_selected_branch_score", details

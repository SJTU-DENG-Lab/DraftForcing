"""Shared frozen-v9-draft utilities for discrepancy-head data and training.

The scorer itself deliberately remains the implementation in
``self_forcing_speculative/discrepancy_head.py``.  This file only adapts its
two frozen inputs to a self-contained v9 final draft: the v9 model consumes a
full sequence of 14B post-commit features rather than the original 1.3B
draft's own KV cache.
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import sys
from typing import Any

import torch

SPEC_DIR = Path(__file__).resolve().parents[2] / "shared" / "wan"
if str(SPEC_DIR) not in sys.path:
    sys.path.insert(0, str(SPEC_DIR))

from discrepancy_head import HiddenStateCapture
from final_checkpoint import load_final_draft, load_final_payload
from infer import denoising_schedule, target_context
from runtime import REPO_ROOT, speculative as impl


# Keep the original scorer payload format byte-for-byte compatible for its
# common fields.  The additional ``v9_*`` metadata prevents this launcher from
# accidentally training a head against the wrong frozen draft.
V9_SCORER_DATASET_FORMAT = "self_forcing_target_head_dataset_v1"
V9_SOURCE_FORMATS = frozenset({
    "self_forcing_v9_draft_dataset_v2",
    "self_forcing_v9_draft_dataset_v3",
})


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def load_v9_final_for_scorer(
    runtime: dict[str, Any], cfg: dict[str, Any], device: torch.device,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Load only the self-contained v9 final draft, never a raw 1.3B base."""
    # ``cfg`` is the actual existing v9 ``*_success.yaml`` selected by the
    # launcher, with scorer-only values overlaid from its hardcoded --set
    # arguments. The final loader verifies its target architecture against the
    # self-contained checkpoint, so a second shadow YAML is neither needed nor
    # permitted here.
    final_cfg = cfg
    value = str(cfg.get("v9_final_checkpoint", "")).strip()
    if not value:
        raise ValueError("v9_final_checkpoint is required")
    path = resolve_path(value)
    payload = load_final_payload(path)
    # ``load_final_draft`` additionally verifies the final payload's saved
    # target-context architecture.  Passing the supplied paired config keeps
    # this check independent of incidental scorer optimizer settings.
    model = load_final_draft(runtime, payload, final_cfg, device)
    if str(cfg.get("scorer_architecture", "v1")) == "v1":
        draft_layer = int(cfg["draft_layer"])
        if not 0 <= draft_layer < len(model.blocks):
            raise ValueError(
                f"draft_layer={draft_layer} is outside final v9 draft blocks [0, {len(model.blocks) - 1}]"
            )
    if int(cfg.get("v9_target_draft_steps", 0)) != 0:
        raise ValueError(
            "v9_target_draft_steps must be 0 for discrepancy-head training: "
            "the original scorer captures the final draft denoising state, which "
            "does not exist when its final call is replaced by the target model"
        )
    return model, final_cfg, payload


def make_v9_draft_pipeline(
    runtime: dict[str, Any], model: Any, final_cfg: dict[str, Any], device: torch.device,
) -> Any:
    steps = denoising_schedule(
        final_cfg, "inference_draft_denoising_steps", impl.DRAFT_DENOISING_STEPS,
    )
    warp = bool(final_cfg.get("inference_draft_warp_denoising_steps", impl.DRAFT_WARP_DENOISING_STEPS))
    return impl.make_pipeline(runtime, model.transformer, steps, warp, device)


def make_target_pipeline(
    runtime: dict[str, Any], transformer: Any, final_cfg: dict[str, Any], device: torch.device,
) -> Any:
    steps = denoising_schedule(
        final_cfg, "inference_target_denoising_steps", impl.TARGET_DENOISING_STEPS,
    )
    warp = bool(final_cfg.get("inference_target_warp_denoising_steps", impl.TARGET_WARP_DENOISING_STEPS))
    return impl.make_pipeline(runtime, transformer, steps, warp, device)


def generate_v9_draft_chunk(
    model: Any, pipeline: Any, noise: torch.Tensor, prompt: torch.Tensor,
    feature_chunks: dict[int, list[torch.Tensor]], layers: list[int], position: int,
    capture: HiddenStateCapture | None = None,
) -> tuple[torch.Tensor, dict[int, torch.Tensor] | None]:
    """Run the exact v9 inference sampler, optionally capturing its final block state.

    Capturing only the final denoising call is identical to the original
    discrepancy head's ``ChunkRunner.generate_chunk(..., capture_hidden=True)``.
    The context is the same concatenated post-commit 14B history used by v9
    inference; every previous draft proposal has already been committed by the
    caller before the next invocation.
    """
    if not all(feature_chunks[layer] for layer in layers):
        raise ValueError("v9 draft requires at least one committed target-history chunk")
    import noise_alignment as aligned
    if aligned.active():
        aligned.begin(int(position) * impl.NUM_FRAME_PER_BLOCK, "draft", noise)
    noisy = noise
    prediction = None
    context = target_context(feature_chunks, layers)
    try:
        for index, current_timestep in enumerate(pipeline.denoising_step_list):
            timestep = torch.full(
                (1, noisy.shape[1]), int(current_timestep),
                device=noisy.device, dtype=torch.long,
            )
            should_capture = capture is not None and index == len(pipeline.denoising_step_list) - 1
            with capture.record() if should_capture else nullcontext():
                _, prediction = model(noisy, timestep, prompt, context, [position])
            model.clear_target_context()
            if index + 1 < len(pipeline.denoising_step_list):
                next_timestep = pipeline.denoising_step_list[index + 1]
                flat = prediction.flatten(0, 1)
                step_noise = aligned.draw(flat, pipeline, index, next_timestep) if aligned.active() else torch.randn_like(flat)
                noisy = pipeline.scheduler.add_noise(
                    flat, step_noise,
                    torch.full((flat.shape[0],), int(next_timestep), device=flat.device, dtype=torch.long),
                ).unflatten(0, prediction.shape[:2])
    finally:
        model.clear_target_context()
    if prediction is None:
        raise RuntimeError("empty v9 draft denoising schedule")
    return prediction, None if capture is None else capture.pop()


def append_target_history(
    feature_chunks: dict[int, list[torch.Tensor]], hidden: dict[int, torch.Tensor], layers: list[int],
) -> None:
    for layer in layers:
        feature_chunks[layer].append(hidden[layer])

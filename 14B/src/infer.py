#!/usr/bin/env python3
"""Run the trained v9-adapted 1.3B draft with the online 14B target context.

``--target-draft-steps M`` optionally makes a draft proposal a hybrid
denoising trajectory: positive ``M`` replaces its first ``M`` draft-schedule
network calls with the 14B target, while negative ``M`` replaces its last
``abs(M)`` calls.  The draft schedule and its noise transitions are retained
verbatim; only the network that predicts a clean chunk at those positions is
changed.  This is deliberately distinct from changing either model's sampling
schedule.
"""
from __future__ import annotations

import argparse
import gc
from contextlib import nullcontext
from pathlib import Path

import torch

from acceptance_log import write_acceptance_from_stats
from anchor_history import ANCHOR_ARCHITECTURE, TargetAnchorState
from final_checkpoint import is_final_payload, load_final_draft
from model import SelfForcingV9Draft, adapter_spec_from_config, draft_layer_stride_from_config
from rmse_budget import add_budget_argument, make_rmse_budget
from score_drop_stop import (
    add_early_stop_argument, make_score_drop_stop, mark_forced_target,
    record_observation, stats_fields,
)
import noise_alignment as aligned
from runtime import load_configured_draft_transformer, load_yaml, speculative as impl
from v9_scorer_inference import (
    load_v9_scorer, parse_scorer_branches, score_v9_proposal,
    v2_fused_history, v3_previous_latents,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", default="", help="Text prompt for this video")
    parser.add_argument("--prompt-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--draft-chunks-after-target", type=parse_draft_chunks_after_target, default=1,
        help=("Number of consecutive draft chunks after each target chunk; "
              "use 'all' to generate only the first chunk fully with target and "
              "all remaining chunks with draft/hybrid proposals."),
    )
    parser.add_argument(
        "--target-draft-steps", type=int, default=0,
        help=("Per draft chunk, replace the first M (M>0) or last abs(M) (M<0) "
              "draft denoising-model calls with the 14B target; 0 keeps pure draft."),
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--scorer-checkpoint", default="")
    parser.add_argument("--scorer-threshold", type=float, default=None)
    parser.add_argument("--scorer-branches", default="all")
    add_budget_argument(parser)
    add_early_stop_argument(parser)
    return parser.parse_args()


def parse_draft_chunks_after_target(value: str) -> int | str:
    """Parse a finite target/draft cadence or the first-target-only mode."""
    if value == "all":
        return value
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer or 'all'")
    return parsed


def use_full_target_chunk(block: int, consecutive_draft: int,
                          draft_chunks_after_target: int | str) -> bool:
    """Select full-target chunks without affecting hybrid draft denoising."""
    return block == 0 or (
        draft_chunks_after_target != "all"
        and consecutive_draft >= draft_chunks_after_target
    )


def target_context(feature_chunks: dict[int, list[torch.Tensor]],
                   layers: list[int]) -> list[torch.Tensor]:
    """Build the single-item ragged context expected by SelfForcingV9Draft."""
    return [torch.stack(
        [torch.cat(feature_chunks[layer], dim=1).squeeze(0) for layer in layers], dim=0
    )]


def paired_target_chunk(runner, noise_chunk: torch.Tensor, start: int,
                        cpu_state: torch.Tensor, device_state: torch.Tensor,
                        keep_target_rng: bool = False) -> torch.Tensor:
    """Replay the target from the RNG state saved before the draft proposal.

    The initial latent noise is shared. Scheduler noise drawn inside the
    target schedule therefore matches a pure target chunk that started from
    the same state. The default restores the caller's post-draft RNG so a
    probe does not change later chunks. A selected rejection fallback passes
    ``keep_target_rng=True``: the draft schedule draws fewer noises than the
    target schedule, and restoring that shorter stream would make every later
    chunk diverge from the official target rollout.
    """
    cpu_after = torch.get_rng_state()
    device_after = torch.cuda.get_rng_state(noise_chunk.device)
    try:
        torch.set_rng_state(cpu_state)
        torch.cuda.set_rng_state(device_state, noise_chunk.device)
        return runner.generate_chunk(noise_chunk, start)
    finally:
        if not keep_target_rng:
            torch.set_rng_state(cpu_after)
            torch.cuda.set_rng_state(device_after, noise_chunk.device)


def denoising_schedule(cfg: dict, key: str, default: list[int]) -> list[int]:
    value = cfg.get(key, default)
    if not isinstance(value, list) or not value:
        raise ValueError(f"{key} must be a non-empty list of integer timesteps")
    steps = [int(item) for item in value]
    if any(step < 0 or step > 1000 for step in steps):
        raise ValueError(f"{key} values must be in [0, 1000]")
    return steps


def target_draft_step_indices(num_steps: int, target_draft_steps: int) -> frozenset[int]:
    """Resolve signed hybrid-step selection against one draft schedule.

    ``M > 0`` selects the first M calls, ``M < 0`` selects the final abs(M)
    calls, and zero selects none.  Rejecting an oversized M is important: it
    catches a configuration typo instead of silently turning every purported
    draft proposal into a target-only trajectory.
    """
    if isinstance(target_draft_steps, bool) or not isinstance(target_draft_steps, int):
        raise ValueError("target_draft_steps must be an integer")
    if num_steps < 1:
        raise ValueError("draft denoising schedule must be non-empty")
    selected = abs(target_draft_steps)
    if selected > num_steps:
        raise ValueError(
            f"abs(target_draft_steps)={selected} exceeds draft denoising steps={num_steps}"
        )
    if target_draft_steps > 0:
        return frozenset(range(selected))
    if target_draft_steps < 0:
        return frozenset(range(num_steps - selected, num_steps))
    return frozenset()


def generate_draft_chunk(
    model: SelfForcingV9Draft, pipeline, noise: torch.Tensor,
    prompt: torch.Tensor, context: list[torch.Tensor], position: int | float,
    *, target_runner=None, target_draft_steps: int = 0, return_step_sources: bool = False,
    draft_capture=None,
) -> torch.Tensor | tuple[torch.Tensor, list[str]] | tuple[torch.Tensor, list[str], dict[int, torch.Tensor]]:
    """Generate one proposal on the draft schedule, optionally hybridized.

    The target forward receives the target runner's live cache, which contains
    every already committed output chunk.  We intentionally keep using the
    *draft* pipeline scheduler after either kind of forward, so the supplied
    draft timesteps and all draft noise transitions are unchanged.
    """
    if aligned.active():
        aligned.begin(round(position * impl.NUM_FRAME_PER_BLOCK), "draft", noise)
    noisy = noise
    prediction = None
    target_indices = target_draft_step_indices(
        len(pipeline.denoising_step_list), target_draft_steps,
    )
    if target_indices and target_runner is None:
        raise ValueError("target_runner is required when target_draft_steps is non-zero")
    step_sources: list[str] = []
    for index, current_timestep in enumerate(pipeline.denoising_step_list):
        timestep = torch.full(
            (1, noisy.shape[1]), int(current_timestep),
            device=noisy.device, dtype=torch.long,
        )
        if index in target_indices:
            # ``target_runner`` was never reset between chunks.  This call
            # therefore uses the full target KV history, exactly like a normal
            # target generation step.  Its temporary current-chunk KV entries
            # are overwritten on the next denoising call and by the final
            # t=0 commit below.
            _, prediction = target_runner.forward(
                noisy, timestep, round(position * impl.NUM_FRAME_PER_BLOCK),
            )
            step_sources.append("target")
        else:
            # Keep position metadata on the host.  It is only used to select
            # RoPE offsets/target-prefix lengths and must not introduce a CUDA
            # .item() synchronization in every draft block.
            capture_final = draft_capture is not None and index == len(pipeline.denoising_step_list) - 1
            with draft_capture.record() if capture_final else nullcontext():
                _, prediction = model(noisy, timestep, prompt, context, [position])
            model.clear_target_context()
            step_sources.append("draft")
        if index + 1 < len(pipeline.denoising_step_list):
            next_timestep = pipeline.denoising_step_list[index + 1]
            flat = prediction.flatten(0, 1)
            step_noise = aligned.draw(flat, pipeline, index, next_timestep) if aligned.active() else torch.randn_like(flat)
            noisy = pipeline.scheduler.add_noise(
                flat, step_noise,
                torch.full((flat.shape[0],), int(next_timestep), device=flat.device, dtype=torch.long),
            ).unflatten(0, prediction.shape[:2])
    if prediction is None:
        raise RuntimeError("empty draft denoising schedule")
    if draft_capture is not None:
        if not step_sources or step_sources[-1] != "draft":
            raise ValueError("scorer requires the final denoising forward to use draft")
        hidden = draft_capture.pop()
        if return_step_sources:
            return prediction, step_sources, hidden
        return prediction, hidden
    if return_step_sources:
        return prediction, step_sources
    return prediction


def main() -> None:
    a = parse_args()
    cfg = load_yaml(a.config)
    layers = [int(x) for x in cfg["target_layers"]]
    target_steps = denoising_schedule(
        cfg, "inference_target_denoising_steps", impl.TARGET_DENOISING_STEPS
    )
    draft_steps = denoising_schedule(
        cfg, "inference_draft_denoising_steps", impl.DRAFT_DENOISING_STEPS
    )
    target_draft_step_indices(len(draft_steps), a.target_draft_steps)
    target_warp = bool(cfg.get(
        "inference_target_warp_denoising_steps", impl.TARGET_WARP_DENOISING_STEPS
    ))
    draft_warp = bool(cfg.get(
        "inference_draft_warp_denoising_steps", impl.DRAFT_WARP_DENOISING_STEPS
    ))
    runtime = impl.import_runtime()
    device = torch.device("cuda")
    prompt_text = a.prompt or impl.read_prompt(a.prompt_index)

    encoder = impl.load_official_text_encoder(runtime, device)
    with torch.inference_mode():
        condition = encoder(text_prompts=[prompt_text])
    del encoder
    gc.collect()
    torch.cuda.empty_cache()

    target_transformer = impl.load_transformer(
        runtime, impl.TARGET_CKPT, impl.TARGET_MODEL_NAME, True, device
    )
    target_pipeline = impl.make_pipeline(
        runtime, target_transformer, target_steps, target_warp, device,
    )
    checkpoint = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    if is_final_payload(checkpoint):
        # This branch deliberately never calls load_configured_draft_transformer:
        # the final checkpoint owns every 1.3B/v9 draft tensor.
        model = load_final_draft(runtime, checkpoint, cfg, device)
        draft_transformer = model.transformer
        draft_description = "self-contained final checkpoint"
    else:
        draft_transformer = load_configured_draft_transformer(runtime, cfg, device)
        draft_layer_stride = draft_layer_stride_from_config(cfg)
        adapter_spec = adapter_spec_from_config(cfg)
        model = SelfForcingV9Draft(
            draft_transformer, int(cfg["target_dim"]), layers,
            draft_layer_stride=draft_layer_stride,
            adapter_spec=adapter_spec,
        ).to(device)
        model.configure_trainable(str(cfg.get("trainable_scope", "attention")))
        saved_cfg = checkpoint.get("config", {})
        if ([int(x) for x in saved_cfg.get("target_layers", layers)] != layers
                or int(saved_cfg.get("target_dim", cfg["target_dim"])) != int(cfg["target_dim"])
                or draft_layer_stride_from_config(saved_cfg) != draft_layer_stride
                or adapter_spec_from_config(saved_cfg) != adapter_spec
                or str(saved_cfg.get("draft_pruned_checkpoint", ""))
                != str(cfg.get("draft_pruned_checkpoint", ""))):
            raise ValueError("checkpoint architecture/target feature configuration does not match inference config")
        missing, unexpected = model.load_state_dict(checkpoint["trainable"], strict=False)
        trainable_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
        bad_missing = [name for name in missing if name in trainable_names]
        if bad_missing or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing={bad_missing}, unexpected={unexpected}")
        model.to(dtype=torch.bfloat16).eval().requires_grad_(False)
        draft_description = f"base-backed adapter; stride={draft_layer_stride}; adapter={adapter_spec}"
    draft_pipeline = impl.make_pipeline(
        runtime, draft_transformer, draft_steps, draft_warp, device,
    )
    scorer = None
    scorer_branches = None
    draft_capture = None
    if a.scorer_checkpoint:
        scorer = load_v9_scorer(
            a.scorer_checkpoint, a.scorer_threshold, device, model, cfg, a.checkpoint,
            draft_payload=checkpoint,
        )
        if (len(draft_steps) - 1) in target_draft_step_indices(len(draft_steps), a.target_draft_steps):
            raise ValueError("scorer mode needs a final draft denoising forward")
        scorer_branches = parse_scorer_branches(a.scorer_branches, scorer.config.score_variant)
        if scorer.config.current_input_type == "hidden_state" and scorer.config.scorer_architecture in {"v1", "v3", ANCHOR_ARCHITECTURE}:
            draft_capture = impl.HiddenStateCapture(draft_transformer, [scorer.config.draft_layer])
    print(
        f"target denoise steps={target_steps}, warp={target_warp}; "
        f"draft denoise steps={draft_steps}, warp={draft_warp}; "
        f"target-draft-steps={a.target_draft_steps}; "
        f"draft={draft_description}; blocks={list(model.draft_block_indices)}",
        flush=True,
    )

    runner = impl.ChunkRunner("target", target_transformer, target_pipeline, condition, torch, device)
    runner.reset_cache()
    runner.enable_hidden_capture(layers)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    noise = torch.randn(
        [1, impl.NUM_OUTPUT_LATENT_FRAMES, impl.LATENT_CHANNELS,
         impl.LATENT_HEIGHT, impl.LATENT_WIDTH],
        device=device, dtype=torch.bfloat16,
    )
    aligned.start_video(a.seed, noise)
    chunks: list[torch.Tensor] = []
    feature_chunks: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}
    consecutive_draft = a.draft_chunks_after_target
    producers: list[str] = []
    decisions: list[dict] = []
    target_history: dict[int, torch.Tensor] | None = None
    anchor_state = TargetAnchorState()
    rmse_budget = make_rmse_budget(scorer, a.scorer_rmse_budget, mode=a.scorer_rmse_budget_mode)
    early_stop = make_score_drop_stop(a.early_stop, scorer is not None)
    if scorer is not None and scorer.config.scorer_architecture == ANCHOR_ARCHITECTURE and a.target_draft_steps:
        raise ValueError("anchor scorer requires pure Draft proposals")
    try:
        with torch.inference_mode():
            for block in range(impl.NUM_BLOCKS):
                start = block * 3
                budget_record = {}
                use_target = use_full_target_chunk(
                    block, consecutive_draft, a.draft_chunks_after_target,
                )
                early_forced = early_stop is not None and early_stop.should_force_target()
                use_target = use_target or (rmse_budget is not None and rmse_budget.should_force_target())
                use_target = use_target or early_forced
                if use_target:
                    clean = runner.generate_chunk(noise[:, start:start + 3], start)
                    producer = "target"
                    consecutive_draft = 0
                    if scorer is not None:
                        decision = {"block": block + 1,
                                    "candidate": "early_stop" if early_forced else "target_anchor",
                                    "result": "target", "accepted": None, "frame_scores": None,
                                    "block_score": None, "threshold": scorer.threshold}
                        mark_forced_target(early_stop, decision, early_forced)
                        decisions.append(decision)
                else:
                    context = target_context(feature_chunks, layers)
                    if scorer is not None and scorer.config.scorer_architecture == "v2":
                        model.enable_scorer_history_capture()
                    if scorer is not None:
                        cpu_state = torch.get_rng_state()
                        device_state = torch.cuda.get_rng_state(device)
                    proposal_result = generate_draft_chunk(
                        model, draft_pipeline, noise[:, start:start + 3],
                        condition["prompt_embeds"], context, block,
                        target_runner=runner, target_draft_steps=a.target_draft_steps,
                        return_step_sources=True, draft_capture=draft_capture,
                    )
                    if scorer is None:
                        clean, step_sources = proposal_result
                        accepted = True
                    else:
                        if scorer.config.scorer_architecture == "v2":
                            proposal, step_sources = proposal_result
                            history_input = v2_fused_history(model)
                            current_input = proposal
                            previous_input = None
                        elif scorer.config.scorer_architecture == "v3":
                            proposal, step_sources, draft_hidden = proposal_result
                            if not chunks:
                                raise RuntimeError("v3 scorer requires a committed previous latent frame")
                            history_input = None
                            current_input = draft_hidden
                            previous_input = v3_previous_latents(proposal, chunks[-1][:, -1:])
                        elif scorer.config.current_input_type == "clean_latent":
                            proposal, step_sources = proposal_result
                            if target_history is None:
                                raise RuntimeError("scorer has no committed target history")
                            history_input = target_history
                            current_input = proposal
                            previous_input = None
                        else:
                            proposal, step_sources, draft_hidden = proposal_result
                            if target_history is None:
                                raise RuntimeError("scorer has no committed target history")
                            history_input = target_history
                            current_input = draft_hidden
                            previous_input = None
                        anchor_inputs = (anchor_state.inputs(block)
                                         if scorer.config.scorer_architecture == ANCHOR_ARCHITECTURE else {})
                        accepted, score, score_name, details = score_v9_proposal(
                            scorer, history_input, current_input, scorer_branches, previous_input,
                            **anchor_inputs,
                        )
                        if rmse_budget is not None:
                            accepted, budget_record = rmse_budget.consider(details["frame_scores"], accepted)
                        decisions.append({
                            "block": block + 1, "candidate": "draft", "result": "draft" if accepted else "target(fallback)",
                            "accepted": accepted, "block_score": score, "score_name": score_name,
                            "frame_scores": details["frame_scores"], **scorer.branch_score_record(details),
                            "all_frame_scores": details.get("all_frame_scores"),
                            "selected_branches": list(scorer_branches) if scorer_branches is not None else None,
                            "threshold": scorer.threshold, "denoising_step_sources": step_sources,
                            **(anchor_state.metadata(block) if anchor_inputs else {}),
                            **budget_record,
                        })
                        print(f"block {block + 1}/{impl.NUM_BLOCKS}: {score_name}={score:.6f}, "
                              f"threshold={scorer.threshold:.6f}, accepted={accepted}, "
                              f"branches={a.scorer_branches}, frames={details['frame_scores']}"
                              + scorer.format_score_details(details), flush=True)
                        record_observation(
                            early_stop, decisions[-1], block + 1,
                            accepted=bool(accepted), block_score=float(score),
                        )
                        clean = proposal if accepted else paired_target_chunk(
                            runner, noise[:, start:start + 3], start, cpu_state, device_state,
                        )
                    if accepted:
                        producer = "draft" if not any(source == "target" for source in step_sources) else "hybrid"
                        consecutive_draft += 1
                    else:
                        producer = "target(fallback)"
                        consecutive_draft = 0
                hidden = runner.commit_clean_chunk(clean, start, capture_hidden=True)
                if hidden is None:
                    raise RuntimeError("target commit returned no hidden states")
                for layer in layers:
                    feature_chunks[layer].append(hidden[layer])
                target_history = hidden
                if rmse_budget is not None:
                    if use_target:
                        decisions[-1].update(rmse_budget.reset())
                    else:
                        rmse_budget.commit(accepted, budget_record)
                if scorer is not None and scorer.config.scorer_architecture == ANCHOR_ARCHITECTURE:
                    snapshot = {layer: scorer.head._pool_spatial(value).detach().clone()
                                for layer, value in hidden.items()}
                    anchor_state.commit(snapshot, block, producer)
                chunks.append(clean)
                producers.append(producer)
                if producer == "hybrid":
                    print(
                        f"block {block + 1}/{impl.NUM_BLOCKS}: hybrid "
                        f"(draft schedule step sources={'/'.join(step_sources)})",
                        flush=True,
                    )
                else:
                    print(f"block {block + 1}/{impl.NUM_BLOCKS}: {producer}", flush=True)
    finally:
        if draft_capture is not None:
            draft_capture.close()
        runner.disable_hidden_capture()
        runner.release_cache()
        model.clear_target_context()
    latents = torch.cat(chunks, dim=1)
    print("producer sequence:", " -> ".join(producers), flush=True)
    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if scorer is not None:
        import json
        stats = output.parent / "generation_stats" / f"{output.name}.json"
        stats.parent.mkdir(parents=True, exist_ok=True)
        stats.write_text(json.dumps({"video": output.name, "producer_sequence": producers,
                                     "scorer_checkpoint": a.scorer_checkpoint,
                                     "scorer_threshold": scorer.threshold,
                                     "scorer_branches": list(scorer_branches) if scorer_branches is not None else "all",
                                     "draft_chunks_after_target": a.draft_chunks_after_target,
                                     "decisions": decisions,
                                     **stats_fields(early_stop, a.early_stop)},
                                    ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        write_acceptance_from_stats(stats)
    del runner, target_pipeline, draft_pipeline, target_transformer, draft_transformer, model
    gc.collect()
    torch.cuda.empty_cache()

    vae = runtime["WanVAEWrapper"]().eval().to(device=device, dtype=torch.bfloat16)
    vae.requires_grad_(False)
    with torch.inference_mode():
        video = vae.decode_to_pixel(latents, use_cache=False)
        video = (video * 0.5 + 0.5).clamp(0, 1)
    impl.save_video(torch, video, output)


if __name__ == "__main__":
    main()

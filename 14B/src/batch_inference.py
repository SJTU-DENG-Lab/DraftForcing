#!/usr/bin/env python3
"""Multi-GPU evaluation entrypoint for the v9-adapted draft model.

One process owns one GPU and loads the target, draft, and trained v9 adapter
once.  ``--draft-chunks-after-target K`` means one target-generated anchor,
then exactly K draft-generated chunks; ``all`` means that only the first chunk
is fully target-generated.  ``--target-draft-steps M`` can replace
the first M (M>0) or final abs(M) (M<0) network calls of every draft-schedule
proposal with the target, without changing its draft schedule.  Every selected
draft/hybrid chunk is replayed through the frozen target at t=0 before the
next proposal, matching ``infer.py`` and the training-time live target commit
semantics.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import torch

from acceptance_log import write_acceptance_from_stats
from anchor_history import ANCHOR_ARCHITECTURE, TargetAnchorState
from final_checkpoint import is_final_payload, load_final_draft
import noise_alignment as aligned
from rmse_budget import add_budget_argument, make_rmse_budget
from score_drop_stop import (
    add_early_stop_argument, make_score_drop_stop, mark_forced_target,
    record_observation, stats_fields,
)
from infer import (
    denoising_schedule,
    generate_draft_chunk,
    paired_target_chunk,
    parse_draft_chunks_after_target,
    target_context,
    target_draft_step_indices,
    use_full_target_chunk,
)
from model import SelfForcingV9Draft, adapter_spec_from_config, draft_layer_stride_from_config
from runtime import load_configured_draft_transformer, load_yaml, speculative as impl
from v9_scorer_inference import (
    load_v9_scorer, parse_scorer_branches, score_v9_proposal,
    v2_fused_history, v3_previous_latents,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--prompts-file", required=True)
    parser.add_argument("--extended-prompts-file", default="")
    parser.add_argument("--start-prompt", type=int, default=0)
    parser.add_argument("--num-prompts", type=int, default=0)
    parser.add_argument("--prompt-rank", type=int, default=0)
    parser.add_argument("--prompt-world-size", type=int, default=1)
    parser.add_argument("--sample-start", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument(
        "--draft-chunks-after-target", type=parse_draft_chunks_after_target, default=1,
    )
    parser.add_argument(
        "--target-draft-steps", type=int, default=0,
        help=("For every draft proposal, use target for the first M (M>0) or "
              "last abs(M) (M<0) draft-schedule forwards; 0 is pure draft."),
    )
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--naming-mode", choices=("indexed", "vbench"), required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--measure-sampling-time", action="store_true")
    parser.add_argument("--scorer-checkpoint", default="")
    parser.add_argument("--scorer-threshold", type=float, default=None)
    parser.add_argument("--scorer-branches", default="all")
    add_budget_argument(parser)
    add_early_stop_argument(parser)
    return parser.parse_args()


def read_lines(path: Path) -> list[str]:
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    if not lines or any(not line for line in lines):
        raise ValueError(f"prompt 文件必须非空且不含空行: {path}")
    return lines


def read_jobs(args: argparse.Namespace) -> list[tuple[int, str, str, int, Path]]:
    prompts = read_lines(Path(args.prompts_file))
    model_prompts = prompts if not args.extended_prompts_file else read_lines(Path(args.extended_prompts_file))
    if len(model_prompts) != len(prompts):
        raise ValueError("原始/扩写 prompt 数量不一致")
    if not 0 <= args.start_prompt < len(prompts) or args.num_prompts < 0:
        raise ValueError("非法 prompt 范围")
    if args.prompt_world_size < 1 or not 0 <= args.prompt_rank < args.prompt_world_size:
        raise ValueError("prompt rank/world size 不合法")
    end = len(prompts) if args.num_prompts == 0 else min(len(prompts), args.start_prompt + args.num_prompts)
    output_dir = Path(args.output_dir)
    selected = ((index, prompts[index], model_prompts[index]) for index in range(args.start_prompt, end)
                if index % args.prompt_world_size == args.prompt_rank)
    return [(index, prompt, model_prompt, sample,
             output_dir / filename(prompt, index, sample, args.naming_mode))
            for index, prompt, model_prompt in selected
            for sample in range(args.sample_start, args.sample_start + args.num_samples)]


def filename(prompt: str, index: int, sample: int, mode: str) -> str:
    if mode == "vbench":
        if "/" in prompt or "\\" in prompt or "\x00" in prompt:
            raise ValueError(f"VBench prompt 不能作为文件名: {prompt!r}")
        name = f"{prompt}-{sample}.mp4"
        if len(name.encode("utf-8")) > 250:
            raise ValueError(f"VBench 文件名过长: {prompt!r}")
        return name
    slug = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", prompt)
    slug = re.sub(r"\s+", " ", slug).strip().rstrip(".")[:80] or "prompt"
    return f"p{index:05d}_s{sample:02d}__{slug}.mp4"


def noise_for(seed: int, device: torch.device) -> torch.Tensor:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    initial = torch.randn(
        [1, impl.NUM_OUTPUT_LATENT_FRAMES, impl.LATENT_CHANNELS,
         impl.LATENT_HEIGHT, impl.LATENT_WIDTH],
        device=device, dtype=torch.bfloat16,
    )
    aligned.start_video(seed, initial)
    return initial


def encode_prompts(runtime: dict[str, Any], prompts: set[str], device: torch.device) -> dict[str, dict[str, torch.Tensor]]:
    encoder = impl.load_official_text_encoder(runtime, device)
    result: dict[str, dict[str, torch.Tensor]] = {}
    with torch.inference_mode():
        for prompt in sorted(prompts):
            result[prompt] = {
                key: value.to("cpu", dtype=torch.bfloat16).contiguous()
                for key, value in encoder(text_prompts=[prompt]).items()
            }
    del encoder
    gc.collect()
    torch.cuda.empty_cache()
    return result


def load_adapter(cfg: dict[str, Any], checkpoint: dict[str, Any], draft_transformer: Any,
                 layers: list[int], device: torch.device) -> SelfForcingV9Draft:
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
    return model.to(dtype=torch.bfloat16).eval().requires_grad_(False)


def stats_path(output: Path) -> Path:
    return output.parent / "generation_stats" / f"{output.name}.json"


def write_stats(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def combination_identity(args: argparse.Namespace, attention: dict[str, Any]) -> dict[str, Any]:
    def revision(value: str | Path) -> dict[str, Any] | None:
        if not value:
            return None
        path = Path(value).resolve()
        stat = path.stat()
        return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}

    identity = {
        "format": "v9_attention_comparison_v1",
        "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
        "draft": revision(args.checkpoint), "target": revision(impl.TARGET_CKPT),
        "scorer": revision(args.scorer_checkpoint),
        "target_attention": attention, "base_seed": args.base_seed,
        "draft_chunks_after_target": args.draft_chunks_after_target,
        "target_draft_steps": args.target_draft_steps,
        "scorer_threshold": args.scorer_threshold, "scorer_branches": args.scorer_branches,
        "framewise_scorer": False,
        "oracle_scorer": False, "oracle_score_mode": "motion",
        "fps": args.fps,
        "noise_protocol": aligned.VERSION,
        "scorer_rmse_budget": getattr(args, "scorer_rmse_budget", 0),
        "scorer_rmse_budget_mode": getattr(args, "scorer_rmse_budget_mode", "candidate"),
        "native_draft": False,
        "native_k": 3,
    }
    # Only record the flag when it changes the video. Off and framewise match
    # older stats that did not have this key.
    if args.scorer_checkpoint and int(getattr(args, "early_stop", 0)) == 1:
        identity["early_stop"] = 1
    return identity


def sample_one(index: int, prompt: str, model_prompt: str, sample: int, output: Path,
               conditions: dict[str, dict[str, torch.Tensor]], target_transformer: Any,
               target_pipeline: Any, draft_pipeline: Any, model: SelfForcingV9Draft,
               layers: list[int], device: torch.device, args: argparse.Namespace,
               scorer: impl.DiscrepancyScorer | None = None,
               draft_capture: impl.HiddenStateCapture | None = None,
               scorer_branches: tuple[str, ...] | None = None) -> None:
    if (scorer is not None and scorer.config.scorer_architecture == ANCHOR_ARCHITECTURE
            and args.target_draft_steps):
        raise ValueError("anchor scorer requires whole chunks and pure Draft proposals")
    anchor_state = TargetAnchorState()
    rmse_budget = make_rmse_budget(
        scorer, args.scorer_rmse_budget, framewise=False, oracle=False,
        mode=args.scorer_rmse_budget_mode,
    )
    early_stop = make_score_drop_stop(
        getattr(args, "early_stop", 0),
        scorer is not None,
    )
    seed = args.base_seed + index * 100000 + sample
    condition = {key: value.to(device, dtype=torch.bfloat16).contiguous()
                 for key, value in conditions[model_prompt].items()}
    runner = impl.ChunkRunner("target", target_transformer, target_pipeline, condition, torch, device)
    runner.reset_cache()
    runner.enable_hidden_capture(layers)
    chunks: list[torch.Tensor] = []
    feature_chunks: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}
    producers: list[str] = []
    proposal_step_sources: list[list[str]] = []
    target_generated_chunks = 0
    hybrid_generated_chunks = 0
    target_denoising_forwards = 0
    draft_denoising_forwards = 0
    candidate_draft_forwards = 0
    rejected_draft_chunks = 0
    decisions: list[dict[str, Any]] = []
    target_history: dict[int, torch.Tensor] | None = None
    try:
        noise = noise_for(seed, device)
        measure_time = getattr(args, "measure_sampling_time", False)
        sampling_seconds = None
        if measure_time:
            torch.cuda.synchronize(device)
            sampling_started = time.perf_counter()
        with torch.inference_mode():
            consecutive_draft = args.draft_chunks_after_target
            for block in range(impl.NUM_BLOCKS):
                start = block * impl.NUM_FRAME_PER_BLOCK
                budget_record: dict[str, Any] = {}
                use_target = use_full_target_chunk(
                    block, consecutive_draft, args.draft_chunks_after_target,
                )
                early_forced = early_stop is not None and early_stop.should_force_target()
                use_target = use_target or (rmse_budget is not None and rmse_budget.should_force_target())
                use_target = use_target or early_forced
                if use_target:
                    clean = runner.generate_chunk(noise[:, start:start + impl.NUM_FRAME_PER_BLOCK], start)
                    producer = "target"
                    target_generated_chunks += 1
                    step_sources = ["target"] * len(target_pipeline.denoising_step_list)
                    consecutive_draft = 0
                    if scorer is not None:
                        decision = {
                            "block": block + 1, "latent_range": [start, start + impl.NUM_FRAME_PER_BLOCK],
                            "candidate": "early_stop" if early_forced else "target_anchor",
                            "result": "target", "accepted": None,
                            "frame_scores": None, "block_score": None, "threshold": scorer.threshold,
                        }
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
                        model, draft_pipeline,
                        noise[:, start:start + impl.NUM_FRAME_PER_BLOCK],
                        condition["prompt_embeds"], context, block,
                        target_runner=runner, target_draft_steps=args.target_draft_steps,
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
                                raise RuntimeError("v9 scorer has no committed target history")
                            history_input = target_history
                            current_input = proposal
                            previous_input = None
                        else:
                            proposal, step_sources, draft_hidden = proposal_result
                            if target_history is None:
                                raise RuntimeError("v9 scorer has no committed target history")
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
                        candidate_draft_forwards += sum(source == "draft" for source in step_sources)
                        rejected_draft_chunks += int(not accepted)
                        if not accepted:
                            # A rejected proposal still cost its draft-schedule
                            # forwards. Include them in the compute totals;
                            # the selected target fallback is counted below.
                            target_denoising_forwards += sum(source == "target" for source in step_sources)
                            draft_denoising_forwards += sum(source == "draft" for source in step_sources)
                        decisions.append({
                            "block": block + 1, "latent_range": [start, start + impl.NUM_FRAME_PER_BLOCK],
                            "candidate": "draft", "result": "draft" if accepted else "target(fallback)",
                            "accepted": bool(accepted), "frame_scores": details["frame_scores"],
                            **scorer.branch_score_record(details), "block_score": float(score),
                            "all_frame_scores": details.get("all_frame_scores"),
                            "selected_branches": list(scorer_branches) if scorer_branches is not None else None,
                            "score_name": score_name, "threshold": scorer.threshold,
                            **(anchor_state.metadata(block) if anchor_inputs else {}),
                            **budget_record,
                            "denoising_step_sources": step_sources,
                            "raw_reconstruction_errors": details.get("raw_reconstruction_errors"),
                            "raw_local_errors": details.get("raw_local_errors"),
                            "raw_global_errors": details.get("raw_global_errors"),
                            "raw_smooth_errors": details.get("raw_smooth_errors"),
                            "raw_ssim_scores": details.get("raw_ssim_scores"),
                            "rgb_frame_ssim": details.get("rgb_frame_ssim"),
                            "ssim_cdf_source": details.get("ssim_cdf_source"),
                            "ssim_cdf_samples": details.get("ssim_cdf_samples"),
                            "raw_chunk_ssim_mean": details.get("raw_chunk_ssim_mean"),
                            "ssim_cdf_chunk_mean": details.get("ssim_cdf_chunk_mean"),
                            "ssim_reference_source": details.get("ssim_reference_source"),
                            "raw_lpips_errors": details.get("raw_lpips_errors"),
                            "rgb_frame_lpips": details.get("rgb_frame_lpips"),
                            "raw_chunk_lpips_mean": details.get("raw_chunk_lpips_mean"),
                            "lpips_cdf_chunk_mean": details.get("lpips_cdf_chunk_mean"),
                            "lpips_cdf_source": details.get("lpips_cdf_source"),
                            "lpips_cdf_samples": details.get("lpips_cdf_samples"),
                            "lpips_reference_source": details.get("lpips_reference_source"),
                            "branch_cdf_sources": details.get("branch_cdf_sources"),
                            "branch_cdf_samples": details.get("branch_cdf_samples"),
                        })
                        print(
                            f"[{output.name}] block {block + 1}/{impl.NUM_BLOCKS}: "
                            f"{score_name}={score:.6f}, threshold={scorer.threshold:.6f}, "
                            f"accepted={accepted}, branches={args.scorer_branches}, frames={details['frame_scores']}"
                            + scorer.format_score_details(details), flush=True,
                        )
                        record_observation(
                            early_stop, decisions[-1], block + 1,
                            accepted=bool(accepted), block_score=float(score),
                            label=f"[{output.name}]",
                        )
                        if accepted:
                            clean = proposal
                        else:
                            # Continue from the target schedule's RNG. Restoring
                            # the draft stream would drop one scheduler draw per
                            # rejection and desynchronize every later chunk.
                            clean = paired_target_chunk(
                                runner, noise[:, start:start + impl.NUM_FRAME_PER_BLOCK],
                                start, cpu_state, device_state, keep_target_rng=True,
                            )
                    if accepted:
                        producer = "draft" if not any(source == "target" for source in step_sources) else "hybrid"
                        hybrid_generated_chunks += producer == "hybrid"
                        consecutive_draft += 1
                    else:
                        producer = "target(fallback)"
                        target_generated_chunks += 1
                        consecutive_draft = 0
                        step_sources = ["target"] * len(target_pipeline.denoising_step_list)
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
                proposal_step_sources.append(step_sources)
                target_denoising_forwards += sum(source == "target" for source in step_sources)
                draft_denoising_forwards += sum(source == "draft" for source in step_sources)
                if producer == "hybrid":
                    print(
                        f"[{output.name}] block {block + 1}/{impl.NUM_BLOCKS}: hybrid "
                        f"(draft schedule step sources={'/'.join(step_sources)})",
                        flush=True,
                    )
                else:
                    print(f"[{output.name}] block {block + 1}/{impl.NUM_BLOCKS}: {producer}", flush=True)
        if measure_time:
            torch.cuda.synchronize(device)
            sampling_seconds = time.perf_counter() - sampling_started
        latents = torch.cat(chunks, dim=1).cpu()
        latent_path = output.with_suffix(".latent.pt")
        torch.save(latents, latent_path)
        draft_generated_chunks = sum(producer in ("draft", "hybrid") for producer in producers)
        video_stats = stats_path(output)
        write_stats(video_stats, {
            "format": "self_forcing_v9_draft_generation_stats_v2",
            "target_attention": {"backend": "none"},
            "combination_identity": getattr(args, "combination_identity", None),
            "scorer_context_status": "original_context" if scorer is not None else "no_learned_scorer",
            "sampling_seconds": sampling_seconds,
            "sampling_timing_scope": "chunk_rollout_wall_time_excluding_model_loading_t5_vae_and_video_latent_io",
            "video": output.name,
            "prompt_index": index,
            "prompt": prompt,
            "model_prompt": model_prompt,
            "sample": sample,
            "seed": seed,
            "draft_chunks_after_target": args.draft_chunks_after_target,
            "target_draft_steps": args.target_draft_steps,
            "acceptance_mode": "scorer" if scorer is not None else "fixed_k",
            "scorer_checkpoint": args.scorer_checkpoint if scorer is not None else None,
            "scorer_threshold": scorer.threshold if scorer is not None else None,
            "scorer_branches": list(scorer_branches) if scorer_branches is not None else "all",
            "decisions": decisions if scorer is not None else None,
            "rejected_draft_chunks": rejected_draft_chunks,
            "candidate_draft_denoising_forwards": candidate_draft_forwards,
            "producer_sequence": producers,
            "denoising_step_sources": proposal_step_sources,
            "selected_target_chunks": target_generated_chunks,
            "selected_draft_chunks": draft_generated_chunks,
            "selected_hybrid_chunks": hybrid_generated_chunks,
            "selected_target_frames": target_generated_chunks * impl.NUM_FRAME_PER_BLOCK,
            "selected_draft_frames": draft_generated_chunks * impl.NUM_FRAME_PER_BLOCK,
            # Keep the original chunk-level counter for compatibility.  The
            # forward-level counts below are the accurate compute accounting
            # for hybrid trajectories.
            "target_generation_calls": target_generated_chunks,
            "target_commit_calls": len(producers),
            "draft_generation_calls": draft_generated_chunks,
            "target_denoising_forwards": target_denoising_forwards,
            "draft_denoising_forwards": draft_denoising_forwards,
            **stats_fields(early_stop, getattr(args, "early_stop", 0)),
        })
        if scorer is not None:
            write_acceptance_from_stats(video_stats)
        print(f"[{output.name}] producer sequence: {' -> '.join(producers)}", flush=True)
    finally:
        runner.disable_hidden_capture()
        runner.release_cache()
        model.clear_target_context()
        del condition, chunks, feature_chunks
        torch.cuda.empty_cache()


def decode_pending(runtime: dict[str, Any], jobs: list[tuple[int, str, str, int, Path]], device: torch.device,
                   fps: int) -> None:
    # ``jobs`` are precisely the outputs requested by this invocation.  In an
    # explicit overwrite run the old MP4 may still exist, but must be replaced.
    pending = [output for *_, output in jobs]
    if not pending:
        return
    vae = runtime["WanVAEWrapper"]().eval().to(device=device, dtype=torch.bfloat16)
    vae.requires_grad_(False)
    for output in pending:
        latent_path = output.with_suffix(".latent.pt")
        if not latent_path.is_file():
            raise RuntimeError(f"缺少待解码 latent: {latent_path}")
        latents = torch.load(latent_path, map_location=device, weights_only=True)
        with torch.inference_mode():
            video = (vae.decode_to_pixel(latents, use_cache=False) * 0.5 + 0.5).clamp(0, 1)
        if fps != 16:
            print(f"[{output.name}] requested fps={fps}; realtime-video save_video is fixed at 16 fps", flush=True)
        impl.save_video(torch, video, output)
        latent_path.unlink()
        if hasattr(vae.model, "clear_cache"):
            vae.model.clear_cache()
        del latents, video
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    if not args.checkpoint:
        raise ValueError("缺少 draft checkpoint")
    attention_description = {"backend": "none"}
    if args.num_samples < 1 or args.sample_start < 0 or args.base_seed < 0:
        raise ValueError("draft/sample/seed 参数不合法")
    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA GPU")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs = read_jobs(args)
    args.combination_identity = combination_identity(args, attention_description)
    if not args.overwrite:
        # A resumed comparison must not silently reuse dense-attention videos
        # or outputs produced by another head file/commit policy.
        for index, prompt, model_prompt, sample, output in jobs:
            if not output.exists():
                continue
            path = stats_path(output)
            saved = json.loads(path.read_text()) if path.is_file() else {}
            actual = saved.get("target_attention", {"backend": "none"})
            if any(actual.get(key) != value for key, value in attention_description.items()):
                raise ValueError(f"existing video's attention backend differs; choose a new output directory: {output}")
            saved_identity = saved.get("combination_identity")
            if saved_identity is not None and saved_identity != args.combination_identity:
                raise ValueError(f"existing video's model/policy/seed differs; choose a new output directory: {output}")
            if saved_identity is not None and (
                saved.get("prompt_index") != index or saved.get("sample") != sample
                or saved.get("prompt") != prompt or saved.get("model_prompt") != model_prompt
            ):
                raise ValueError(f"existing video's prompt differs: {output}")
    print(f"prompts/jobs for rank {args.prompt_rank}: {len({job[0] for job in jobs})}/{len(jobs)}; output={output_dir}", flush=True)
    pending = [job for job in jobs if args.overwrite or not job[4].exists()]
    if not pending:
        print("all assigned videos already exist", flush=True)
        return

    cfg = load_yaml(args.config)
    layers = [int(item) for item in cfg["target_layers"]]
    target_steps = denoising_schedule(cfg, "inference_target_denoising_steps", impl.TARGET_DENOISING_STEPS)
    draft_steps = denoising_schedule(cfg, "inference_draft_denoising_steps", impl.DRAFT_DENOISING_STEPS)
    target_draft_step_indices(len(draft_steps), args.target_draft_steps)
    target_warp = bool(cfg.get("inference_target_warp_denoising_steps", impl.TARGET_WARP_DENOISING_STEPS))
    draft_warp = bool(cfg.get("inference_draft_warp_denoising_steps", impl.DRAFT_WARP_DENOISING_STEPS))
    runtime = impl.import_runtime()
    device = torch.device("cuda")
    conditions = encode_prompts(runtime, {job[2] for job in pending}, device)
    target_transformer = impl.load_transformer(
        runtime, impl.TARGET_CKPT, impl.TARGET_MODEL_NAME,
        True, device,
    )
    target_pipeline = impl.make_pipeline(runtime, target_transformer, target_steps, target_warp, device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if is_final_payload(checkpoint):
        # Do not load a raw/official Self-Forcing draft as a hidden base.  The
        # final checkpoint is the complete draft and only 14B remains external.
        model = load_final_draft(runtime, checkpoint, cfg, device)
        draft_transformer = model.transformer
        draft_description = "self-contained final checkpoint"
    else:
        draft_transformer = load_configured_draft_transformer(runtime, cfg, device)
        model = load_adapter(cfg, checkpoint, draft_transformer, layers, device)
        draft_description = "base-backed adapter checkpoint"
    draft_pipeline = impl.make_pipeline(runtime, draft_transformer, draft_steps, draft_warp, device)
    scorer = None
    scorer_branches = None
    draft_capture = None
    if args.scorer_checkpoint:
        scorer = load_v9_scorer(
            args.scorer_checkpoint, args.scorer_threshold, device, model, cfg, args.checkpoint,
            draft_payload=checkpoint,
        )
        if (len(draft_steps) - 1) in target_draft_step_indices(len(draft_steps), args.target_draft_steps):
            raise ValueError("scorer mode needs the final denoising forward from draft")
        scorer_branches = parse_scorer_branches(args.scorer_branches, scorer.config.score_variant)
        if (scorer.config.current_input_type == "hidden_state" and
                scorer.config.scorer_architecture in {"v1", "v3", ANCHOR_ARCHITECTURE}):
            draft_capture = impl.HiddenStateCapture(draft_transformer, [scorer.config.draft_layer])
    print(f"draft={draft_description}; blocks={list(model.draft_block_indices)}", flush=True)
    print(
        f"target denoise steps={target_steps}, warp={target_warp}; "
        f"draft denoise steps={draft_steps}, warp={draft_warp}; "
        f"target-draft-steps={args.target_draft_steps}",
        flush=True,
    )
    try:
        for job in pending:
            sample_one(*job, conditions, target_transformer, target_pipeline, draft_pipeline,
                       model, layers, device, args, scorer, draft_capture, scorer_branches)
    finally:
        if draft_capture is not None:
            draft_capture.close()
        del model, target_pipeline, draft_pipeline, target_transformer, draft_transformer, conditions
        gc.collect()
        torch.cuda.empty_cache()
    decode_pending(runtime, pending, device, args.fps)


if __name__ == "__main__":
    main()

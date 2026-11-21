#!/usr/bin/env python3
"""Shard prompt/sample jobs between H3 worlds; all ranks inside a world agree."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from draft import install_h20_linear_guard
from generators import policy_name, prepare_generators, resolved_limit
from generation_identity import (file_revision, matches_video, native_latent_path,
                                 replay_latent_path, run_identity, video_identity)
from geometry import geometry_from_config
from h3_common import atomic_torch_save, load_yaml, resolve_path
from h3_runtime import open_session
from commit_policy import inference_config
from latent_layout import broadcast_flag
from media import (generation_record, save_first_frame, save_json, save_mp4,
                   save_native_mp4, seed_for, stats_path, video_name)
from parallel import WorkerShard
from rollout import speculate, target_chunked, target_only
from paired_noise import INFERENCE_SEED_POLICIES, configure_inference_seed_policy
from scorer_policy import add_policy_arguments, configure_policy
from wan_runtime import encode_wan_prompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--mapper", default="")
    parser.add_argument("--prompts-file", required=True)
    parser.add_argument("--extended-prompts-file", default="")
    parser.add_argument("--start-prompt", type=int, default=0)
    parser.add_argument("--num-prompts", type=int, default=0)
    parser.add_argument("--sample-start", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--max-blocks", default="")
    parser.add_argument("--scorer-checkpoint", default="")
    parser.add_argument("--scorer-threshold", default="")
    add_policy_arguments(parser)
    parser.add_argument("--target-only", action="store_true")
    parser.add_argument("--paired-target", action="store_true")
    parser.add_argument("--sampling-seed-policy", choices=INFERENCE_SEED_POLICIES, default="auto",
                        help="auto selects the final per-chunk RNG policy")
    parser.add_argument("--av-mode", choices=("video_only", "joint", "av_complete"), default="video_only")
    parser.add_argument("--video-provider", choices=("target", "file"), default="target")
    parser.add_argument("--v2a-steps", type=int, default=4)
    parser.add_argument("--video-latents-dir", default="", help="av_complete/file: native joint dumps or original Raven flat dumps")
    parser.add_argument("--latent-dump-dir", default="", help="save native Target latents for exact video replay")
    parser.add_argument("--naming-mode", choices=("vbench", "indexed"), default="indexed")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--save-opening-target", action="store_true",
                        help="also decode the raw opening Target block in isolation and save its first PNG/hash")
    return parser.parse_args()


def read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    args = parse_args()
    # Target-only never builds the Wan draft, but Qwen3-VL q_proj (8192x5120)
    # hits the same H20 bf16 SIGFPE on short prompts such as MovieGen index 9.
    install_h20_linear_guard()
    cfg = inference_config(configure_inference_seed_policy(load_yaml(args.config), getattr(args, "sampling_seed_policy", "")))
    configure_policy(cfg, args, enabled=not (args.target_only or args.paired_target) and bool(args.scorer_checkpoint))
    geometry = geometry_from_config(cfg)
    prompts = read_lines(resolve_path(args.prompts_file))
    model_prompts = prompts
    if args.extended_prompts_file:
        model_prompts = read_lines(resolve_path(args.extended_prompts_file))
        if len(model_prompts) != len(prompts):
            raise ValueError("original and extended prompt files have different lengths")
    end = len(prompts) if args.num_prompts == 0 else min(len(prompts), args.start_prompt + args.num_prompts)
    if not 0 <= args.start_prompt < len(prompts):
        raise ValueError("empty prompt range")
    if args.num_prompts < 0 or args.sample_start < 0 or args.num_samples < 1:
        raise ValueError("invalid prompt/sample range")
    jobs = [(index, sample) for index in range(args.start_prompt, end)
            for sample in range(args.sample_start, args.sample_start + args.num_samples)]
    names = [video_name(prompts[index], index, sample, args.naming_mode) for index, sample in jobs]
    if len(names) != len(set(names)):
        raise ValueError("prompt/sample jobs produce duplicate filenames; use indexed naming or unique prompts")
    worker = WorkerShard.from_env()
    selected = worker.indices(len(jobs))
    if not selected:
        return
    output = resolve_path(args.output_dir)
    av_mode = getattr(args, "av_mode", "video_only")
    variant = cfg.get("h3_target_variant", "raven_streaming")
    provider = getattr(args, "video_provider", "target")
    v2a_steps = int(getattr(args, "v2a_steps", 4))
    dump_root = resolve_path(args.latent_dump_dir).resolve() if getattr(args, "latent_dump_dir", "") else None
    replay_root = resolve_path(args.video_latents_dir).resolve() if getattr(args, "video_latents_dir", "") else None
    if av_mode != "video_only" and not args.target_only:
        raise ValueError("joint/av_complete require --target-only; paired/speculative training uses video_only")
    if v2a_steps < 1:
        raise ValueError("v2a-steps must be positive")
    if av_mode == "av_complete" and provider == "file" and (replay_root is None or not replay_root.is_dir()):
        raise ValueError("av_complete/file needs an existing --video-latents-dir")
    if dump_root is not None and not args.target_only:
        raise ValueError("native latent dumping requires --target-only")
    session_options = {} if av_mode == "video_only" else dict(av_mode=av_mode, video_provider=provider, v2a_steps=v2a_steps)
    session = open_session(cfg, worker.runtime(output), **session_options)
    limit = resolved_limit(args.max_blocks, cfg)
    model = pipeline = mapper = scorer = encoder = None
    threshold = None
    if args.target_only and args.paired_target:
        raise ValueError("choose either --target-only or --paired-target")
    if args.target_only or args.paired_target:
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        policy = "target_only" if args.target_only else "paired_h3"
    else:
        if not args.checkpoint:
            raise ValueError("speculative generation needs --checkpoint; its paired mapper is inside that file")
        model, pipeline, mapper, scorer, encoder, threshold = prepare_generators(
            session, cfg, args.checkpoint, args.mapper, args.scorer_checkpoint, args.scorer_threshold,
        )
        policy = policy_name(limit, args.scorer_checkpoint, threshold,
                             cfg["scorer_rmse_budget"], cfg["scorer_rmse_budget_mode"])
    run = run_identity(cfg, args, limit=limit, threshold=threshold) if session.rank == 0 else None
    for job in selected:
        index, sample = jobs[job]
        filename_prompt = prompts[index]
        condition = model_prompts[index]
        if not filename_prompt or not condition:
            raise ValueError(f"prompt {index} is blank")
        # Every rank in this worker executes this same job and the same collectives.
        destination = output / video_name(filename_prompt, index, sample, args.naming_mode)
        seed = seed_for(args.base_seed, index, sample)
        replay_file = replay_latent_path(replay_root, index, sample, condition) if av_mode == "av_complete" and provider == "file" else None
        if replay_file is not None:
            # Native _provide_video reads this exact video. Validate labels as
            # well as shape before its full rollout, and keep file revision in
            # the per-video cache identity.
            session.meta.video_latents_dir = str(replay_file.parent)
            payload = torch.load(replay_file, map_location="cpu", weights_only=False)
            if payload.get("prompt") != condition:
                raise ValueError(f"replay prompt differs: {replay_file}")
            if payload.get("seed", seed) != seed:
                raise ValueError(f"replay seed differs: {replay_file}")
            if payload.get("sampling_seed_policy", "whole_video_v1") != cfg["sampling_seed_policy"]:
                raise ValueError(f"replay noise protocol differs: {replay_file}; regenerate joint latents with the same sampling seed policy")
            if payload.get("geometry", geometry.as_dict()) != geometry.as_dict():
                raise ValueError(f"replay geometry metadata differs: {replay_file}")
            expected_shape = (geometry.target_channels, geometry.target_latent_frames, *geometry.target_latent_hw)
            if not isinstance(payload.get("video"), torch.Tensor) or tuple(payload["video"].shape) != expected_shape:
                raise ValueError(f"replay geometry differs: {replay_file}")
            del payload
        identity = video_identity(
            run, prompt=filename_prompt, condition=condition, index=index, sample=sample,
            seed=seed, naming_mode=args.naming_mode,
        ) if session.rank == 0 else None
        if session.rank == 0 and replay_file is not None:
            identity["video_latent_source"] = file_revision(replay_file)
        exists = not args.overwrite and matches_video(destination, identity) if session.rank == 0 else None
        dump_file = native_latent_path(dump_root, index, sample, condition) if dump_root is not None else None
        if session.rank == 0 and dump_file is not None and not dump_file.is_file():
            exists = False
        if broadcast_flag(exists):
            continue
        embeds = (
            encode_wan_prompt(encoder, condition, torch.device("cuda"))
            if session.rank == 0 and encoder is not None else None
        )
        if session.rank == 0:
            print(f"[generate:start] prompt={index} sample={sample} seed={seed} "
                  f"variant={variant} av_mode={av_mode} seed_policy="
                  f"{cfg['sampling_seed_policy']}", flush=True)
        with torch.no_grad():
            if args.target_only:
                result = target_only(session, condition, seed, seed_policy=cfg["sampling_seed_policy"])
            elif args.paired_target:
                result = target_chunked(session, condition, seed, seed_policy=cfg["sampling_seed_policy"])
            else:
                result = speculate(
                    session, model, pipeline, mapper, condition, embeds, seed=seed,
                    max_blocks=limit, scorer=scorer, threshold=float(threshold or 0.0),
                    reencode_target=False,
                    seed_policy=cfg["sampling_seed_policy"],
                    scorer_rmse_budget=cfg["scorer_rmse_budget"],
                    scorer_rmse_budget_mode=cfg["scorer_rmse_budget_mode"],
                )
        opening_pixels = None
        if getattr(args, "save_opening_target", False):
            # H3's decoder is noncausal. This identical isolated decode keeps
            # later Draft latents out of the test of opening Target sampling.
            opening = result.output_latent[:, :, :geometry.full_chunk_latents]
            opening_pixels = session.decode(opening if session.rank == 0 else None)
        if session.rank == 0:
            if result.pixels is None:
                raise RuntimeError("rank 0 did not receive decoded pixels")
            # Remove the completion marker before replacing the video, so an
            # interrupted write cannot reuse an older matching stats record.
            stats_path(destination).unlink(missing_ok=True)
            if getattr(result, "native_frames", None) is not None:
                save_native_mp4(result.native_frames, destination, geometry.fps,
                    waveform=result.waveform, audio_sample_rate=result.audio_sample_rate)
            else:
                save_mp4(result.pixels, destination, geometry.fps)
            first_frame = save_first_frame(result.pixels, destination)
            record = generation_record(
                result, prompt=filename_prompt, seed=seed, video_name=destination.name, policy=policy,
            )
            record["generation_identity"] = identity
            record["sampling_seed_policy"] = cfg["sampling_seed_policy"]
            record["video_revision"] = file_revision(destination)
            record["first_frame_png"] = file_revision(first_frame)
            record["av_mode"] = av_mode
            record["audio"] = {"generated": getattr(result, "waveform", None) is not None,
                "sample_rate": getattr(result, "audio_sample_rate", None),
                "samples": int(result.waveform.shape[-1]) if getattr(result, "waveform", None) is not None else 0}
            if dump_file is not None:
                atomic_torch_save({"format": "h3_wan_native_latents_v1", "prompt": condition,
                    "video": result.output_latent[0].float().cpu(),
                    "audio": result.audio_latent if result.audio_latent is not None else torch.empty(2, 32, 0),
                    "seed": seed, "prompt_index": index, "sample_index": sample,
                    "geometry": geometry.as_dict(), "av_mode": av_mode,
                    "sampling_seed_policy": cfg["sampling_seed_policy"]}, dump_file)
                record["latent_dump"] = file_revision(dump_file)
            if opening_pixels is not None:
                from model_identity import state_sha256
                record["opening_target_png"] = file_revision(save_first_frame(opening_pixels, destination, "opening_target"))
                record["opening_target_latent_sha256"] = state_sha256({"opening": opening})
            save_json(record, stats_path(destination))
            print(
                f"[generate] {destination.name} target={result.target_blocks} "
                f"draft={result.draft_blocks} "
                f"accept_excluding_opening={record['acceptance_rate_excluding_opening']:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
    from h3_common import finish_distributed
    finish_distributed()

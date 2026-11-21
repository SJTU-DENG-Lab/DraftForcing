#!/usr/bin/env python3
"""Generate independent samples of one prompt, sharded between H3 workers."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from generators import policy_name, prepare_generators, resolved_limit
from geometry import geometry_from_config
from h3_common import load_yaml, resolve_path
from h3_runtime import open_session
from commit_policy import inference_config
from media import generation_record, save_first_frame, save_json, save_mp4, save_native_mp4, stats_path
from parallel import WorkerShard
from paired_noise import INFERENCE_SEED_POLICIES, configure_inference_seed_policy
from scorer_policy import add_policy_arguments, configure_policy
from rollout import speculate, target_chunked, target_only
from wan_runtime import encode_wan_prompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--mapper", default="")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--prompts-file", default="")
    parser.add_argument("--prompt-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--sample-start", type=int, default=0)
    parser.add_argument("--max-blocks", default="")
    parser.add_argument("--scorer-checkpoint", default="")
    parser.add_argument("--scorer-threshold", default="")
    add_policy_arguments(parser)
    parser.add_argument("--target-only", action="store_true")
    parser.add_argument("--paired-target", action="store_true")
    parser.add_argument("--sampling-seed-policy", choices=INFERENCE_SEED_POLICIES, default="auto",
                        help="auto: mandatory per-chunk RNG; whole_video_v1 only for original bidirectional H3")
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def resolve_prompt(args: argparse.Namespace) -> str:
    if args.prompt:
        return args.prompt
    if not args.prompts_file:
        raise ValueError("pass --prompt or --prompts-file")
    prompts = [line.strip() for line in resolve_path(args.prompts_file).read_text(encoding="utf-8").splitlines()]
    if not 0 <= args.prompt_index < len(prompts) or not prompts[args.prompt_index]:
        raise ValueError(f"prompt index {args.prompt_index} is outside {args.prompts_file}")
    return prompts[args.prompt_index]


def sample_output(output: Path, offset: int, sample: int) -> Path:
    # Keep the original output path for the first requested sample.
    return output if offset == 0 else output.with_name(f"{output.stem}_s{sample:02d}{output.suffix}")


def main() -> None:
    args = parse_args()
    if args.num_samples < 1 or args.sample_start < 0:
        raise ValueError("num_samples must be positive and sample_start nonnegative")
    worker = WorkerShard.from_env()
    selected = worker.indices(args.num_samples)
    if not selected:
        return
    cfg = inference_config(configure_inference_seed_policy(load_yaml(args.config), getattr(args, "sampling_seed_policy", "")))
    configure_policy(cfg, args, enabled=bool(args.scorer_checkpoint) and not (args.target_only or args.paired_target))
    geometry = geometry_from_config(cfg)
    output = resolve_path(args.output)
    session = open_session(cfg, worker.runtime(output.parent / output.stem))
    prompt = resolve_prompt(args)
    limit = resolved_limit(args.max_blocks, cfg)
    if args.target_only and args.paired_target:
        raise ValueError("choose either --target-only or --paired-target")
    model = pipeline = mapper = scorer = encoder = None
    threshold = None
    if not args.target_only and not args.paired_target:
        if not args.checkpoint:
            raise ValueError("speculative inference needs --checkpoint; its paired mapper is inside that file")
        model, pipeline, mapper, scorer, encoder, threshold = prepare_generators(
            session, cfg, args.checkpoint, args.mapper, args.scorer_checkpoint, args.scorer_threshold,
        )
    elif torch.distributed.is_initialized():
        torch.distributed.barrier()
    embeds = encode_wan_prompt(encoder, prompt, torch.device("cuda")) if session.rank == 0 and encoder is not None else None
    for offset in selected:
        sample = args.sample_start + offset
        seed = args.seed + sample
        with torch.no_grad():
            if args.target_only:
                result = target_only(session, prompt, seed, seed_policy=cfg["sampling_seed_policy"])
                policy = "target_only"
            elif args.paired_target:
                result = target_chunked(session, prompt, seed, seed_policy=cfg["sampling_seed_policy"])
                policy = "paired_h3"
            else:
                if scorer is not None and threshold is None:
                    raise RuntimeError("scorer threshold was not resolved")
                result = speculate(
                    session, model, pipeline, mapper, prompt, embeds, seed=seed,
                    max_blocks=limit, scorer=scorer, threshold=float(threshold or 0.0),
                    reencode_target=False,
                    seed_policy=cfg["sampling_seed_policy"],
                    scorer_rmse_budget=cfg["scorer_rmse_budget"],
                    scorer_rmse_budget_mode=cfg["scorer_rmse_budget_mode"],
                )
                policy = policy_name(limit, args.scorer_checkpoint, threshold,
                                     cfg["scorer_rmse_budget"], cfg["scorer_rmse_budget_mode"])
        if session.rank == 0:
            if result.pixels is None:
                raise RuntimeError("rank 0 did not receive decoded pixels")
            destination = sample_output(output, offset, sample)
            if getattr(result, "native_frames", None) is not None:
                save_native_mp4(result.native_frames, destination, geometry.fps,
                    waveform=result.waveform, audio_sample_rate=result.audio_sample_rate)
            else:
                save_mp4(result.pixels, destination, geometry.fps)
            first_frame = save_first_frame(result.pixels, destination)
            record = generation_record(result, prompt=prompt, seed=seed, video_name=destination.name, policy=policy)
            record["first_frame_png"] = str(first_frame)
            record["sample_index"] = sample
            record["sampling_seed_policy"] = cfg["sampling_seed_policy"]
            record["worker"] = {"rank": worker.rank, "world_size": worker.world}
            save_json(record, stats_path(destination))
            print(
                f"video: {destination}\n"
                f"sample={sample} seed={seed} worker={worker.rank}/{worker.world}\n"
                f"sampling_seed_policy={cfg['sampling_seed_policy']}\n"
                f"policy: {policy}\n"
                f"blocks: target={result.target_blocks} draft={result.draft_blocks} "
                f"accept_excluding_opening={record['acceptance_rate_excluding_opening']:.3f}\n"
                f"seconds: {record['seconds']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
    from h3_common import finish_distributed
    finish_distributed()

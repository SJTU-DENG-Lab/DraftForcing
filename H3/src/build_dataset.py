#!/usr/bin/env python3
"""Build paired H3 / Wan trajectories.

``--stage pair`` is the dataset build. Existing samples that already have H3
pixels but no Wan encoding are finished first. Each new prompt is saved only
after both the H3 sample and its Wan encoding are on disk. ``--stage h3`` and
``--stage wan`` remain for a single half of that save.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

from dataset_io import (
    CHUNK_LATENT_LAYOUT, FORMAT, PIXEL_FORMAT, WAN_LAYOUT, load_cpu, load_pair,
    pixel_path, sample_path, save_hidden, save_wan_sidecar, validate_pair, wan_pair_ready,
)
from geometry import geometry_from_config
from h3_common import atomic_torch_save, load_yaml, resolve_path
from h3_runtime import open_session
from latent_layout import broadcast_flag
from media import save_mp4
from parallel import WorkerShard, shard_indices
from rollout import generate_reencoded_trajectory, require_reencode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompts-file", required=True)
    parser.add_argument("--stage", choices=("pair", "complete", "h3", "wan"), required=True)
    parser.add_argument("--num-prompts", type=int, default=0)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--save-video-every", type=int, default=None,
                        help="save MP4 for global prompt indices divisible by N; 0 disables previews")
    return parser.parse_args()


def read_prompts(path: Path, limit: int) -> list[str]:
    prompts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    if any(not prompt for prompt in prompts):
        raise ValueError(f"{path} contains a blank line; prompt indices would move")
    if limit < 0:
        raise ValueError("--num-prompts must be >= 0")
    if not prompts or limit > len(prompts):
        raise ValueError(f"requested {limit} prompts but {path} contains {len(prompts)}")
    print(f"Prompt file total: {len(prompts)}; used: {len(prompts) if limit == 0 else limit}", flush=True)
    return prompts if limit == 0 else prompts[:limit]


def save_pixels(chunks: list[torch.Tensor], path: Path) -> None:
    atomic_torch_save({
        "format": PIXEL_FORMAT,
        "chunks": [chunk.detach().cpu().contiguous() for chunk in chunks],
    }, path)


def load_chunk_pixels(path: Path, geometry) -> list[torch.Tensor]:
    payload = load_cpu(path)
    chunks = payload.get("chunks") if isinstance(payload, dict) else None
    if payload.get("format") != PIXEL_FORMAT or not isinstance(chunks, list):
        raise ValueError(f"{path} is not a {PIXEL_FORMAT} pixel file")
    if len(chunks) != geometry.num_blocks:
        raise ValueError(f"{path} has {len(chunks)} chunks, geometry has {geometry.num_blocks}")
    return chunks


def reusable_prompt_embeds(
    path: Path, prompt: str, index: int, seed: int, *, saved: dict | None = None,
) -> torch.Tensor | None:
    """Text embeddings do not depend on the video trajectory."""
    if not path.is_file():
        return None
    saved = load_pair(path) if saved is None else saved
    embeds = saved.get("prompt_embeds")
    if saved.get("prompt") != prompt or int(saved.get("prompt_index", -1)) != index:
        return None
    if int(saved.get("seed", -1)) != seed:
        return None
    if not isinstance(embeds, torch.Tensor) or embeds.ndim != 3 or embeds.shape[0] != 1:
        return None
    return embeds


def split_latents(latent: torch.Tensor, geometry) -> tuple[torch.Tensor, torch.Tensor]:
    """NCTHW clip to full chunks ``[n, 5, C, H, W]`` and a tail ``[2, C, H, W]``."""
    if latent.ndim != 5 or latent.shape[0] != 1:
        raise ValueError(f"H3 latent must be [1, C, T, H, W], got {tuple(latent.shape)}")
    video = latent[0]
    full = []
    for index in range(geometry.full_chunks):
        start, stop = geometry.latent_range(index)
        full.append(video[:, start:stop].permute(1, 0, 2, 3).contiguous())
    tail_start, tail_stop = geometry.latent_range(geometry.full_chunks)
    tail = video[:, tail_start:tail_stop].permute(1, 0, 2, 3).contiguous()
    return torch.stack(full, dim=0), tail


def sample_action(
    output: Path, index: int, prompt: str, args: argparse.Namespace, cfg: dict,
    geometry, layers: list[int], video_every: int,
) -> str:
    """``wan`` finishes an H3 sample; ``generate`` creates one; ``skip`` is complete."""
    destination = sample_path(output, index)
    pixels_file = pixel_path(output, index)
    seed = args.base_seed + index * 100000
    repair_only = os.environ.get("H3_REPAIR_ONLY") == "1"
    if repair_only and not destination.is_file():
        return "skip"
    if args.overwrite or not destination.is_file() or not pixels_file.is_file():
        return "generate"
    saved = load_pair(destination)
    if (saved.get("prompt") != prompt or int(saved.get("seed", -1)) != seed
            or int(saved.get("prompt_index", -1)) != index
            or int(saved.get("target_dim", -1)) != int(cfg["target_dim"])):
        raise ValueError(f"{destination} prompt/index/seed/target_dim changed; use a new OUTPUT or OVERWRITE=1")
    if saved.get("latent_layout") != CHUNK_LATENT_LAYOUT:
        return "generate"
    validate_pair(saved, destination, geometry, layers, need_wan=False)
    video = output / "videos" / f"p{index:06d}_s000.mp4"
    if video_every > 0 and index % video_every == 0 and not video.is_file():
        save_mp4(torch.cat(load_chunk_pixels(pixels_file, geometry), dim=0), video, geometry.fps)
    if wan_pair_ready(destination):
        validate_pair(load_pair(destination), destination, geometry, layers, need_wan=True)
        return "skip"
    return "wan"


def ordered_work(actions: list[tuple[int, str]]) -> list[tuple[str, int]]:
    """Finish incomplete samples before any new prompt is generated."""
    repairs = [index for index, action in actions if action == "wan"]
    fresh = [index for index, action in actions if action == "generate"]
    return [("wan", index) for index in repairs] + [("generate", index) for index in fresh]


def _video_every(args: argparse.Namespace, cfg: dict) -> int:
    video_every = getattr(args, "save_video_every", None)
    video_every = int(cfg.get("save_video_every", 1) if video_every is None else video_every)
    if video_every < 0:
        raise ValueError("save_video_every must be >= 0")
    return video_every


def _load_wan_beside_h3():
    """Load Wan on rank 0 without leaving v9's ``inference`` module in place of Raven."""
    from wan_runtime import encode_wan_prompt, encode_wan_video, load_text_encoder, load_wan_vae

    saved_cwd = os.getcwd()
    saved = {name: module for name, module in sys.modules.items()
             if name == "inference" or name.startswith("inference.")}
    try:
        text_device = torch.device("cpu")
        _impl, runtime, encoder = load_text_encoder(text_device)
        vae_device = torch.device("cuda", torch.cuda.current_device())
        vae = load_wan_vae(runtime, vae_device)
    finally:
        os.chdir(saved_cwd)
        current = [name for name in sys.modules if name == "inference" or name.startswith("inference.")]
        for name in current:
            if name not in saved:
                del sys.modules[name]
        sys.modules.update(saved)
    return encoder, vae, encode_wan_prompt, encode_wan_video


def write_wan_encoding(destination: Path, prompt: str, geometry, layers: list[int],
                       encoder, vae, encode_prompt, encode_video) -> None:
    sample = load_pair(destination)
    if sample.get("prompt") != prompt:
        raise ValueError(f"{destination} prompt does not match the dataset prompt file")
    if sample.get("latent_layout") != CHUNK_LATENT_LAYOUT:
        raise ValueError(f"{destination} still uses the full-clip H3 latent; regenerate that sample")
    chunks_px = load_chunk_pixels(pixel_path(destination.parent.parent, int(sample["prompt_index"])), geometry)
    chunks = []
    device = torch.device("cuda", torch.cuda.current_device())
    with torch.inference_mode():
        for block in range(geometry.full_chunks):
            pixels = chunks_px[block]
            if tuple(pixels.shape) != (geometry.block_pixels(block), 3, geometry.video_height, geometry.video_width):
                raise ValueError(f"unexpected pixel shape {tuple(pixels.shape)} for {destination.name} block {block}")
            latent = encode_video(vae, pixels.to(device))
            if int(latent.shape[1]) != geometry.wan_chunk_frames:
                raise RuntimeError(
                    f"Wan VAE produced {latent.shape[1]} frames for chunk {block}, "
                    f"geometry expects {geometry.wan_chunk_frames}"
                )
            chunks.append(latent[0].to(dtype=torch.float16).cpu())
        embeds = sample.get("prompt_embeds")
        if not isinstance(embeds, torch.Tensor):
            embeds = encode_prompt(encoder, prompt, torch.device("cpu")).cpu()
    sample["wan_latents"] = torch.stack(chunks, dim=0)
    sample["prompt_embeds"] = embeds
    sample["wan_layout"] = WAN_LAYOUT
    validate_pair(sample, destination, geometry, layers, need_wan=True)
    save_wan_sidecar(sample, destination)


def _commit_generated_h3(trajectory, destination, pixels_file, video, preview,
                         geometry, layers, cfg, index, prompt, seed, reused_embeds) -> None:
    if trajectory.hidden is None:
        raise RuntimeError("rank 0 did not receive H3 hidden states")
    latent = trajectory.latent
    diffusion = trajectory.diffusion
    if int(latent.shape[2]) != geometry.target_latent_frames:
        raise RuntimeError(
            f"H3 re-encode has {latent.shape[2]} frames, geometry expects {geometry.target_latent_frames}"
        )
    full, tail = split_latents(latent, geometry)
    diffusion_full, diffusion_tail = split_latents(diffusion, geometry)
    payload = {
        "format": FORMAT,
        "latent_layout": CHUNK_LATENT_LAYOUT,
        "prompt": prompt,
        "prompt_index": index,
        "seed": seed,
        "geometry": geometry.as_dict(),
        "target_layers": layers,
        "target_dim": int(cfg["target_dim"]),
        "h3_full_latents": full.to(dtype=torch.float16).cpu(),
        "h3_tail_latent": tail.to(dtype=torch.float16).cpu(),
        "h3_diffusion_full_latents": diffusion_full.to(dtype=torch.float16).cpu(),
        "h3_diffusion_tail_latent": diffusion_tail.to(dtype=torch.float16).cpu(),
        "h3_hidden": save_hidden(trajectory.hidden),
    }
    if reused_embeds is not None:
        payload["prompt_embeds"] = reused_embeds
    atomic_torch_save(payload, destination)
    save_pixels(trajectory.chunk_pixels, pixels_file)
    if preview:
        save_mp4(torch.cat(trajectory.chunk_pixels, dim=0), video, geometry.fps)


def build_h3(args: argparse.Namespace, cfg: dict, prompts: list[str], output: Path) -> None:
    require_reencode(bool(cfg.get("reencode_target_commits", True)))
    geometry = geometry_from_config(cfg)
    layers = [int(value) for value in cfg["target_layers"]]
    video_every = getattr(args, "save_video_every", None)
    video_every = int(cfg.get("save_video_every", 1) if video_every is None else video_every)
    if video_every < 0:
        raise ValueError("save_video_every must be >= 0")
    worker = WorkerShard.from_env()
    indices = worker.indices(len(prompts))
    if not indices:
        print(f"[h3 worker {worker.rank}] no assigned prompts", flush=True)
        return
    session = open_session(cfg, worker.runtime(output))
    started = time.monotonic()
    for done, index in enumerate(indices, 1):
        prompt = prompts[index]
        seed = args.base_seed + index * 100000
        destination = sample_path(output, index)
        pixels_file = pixel_path(output, index)
        video = output / "videos" / f"p{index:06d}_s000.mp4"
        preview = video_every > 0 and index % video_every == 0
        ready = False
        reused_embeds = None
        repair_only = os.environ.get("H3_REPAIR_ONLY") == "1"
        if repair_only and session.rank == 0 and not destination.is_file():
            ready = True
        elif session.rank == 0 and destination.is_file() and pixels_file.is_file() and not args.overwrite:
            saved = load_pair(destination)
            reused_embeds = reusable_prompt_embeds(destination, prompt, index, seed, saved=saved)
            if saved.get("latent_layout") == CHUNK_LATENT_LAYOUT:
                validate_pair(saved, destination, geometry, layers, need_wan=False)
                if (saved.get("prompt") != prompt or int(saved.get("seed", -1)) != seed
                        or int(saved.get("prompt_index", -1)) != index
                        or int(saved.get("target_dim", -1)) != int(cfg["target_dim"])):
                    raise ValueError(f"{destination} prompt/index/seed/target_dim changed; use a new OUTPUT or OVERWRITE=1")
                if preview and not video.is_file():
                    saved_pixels = load_chunk_pixels(pixels_file, geometry)
                    save_mp4(torch.cat(saved_pixels, dim=0), video, geometry.fps)
                ready = True
        if broadcast_flag(ready if session.rank == 0 else None):
            continue
        if session.rank == 0 and reused_embeds is None:
            reused_embeds = reusable_prompt_embeds(destination, prompt, index, seed)
        # FSDP2 unshard tensors need version counters; inference_mode removes them.
        with torch.no_grad():
            trajectory = generate_reencoded_trajectory(session, prompt, seed)
        if session.rank == 0:
            _commit_generated_h3(
                trajectory, destination, pixels_file, video, preview,
                geometry, layers, cfg, index, prompt, seed, reused_embeds,
            )
            elapsed = max(time.monotonic() - started, 1e-6)
            print(
                f"[h3 worker {worker.rank}] {done}/{len(indices)} prompt={index} -> {destination.name} "
                f"({elapsed / 60:.1f} min, embeds={'reused' if reused_embeds is not None else 'pending'})",
                flush=True,
            )


def _require_independent_wan_process() -> None:
    if "WORLD_SIZE" in os.environ:
        raise RuntimeError("Wan encoding uses independent single-GPU processes, not torchrun")


def _wan_models():
    from wan_runtime import load_text_encoder, load_wan_vae

    torch.cuda.set_device(0)
    _impl, runtime, encoder = load_text_encoder(torch.device("cpu"))
    vae = load_wan_vae(runtime, torch.device("cuda", 0))
    from wan_runtime import encode_wan_prompt, encode_wan_video
    return encoder, vae, encode_wan_prompt, encode_wan_video


def build_wan(args: argparse.Namespace, cfg: dict, prompts: list[str], output: Path) -> None:
    geometry = geometry_from_config(cfg)
    layers = [int(value) for value in cfg["target_layers"]]
    indices = shard_indices(len(prompts), args.rank, args.world_size)
    if not indices:
        print(f"[wan rank {args.rank}] no assigned prompts", flush=True)
        return
    _require_independent_wan_process()
    encoder = vae = encode_prompt = encode_video = None
    for done, index in enumerate(indices, 1):
        destination = sample_path(output, index)
        if not destination.is_file():
            if os.environ.get("H3_WAN_SKIP_MISSING") == "1":
                print(f"[wan rank {args.rank}] skip missing {destination.name}", flush=True)
                continue
            raise FileNotFoundError(f"H3 sample is missing: {destination}")
        saved_overwrite = args.overwrite
        args.overwrite = False
        action = sample_action(output, index, prompts[index], args, cfg, geometry, layers, 0)
        args.overwrite = saved_overwrite
        if action == "skip" and not saved_overwrite:
            continue
        if action == "generate":
            raise ValueError(f"{destination} is not a finished H3 sample; generate it before Wan encoding")
        if encoder is None:
            encoder, vae, encode_prompt, encode_video = _wan_models()
        write_wan_encoding(destination, prompts[index], geometry, layers, encoder, vae, encode_prompt, encode_video)
        print(f"[wan rank {args.rank}] {done}/{len(indices)} {destination.name}", flush=True)


def build_complete(args: argparse.Namespace, cfg: dict, prompts: list[str], output: Path) -> None:
    """Encode Wan for this worker's H3-only samples. Missing prompts stay for generation."""
    _require_independent_wan_process()
    geometry = geometry_from_config(cfg)
    layers = [int(value) for value in cfg["target_layers"]]
    worker = WorkerShard.from_env()
    indices = list(worker.indices(len(prompts)))
    pending = [index for index in indices
               if sample_action(output, index, prompts[index], args, cfg, geometry, layers, 0) == "wan"]
    print(f"[complete worker {worker.rank}] {len(pending)} incomplete samples to finish", flush=True)
    if not pending:
        return
    encoder, vae, encode_prompt, encode_video = _wan_models()
    for done, index in enumerate(pending, 1):
        destination = sample_path(output, index)
        write_wan_encoding(destination, prompts[index], geometry, layers, encoder, vae, encode_prompt, encode_video)
        print(f"[complete worker {worker.rank}] {done}/{len(pending)} {destination.name}", flush=True)


def _backfill_incomplete(args: argparse.Namespace, output: Path) -> None:
    """Finish H3-only files in a child process before this process initializes CUDA."""
    import subprocess

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    worker = WorkerShard.from_env()
    token = os.environ.get("TORCHELASTIC_RUN_ID") or f"pid-{os.getpid()}"
    flag = worker.runtime(output) / f"wan_backfill.{token}.done"
    if local_rank != 0:
        deadline = time.monotonic() + 7 * 24 * 3600
        while not flag.is_file():
            if time.monotonic() > deadline:
                raise TimeoutError(f"timed out waiting for {flag}")
            time.sleep(1)
        return
    if flag.is_file():
        return
    env = os.environ.copy()
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK",
                "ROLE_RANK", "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(key, None)
    command = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--config", args.config, "--output", str(output),
        "--prompts-file", args.prompts_file, "--num-prompts", str(args.num_prompts),
        "--base-seed", str(args.base_seed), "--stage", "complete",
    ]
    if args.overwrite:
        command.append("--overwrite")
    print(f"[pair worker {worker.rank}] finishing incomplete samples before new prompts", flush=True)
    subprocess.run(command, env=env, check=True)
    flag.parent.mkdir(parents=True, exist_ok=True)
    flag.write_text("ok\n")


def _share_plan(session, plan: list[tuple[str, int]] | None) -> list[tuple[str, int]]:
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size() == 1:
        if plan is None:
            raise RuntimeError("rank 0 must build the sample plan")
        return plan
    payload = [plan if session.rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    shared = payload[0]
    if not isinstance(shared, list):
        raise RuntimeError("sample plan was not broadcast")
    return shared


def build_pair(args: argparse.Namespace, cfg: dict, prompts: list[str], output: Path) -> None:
    require_reencode(bool(cfg.get("reencode_target_commits", True)))
    worker = WorkerShard.from_env()
    indices = list(worker.indices(len(prompts)))
    if not indices:
        print(f"[pair worker {worker.rank}] no assigned prompts", flush=True)
        return
    _backfill_incomplete(args, output)
    geometry = geometry_from_config(cfg)
    layers = [int(value) for value in cfg["target_layers"]]
    video_every = _video_every(args, cfg)
    session = open_session(cfg, worker.runtime(output))
    plan = None
    if session.rank == 0:
        actions = [(index, sample_action(output, index, prompts[index], args, cfg, geometry, layers, video_every))
                   for index in indices]
        plan = ordered_work(actions)
        repairs = sum(action == "wan" for action, _index in plan)
        fresh = sum(action == "generate" for action, _index in plan)
        print(
            f"[pair worker {worker.rank}] {repairs} incomplete samples, then {fresh} new prompts",
            flush=True,
        )
    plan = _share_plan(session, plan)
    wan = None
    started = time.monotonic()
    import torch.distributed as dist
    for done, (action, index) in enumerate(plan, 1):
        prompt = prompts[index]
        seed = args.base_seed + index * 100000
        destination = sample_path(output, index)
        if action == "wan":
            if session.rank == 0:
                if wan is None:
                    wan = _load_wan_beside_h3()
                write_wan_encoding(destination, prompt, geometry, layers, *wan)
                print(f"[pair worker {worker.rank}] finished {destination.name} ({done}/{len(plan)})", flush=True)
        elif action == "generate":
            pixels_file = pixel_path(output, index)
            video = output / "videos" / f"p{index:06d}_s000.mp4"
            preview = video_every > 0 and index % video_every == 0
            reused_embeds = reusable_prompt_embeds(destination, prompt, index, seed) if session.rank == 0 else None
            with torch.no_grad():
                trajectory = generate_reencoded_trajectory(session, prompt, seed)
            if session.rank == 0:
                _commit_generated_h3(
                    trajectory, destination, pixels_file, video, preview,
                    geometry, layers, cfg, index, prompt, seed, reused_embeds,
                )
                if wan is None:
                    wan = _load_wan_beside_h3()
                write_wan_encoding(destination, prompt, geometry, layers, *wan)
                elapsed = max(time.monotonic() - started, 1e-6)
                print(
                    f"[pair worker {worker.rank}] {done}/{len(plan)} prompt={index} -> {destination.name} "
                    f"({elapsed / 60:.1f} min, complete)",
                    flush=True,
                )
        else:
            raise RuntimeError(f"unexpected sample action {action}")
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.barrier()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    output = resolve_path(args.output)
    prompts = read_prompts(resolve_path(args.prompts_file), args.num_prompts)
    output.mkdir(parents=True, exist_ok=True)
    if args.stage == "h3":
        build_h3(args, cfg, prompts, output)
    elif args.stage == "pair":
        build_pair(args, cfg, prompts, output)
    elif args.stage == "complete":
        build_complete(args, cfg, prompts, output)
    else:
        if args.world_size < 1 or not 0 <= args.rank < args.world_size:
            raise ValueError("invalid wan stage rank")
        build_wan(args, cfg, prompts, output)


if __name__ == "__main__":
    main()
    from h3_common import finish_distributed
    finish_distributed()

#!/usr/bin/env python3
"""Train the H3 history adapter and Wan attention LoRA with a frozen Sol mapper.

The original final32 Flow/Delta/Wan-VAE LPIPS objective is reused verbatim.
Mapping error backpropagates to Draft, never to mapper weights. Live H3 history
uses an independent frozen H3 replica and one DDP training batch per rank.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from dataset_io import aligned_history, load_pair, native_history, validate_pair, wan_pair_ready
from feature_fusion import fusion_config
from draft import TRAINING_FORMAT, build_draft, load_draft_checkpoint, trainable_state
from geometry import Geometry, geometry_from_config
from h3_common import atomic_torch_save, ensure_python_path, load_yaml, resolve_path, setup_distributed
from latent_mapper import mapper_checkpoint_format
from schedules import build_adamw, make_scheduler, shifted_sigma, trainable_parameters
from scorer import latent_rmse
from train_util import TrainingProgress, reduce_mean, seed_everything, unwrap, wrap
from parallel import padded_training_shard
from wan_runtime import load_mapper_checkpoint, load_paired_mapper, prepare_process


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", default="")
    parser.add_argument("--warm-start", default="", help="initialize weights under a new objective; reset optimizer/step")
    parser.add_argument("--mapper", default="", help="trained Sol mapper; required for scratch/warm-start, frozen throughout")
    return parser.parse_args()



def sample_files(root: Path, rank: int, world: int) -> list[Path]:
    """Share one snapshot of finished pairs. Unfinished H3 saves stay unread."""
    names = None
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        candidates = sorted((root / "samples").glob("p*_s000.pt"))
        names = [path.relative_to(root).as_posix() for path in candidates if wan_pair_ready(path)]
        if not names:
            raise ValueError(f"no finished Wan/H3 pairs in {root / 'samples'}")
        print(
            f"[draft data] using {len(names)} finished pairs, "
            f"leaving {len(candidates) - len(names)} unfinished samples unread",
            flush=True,
        )
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        payload = [names]
        torch.distributed.broadcast_object_list(payload, src=0)
        names = payload[0]
    files = [root / name for name in names]
    return padded_training_shard(files, rank, world)


def draft_positions(geometry: Geometry) -> list[int]:
    positions = [index for index in range(geometry.num_blocks) if geometry.is_draftable(index)]
    if not positions:
        raise RuntimeError("geometry has no draftable H3 chunks")
    return positions


def pad_prompts(embeds: list[torch.Tensor]) -> torch.Tensor:
    width = max(item.shape[1] for item in embeds)
    rows = []
    for item in embeds:
        if item.shape[0] != 1:
            raise ValueError("each Wan prompt embedding must be [1, tokens, dim]")
        if item.shape[1] < width:
            pad = item.new_zeros(1, width - item.shape[1], item.shape[2])
            item = torch.cat([item, pad], dim=1)
        rows.append(item)
    return torch.cat(rows, dim=0)


def collate(
    pairs: list[tuple[dict, int]], geometry: Geometry, layers: list[int],
    device: torch.device, dtype: torch.dtype, *, aligned=None, native: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[int], torch.Tensor]:
    targets, contexts, frames, prompts, h3_targets = [], [], [], [], []
    # draw_pairs returns multiple positions of the same sample. Align its
    # longest selected prefix once and use views for the shorter positions.
    longest: dict[int, int] = {}
    for sample, position in pairs:
        longest[id(sample)] = max(longest.get(id(sample), 0), position)
    aligned = {} if aligned is None else aligned
    for sample, position in pairs:
        targets.append(sample["wan_latents"][position].to(device=device, dtype=dtype))
        frames.append(geometry.history_latent_frames(position))
        key = id(sample)
        if key not in aligned:
            aligned[key] = (native_history(sample, layers, longest[key], geometry, device=device) if native else
                            aligned_history(sample, layers, longest[key], geometry, device=device, dtype=dtype))
        grid = geometry.target_patch_hw if native else geometry.wan_patch_hw
        tokens = frames[-1] * grid[0] * grid[1]
        # Share the longest prefix as in v9's ragged history; fusion accepts views.
        contexts.append(aligned[key][:, :tokens])
        prompts.append(sample["prompt_embeds"].to(device=device, dtype=dtype))
        h3_targets.append(sample["h3_full_latents"][position].to(device=device, dtype=torch.float32))
    return torch.stack(targets, dim=0), pad_prompts(prompts), contexts, frames, torch.stack(h3_targets, dim=0)


def lpips_training_weight(cfg: dict, step: int) -> float:
    """Linear ramp from 0 to alpha_pixel_lpips, reaching it at lpips_warmup_steps."""
    target = float(cfg.get("alpha_pixel_lpips", 0.0))
    warmup = int(cfg.get("lpips_warmup_steps", 0))
    if target < 0.0 or warmup < 0:
        raise ValueError("alpha_pixel_lpips and lpips_warmup_steps must be non-negative")
    if warmup == 0 or step >= warmup:
        return target
    return target * (step / warmup)


def combined_loss(
    flow: torch.Tensor, prediction: torch.Tensor, noise: torch.Tensor, wan_target: torch.Tensor,
    h3_target: torch.Tensor, mapper: torch.nn.Module, flow_weight: float, mapper_weight: float,
    anchor_weight: float, *, previous=None, cfg=None, pixel_vae=None, pixel_perceptual=None,
    step: int | None = None, return_terms=False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Original v9 objective plus mapping error through the frozen mapper.

    Do not use no_grad on the prediction path: Draft needs the input gradient.
    The legacy anchor return slot is zero; that loss only trained the mapper.
    """
    if anchor_weight != 0:
        raise ValueError("mapper_anchor_weight must be zero with a frozen mapper")
    from v9_reference import training_reference
    loss_cfg = dict(cfg or {"flow_loss_weight": flow_weight, "delta_loss_weight": 0.0, "motion_loss_boost": 0.0})
    if step is not None:
        loss_cfg["alpha_pixel_lpips"] = lpips_training_weight(cfg or loss_cfg, step)
    if previous is None:
        previous = wan_target[:, :1]
    original, terms = training_reference().draft_loss_terms(
        flow, prediction, noise, wan_target, previous, loss_cfg, pixel_vae, pixel_perceptual,
    )
    flow_loss = terms["flow_loss"]
    terms["lpips_weight"] = flow_loss.new_tensor(float(loss_cfg.get("alpha_pixel_lpips", 0.0)))
    mapped_pred = mapper(prediction)
    mapper_loss = F.mse_loss(mapped_pred.float(), h3_target.float())
    anchor_loss = mapper_loss.new_zeros(())
    total = original + mapper_weight * mapper_loss
    result = (total, flow_loss, mapper_loss, anchor_loss, mapped_pred.detach())
    return (*result, terms) if return_terms else result


def _load_mapper_weights(path: str, cfg: dict, device: torch.device) -> torch.nn.Module:
    mapper, payload = load_mapper_checkpoint(path, device)
    saved = payload["config"]
    keys = ("mapper_architecture", "mapper_width", "mapper_blocks", "mapper_expansion",
            "mapper_groups", "mapper_mixed_precision", "mapper_gradient_checkpointing",
            "wan_channels", "target_channels")
    changed = [key for key in keys if saved.get(key) != cfg.get(key)]
    if geometry_from_config(saved) != geometry_from_config(cfg):
        changed.append("geometry")
    if changed:
        raise ValueError(f"Sol mapper checkpoint/draft config mismatch: {changed}")
    mapper.mapper_source = {"path": str(resolve_path(path)), "step": payload.get("step"),
                            "stage": payload.get("stage"), "format": payload["format"],
                            "source_commit": payload.get("source_commit")}
    return mapper


def _mapper_state(mapper: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu() for name, value in unwrap(mapper).state_dict().items()}


def batch_to_device(prepared, device):
    """Transfer each trajectory's maximal prefix once, retaining ragged views."""
    target, prompt, contexts, history, h3_target, previous = prepared
    groups = {}
    for context in contexts:
        key = (context.untyped_storage().data_ptr(), context.storage_offset())
        if key not in groups or context.shape[1] > groups[key].shape[1]:
            groups[key] = context
    moved = {key: value.to(device=device, non_blocking=True) for key, value in groups.items()}
    views = [moved[(x.untyped_storage().data_ptr(), x.storage_offset())][:, :x.shape[1]] for x in contexts]
    return (target.to(device, non_blocking=True), prompt.to(device, non_blocking=True), views, history,
            h3_target.to(device, non_blocking=True), previous.to(device, non_blocking=True))


def draw_pairs(files: list[Path], pool: list[int], batch_size: int, per_sample: int,
               geometry: Geometry, layers: list[int]) -> list[tuple[dict, int]]:
    pairs = []
    count = min(per_sample, len(pool))
    for _ in range(batch_size):
        path = files[int(torch.randint(len(files), ()).item())]
        sample = load_pair(path)
        validate_pair(sample, path, geometry, layers, need_wan=True)
        pick = torch.randperm(len(pool))[:count].tolist()
        pairs.extend((sample, pool[index]) for index in pick)
    return pairs


def training_batch_paths(files, trajectory, batch_size, rank, world):
    """Exactly v9's global contiguous batch assignment, including dataset wrap."""
    offset = (trajectory * world + rank) * batch_size
    return [files[(offset + index) % len(files)] for index in range(batch_size)]


def prepare_live_contexts(session, samples, positions, geometry, layers, rank, world, device, dtype,
                          *, native=False):
    """Each rank replays ONLY its own longest prefixes, as in final32."""
    from rollout import context_from_hidden
    from latent_layout import swap_time_channel
    if world > 1 and not session.independent:
        raise RuntimeError("Draft DDP requires independent H3 replicas")
    contexts = {}
    try:
        for sample, picks in zip(samples, positions):
            session.start_trajectory(str(sample["prompt"]))
            for block in range(max(picks)):
                session.commit_selected(swap_time_channel(sample["h3_full_latents"][block:block+1]
                                        .to(device=device, dtype=torch.bfloat16)))
            contexts[id(sample)] = context_from_hidden(
                session.live_hidden(), layers, geometry, device, dtype, source="live_target_commit", native=native,
            )[0]
    finally:
        session.release_trajectory()
    return contexts


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    if cfg.get("mapper_architecture") != "sol_h3_conv" or cfg.get("mapper_frozen") is not True:
        raise ValueError("draft training requires the frozen Sol mapper; use H3/configs/draft.yaml")
    if float(cfg.get("mapper_anchor_weight", 0.0)) != 0.0:
        raise ValueError("mapper_anchor_weight must be zero with a frozen mapper")
    if args.resume and args.warm_start:
        raise ValueError("--resume and --warm-start are mutually exclusive")
    if not args.resume and not args.mapper:
        raise ValueError("scratch and warm-start runs need --mapper with the trained Sol checkpoint")
    if "reference_data_parallel_size" in cfg:
        raise ValueError("reference_data_parallel_size was removed; GPU_IDS controls the actual DDP world")
    source = str(cfg.get("target_history_source", "live_target_commit"))
    use_native_history = fusion_config(cfg)["history_fusion"] == "enhanced_v1"
    if source not in {"live_target_commit", "offline_features"}:
        raise ValueError("invalid target_history_source")
    live = source == "live_target_commit"
    if bool(cfg.get("use_saved_generation_noise", False)):
        raise ValueError("H3 paired data has no saved Wan generation noise; use_saved_generation_noise must be false")
    output = resolve_path(args.output)
    # Raven must initialize its distributed topology before any CUDA call.
    session = None
    if live:
        from h3_runtime import open_session
        session = open_session(cfg, output / "runtime", independent=True)
    rank, world, device = setup_distributed()
    seed_everything(int(cfg.get("seed", 0)), rank)
    random.seed(int(cfg.get("seed", 0)) + rank)
    from v9_reference import training_reference
    ref = training_reference()
    impl = prepare_process()
    runtime = impl.import_runtime()
    from draft import _import_v9
    configured_draft_base_info = _import_v9()[3]
    geometry = geometry_from_config(cfg)
    layers = [int(value) for value in cfg["target_layers"]]
    pool = draft_positions(geometry)
    files = sample_files(resolve_path(cfg["data_path"]), 0, 1)
    if int(cfg.get("positions_per_sample", 6)) > len(pool):
        raise ValueError("positions_per_sample exceeds available draftable chunks")
    dtype = torch.bfloat16 if bool(cfg.get("mixed_precision", True)) else torch.float32
    payload = None
    model = mapper = optimizer = scheduler = pixel_vae = pixel_perceptual = None
    step = 0
    initialization = args.resume or args.warm_start
    if initialization:
        from model_identity import validate_draft_resume
        payload = torch.load(resolve_path(initialization), map_location="cpu", weights_only=False)
        validate_draft_resume(payload, cfg, warm_start=bool(args.warm_start),
                              replace_mapper=bool(args.warm_start and args.mapper), world=world)
        upgrade = (bool(args.warm_start) and use_native_history
                   and fusion_config(payload["config"])["history_fusion"] == "v9")
        model, payload = load_draft_checkpoint(initialization, cfg, device, for_training=True, upgrade_fusion=upgrade)
        if args.resume:
            mapper = load_paired_mapper(payload, device, args.mapper)[0]
            mapper_source = payload.get("mapper_source")
        else:
            mapper = _load_mapper_weights(args.mapper, cfg, device)
            mapper_source = getattr(mapper, "mapper_source", None)
        step = int(payload["step"]) + 1 if args.resume else 0
        if args.warm_start:
            # Weights may be reused, but the new run owns its history policy.
            model.target_history_source = source
            payload = None
    else:
        model = build_draft(runtime, cfg, device)
        model.configure_trainable(str(cfg.get("trainable_scope", "attention")), bool(cfg.get("freeze_draft_interfaces", True)))
        mapper = _load_mapper_weights(args.mapper, cfg, device)
        mapper_source = getattr(mapper, "mapper_source", None)
    model.train()
    mapper.eval().requires_grad_(False)
    # A frozen module needs neither a DDP reducer nor an optimizer group.
    for parameter in mapper.parameters():
        parameter.grad = None
    if any(parameter.requires_grad for parameter in mapper.parameters()):
        raise RuntimeError("frozen Sol mapper still has trainable parameters")
    pixel_vae, pixel_perceptual = ref.load_pixel_loss_modules(runtime, cfg, device, dtype)
    optimizer = build_adamw(model, cfg)
    scheduler = make_scheduler(optimizer, cfg)
    if payload is not None:
        optimizer.load_state_dict(payload["optimizer"])
        if scheduler is not None:
            if payload.get("scheduler") is None:
                raise ValueError("resume checkpoint has no scheduler state")
            scheduler.load_state_dict(payload["scheduler"])
    model = wrap(model, world, device)
    del payload
    max_steps = int(cfg["max_steps"])
    accum = int(cfg.get("gradient_accumulation_steps", 1))
    batch_size = int(cfg.get("batch_size", 1))
    per_sample = int(cfg.get("positions_per_sample", 6))
    reuse = int(cfg.get("target_kv_reuse_steps", 4))
    if min(accum, batch_size, per_sample, reuse) < 1 or per_sample > len(pool):
        raise ValueError("invalid batch/accumulation/positions/reuse settings")
    if rank == 0:
        print(f"Draft DDP + frozen Sol mapper: max_steps={max_steps} "
              f"lpips_weight=0->{float(cfg.get('alpha_pixel_lpips', 0.0)):g} "
              f"by step {int(cfg.get('lpips_warmup_steps', 0))}; "
              f"stage={None if mapper_source is None else mapper_source.get('stage')} "
              f"step={None if mapper_source is None else mapper_source.get('step')} "
              f"path={None if mapper_source is None else mapper_source.get('path')}; "
              f"{world} actual ranks, {batch_size} trajectories/rank, "
              f"{per_sample} packed positions/trajectory, {accum} accumulation; "
              f"{world * batch_size * per_sample * accum} positions/update; history reuse={reuse}; "
              f"fusion={fusion_config(cfg)['history_fusion']}; "
              f"trainable_parameters={sum(p.numel() for p in trainable_parameters(unwrap(model)))}; "
              f"target={'independent H3 replica/rank' if live else 'offline features'}", flush=True)
    weight = float(cfg.get("flow_loss_weight", 1.0))
    mapper_weight = float(cfg.get("mapper_loss_weight", 1.0))
    anchor_weight = float(cfg.get("mapper_anchor_weight", 0.0))
    progress = TrainingProgress(output, tag="draft", max_steps=max_steps, start_step=step,
                                log_every=int(cfg.get("log_every", 10)), rank=rank)
    loader = ThreadPoolExecutor(max_workers=max(1, int(cfg.get("data_prefetch_workers", 2))))
    pin = bool(cfg.get("pin_memory", True))
    trajectory = (step * accum) // reuse
    reuse_index = (step * accum) % reuse
    prepared = None
    paths_for = lambda index: training_batch_paths(files, index, batch_size, rank, world)
    def load(paths):
        samples = [load_pair(path) for path in paths]
        for sample, path in zip(samples, paths):
            validate_pair(sample, path, geometry, layers, need_wan=True)
        if pin:
            def pinned(x):
                if isinstance(x, torch.Tensor): return x.pin_memory()
                if isinstance(x, dict): return {k: pinned(v) for k, v in x.items()}
                return x
            samples = [{k: pinned(v) if k in {"wan_latents", "h3_full_latents", "prompt_embeds"} else v
                        for k, v in sample.items()} for sample in samples]
        return samples
    future = loader.submit(load, paths_for(trajectory))
    try:
        while step < max_steps:
            optimizer.zero_grad(set_to_none=True)
            metrics = []
            for micro in range(accum):
                if prepared is None or reuse_index >= reuse:
                    if prepared is not None:
                        trajectory += 1
                        reuse_index = 0
                        prepared = None
                    samples = future.result()
                    future = loader.submit(load, paths_for(trajectory + 1))
                    positions = [random.sample(pool, per_sample) for _ in samples]
                    live_contexts = (prepare_live_contexts(session, samples, positions, geometry,
                                     layers, rank, world, device, dtype, native=use_native_history) if live else None)
                    pairs = [(sample, position) for sample, picks in zip(samples, positions) for position in picks]
                    target, prompt, contexts, history, h3_target = collate(
                        pairs, geometry, layers, device, dtype, aligned=live_contexts, native=use_native_history,
                    )
                    previous = torch.stack([sample["wan_latents"][position-1, -1] for sample, position in pairs])
                    previous = previous.to(device=device, dtype=dtype).unsqueeze(1)
                    prepared = (target, prompt, contexts, history, h3_target, previous)
                    # Prepared prefixes now own the required GPU tensors, as in v9.
                    del live_contexts, pairs, samples
                target, prompt, contexts, history, h3_target, previous = prepared
                timestep, sigma = shifted_sigma(cfg, target.shape[0], device, dtype, geometry.wan_chunk_frames)
                noise = torch.randn_like(target)
                noisy = (1.0 - sigma[..., None, None, None]) * target + sigma[..., None, None, None] * noise
                with ExitStack() as synced:
                    if micro + 1 != accum and world > 1:
                        synced.enter_context(model.no_sync())
                    flow, prediction = model(noisy, timestep, prompt, contexts, history)
                    total, flow_loss, mapper_loss, anchor_loss, mapped, terms = combined_loss(
                        flow, prediction, noise, target, h3_target, mapper, weight, mapper_weight, anchor_weight,
                        previous=previous, cfg=cfg, pixel_vae=pixel_vae, pixel_perceptual=pixel_perceptual,
                        step=step, return_terms=True,
                    )
                    (total / accum).backward()
                    unwrap(model).clear_history()
                row = {**terms, "loss": total, "mapper_loss": mapper_loss, "anchor_loss": anchor_loss,
                       "rmse": torch.sqrt(F.mse_loss(prediction.detach().float(), target.float())),
                       "mapper_rmse": latent_rmse(mapped, h3_target).mean(), "timestep": timestep.float().mean()}
                metrics.append({k: v.detach() for k, v in row.items()})
                del flow, prediction, mapped, total, row, terms, flow_loss, mapper_loss, anchor_loss
                del target, prompt, contexts, history, h3_target, previous, noise, noisy, timestep, sigma
                reuse_index += 1
            torch.nn.utils.clip_grad_norm_(trainable_parameters(unwrap(model)), float(cfg.get("max_grad_norm", 1.0)))
            optimizer.step()
            if scheduler is not None: scheduler.step()
            keys = list(metrics[0])
            values = torch.stack([torch.stack([row[k] for row in metrics]).mean() for k in keys])
            values = reduce_mean(values, world).cpu().tolist()
            progress.step(step, dict(zip(keys, values)), lr=float(optimizer.param_groups[0]["lr"]))
            if (step + 1) % int(cfg.get("save_every", 500)) == 0 or step + 1 == max_steps:
                if rank == 0:
                    mapper_weights = _mapper_state(mapper)
                    atomic_torch_save({"format": TRAINING_FORMAT, "step": step, "config": cfg,
                        "draft_base": configured_draft_base_info(cfg), "trainable": trainable_state(unwrap(model)),
                        "mapper": mapper_weights, "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict() if scheduler is not None else None,
                        "training_objective": "final32_frozen_sol_mapper_ddp_v4", "data_parallel_world_size": world,
                        "mapper_frozen": True, "mapper_source": mapper_source,
                        "target_parallelism": "independent_replica_per_rank" if live else "offline_features",
                        "effective_trajectories_per_update": world * batch_size * accum}, output / f"draft_step_{step:07d}.pt")
                    atomic_torch_save({"format": mapper_checkpoint_format(cfg), "step": step, "config": cfg,
                        "mapper_frozen": True, "mapper_source": mapper_source, "model": mapper_weights}, output / f"mapper_step_{step:07d}.pt")
            if world > 1: torch.distributed.barrier()
            step += 1
    finally:
        loader.shutdown(wait=True)
        progress.close()


if __name__ == "__main__":
    main()
    from h3_common import finish_distributed
    finish_distributed()

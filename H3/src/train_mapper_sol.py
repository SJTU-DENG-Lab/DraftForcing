#!/usr/bin/env python3
"""Fit/freeze affine skip, then train the published Sol latent/decoder objectives.

The network is vendored upstream code. Decoder-aware phases follow Sol-H3
Appendix A; unpublished initial-pretraining settings are explicit in config.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
import yaml

from dataset_io import load_pair, source_revision, validate_pair, wan_sidecar_path
from geometry import geometry_from_config
from h3_common import atomic_text, atomic_torch_save, finish_distributed, load_yaml, resolve_path, setup_distributed
from schedules import build_adamw, trainable_parameters, mapper_scheduler
from sol_mapper import (
    SOURCE_COMMIT, SOL_MAPPER_FORMAT, decode_h3_float, decoder_objective, latent_objective,
    pack_wan_spatial, prepare_h3_decoder,
)
from train_util import TrainingProgress, reduce_mean, seed_everything, unwrap, wrap
from wan_runtime import mapper_from_config


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", default="")
    parser.add_argument("--stage", choices=("both", "latent", "decoder"), default="both")
    parser.add_argument("--initialize-from", default="", help="start decoder stage from a Sol latent checkpoint")
    parser.add_argument("--max-updates", type=int, default=0, help="bounded startup check; 0 keeps training")
    parser.add_argument("--accumulation", type=int, default=0, help="explicit runtime accumulation override")
    return parser.parse_args()


def read_manifest(path: Path) -> dict:
    manifest = json.loads(path.read_text())
    content = {key: value for key, value in manifest.items() if key != "sha256"}
    digest = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
    if manifest.get("sha256") != digest:
        raise ValueError("mapper data manifest checksum differs")
    return manifest


def data_manifest(cfg, output, rank, world, *, resume=False):
    destination = output / "data_manifest.json"
    geometry = geometry_from_config(cfg)
    if rank == 0 and not destination.exists():
        root = resolve_path(cfg["data_path"]).resolve()
        records, skipped = [], []
        files = sorted((root / "samples").glob("p*_s000.pt"))
        for path in files:
            sample = load_pair(path)
            if sample.get("wan_latents") is None:
                skipped.append(path.name)
                continue
            validate_pair(sample, path, geometry, cfg["target_layers"], need_wan=True)
            sidecar = wan_sidecar_path(path)
            from prepare_mapper_modes import MODE_FORMAT, mode_path
            cached = mode_path(cfg, path)
            encoded = torch.load(cached, map_location="cpu", weights_only=False, mmap=True)
            if encoded.get("format") != MODE_FORMAT or encoded.get("source_revision") != list(source_revision(path)):
                raise ValueError(f"missing/stale posterior-mode cache {cached}; prepare modes first")
            records.append({"path": str(path), "source_revision": list(source_revision(path)),
                            "wan_revision": list(source_revision(sidecar)) if sidecar.is_file() else None,
                            "h3_mode_path": str(cached.resolve()), "mode_revision": list(source_revision(cached))})
        def partition(record):
            identifier = Path(record["path"]).stem
            unit = int(hashlib.sha256(identifier.encode()).hexdigest()[:16], 16) / 2**64
            return "train" if unit < .98 else "validation" if unit < .99 else "test"
        manifest = {"format": "h3_wan_mapper_comparison_data_v1", "geometry": geometry.as_dict(),
                    "seed": int(cfg.get("seed", 42)), "data_path": str(root),
                    "train": [r for r in records if partition(r) == "train"],
                    "validation": [r for r in records if partition(r) == "validation"],
                    "test": [r for r in records if partition(r) == "test"],
                    "split": "stable_hash_98_1_1", "posterior": "mode",
                    "skipped_missing_wan": skipped}
        if any(not manifest[key] for key in ("train", "validation", "test")):
            raise ValueError("not enough videos for nonempty stable-hash train/development/test splits")
        manifest["sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        atomic_text(destination, json.dumps(manifest, indent=2) + "\n")
    if world > 1:
        dist.barrier()
    manifest = read_manifest(destination)
    if (manifest["geometry"] != geometry.as_dict()
            or manifest["data_path"] != str(resolve_path(cfg["data_path"]).resolve())
            or manifest["seed"] != int(cfg.get("seed", 42))):
        raise ValueError("mapper comparison data/config differs; use a new OUTPUT")
    if manifest.get("split") != cfg.get("mapper_split") or manifest.get("posterior") != "mode":
        raise ValueError("mapper posterior/split differs from the paper recipe")
    return manifest


def load_record(record, cfg, geometry):
    path = Path(record["path"])
    sidecar = wan_sidecar_path(path)
    current_wan = list(source_revision(sidecar)) if sidecar.is_file() else None
    if list(source_revision(path)) != record["source_revision"] or current_wan != record["wan_revision"]:
        raise ValueError(f"{path} changed after freezing comparison data")
    sample = load_pair(path)
    if record.get("h3_mode_path"):
        cache_path = Path(record["h3_mode_path"])
        if list(source_revision(cache_path)) != record["mode_revision"]:
            raise ValueError(f"posterior-mode cache changed: {cache_path}")
        cached = torch.load(cache_path, map_location="cpu", weights_only=False, mmap=True)
        if cached.get("source_revision") != record["source_revision"] or cached.get("posterior") != "mode":
            raise ValueError("posterior-mode cache does not match its RGB/source")
        sample["h3_full_latents"] = cached["h3_full_latents"]
    validate_pair(sample, path, geometry, cfg["target_layers"], need_wan=True)
    return sample


@torch.no_grad()
def fit_affine(model, records, cfg, geometry, rank, world, device):
    """Paper's fitted/frozen ridge affine; only training records are used."""
    channels = model.in_channels * 4
    gram = torch.zeros(channels + 1, channels + 1, device=device, dtype=torch.float64)
    cross = torch.zeros(channels + 1, model.out_channels, device=device, dtype=torch.float64)
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    for local_index, index in enumerate(range(rank, len(records), world)):
        sample = load_record(records[index], cfg, geometry)
        source = sample["wan_latents"].to(device=device, dtype=torch.float32)
        target = sample["h3_full_latents"].to(device=device, dtype=torch.float64)
        features = pack_wan_spatial(source).permute(0, 2, 3, 4, 1).reshape(-1, channels).double()
        features = torch.cat((features, torch.ones_like(features[:, :1])), dim=1)
        labels = target.permute(0, 1, 3, 4, 2).reshape(-1, model.out_channels)
        gram.add_(features.T @ features)
        cross.add_(features.T @ labels)
        totals[0].add_(features.shape[0])
        totals[1].add_(labels.square().sum())
        if rank == 0 and local_index % 25 == 0:
            print(f"[sol affine] rank0 videos={local_index+1}; full training-set fit", flush=True)
        del sample, source, target, features, labels
    if world > 1:
        for value in (gram, cross, totals):
            dist.all_reduce(value)
    ridge = float(cfg.get("mapper_affine_ridge", 1e-4))
    if ridge < 0:
        raise ValueError("ridge coefficient must be nonnegative")
    matrix, right = (gram / totals[0]).cpu(), (cross / totals[0]).cpu()
    penalty = torch.eye(channels + 1, dtype=matrix.dtype) * ridge
    penalty[-1, -1] = 0  # Standard affine ridge does not penalize the intercept.
    coefficients = torch.linalg.lstsq(matrix + penalty, right, driver="gelsd").solution.to(device)
    model.adapter.skip.weight.copy_(coefficients[:-1].T.reshape(model.out_channels, channels, 1, 1, 1))
    model.adapter.skip.bias.copy_(coefficients[-1])
    model.freeze_affine()
    residual = (totals[1] - 2 * (coefficients * cross).sum()
                + (coefficients * (gram @ coefficients)).sum()).clamp_min(0)
    return {"method": "full_train_affine_ridge_fp64", "upstream_fit_code_published": False,
            "ridge": ridge, "ridge_coefficient_published": False,
            "points": int(totals[0]), "train_videos": len(records),
            "mse": float(residual / (totals[0] * model.out_channels))}


def checkpoint_payload(raw, cfg, manifest, affine, stage, completed, global_step,
                       optimizer=None, scheduler=None, data_rng=None, world=1):
    states = None
    if data_rng is not None:
        states = [None] * world
        if world > 1:
            dist.all_gather_object(states, data_rng.get_state())
        else:
            states[0] = data_rng.get_state()
    return {"format": SOL_MAPPER_FORMAT, "step": global_step, "stage": stage,
            "completed_stage_steps": completed, "config": cfg, "source_commit": SOURCE_COMMIT,
            "data_manifest_sha256": manifest["sha256"], "affine": affine,
            "model": {k: v.detach().cpu() for k, v in raw.state_dict().items()} if int(os.environ.get('RANK', '0')) == 0 else {},
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "data_rng_states": states, "data_parallel_world_size": world}


def train(args):
    cfg = load_yaml(args.config)
    if cfg.get("mapper_architecture") != "sol_h3_conv" or cfg.get("mapper_objective") != "sol_paper_recipe_v2":
        raise ValueError("Sol trainer requires the released Sol architecture and two-stage objective")
    architecture = tuple(int(cfg[key]) for key in ("mapper_width", "mapper_blocks", "mapper_expansion", "mapper_groups"))
    if architecture != (752, 22, 2, 16) or not cfg.get("mapper_mixed_precision", True):
        raise ValueError("this Sol training port requires released width=752, blocks=22, expansion=2, groups=16 and BF16")
    if args.resume and args.initialize_from:
        raise ValueError("--resume and --initialize-from are mutually exclusive")
    if args.initialize_from and args.stage != "decoder":
        raise ValueError("--initialize-from is only for the decoder stage")
    if args.max_updates < 0 or args.accumulation < 0:
        raise ValueError("runtime update/accumulation limits cannot be negative")
    if args.accumulation:
        cfg["gradient_accumulation_steps"] = args.accumulation
    rank, world, device = setup_distributed()
    output = resolve_path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(int(cfg.get("seed", 42)), rank)
    geometry = geometry_from_config(cfg)
    manifest = data_manifest(cfg, output, rank, world, resume=bool(args.resume))
    model = mapper_from_config(cfg).to(device)
    parent = args.resume or args.initialize_from
    payload = None
    if parent:
        payload = torch.load(resolve_path(parent), map_location="cpu", weights_only=False, mmap=True)
        if payload.get("format") != SOL_MAPPER_FORMAT or payload.get("source_commit") != SOURCE_COMMIT:
            raise ValueError("initialization is not the pinned Sol mapper")
        if payload.get("data_manifest_sha256") != manifest["sha256"]:
            raise ValueError("initialization uses a different frozen comparison dataset")
        keys = ("mapper_width", "mapper_blocks", "mapper_groups", "mapper_expansion", "mapper_architecture")
        if any(payload["config"].get(key) != cfg.get(key) for key in keys):
            raise ValueError("Sol checkpoint architecture differs")
        if args.resume:
            for key in ("mapper_latent_steps", "mapper_decoder_1_steps", "mapper_decoder_2_steps", "mapper_lr", "lr_scheduler", "warmup_ratio",
                        "betas", "weight_decay", "batch_size", "gradient_accumulation_steps", "mapper_objective",
                        "mapper_decoder_lr", "mapper_decoder_weight_decay", "mapper_decoder_warmup_steps",
                        "mapper_decoder_min_lr_ratio", "mapper_affine_ridge", "mapper_label_posterior", "mapper_split"):
                if payload["config"].get(key) != cfg.get(key):
                    raise ValueError(f"resume changes training parameter: {key}")
            if payload["data_parallel_world_size"] != world:
                raise ValueError("resume changes actual DDP world size")
        elif payload.get("stage") != "latent":
            raise ValueError("decoder initialization must be a latent-stage checkpoint")
        model.load_state_dict(payload["model"], strict=True)
        affine = payload["affine"]
    else:
        if args.stage == "decoder":
            raise ValueError("decoder training needs --initialize-from or --resume")
        if (output / "metrics.jsonl").exists():
            raise ValueError("OUTPUT already contains training; use --resume or a fresh OUTPUT")
        affine = fit_affine(model, manifest["train"], cfg, geometry, rank, world, device)
        initial = checkpoint_payload(model, cfg, manifest, affine, "affine", 0, -1, world=world)
        if rank == 0:
            atomic_torch_save(initial, output / "mapper_affine.pt")
            atomic_text(output / "resolved_config.yaml", yaml.safe_dump(cfg, sort_keys=False))
            print(f"[sol affine] fitted and frozen: {affine}", flush=True)
        if world > 1:
            dist.barrier()
        del initial
    model.freeze_affine()
    model.train()
    parameters = sum(p.numel() for p in model.parameters())
    frozen_skip = {k: v.detach().clone() for k, v in model.adapter.skip.state_dict().items()}
    model = wrap(model, world, device)
    stages = ["latent", "decoder_1", "decoder_2"] if args.stage == "both" else ["decoder_1", "decoder_2"] if args.stage == "decoder" else ["latent"]
    if args.resume and payload["stage"] in stages:
        stages = stages[stages.index(payload["stage"]):]
    batch = int(cfg.get("batch_size", 1))
    accumulation = int(cfg.get("gradient_accumulation_steps", 1))
    if min(batch, accumulation) < 1:
        raise ValueError("batch and accumulation must be positive")
    rng = torch.Generator().manual_seed(int(cfg.get("seed", 42)) + rank)
    if args.resume and payload.get("data_rng_states"):
        rng.set_state(payload["data_rng_states"][rank])
    completed_run = 0
    vae = None
    for stage in stages:
        maximum = int(cfg[f"mapper_{stage}_steps"])
        if maximum < 1:
            raise ValueError("both Sol stage budgets must be positive")
        stage_resume = args.resume and payload["stage"] == stage
        start = int(payload["completed_stage_steps"]) if stage_resume else 0
        if start >= maximum:
            continue
        if stage.startswith("decoder") and vae is None:
            from h3_runtime import load_video_vae
            vae = prepare_h3_decoder(load_video_vae(cfg, output / "runtime" / f"rank_{rank:03d}", device, for_training=True),
                                     activation_checkpointing=bool(cfg.get("mapper_decoder_checkpointing", True)))
        stage_cfg = dict(cfg)
        if stage.startswith("decoder"):
            stage_cfg.update(lr=float(cfg["mapper_decoder_lr"]), weight_decay=float(cfg["mapper_decoder_weight_decay"]))
        else:
            stage_cfg["lr"] = float(cfg["mapper_lr"])
        optimizer = build_adamw(unwrap(model), stage_cfg)
        if stage_resume and payload.get("optimizer") is not None:
            optimizer.load_state_dict(payload["optimizer"])
        if stage == "latent":
            scheduler = mapper_scheduler(optimizer, {**cfg, "mapper_max_steps": maximum}, completed_steps=start,
                                         state=payload.get("scheduler") if stage_resume else None)
        else:
            warmup = int(cfg["mapper_decoder_warmup_steps"][int(stage[-1])-1])
            floor = float(cfg["mapper_decoder_min_lr_ratio"])
            def scale(index):
                if index < warmup:
                    return (index+1)/warmup
                fraction = min(1., (index-warmup)/(maximum-warmup))
                return floor+(1-floor)*.5*(1+math.cos(math.pi*fraction))
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
            if stage_resume and payload.get("scheduler"):
                scheduler.load_state_dict(payload["scheduler"])
                for group, rate in zip(optimizer.param_groups, scheduler.get_last_lr()):
                    group["lr"] = rate
        offset = 0 if stage == "latent" else int(cfg["mapper_latent_steps"])+(int(cfg["mapper_decoder_1_steps"]) if stage == "decoder_2" else 0)
        if rank == 0:
            print(f"[sol mapper] stage={stage} parameters={parameters:,} source={SOURCE_COMMIT} "
                  f"world={world} batch/rank={batch} accumulation={accumulation} "
                  f"effective_batch={world*batch*accumulation} train={len(manifest['train'])} "
                  f"validation={len(manifest['validation'])} steps={start}..{maximum}", flush=True)
        progress = TrainingProgress(output, tag=f"sol_mapper_{stage}", max_steps=offset+maximum,
                                    start_step=offset+start, log_every=int(cfg.get("log_every", 10)), rank=rank)
        try:
            for step in range(start, maximum):
                optimizer.zero_grad(set_to_none=True)
                rows = []
                for micro in range(accumulation):
                    sources, targets = [], []
                    for _ in range(batch):
                        selected = int(torch.randint(len(manifest["train"]), (), generator=rng))
                        sample = load_record(manifest["train"][selected], cfg, geometry)
                        block = int(torch.randint(geometry.full_chunks, (), generator=rng))
                        sources.append(sample["wan_latents"][block])
                        targets.append(sample["h3_full_latents"][block])
                    source = torch.stack(sources).to(device=device, dtype=torch.float32)
                    target = torch.stack(targets).to(device=device, dtype=torch.float32)
                    sync = nullcontext() if world == 1 or micro+1 == accumulation else model.no_sync()
                    with sync:
                        prediction = model(source)
                        if stage == "latent":
                            loss, terms = latent_objective(prediction, target)
                        else:
                            loss, terms = decoder_objective(prediction, target, lambda z: decode_h3_float(vae, z))
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f"non-finite {stage} mapper objective")
                        (loss / accumulation).backward()
                    rows.append({"loss": loss.detach(), **{k: v.detach() for k, v in terms.items()}})
                    del source, target, prediction, loss, terms, sources, targets, sample
                raw = unwrap(model)
                gradient_norm = torch.nn.utils.clip_grad_norm_(trainable_parameters(raw), 1.0, error_if_nonfinite=True)
                before = raw.adapter.head.weight.detach().clone() if step == start else None
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                keys = list(rows[0])
                values = reduce_mean(torch.stack([torch.stack([row[k] for row in rows]).mean() for k in keys]), world)
                metrics = dict(zip(keys, values.cpu().tolist()))
                metrics["grad_norm"] = float(reduce_mean(gradient_norm.reshape(1), world)[0])
                if before is not None:
                    delta = (raw.adapter.head.weight.detach() - before).float().norm()
                    if not torch.isfinite(delta) or delta <= 0:
                        raise RuntimeError("mapper optimizer did not update the head weights")
                    if any(not torch.equal(frozen_skip[k], v) for k, v in raw.adapter.skip.state_dict().items()):
                        raise RuntimeError("the fitted affine skip changed during nonlinear training")
                    update = {"rank": rank, "stage": stage, "global_step": offset+step,
                              "head_delta_l2": float(delta), "grad_norm": float(gradient_norm),
                              "skip_frozen": True, "vae_frozen": vae is None or all(not p.requires_grad for p in vae.parameters())}
                    updates = [None] * world
                    if world > 1:
                        dist.all_gather_object(updates, update)
                    else:
                        updates[0] = update
                    if rank == 0:
                        atomic_text(output / f"updates_verified_{stage}.json", json.dumps(updates, indent=2)+"\n")
                        print(f"[sol verified] {updates}", flush=True)
                progress.step(offset+step, metrics, lr=float(optimizer.param_groups[0]["lr"]))
                completed_run += 1
                stop = args.max_updates > 0 and completed_run >= args.max_updates
                if step == start or (step+1) % int(cfg.get("mapper_save_every", 1000)) == 0 or step+1 == maximum or stop:
                    saved = checkpoint_payload(raw, cfg, manifest, affine, stage, step+1, offset+step,
                                               optimizer, scheduler, rng, world)
                    if rank == 0:
                        atomic_torch_save(saved, output / f"mapper_step_{offset+step:07d}.pt")
                        print(f"[sol mapper] saved {stage} step={offset+step}", flush=True)
                    if world > 1:
                        dist.barrier()
                    del saved
                if stop:
                    return
        finally:
            progress.close()
        del optimizer, scheduler


if __name__ == "__main__":
    try:
        train(arguments())
    finally:
        finish_distributed()

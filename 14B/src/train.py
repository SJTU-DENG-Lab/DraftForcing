#!/usr/bin/env python3
"""Train the 1.3B Self-Forcing model with offline 14B v9 context."""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from model import SelfForcingV9Draft, adapter_spec_from_config, draft_layer_stride_from_config
from runtime import (
    REPO_ROOT, configured_draft_base_info, load_configured_draft_transformer,
    load_yaml, speculative as impl,
)


# Shared with the H3 adaptation; these functions preserve the v9 objective.
from training_losses import (
    shifted_sigma, pixel_loss_weights, load_pixel_loss_modules, ps_sr_pixel_losses,
    draft_loss_terms, make_scheduler,
)


FORMAT_OFFLINE = "self_forcing_v9_draft_dataset_v2"
FORMAT_LIVE = "self_forcing_v9_draft_dataset_v3"
FEATURE_QUANTIZATION = "symmetric_int8_per_chunk_channel_v1"
HISTORY_SOURCES = frozenset({"offline_features", "live_target_commit"})
MERGED_V9_FORMAT = "self_forcing_v9_draft_merged_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", default="")
    return parser.parse_args()


def setup() -> tuple[int, int, torch.device]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl")
    return rank, world, torch.device("cuda", local)


def sample_files(root: Path) -> list[Path]:
    files = sorted((root / "samples").glob("p*_s*.pt"))
    if not files:
        raise FileNotFoundError(f"no samples found under {root / 'samples'}")
    return files


def load_samples(paths: list[Path], pin_memory: bool) -> list[dict[str, Any]]:
    """Load the next CPU batch off the training stream.

    The serialized sample format is unchanged.  Pinning is recursive because
    offline target features live under nested per-layer dictionaries.
    """
    def pin(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return value.pin_memory() if pin_memory else value
        if isinstance(value, dict):
            return {key: pin(item) for key, item in value.items()}
        if isinstance(value, list):
            return [pin(item) for item in value]
        if isinstance(value, tuple):
            return tuple(pin(item) for item in value)
        return value

    return [pin(torch.load(path, map_location="cpu", weights_only=False)) for path in paths]


def target_history_source(cfg: dict) -> str:
    source = str(cfg.get("target_history_source", "live_target_commit"))
    if source not in HISTORY_SOURCES:
        raise ValueError(f"target_history_source must be one of {sorted(HISTORY_SOURCES)}")
    return source


def target_feature_spec(cfg: dict, source: str) -> dict:
    layers = [int(x) for x in cfg["target_layers"]]
    return {
        "source": source,
        "model_name": impl.TARGET_MODEL_NAME,
        "checkpoint_name": impl.TARGET_CKPT.name,
        "layers": layers,
        "dim": int(cfg["target_dim"]),
        "num_chunks": impl.NUM_BLOCKS,
        "frames_per_chunk": impl.NUM_FRAME_PER_BLOCK,
        "tokens_per_chunk": 3 * 30 * 52,
        "quantization": FEATURE_QUANTIZATION if source == "offline_features" else None,
        "target_commit_timestep": impl.CONTEXT_NOISE,
    }


def validate_sample(sample: dict[str, Any], cfg: dict, path: Path, source: str) -> None:
    expected_format = FORMAT_OFFLINE if source == "offline_features" else FORMAT_LIVE
    if sample.get("format") != expected_format:
        raise ValueError(f"unsupported sample format: {path}")
    chunks = sample.get("target_chunks")
    if (not isinstance(chunks, torch.Tensor)
            or tuple(chunks.shape) != (impl.NUM_BLOCKS, 3, 16, 60, 104)
            or chunks.dtype != torch.bfloat16 or not torch.isfinite(chunks).all()):
        raise ValueError(f"invalid target_chunks in {path}")
    prompt = sample.get("prompt_embeds")
    if (not isinstance(prompt, torch.Tensor) or prompt.ndim != 3
            or prompt.shape[0] != 1 or prompt.dtype != torch.bfloat16
            or not torch.isfinite(prompt).all()):
        raise ValueError(f"invalid prompt_embeds in {path}")
    if bool(cfg.get("use_saved_generation_noise", False)):
        noise = sample.get("generation_noise")
        if not isinstance(noise, torch.Tensor) or tuple(noise.shape) != (
            1, chunks.shape[0] * 3, chunks.shape[2], chunks.shape[3], chunks.shape[4]
        ):
            raise ValueError(f"saved generation noise is missing or malformed in {path}")
    if source == "live_target_commit":
        if any(key in sample for key in ("target_features", "target_feature_storage", "feature_layout")):
            raise ValueError(f"live-target sample unexpectedly contains offline hidden features: {path}")
        return
    layers = [int(x) for x in cfg["target_layers"]]
    if sample.get("target_layers") != layers:
        raise ValueError(f"target layers in {path} do not match config")
    expected_spec = target_feature_spec(cfg, source)
    if sample.get("target_feature_spec") != expected_spec:
        raise ValueError(f"target feature spec in {path} does not exactly match this runtime/config")
    if sample.get("target_feature_storage") != "int8_per_channel":
        raise ValueError(f"unsupported target feature storage in {path}")
    features = sample.get("target_features")
    if not isinstance(features, dict):
        raise ValueError(f"missing target_features in {path}")
    for layer in layers:
        value = features.get(layer)
        if not isinstance(value, dict) or value.get("quantization") != FEATURE_QUANTIZATION:
            raise ValueError(f"invalid target feature layer {layer} in {path}")
        quantized, scales = value.get("values"), value.get("scales")
        expected_values = (chunks.shape[0], 3 * 30 * 52, int(cfg["target_dim"]))
        expected_scales = (chunks.shape[0], int(cfg["target_dim"]))
        if (not isinstance(quantized, torch.Tensor) or quantized.dtype != torch.int8
                or tuple(quantized.shape) != expected_values):
            raise ValueError(f"target feature shape mismatch at layer {layer} in {path}")
        if (not isinstance(scales, torch.Tensor) or scales.dtype != torch.bfloat16
                or tuple(scales.shape) != expected_scales
                or not torch.isfinite(scales).all() or not (scales > 0).all()):
            raise ValueError(f"target feature scales are invalid at layer {layer} in {path}")


def packed_position_context(sample: dict[str, Any], layers: list[int], positions: list[int],
                            device: torch.device, dtype: torch.dtype) -> list[torch.Tensor]:
    """Decode one maximal prefix and return zero-copy ragged prefix views.

    Selected positions from one trajectory are nested target histories.  A
    single decoded ``T[:max_position]`` is therefore sufficient; callers keep
    the exact old per-position shapes by receiving prefix views of it.
    """
    max_position = max(positions)
    tokens_per_chunk = 3 * 30 * 52
    maximal_context = torch.empty(
        (len(layers), max_position * tokens_per_chunk, int(sample["target_feature_spec"]["dim"])),
        device=device, dtype=dtype,
    )
    # Decode one target layer at a time.  Do not first materialize all layers,
    # and do not pad a short prefix to the longest selected prefix.
    for layer_index, layer in enumerate(layers):
        payload = sample["target_features"][layer]
        quantized = payload["values"][:max_position].to(device=device, non_blocking=True)
        scales = payload["scales"][:max_position].to(
            device=device, dtype=dtype, non_blocking=True
        )
        decoded = quantized.to(dtype) * scales[:, None, :]
        maximal_context[layer_index].copy_(decoded.flatten(0, 1))
    return [maximal_context[:, :position * tokens_per_chunk] for position in positions]


def live_target_position_context(
    target_transformer: Any, target_pipeline: Any, sample: dict[str, Any],
    layers: list[int], positions: list[int], device: torch.device,
    dtype: torch.dtype, target_dim: int,
) -> list[torch.Tensor]:
    """Replay only the clean prefix needed for this packed training step.

    The frozen 14B runs t=0 commit forwards, not denoising and not backward.
    Each captured chunk hidden already contains its preceding clean target KV.
    """
    max_position = max(positions)
    condition = {
        "prompt_embeds": sample["prompt_embeds"].to(
            device=device, dtype=torch.bfloat16, non_blocking=True
        )
    }
    runner = impl.ChunkRunner(
        "target_train_history", target_transformer, target_pipeline,
        condition, torch, device,
    )
    tokens_per_chunk = 3 * 30 * 52
    # These must be ordinary tensors, not tensors *created* under
    # torch.inference_mode(). Fusion is trainable and autograd needs to retain
    # the target context as its input during the draft backward pass.
    maximal_context = torch.empty(
        (len(layers), max_position * tokens_per_chunk, target_dim),
        device=device, dtype=dtype,
    )
    runner.reset_cache()
    runner.enable_hidden_capture(layers)
    try:
        with torch.inference_mode():
            for block in range(max_position):
                clean = sample["target_chunks"][block:block + 1].to(
                    device=device, dtype=torch.bfloat16, non_blocking=True
                )
                hidden = runner.commit_clean_chunk(clean, block * 3, capture_hidden=True)
                if hidden is None:
                    raise RuntimeError("live target history capture returned nothing")
                first_hidden = hidden[layers[0]]
                if tuple(first_hidden.shape[:2]) != (1, tokens_per_chunk):
                    raise ValueError("unexpected target hidden token layout during live replay")
                if first_hidden.shape[-1] != maximal_context.shape[-1]:
                    raise ValueError("target hidden dimension does not match current config")
                start, end = block * tokens_per_chunk, (block + 1) * tokens_per_chunk
                for layer_index, layer in enumerate(layers):
                    maximal_context[layer_index, start:end].copy_(hidden[layer].squeeze(0))
        return [maximal_context[:, :position * tokens_per_chunk] for position in positions]
    finally:
        runner.disable_hidden_capture()
        runner.release_cache()


@dataclass
class PreparedPositionBatch:
    """Deterministic target-side inputs shared by stochastic draft updates."""

    flat_pairs: list[tuple[dict[str, Any], int]]
    target: torch.Tensor
    prompt: torch.Tensor
    contexts: list[torch.Tensor]
    position_values: list[int]
    context_group_ids: list[int]
    trajectory_count: int


def prepare_position_batch(
    samples: list[dict[str, Any]],
    positions_by_sample: list[list[int]], cfg: dict, device: torch.device,
    compute_dtype: torch.dtype, target_transformer: Any | None = None,
    target_pipeline: Any | None = None,
) -> PreparedPositionBatch:
    """Prepare target prefixes once for one trajectory batch.

    This is intentionally separate from :func:`batched_position_loss`: a
    live-target run spends most of its time replaying the frozen 14B model to
    obtain these KV-derived hidden prefixes.  The same fixed trajectory and
    positions can then train several independent timestep/noise draws without
    another 14B replay.
    """
    if len(samples) != len(positions_by_sample) or not samples:
        raise ValueError("samples and positions_by_sample must be non-empty and have equal length")
    counts = {len(positions) for positions in positions_by_sample}
    if len(counts) != 1 or 0 in counts:
        raise ValueError("every trajectory in a batch must select the same positive number of positions")

    flat_pairs = [
        (sample, position)
        for sample, positions in zip(samples, positions_by_sample)
        for position in positions
    ]
    count = len(flat_pairs)
    target = torch.stack([
        sample["target_chunks"][position] for sample, position in flat_pairs
    ]).to(device=device, dtype=compute_dtype)
    prompt = torch.cat([
        sample["prompt_embeds"].to(device=device, dtype=compute_dtype).expand(
            len(positions), -1, -1
        )
        for sample, positions in zip(samples, positions_by_sample)
    ], dim=0)
    layers = [int(x) for x in cfg["target_layers"]]
    source = target_history_source(cfg)
    contexts: list[torch.Tensor] = []
    context_group_ids: list[int] = []
    if source == "offline_features":
        for sample_index, (sample, positions) in enumerate(zip(samples, positions_by_sample)):
            contexts.extend(
                packed_position_context(sample, layers, positions, device, compute_dtype)
            )
            context_group_ids.extend([sample_index] * len(positions))
    else:
        if target_transformer is None or target_pipeline is None:
            raise RuntimeError("live_target_commit requires the frozen 14B target")
        for sample_index, (sample, positions) in enumerate(zip(samples, positions_by_sample)):
            contexts.extend(live_target_position_context(
                target_transformer, target_pipeline, sample, layers, positions,
                device, compute_dtype, int(cfg["target_dim"]),
            ))
            context_group_ids.extend([sample_index] * len(positions))

    return PreparedPositionBatch(
        flat_pairs=flat_pairs,
        target=target,
        prompt=prompt,
        contexts=contexts,
        position_values=[position for _, position in flat_pairs],
        context_group_ids=context_group_ids,
        trajectory_count=len(samples),
    )


def batched_position_loss(
    model: torch.nn.Module, prepared: PreparedPositionBatch, cfg: dict,
    device: torch.device, pixel_vae: Any | None = None,
    pixel_perceptual: torch.nn.Module | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Train one independent timestep/noise draw using prepared target KV.

    ``prepared`` is immutable target data.  Each invocation independently
    samples timestep and noise, while the draft forward builds a fresh
    autograd graph and therefore remains safe across repeated backwards.
    """
    flat_pairs = prepared.flat_pairs
    target = prepared.target
    timestep, sigma = shifted_sigma(cfg, len(flat_pairs), device, target.dtype)
    if bool(cfg.get("use_saved_generation_noise", False)):
        noise = torch.stack([
            sample["generation_noise"][0, position * 3:(position + 1) * 3]
            for sample, position in flat_pairs
        ]).to(device=device, dtype=target.dtype)
    else:
        noise = torch.randn_like(target)
    sigma_view = sigma[..., None, None, None]
    noisy = (1.0 - sigma_view) * target + sigma_view * noise
    flow_target = noise - target
    flow, prediction_x0 = model(
        noisy, timestep, prepared.prompt, prepared.contexts,
        prepared.position_values, prepared.context_group_ids,
    )
    previous = torch.stack([
        sample["target_chunks"][position - 1, -1] for sample, position in flat_pairs
    ]).to(device=device, dtype=target.dtype).unsqueeze(1)
    loss, terms = draft_loss_terms(
        flow, prediction_x0, noise, target, previous, cfg, pixel_vae, pixel_perceptual,
    )
    flow_loss, delta_loss = terms["flow_loss"], terms["delta_loss"]
    pixel_l2, pixel_lpips = terms["pixel_l2_loss"], terms["pixel_lpips_loss"]
    # Keep measurements on device until the single logging reduction below.
    # Converting each value to a Python float here forces a CUDA synchronize
    # once per micro-step and prevents useful overlap with the next input.
    metrics = {
        "loss": loss.detach(),
        "flow_loss": flow_loss.detach(),
        "delta_loss": delta_loss.detach(),
        "pixel_l2_loss": pixel_l2.detach(),
        "pixel_lpips_loss": pixel_lpips.detach(),
        "rmse": torch.sqrt(F.mse_loss(prediction_x0.float(), target.float())).detach(),
        "timestep": timestep.float().mean().detach(),
        "position": loss.new_tensor(sum(position for _, position in flat_pairs) / len(flat_pairs)),
        "trajectory_batch_size": loss.new_tensor(prepared.trajectory_count),
        "packed_positions": loss.new_tensor(len(flat_pairs)),
    }
    return loss, metrics


def trainable_state(model: SelfForcingV9Draft) -> dict[str, torch.Tensor]:
    names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    return {name: value.detach().cpu() for name, value in model.state_dict().items() if name in names}


def main() -> None:
    a = parse_args()
    cfg = load_yaml(a.config)
    source = target_history_source(cfg)
    if (source == "offline_features"
            and str(cfg.get("target_feature_storage", "")) != "int8_per_channel"):
        raise ValueError("training requires target_feature_storage=int8_per_channel")
    if int(cfg.get("draft_dim", 1536)) != 1536:
        raise ValueError("the official Self-Forcing 1.3B draft requires draft_dim=1536")
    batch_size = int(cfg.get("batch_size", 1))
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    rank, world, device = setup()
    seed = int(cfg.get("seed", 42))
    random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    torch.cuda.manual_seed_all(seed + rank)
    output = Path(a.output)
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

    runtime = impl.import_runtime()
    transformer = load_configured_draft_transformer(runtime, cfg, device)
    mixed_precision = bool(cfg.get("mixed_precision", True))
    compute_dtype = torch.bfloat16 if mixed_precision else torch.float32
    if not mixed_precision:
        transformer.to(dtype=torch.float32)
    transformer.model.gradient_checkpointing = bool(cfg.get("gradient_checkpointing", True))
    pixel_l2_weight, pixel_lpips_weight = pixel_loss_weights(cfg)
    pixel_vae, pixel_perceptual = load_pixel_loss_modules(
        runtime, cfg, device, compute_dtype,
    )
    if rank == 0:
        if pixel_vae is None:
            print("PS-SR pixel clarity losses disabled (both alpha_pixel_* weights are zero)", flush=True)
        else:
            print(
                "PS-SR pixel clarity losses enabled: "
                f"pixel_l2={pixel_l2_weight:g}, pixel_lpips={pixel_lpips_weight:g}; "
                f"latent crop={int(cfg.get('pixel_loss_crop_h', 20))}x"
                f"{int(cfg.get('pixel_loss_crop_w', 20))}",
                flush=True,
            )
    target_transformer = None
    target_pipeline = None
    if source == "live_target_commit":
        target_transformer = impl.load_transformer(
            runtime, impl.TARGET_CKPT, impl.TARGET_MODEL_NAME, True, device
        )
        target_transformer.eval().requires_grad_(False)
        target_pipeline = impl.make_pipeline(
            runtime, target_transformer, impl.TARGET_DENOISING_STEPS,
            impl.TARGET_WARP_DENOISING_STEPS, device,
        )
        if rank == 0:
            print("target_history_source=live_target_commit: frozen 14B t=0 KV replay enabled", flush=True)
    draft_layer_stride = draft_layer_stride_from_config(cfg)
    adapter_spec = adapter_spec_from_config(cfg)
    raw_model = SelfForcingV9Draft(
        transformer, int(cfg["target_dim"]), [int(x) for x in cfg["target_layers"]],
        draft_layer_stride=draft_layer_stride,
        adapter_spec=adapter_spec,
    ).to(device)
    if rank == 0:
        print(
            f"draft layer structure: stride={draft_layer_stride}; "
            f"kept {len(raw_model.blocks)}/{raw_model.original_draft_num_layers} official blocks "
            f"at indices={list(raw_model.draft_block_indices)}; adapter={adapter_spec}",
            flush=True,
        )
    raw_model.configure_trainable(
        str(cfg.get("trainable_scope", "attention")),
        bool(cfg.get("freeze_draft_interfaces", True)),
    )
    trainable = [parameter for parameter in raw_model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("configuration selected no trainable parameters")
    optimizer = torch.optim.AdamW(
        trainable, lr=float(cfg["lr"]), betas=tuple(float(x) for x in cfg["betas"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    scheduler = make_scheduler(optimizer, cfg)
    start_step = 0
    if a.resume:
        checkpoint = torch.load(a.resume, map_location="cpu", weights_only=False)
        saved_cfg = checkpoint.get("config", {})
        if (target_history_source(saved_cfg) != source
                or [int(x) for x in saved_cfg.get("target_layers", [])]
                != [int(x) for x in cfg["target_layers"]]
                or int(saved_cfg.get("target_dim", -1)) != int(cfg["target_dim"])
                or draft_layer_stride_from_config(saved_cfg) != draft_layer_stride
                or adapter_spec_from_config(saved_cfg) != adapter_spec
                or str(saved_cfg.get("draft_pruned_checkpoint", ""))
                != str(cfg.get("draft_pruned_checkpoint", ""))):
            raise ValueError("resume checkpoint target-history configuration does not match current config")
        if checkpoint.get("format") == MERGED_V9_FORMAT:
            if adapter_spec["adapter_type"] != "full":
                raise ValueError("a merged LoRA checkpoint requires adapter_type: full for non-LoRA fine-tuning")
            state = checkpoint.get("model")
            if not isinstance(state, dict):
                raise ValueError("malformed merged checkpoint: missing full model state")
            missing, unexpected = raw_model.load_state_dict(state, strict=True)
            if missing or unexpected:
                raise RuntimeError(f"merged checkpoint mismatch: missing={missing}, unexpected={unexpected}")
            # LoRA optimizer states do not correspond to the materialized
            # attention weights. This is an intentional warm start: step
            # numbering, Adam moments, and scheduler all start afresh.
            start_step = 0
            if rank == 0:
                print(
                    f"loaded merged LoRA checkpoint as non-LoRA warm start: {a.resume}; "
                    "optimizer/scheduler reset; next optimizer step=1",
                    flush=True,
                )
        else:
            missing, unexpected = raw_model.load_state_dict(checkpoint["trainable"], strict=False)
            trainable_names = {name for name, p in raw_model.named_parameters() if p.requires_grad}
            bad_missing = [name for name in missing if name in trainable_names]
            if bad_missing or unexpected:
                raise RuntimeError(f"resume mismatch: missing={bad_missing}, unexpected={unexpected}")
            optimizer.load_state_dict(checkpoint["optimizer"])
            if scheduler is not None:
                if checkpoint.get("scheduler") is None:
                    raise ValueError("resume checkpoint has no scheduler state")
                scheduler.load_state_dict(checkpoint["scheduler"])
            start_step = int(checkpoint["step"])
            if rank == 0:
                print(
                    f"resumed from {a.resume}: step={start_step}; "
                    f"next optimizer step={start_step + 1}",
                    flush=True,
                )
    elif rank == 0:
        print("starting fresh: step=0; next optimizer step=1", flush=True)

    # DDP owns gradient synchronization and combines parameters into buckets,
    # avoiding one blocking NCCL all-reduce per trainable tensor.  It is
    # deliberately installed only after all v9 module replacement, optional
    # checkpoint loading and trainable-parameter selection are complete.
    if world > 1:
        model: SelfForcingV9Draft | DistributedDataParallel = DistributedDataParallel(
            raw_model, device_ids=[device.index], output_device=device.index,
            broadcast_buffers=False, find_unused_parameters=False,
            gradient_as_bucket_view=True,
        )
        if hasattr(model, "_set_static_graph"):
            model._set_static_graph()
    else:
        model = raw_model

    data_root = Path(str(cfg["data_path"]))
    if not data_root.is_absolute():
        data_root = REPO_ROOT / data_root
    files = sample_files(data_root)
    positions_per_sample = int(cfg.get("positions_per_sample", 2))
    accumulation = int(cfg.get("gradient_accumulation_steps", 1))
    target_kv_reuse_steps = int(cfg.get("target_kv_reuse_steps", 1))
    if positions_per_sample < 1 or accumulation < 1 or target_kv_reuse_steps < 1:
        raise ValueError(
            "positions_per_sample, gradient_accumulation_steps, and "
            "target_kv_reuse_steps must be positive"
        )
    if rank == 0:
        print(
            f"target_kv_reuse_steps={target_kv_reuse_steps}: each prepared target "
            "history is reused for this many independent timestep/noise draws",
            flush=True,
        )
    metrics_path = output / "metrics.jsonl"
    optimizer.zero_grad(set_to_none=True)
    model.train()
    micro_step = start_step * accumulation
    optimizer_step = start_step
    accumulated_metrics: list[dict[str, torch.Tensor]] = []
    optimizer_started = time.monotonic()
    prefetch_workers = int(cfg.get("data_prefetch_workers", 2))
    if prefetch_workers < 0:
        raise ValueError("data_prefetch_workers must be non-negative")
    pin_memory = bool(cfg.get("pin_memory", True))

    def paths_for(trajectory_index: int) -> list[Path]:
        batch_offset = (trajectory_index * world + rank) * batch_size
        return [files[(batch_offset + index) % len(files)] for index in range(batch_size)]

    loader: ThreadPoolExecutor | None = (
        ThreadPoolExecutor(max_workers=prefetch_workers, thread_name_prefix="v9-data")
        if prefetch_workers else None
    )
    # A resumed checkpoint is always at an optimizer boundary.  If its
    # accumulation boundary fell inside a reuse group, replay the same
    # trajectory but only execute the remaining stochastic draws; model and
    # optimizer state remain correct without serializing 14B KV tensors.
    trajectory_index = micro_step // target_kv_reuse_steps
    reuse_start = micro_step % target_kv_reuse_steps
    next_paths = paths_for(trajectory_index)
    next_future: Future[list[dict[str, Any]]] | None = (
        loader.submit(load_samples, next_paths, pin_memory) if loader is not None else None
    )
    try:
        while optimizer_step < int(cfg["max_steps"]):
            # Give each rank a disjoint contiguous trajectory batch before wrapping
            # around the dataset. This preserves the old deterministic sharding
            # semantics for batch_size=1 and extends it to arbitrary local batches.
            paths = next_paths
            samples = (
                next_future.result()
                if next_future is not None else load_samples(paths, pin_memory)
            )
            next_paths = paths_for(trajectory_index + 1)
            next_future = (
                loader.submit(load_samples, next_paths, pin_memory) if loader is not None else None
            )
            for sample, path in zip(samples, paths):
                validate_sample(sample, cfg, path, source)
            positions_by_sample = []
            for sample in samples:
                num_chunks = int(sample["target_chunks"].shape[0])
                if positions_per_sample > num_chunks - 1:
                    raise ValueError(
                        f"positions_per_sample={positions_per_sample} exceeds "
                        f"{num_chunks - 1} valid positions"
                    )
                positions_by_sample.append(
                    random.sample(range(1, num_chunks), positions_per_sample)
                )
            prepared = prepare_position_batch(
                samples, positions_by_sample, cfg, device, compute_dtype,
                target_transformer, target_pipeline,
            )
            try:
                for reuse_index in range(reuse_start, target_kv_reuse_steps):
                    if optimizer_step >= int(cfg["max_steps"]):
                        break
                    # With gradient accumulation, only the final micro-step may
                    # launch DDP's bucketed all-reduce.  Reusing a target prefix
                    # changes neither this averaging nor the optimizer-step count.
                    should_sync = (micro_step + 1) % accumulation == 0
                    sync_context = (
                        model.no_sync()
                        if isinstance(model, DistributedDataParallel) and not should_sync
                        else nullcontext()
                    )
                    try:
                        with sync_context:
                            with torch.autocast(
                                device_type="cuda", dtype=torch.bfloat16, enabled=mixed_precision,
                            ):
                                loss, values = batched_position_loss(
                                    model, prepared, cfg, device, pixel_vae, pixel_perceptual,
                                )
                            (loss / accumulation).backward()
                            values["target_kv_reuse_steps"] = loss.new_tensor(target_kv_reuse_steps).detach()
                            values["target_kv_reuse_index"] = loss.new_tensor(reuse_index + 1).detach()
                            accumulated_metrics.append(values)
                    finally:
                        # The model retains references to the target prefix only
                        # for its current forward; PreparedPositionBatch owns the
                        # reusable tensors for the next stochastic draw.
                        raw_model.clear_target_context()
                    micro_step += 1
                    if micro_step % accumulation:
                        continue
                    grad_norm = torch.nn.utils.clip_grad_norm_(trainable, float(cfg["max_grad_norm"]))
                    optimizer.step()
                    if scheduler is not None:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    optimizer_step += 1
                    metric_keys = tuple(accumulated_metrics[0])
                    metric_values = torch.stack([
                        torch.stack([item[key] for item in accumulated_metrics]).mean()
                        for key in metric_keys
                    ])
                    if world > 1:
                        dist.all_reduce(metric_values, op=dist.ReduceOp.SUM)
                        metric_values.div_(world)
                    if rank == 0:
                        averaged = {
                            key: float(value) for key, value in zip(metric_keys, metric_values.detach().cpu().tolist())
                        }
                        averaged.update({
                            "step": optimizer_step,
                            "grad_norm": float(grad_norm),
                            "lr": float(optimizer.param_groups[0]["lr"]),
                            "seconds": time.monotonic() - optimizer_started,
                            "positions_by_sample": positions_by_sample,
                            "samples": [path.name for path in paths],
                        })
                        with metrics_path.open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(averaged, ensure_ascii=False) + "\n")
                        print(
                            f"step={optimizer_step}/{int(cfg['max_steps'])} "
                            f"loss={averaged['loss']:.6f} "
                            f"flow_loss={averaged['flow_loss']:.6f} "
                            f"delta_loss={averaged['delta_loss']:.6f} "
                            f"pixel_l2={averaged['pixel_l2_loss']:.6f} "
                            f"pixel_lpips={averaged['pixel_lpips_loss']:.6f} "
                            f"rmse={averaged['rmse']:.6f} "
                            f"reuse={int(averaged['target_kv_reuse_index'])}/"
                            f"{int(averaged['target_kv_reuse_steps'])} "
                            f"lr={averaged['lr']:.3e} "
                            f"seconds={averaged['seconds']:.2f}",
                            flush=True,
                        )
                        if optimizer_step % int(cfg["log_every"]) == 0:
                            print(json.dumps(averaged, ensure_ascii=False), flush=True)
                        if optimizer_step % int(cfg["save_every"]) == 0:
                            checkpoint_path = output / f"draft_step_{optimizer_step:07d}.pt"
                            torch.save({
                                "format": "self_forcing_v9_draft_checkpoint_v1",
                                "step": optimizer_step,
                                "config": cfg,
                                # The adapter remains compact, but its exact raw 1.3B
                                # dependency is explicit for later LoRA merging.
                                "draft_base": configured_draft_base_info(cfg),
                                "trainable": trainable_state(raw_model),
                                "optimizer": optimizer.state_dict(),
                                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                            }, checkpoint_path)
                    accumulated_metrics.clear()
                    optimizer_started = time.monotonic()
            finally:
                raw_model.clear_target_context()
                del prepared
            trajectory_index += 1
            reuse_start = 0
            del samples
    finally:
        if loader is not None:
            loader.shutdown(wait=True, cancel_futures=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

"""Cheap H3 CPU-offload budget check: read safetensors headers, never tensors.

This checks replicated resident weights, not GPU activations or a guaranteed
startup peak. It rejects clearly impossible launches; passing is not an OOM
guarantee. No torch/CUDA import is allowed in the parent launcher.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import struct

from resource_diagnostics import memory_snapshot

GIB = 2**30
REPO_ROOT = Path(__file__).resolve().parents[2]
_TEXT_LAYER = re.compile(r"(?:^|\.)language_model\.layers\.(\d+)\.")


def option(arguments: list[str], name: str, default=None):
    for index, value in enumerate(arguments):
        if value == name:
            if index + 1 >= len(arguments):
                raise ValueError(f"missing value for {name}")
            return arguments[index + 1]
        if value.startswith(name + "="):
            return value.split("=", 1)[1]
    return default


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def tensor_bytes(source: Path, *, text_layers: int | None = None) -> int:
    """Stored bytes, or BF16 bytes for retained text-encoder floating tensors."""
    if source.name.endswith(".safetensors.index.json"):
        index = json.loads(source.read_text())
        paths = [source.parent / name for name in dict.fromkeys(index["weight_map"].values())]
    else:
        paths = [source]
    total = 0
    for path in paths:
        with path.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise ValueError(f"invalid safetensors header: {path}")
            size = struct.unpack("<Q", prefix)[0]
            if not 2 <= size <= 16 * 2**20:
                raise ValueError(f"invalid safetensors header size {size}: {path}")
            header = json.loads(handle.read(size))
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            layer = _TEXT_LAYER.search(name)
            if text_layers is not None and layer and int(layer[1]) >= text_layers:
                continue
            if text_layers is not None and (tensor["dtype"].startswith("F") or tensor["dtype"] == "BF16"):
                total += math.prod(tensor["shape"]) * 2
            else:
                start, stop = tensor["data_offsets"]
                total += stop - start
    return total


def available_memory(snapshot: dict) -> tuple[int | None, str]:
    limits = []
    host = snapshot.get("host", {}).get("MemAvailable")
    if host is not None:
        limits.append((max(0, host), "host MemAvailable"))
    for path, group in snapshot.get("cgroups", {}).items():
        limit, current = group.get("limit_bytes"), group.get("current_bytes")
        if limit is not None and current is not None:
            # Already cached checkpoint pages are reclaimable, not another
            # private weight copy. Otherwise the check double-charges file cache.
            cached = min(current, max(0, group.get("reclaimable_file_bytes", 0)))
            limits.append((max(0, limit - current + cached), f"cgroup {path}"))
    return min(limits) if limits else (None, "unavailable")


def active_workers(arguments: list[str], workers: int) -> int:
    # Empty prompt shards return before open_session(), so do not charge them.
    if option(arguments, "--prompt-index") is not None or option(arguments, "--prompt") is not None:
        return min(workers, int(option(arguments, "--num-samples", "1")))
    prompt_file = option(arguments, "--prompts-file")
    if prompt_file:
        prompts = sum(bool(line.strip()) for line in resolve(prompt_file).read_text().splitlines())
        start = int(option(arguments, "--start-prompt", "0"))
        count = max(0, prompts - start)
        requested = int(option(arguments, "--num-prompts", "0"))
        if requested:
            count = min(count, requested)
        samples = int(option(arguments, "--num-samples", "1"))
        return min(workers, count * samples)
    dataset = option(arguments, "--dataset")
    if dataset:
        count = len(list((resolve(dataset) / "samples").glob("p*_s000.pt")))
        requested = int(option(arguments, "--num-samples", "0"))
        return min(workers, min(count, requested) if requested else count)
    return workers


def check_h3_memory(arguments: list[str], workers: int, group_size: int,
                    *, snapshot: dict | None = None) -> dict | None:
    """Run before Popen; retain the user's GPU topology, never change it silently."""
    config_file = option(arguments, "--config")
    if not config_file or os.environ.get("H3_MEMORY_CHECK", "1") == "0":
        return None
    import yaml

    cfg = yaml.safe_load(resolve(config_file).read_text())
    active = active_workers(arguments, workers)
    if not active:
        print("[memory preflight] no assigned work; no H3 weights will be loaded", flush=True)
        return dict(active_workers=0, required_bytes=0)
    root = resolve(os.environ.get("H3_MODELS_DIR") or cfg.get(
        "h3_models_dir", "my/models/h3"))
    model = root / "MiniMax-H3"
    backbone = tensor_bytes(model / "FL2VA/transformer/model.safetensors.index.json")
    text = tensor_bytes(model / "FL2VA/text_encoder/model.safetensors.index.json", text_layers=50)
    # Conservative allowance for other weights, which also exist during loading.
    other_sources = [
        model / "FL2VA/video_vae/source/model.safetensors",
        model / "audio_vae/diffusion_pytorch_model.safetensors",
    ]
    if cfg.get("h3_target_variant", "raven_streaming") != "original":
        other_sources.append(root / "mvp-lab/MiniMax-H3-RAVEN-Streaming-LoRA/minimax_h3_raven_streaming_lora_4nfe_preview.safetensors")
    other = sum(tensor_bytes(path) for path in other_sources)
    shard = min(int(os.environ.get("H3_SHARD_SIZE", cfg.get("h3_shard_size", group_size))), group_size)
    if shard < 1 or group_size % shard:
        raise ValueError(f"H3_SHARD_SIZE={shard} must divide GPUs per worker={group_size}")
    replicas = active * group_size // shard
    weights = replicas * (backbone + text) + active * other
    # Keep headroom for private copies, Python, hidden/pixel buffers and loaders.
    required = math.ceil(weights * 1.15) + (2 * GIB if active else 0)
    available, limiting = available_memory(memory_snapshot() if snapshot is None else snapshot)
    report = dict(active_workers=active, gpus_per_worker=group_size, shard_size=shard,
                  weight_replicas=replicas, weight_bytes=weights, required_bytes=required,
                  available_bytes=available, limiting_source=limiting)
    budget = f"{available / GIB:.1f} GiB ({limiting})" if available is not None else "unknown"
    print(f"[memory preflight] active workers={active}, full-weight replicas={replicas}; "
          f"estimated weights={weights / GIB:.1f} GiB, with headroom={required / GIB:.1f} GiB; "
          f"available={budget}. Passing does not guarantee the loading peak fits.", flush=True)
    if available is not None and required > available:
        raise RuntimeError(
            f"H3 内存预检查失败：预计权重及余量需要 {required / GIB:.1f} GiB，"
            f"实际可用 {available / GIB:.1f} GiB（{limiting}）。尚未启动任何 worker。\n"
            "当前默认每卡独立模型；请减少 GPU_IDS 中的独立生成卡数或增加作业内存。\n"
            "H3_MEMORY_CHECK=0 可跳过估算，但不会解决 OOM。"
        )
    return report

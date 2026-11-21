#!/usr/bin/env python3
"""Merge a v9 LoRA checkpoint into its original 1.3B Self-Forcing draft.

The training checkpoint intentionally contains only trainable tensors.  This
tool recreates the exact base selected by the checkpoint config, loads the
adapter, folds every LoRA update into its corresponding linear weight, and
writes a self-contained *full v9* model checkpoint.

The output is not a vanilla official Self-Forcing checkpoint: v9's target
context K/V and fusion modules are new modules with no counterpart in the
official 1.3B model.  They are therefore included as ordinary full weights in
the exported checkpoint.
"""
from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn.utils import parametrize

from model import LoRALinear, SelfForcingV9Draft, adapter_spec_from_config, draft_layer_stride_from_config
from runtime import (
    configured_draft_base_info,
    load_configured_draft_transformer,
    speculative as impl,
)


ADAPTER_FORMAT = "self_forcing_v9_draft_checkpoint_v1"
MERGED_FORMAT = "self_forcing_v9_draft_merged_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="训练保存的 draft_step_*.pt LoRA checkpoint")
    parser.add_argument(
        "--output", default="",
        help="输出完整 v9 checkpoint；默认在输入文件旁写入 *_merged.pt",
    )
    parser.add_argument(
        "--device", default="cuda",
        help="用于加载并融合 base 的设备（默认 cuda；例如 cuda:0）",
    )
    return parser.parse_args()


def default_output(checkpoint: Path) -> Path:
    return checkpoint.with_name(f"{checkpoint.stem}_merged.pt")


def require_adapter_checkpoint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"LoRA checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != ADAPTER_FORMAT:
        raise ValueError(
            f"{path} is not a v9 LoRA training checkpoint "
            f"(expected format={ADAPTER_FORMAT!r}, got {payload.get('format')!r})"
        )
    if not isinstance(payload.get("config"), dict) or not isinstance(payload.get("trainable"), dict):
        raise ValueError("malformed v9 LoRA checkpoint: config/trainable is missing")
    if adapter_spec_from_config(payload["config"]).get("adapter_type") != "lora":
        raise ValueError("merge_lora.py only accepts adapter_type: lora checkpoints")
    return payload


@torch.no_grad()
def merge_lora_children(module: nn.Module) -> int:
    """Replace all LoRALinear children by their base with W += scale * B @ A."""
    merged = 0
    for name, child in list(module.named_children()):
        if isinstance(child, LoRALinear):
            base = child.base
            update = (child.lora_up.float() @ child.lora_down.float()).mul_(child.scale)
            base.weight.add_(update.to(device=base.weight.device, dtype=base.weight.dtype))
            # Dropout affects training only.  Evaluation of the wrapper is now
            # exactly F.linear(x, merged_weight, bias), so replacing it is safe.
            setattr(module, name, base)
            merged += 1
        else:
            merged += merge_lora_children(child)
    return merged


@torch.no_grad()
def materialize_adaln_deltas(model: SelfForcingV9Draft) -> int:
    """Turn optional parametrized modulation = base + delta into a plain tensor."""
    count = 0
    for block in model.blocks:
        if parametrize.is_parametrized(block, "modulation"):
            parametrize.remove_parametrizations(block, "modulation", leave_parametrized=True)
            count += 1
    return count


def full_v9_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Architecture config for the materialized model.

    Topology fields deliberately remain unchanged: the training loader uses
    the selected base only as a module skeleton before this complete state is
    loaded.  This also keeps raw-pruned and stride-pruned exports resumable.
    """
    result = copy.deepcopy(cfg)
    result["adapter_type"] = "full"
    result["enhanced_lora"] = False
    # The sidecar config is intended for LoRA -> non-LoRA fine-tuning. Keep
    # the established v9 policy: full attention and the new context/fusion
    # weights train, while MLP/interfaces remain frozen.
    result["trainable_scope"] = "attention"
    result["freeze_draft_interfaces"] = True
    return result


def cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().contiguous()
        for name, value in model.state_dict().items()
    }


def atomic_save(payload: dict[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_training_config(cfg: dict[str, Any], output: Path) -> Path:
    """Write the matching full-finetune config beside the merged checkpoint."""
    import yaml

    path = output.with_suffix(".yaml")
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    output = Path(args.output).expanduser().resolve() if args.output else default_output(checkpoint_path)
    if output == checkpoint_path:
        raise ValueError("--output must differ from the input LoRA checkpoint")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("LoRA fusion must run on an available CUDA device to load the Self-Forcing base")

    adapter_payload = require_adapter_checkpoint(checkpoint_path)
    cfg = adapter_payload["config"]
    layers = [int(value) for value in cfg["target_layers"]]
    adapter_spec = adapter_spec_from_config(cfg)
    base_info = adapter_payload.get("draft_base") or configured_draft_base_info(cfg)
    if (not isinstance(base_info, dict) or not isinstance(base_info.get("kind"), str)
            or not isinstance(base_info.get("path"), str)):
        raise ValueError("malformed draft_base metadata in adapter checkpoint")
    print(f"adapter checkpoint: {checkpoint_path}", flush=True)
    print(f"base model: {base_info['kind']} -> {base_info['path']}", flush=True)
    print(f"output: {output}", flush=True)

    runtime = impl.import_runtime()
    transformer = load_configured_draft_transformer(runtime, cfg, device)
    model = SelfForcingV9Draft(
        transformer, int(cfg["target_dim"]), layers,
        draft_layer_stride=draft_layer_stride_from_config(cfg),
        adapter_spec=adapter_spec,
    ).to(device)
    model.configure_trainable(str(cfg.get("trainable_scope", "attention")))
    missing, unexpected = model.load_state_dict(adapter_payload["trainable"], strict=False)
    trainable_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    bad_missing = [name for name in missing if name in trainable_names]
    if bad_missing or unexpected:
        raise RuntimeError(f"adapter mismatch: missing={bad_missing}, unexpected={unexpected}")

    # Merge before moving tensors to CPU.  This avoids a second full 1.3B
    # copy on host memory and preserves the loaded base's bfloat16 weights.
    merged_linears = merge_lora_children(model)
    merged_modulations = materialize_adaln_deltas(model)
    leftovers = [name for name, module in model.named_modules() if isinstance(module, LoRALinear)]
    if leftovers:
        raise RuntimeError(f"internal error: unmerged LoRA modules remain: {leftovers[:5]}")
    model.eval().requires_grad_(False)

    payload = {
        "format": MERGED_FORMAT,
        "source_adapter_checkpoint": str(checkpoint_path),
        "source_adapter_step": int(adapter_payload.get("step", -1)),
        "source_base": base_info,
        "config": full_v9_config(cfg),
        # Needed to rebuild a non-uniform raw-pruned topology without loading
        # its former base checkpoint.  For ordinary 30-layer draft this is
        # simply [0, ..., 29].
        "draft_topology": {
            "original_draft_num_layers": int(model.original_draft_num_layers),
            "kept_block_indices": [int(index) for index in model.draft_block_indices],
        },
        "model": cpu_state_dict(model),
    }
    atomic_save(payload, output)
    config_path = write_training_config(payload["config"], output)
    print(
        f"merged {merged_linears} LoRA linears and {merged_modulations} AdaLN deltas; "
        f"wrote full v9 state ({len(payload['model'])} tensors) and training config: {config_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()

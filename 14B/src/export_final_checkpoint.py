#!/usr/bin/env python3
"""Materialize a full v9 final draft from a full or LoRA training checkpoint.

This is intentionally a one-time export step.  It loads the raw draft selected
by the training checkpoint only to fill frozen parameters, then writes one
self-contained draft model with no optimizer, scheduler, or 14B target state.
"""
from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

from final_checkpoint import FINAL_FORMAT
from merge_lora import materialize_adaln_deltas, merge_lora_children
from model import LoRALinear, SelfForcingV9Draft, adapter_spec_from_config, draft_layer_stride_from_config
from runtime import configured_draft_base_info, load_configured_draft_transformer, speculative as impl


TRAINING_FORMAT = "self_forcing_v9_draft_checkpoint_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="训练完成的 draft_step_*.pt")
    parser.add_argument("--output", default="", help="完整最终 draft checkpoint 路径")
    parser.add_argument("--device", default="cuda", help="导出时加载原始 draft 的 CUDA 设备")
    return parser.parse_args()


def default_output(path: Path) -> Path:
    return path.with_name(f"{path.stem}_final.pt")


def load_training_checkpoint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"training checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != TRAINING_FORMAT:
        raise ValueError(
            f"{path} is not a regular v9 training checkpoint "
            f"(expected {TRAINING_FORMAT!r}, got {payload.get('format')!r})"
        )
    if not isinstance(payload.get("config"), dict) or not isinstance(payload.get("trainable"), dict):
        raise ValueError("malformed training checkpoint: config/trainable is missing")
    adapter_type = adapter_spec_from_config(payload["config"]).get("adapter_type")
    if adapter_type not in {"full", "lora"}:
        raise ValueError(
            f"unsupported v9 adapter_type in training checkpoint: {adapter_type!r}"
        )
    return payload


def cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu().contiguous() for name, value in model.state_dict().items()}


def atomic_save(payload: dict[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_final_inference_config(cfg: dict[str, Any], output: Path) -> Path:
    """Write the matching base-free config beside a self-contained export."""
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


def final_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Keep inference settings but remove the no-longer-needed base path."""
    result = copy.deepcopy(cfg)
    result.pop("draft_pruned_checkpoint", None)
    result["adapter_type"] = "full"
    # A materialized final model has ordinary Linear modules and plain AdaLN
    # tensors. These values make its saved architecture explicit and prevent
    # a later consumer from attempting to install LoRA wrappers.
    result["enhanced_lora"] = False
    result["trainable_scope"] = "attention"
    return result


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    output = Path(args.output).expanduser().resolve() if args.output else default_output(checkpoint_path)
    if output == checkpoint_path:
        raise ValueError("--output must differ from --checkpoint")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("final export requires an available CUDA device to materialize the source draft")

    training = load_training_checkpoint(checkpoint_path)
    cfg = training["config"]
    layers = [int(value) for value in cfg["target_layers"]]
    adapter_spec = adapter_spec_from_config(cfg)
    print(f"training checkpoint: {checkpoint_path}", flush=True)
    print(f"source draft used only for export: {configured_draft_base_info(cfg)['path']}", flush=True)
    print(f"final output: {output}", flush=True)

    runtime = impl.import_runtime()
    transformer = load_configured_draft_transformer(runtime, cfg, device)
    model = SelfForcingV9Draft(
        transformer, int(cfg["target_dim"]), layers,
        draft_layer_stride=draft_layer_stride_from_config(cfg),
        adapter_spec=adapter_spec,
    ).to(device)
    model.configure_trainable(
        str(cfg.get("trainable_scope", "attention")),
        bool(cfg.get("freeze_draft_interfaces", True)),
    )
    missing, unexpected = model.load_state_dict(training["trainable"], strict=False)
    trainable_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    missing_trainable = [name for name in missing if name in trainable_names]
    if missing_trainable or unexpected:
        raise RuntimeError(f"training checkpoint mismatch: missing={missing_trainable}, unexpected={unexpected}")

    merged_linears = 0
    merged_modulations = 0
    if adapter_spec["adapter_type"] == "lora":
        # LoRA state is loaded into the exact training wrappers first. Fold
        # every Q/K/V/O, target-context K/V, and optional enhanced MLP adapter
        # into its own frozen base before serializing the final model.
        merged_linears = merge_lora_children(model)
        merged_modulations = materialize_adaln_deltas(model)
        leftovers = [name for name, module in model.named_modules() if isinstance(module, LoRALinear)]
        if leftovers:
            raise RuntimeError(f"internal error: unmerged LoRA modules remain: {leftovers[:5]}")

    model.eval().requires_grad_(False)
    exported_config = final_config(cfg)
    payload = {
        "format": FINAL_FORMAT,
        "source_training_checkpoint": str(checkpoint_path),
        "source_training_step": int(training.get("step", -1)),
        "config": exported_config,
        "draft_topology": {
            "num_blocks": len(model.blocks),
            "trained_draft_block_indices": [int(index) for index in model.draft_block_indices],
        },
        # Complete v9 draft only: no target model, optimizer, or scheduler.
        "model": cpu_state_dict(model),
    }
    atomic_save(payload, output)
    config_path = write_final_inference_config(exported_config, output)
    print(
        f"wrote self-contained final draft: {len(payload['model'])} tensors; "
        f"merged_lora_linears={merged_linears}; merged_adaln_deltas={merged_modulations}; "
        f"no optimizer/scheduler/14B target; matching inference config: {config_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()

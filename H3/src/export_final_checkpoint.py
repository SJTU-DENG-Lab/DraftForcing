#!/usr/bin/env python3
"""Fold a flow-matching draft checkpoint into one self-contained Wan draft."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import torch
import yaml

from h3_common import atomic_text, atomic_torch_save
from draft import FINAL_FORMAT, TRAINING_FORMAT, build_draft, canonicalize_draft
from wan_runtime import prepare_process


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def final_config(cfg: dict) -> dict:
    exported = copy.deepcopy(cfg)
    exported.pop("draft_pruned_checkpoint", None)
    exported["adapter_type"] = "full"
    exported["enhanced_lora"] = False
    exported["trainable_scope"] = "attention"
    return exported


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("export needs a CUDA device so the raw Wan draft can be materialized")
    source = Path(args.checkpoint).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    if output == source:
        raise ValueError("--output must differ from --checkpoint")
    payload = torch.load(source, map_location="cpu", weights_only=False)
    if payload.get("format") != TRAINING_FORMAT:
        raise ValueError(f"{source} is not a {TRAINING_FORMAT} checkpoint")
    if not isinstance(payload.get("mapper"), dict):
        raise ValueError(f"{source} has no embedded mapper to export with the draft")
    cfg = payload["config"]
    impl = prepare_process()
    runtime = impl.import_runtime()
    model = build_draft(runtime, cfg, device)
    model.configure_trainable(str(cfg.get("trainable_scope", "attention")), bool(cfg.get("freeze_draft_interfaces", True)))
    missing, unexpected = model.load_state_dict(payload["trainable"], strict=False)
    trainable_names = {name for name, parameter in model.inner.named_parameters() if parameter.requires_grad}
    bad = [name for name in missing if name in trainable_names]
    if bad or unexpected:
        raise RuntimeError(f"training checkpoint mismatch: missing={bad}, unexpected={unexpected}")
    from merge_lora import materialize_adaln_deltas, merge_lora_children
    from model import LoRALinear

    merged = 0
    if str(cfg.get("adapter_type", "lora")) == "lora":
        merged = merge_lora_children(model.inner)
        materialize_adaln_deltas(model.inner)
        leftovers = [name for name, module in model.inner.named_modules() if isinstance(module, LoRALinear)]
        if leftovers:
            raise RuntimeError(f"unmerged LoRA modules remain: {leftovers[:5]}")
    canonicalize_draft(model, cfg)
    exported = final_config(cfg)
    from model_identity import file_sha256
    from draft import _import_v9
    base_info = payload.get("draft_base") or _import_v9()[3](cfg)
    atomic_torch_save({
        "format": FINAL_FORMAT,
        "source_training_checkpoint": str(source),
        "source_training_sha256": file_sha256(source),
        "source_draft_base_sha256": file_sha256(base_info["path"]),
        "draft_base": base_info,
        "source_training_step": int(payload.get("step", -1)),
        "config": exported,
        "draft_topology": {"num_blocks": len(model.blocks),
                           "block_indices": list(model.inner.draft_block_indices)},
        "merged_lora_linears": int(merged),
        "mapper_frozen": payload.get("mapper_frozen", False),
        "mapper_source": copy.deepcopy(payload.get("mapper_source")),
        "mapper": {name: value.detach().cpu().contiguous() for name, value in payload["mapper"].items()},
        "model": {name: value.detach().cpu().contiguous() for name, value in model.state_dict().items()},
    }, output)
    sidecar = output.with_suffix(".yaml")
    atomic_text(sidecar, yaml.safe_dump(exported, allow_unicode=True, sort_keys=False))
    print(f"final draft: {output}", flush=True)
    print(f"inference config: {sidecar}", flush=True)
    return


if __name__ == "__main__":
    main()

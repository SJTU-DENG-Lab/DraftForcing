"""Self-contained final-checkpoint support for v9 drafts.

The regular training checkpoints intentionally save only trainable tensors.
``export_final_checkpoint.py`` materializes one of them against its original
raw draft once, then writes this format.  Loading this format for inference
does *not* read either ``draft_pruned_checkpoint`` or the official
Self-Forcing 1.3B checkpoint: all draft parameters, including the frozen
interfaces, are in ``model``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from model import SelfForcingV9Draft, adapter_spec_from_config
from runtime import speculative as impl
from utils.scheduler import FlowMatchScheduler
from wan.modules.causal_model import CausalWanModel
from wan.modules.model import rope_params


FINAL_FORMAT = "self_forcing_v9_draft_final_v1"


def load_final_payload(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"final v9 draft checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != FINAL_FORMAT:
        raise ValueError(
            f"{path} is not a self-contained v9 final checkpoint "
            f"(expected {FINAL_FORMAT!r}, got {payload.get('format')!r})"
        )
    if not isinstance(payload.get("config"), dict) or not isinstance(payload.get("model"), dict):
        raise ValueError("malformed final v9 checkpoint: config/model is missing")
    if adapter_spec_from_config(payload["config"]).get("adapter_type") != "full":
        raise ValueError("a final v9 checkpoint must have adapter_type: full")
    topology = payload.get("draft_topology")
    if not isinstance(topology, dict):
        raise ValueError("malformed final v9 checkpoint: draft_topology is missing")
    count = topology.get("num_blocks")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("malformed final v9 checkpoint: draft_topology.num_blocks is invalid")
    return payload


def is_final_payload(payload: dict[str, Any]) -> bool:
    return payload.get("format") == FINAL_FORMAT


def validate_inference_config(cfg: dict[str, Any], saved_cfg: dict[str, Any]) -> list[int]:
    """Validate only architecture fields relevant to inference.

    In particular, this deliberately ignores ``draft_pruned_checkpoint``.
    The final checkpoint owns every draft tensor and its saved topology.  The
    caller may therefore use the original LoRA training config: its
    ``adapter_type`` and every LoRA/base-path field are irrelevant once the
    final state is loaded.  Target-layer selection still must match because
    the online 14B capture supplies those tensors to the saved v9 fusion.
    """
    layers = [int(value) for value in cfg["target_layers"]]
    saved_layers = [int(value) for value in saved_cfg.get("target_layers", layers)]
    if saved_layers != layers or int(saved_cfg.get("target_dim", cfg["target_dim"])) != int(cfg["target_dim"]):
        raise ValueError("final checkpoint target-context configuration does not match inference config")
    return layers


def _meta_draft_wrapper(runtime: dict[str, Any], *, num_blocks: int, cfg: dict[str, Any]) -> nn.Module:
    """Build only a meta-device module skeleton; never load draft weights.

    ``WanDiffusionWrapper(..., meta_init=True)`` still routes through
    ``from_pretrained``.  Constructing from config directly is important here:
    it reads only the tiny architecture JSON and cannot accidentally stream an
    official Wan or Self-Forcing parameter file before final-state loading.
    """
    model_dir = impl.MODEL_DIR / impl.DRAFT_MODEL_NAME
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"missing Wan draft architecture config: {model_dir / 'config.json'}")
    model_cfg = dict(CausalWanModel.load_config(str(model_dir)))
    model_cfg["local_attn_size"] = int(impl.LOCAL_ATTN_SIZE)
    model_cfg["sink_size"] = 0
    with torch.device("meta"):
        backbone = CausalWanModel.from_config(model_cfg)
    # ``freqs`` is deliberately a plain runtime tensor in CausalWanModel, not
    # a registered buffer.  It is consequently absent from every state_dict.
    # Recreate the exact official deterministic RoPE table on CPU; all actual
    # learned draft tensors are still supplied by the final checkpoint.
    head_dim = int(backbone.dim) // int(backbone.num_heads)
    backbone.freqs = torch.cat([
        rope_params(1024, head_dim - 4 * (head_dim // 6)),
        rope_params(1024, 2 * (head_dim // 6)),
        rope_params(1024, 2 * (head_dim // 6)),
    ], dim=1)

    # Build the wrapper's non-parameter runtime state without invoking its
    # constructor, whose normal path calls CausalWanModel.from_pretrained.
    wrapper_type = runtime["WanDiffusionWrapper"]
    wrapper = wrapper_type.__new__(wrapper_type)
    nn.Module.__init__(wrapper)
    wrapper.model = backbone
    wrapper.model.eval()
    wrapper.uniform_timestep = False
    wrapper.scheduler = FlowMatchScheduler(
        shift=float(cfg.get("timestep_shift", impl.TIMESTEP_SHIFT)),
        sigma_min=0.0, extra_one_step=True,
    )
    wrapper.scheduler.set_timesteps(1000, training=True)
    wrapper.seq_len = 32760
    wrapper.post_init()
    all_blocks = list(wrapper.model.blocks)
    if num_blocks > len(all_blocks):
        raise ValueError(
            f"final checkpoint expects {num_blocks} draft blocks, but the installed Wan architecture has "
            f"only {len(all_blocks)}"
        )
    # Block identities no longer matter after strict full-state loading.  The
    # saved state is ordered [0..num_blocks), exactly as a raw-pruned v9
    # wrapper was ordered during training.
    wrapper.model.blocks = nn.ModuleList(all_blocks[:num_blocks])
    wrapper.model.num_layers = num_blocks
    return wrapper


def load_final_draft(
    runtime: dict[str, Any], payload: dict[str, Any], cfg: dict[str, Any], device: torch.device,
) -> SelfForcingV9Draft:
    """Construct and strictly load a final draft without any base draft file."""
    saved_cfg = payload["config"]
    layers = validate_inference_config(cfg, saved_cfg)
    num_blocks = int(payload["draft_topology"]["num_blocks"])
    wrapper = _meta_draft_wrapper(runtime, num_blocks=num_blocks, cfg=saved_cfg)
    model = SelfForcingV9Draft(
        wrapper, int(saved_cfg["target_dim"]), layers,
        # ``wrapper`` already has exactly the retained count.  Do not apply a
        # config stride a second time.
        draft_layer_stride=1,
        adapter_spec={"adapter_type": "full"},
    )
    try:
        missing, unexpected = model.load_state_dict(payload["model"], strict=True, assign=True)
    except TypeError:
        # ``assign`` is available in supported PyTorch versions.  Keep this
        # fallback for older installations while preserving strict loading.
        model.to_empty(device="cpu")
        missing, unexpected = model.load_state_dict(payload["model"], strict=True)
    if missing or unexpected:
        raise RuntimeError(f"final checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    model.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    print(
        f"Loaded self-contained final v9 draft: {num_blocks} blocks; "
        "no raw/official Self-Forcing draft checkpoint was read.",
        flush=True,
    )
    return model

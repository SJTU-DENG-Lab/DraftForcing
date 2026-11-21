"""Wan text, VAE, mapper, and scorer loading. This module does not import Raven."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from h3_common import REPO_ROOT, ensure_python_path, ensure_wan_symlink, resolve_path
from latent_mapper import LatentMapper, validate_mapper_format
from scorer import ANCHOR_ARCHITECTURE, SCORER_CHECKPOINT_FORMAT, BlockScorer, EmpiricalCDF


def prepare_process() -> Any:
    """Make Wan's relative ``wan_models`` path resolve, then return the speculative runtime module."""
    import sys

    ensure_python_path()
    ensure_wan_symlink()
    os.chdir(REPO_ROOT)
    # Raven/open_session may have cached a different ``inference`` module. Drop it
    # so v9 can bind ``runtime.speculative`` to self_forcing_speculative/inference.py.
    for name in list(sys.modules):
        if name == "inference" or name.startswith("inference."):
            del sys.modules[name]
    from draft import _import_v9

    impl = _import_v9()[-1]
    if not hasattr(impl, "import_runtime"):
        raise RuntimeError(
            f"expected v9 speculative runtime, got {getattr(impl, '__file__', type(impl))}"
        )
    return impl


def load_text_encoder(device: torch.device):
    impl = prepare_process()
    runtime = impl.import_runtime()
    encoder = impl.load_official_text_encoder(runtime, device)
    return impl, runtime, encoder


def load_wan_vae(runtime: dict, device: torch.device):
    vae = runtime["WanVAEWrapper"]().eval().to(device)
    vae.requires_grad_(False)
    return vae


def encode_wan_prompt(encoder, prompt: str, device: torch.device) -> torch.Tensor:
    condition = encoder(text_prompts=[prompt])
    embeds = condition["prompt_embeds"]
    if embeds.ndim == 2:
        embeds = embeds.unsqueeze(0)
    if embeds.ndim != 3 or embeds.shape[0] != 1:
        raise RuntimeError(f"unexpected Wan prompt shape {tuple(embeds.shape)}")
    return embeds.to(device=device, dtype=torch.bfloat16)


def encode_wan_video(vae, pixels: torch.Tensor) -> torch.Tensor:
    """Encode uint8 ``[T, 3, H, W]`` with the causal Wan VAE. Returns ``[1, T, C, H, W]``."""
    video = pixels.float().div(127.5).sub(1.0)
    video = video.permute(1, 0, 2, 3).unsqueeze(0).contiguous()
    return vae.encode_to_latent(video.to(device=next(vae.parameters()).device))


def mapper_from_config(cfg: dict[str, Any]) -> torch.nn.Module:
    architecture = cfg.get("mapper_architecture", "v1")
    if architecture == "sol_h3_conv":
        from sol_mapper import SolWanH3Mapper
        return SolWanH3Mapper(cfg)
    if architecture != "v1":
        raise ValueError(f"unsupported mapper architecture: {architecture}")
    return LatentMapper(
        in_channels=int(cfg.get("wan_channels", 16)),
        out_channels=int(cfg.get("target_channels", 24)),
        width=int(cfg.get("mapper_width", 256)),
        blocks=int(cfg.get("mapper_blocks", 4)),
    )


def load_paired_mapper(
    payload: dict[str, Any], device: torch.device, mapper_path: str | Path = "",
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load the mapper stored in a draft checkpoint.

    A separate file may confirm the paired mapper, but its weights
    must exactly match the embedded state. Older checkpoints without an
    embedded mapper still load the explicitly supplied file.
    """
    embedded = payload.get("mapper")
    path = str(mapper_path).strip()
    if isinstance(embedded, dict):
        if path:
            external = torch.load(resolve_path(path), map_location="cpu", weights_only=False)
            validate_mapper_format(external)
            weights = external.get("model")
            if not isinstance(weights, dict) or weights.keys() != embedded.keys():
                raise ValueError("separate mapper state does not match the draft's embedded mapper")
            for name, value in embedded.items():
                other = weights[name]
                if (not isinstance(other, torch.Tensor) or value.shape != other.shape
                        or value.dtype != other.dtype or not torch.equal(value.cpu(), other.cpu())):
                    raise ValueError(f"separate mapper differs from the draft's embedded mapper: {name}")
        cfg = payload.get("config")
        if not isinstance(cfg, dict):
            raise ValueError("draft checkpoint is missing the config for its mapper")
        model = mapper_from_config(cfg).to(device)
        missing, unexpected = model.load_state_dict(embedded, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"embedded mapper mismatch: missing={missing}, unexpected={unexpected}")
        model.eval().requires_grad_(False)
        return model, payload
    if not path:
        raise ValueError(
            "draft checkpoint has no embedded mapper; "
            "pass --mapper only for a legacy checkpoint without an embedded mapper"
        )
    return load_mapper_checkpoint(path, device)


def require_frozen_sol_mapper(payload: dict[str, Any]) -> None:
    """Prevent later training stages from silently using a legacy joint mapper."""
    cfg = payload.get("config", {})
    if (cfg.get("mapper_architecture") != "sol_h3_conv"
            or cfg.get("mapper_frozen") is not True
            or payload.get("mapper_frozen") is not True
            or not isinstance(payload.get("mapper"), dict)):
        raise ValueError(
            "scorer training requires a new 03 checkpoint (or its 05 export) "
            "with the frozen Sol mapper; legacy jointly trained mappers cannot be reused"
        )


def load_mapper_checkpoint(path: str | Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    payload = torch.load(resolve_path(path), map_location="cpu", weights_only=False)
    validate_mapper_format(payload)
    model = mapper_from_config(payload["config"]).to(device)
    missing, unexpected = model.load_state_dict(payload["model"], strict=True)
    if missing or unexpected:
        raise RuntimeError(f"mapper mismatch: missing={missing}, unexpected={unexpected}")
    model.eval().requires_grad_(False)
    return model, payload


def load_scorer_checkpoint(path: str | Path, device: torch.device) -> tuple[BlockScorer, dict[str, Any]]:
    payload = torch.load(resolve_path(path), map_location="cpu", weights_only=False)
    if payload.get("format") != SCORER_CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a {SCORER_CHECKPOINT_FORMAT} checkpoint")
    saved = payload["config"]
    version = payload.get("training_version")
    expected = ANCHOR_ARCHITECTURE if version == ANCHOR_ARCHITECTURE else "v1"
    if (version not in {"v4", ANCHOR_ARCHITECTURE} or saved.get("scorer_architecture", "v1") != expected
            or not isinstance(payload.get("draft_identity"), dict)):
        raise ValueError("scorer must be a matching on-policy checkpoint; retrain with 11_train_scorer.sh")
    if payload.get("score_calibration_frozen") is not True:
        raise ValueError("scorer checkpoint requires a frozen deployment CDF snapshot")
    model = BlockScorer(saved).to(device)
    missing, unexpected = model.load_state_dict(payload["model"], strict=True)
    if missing or unexpected:
        raise RuntimeError(f"scorer mismatch: missing={missing}, unexpected={unexpected}")
    model.score_calibration = EmpiricalCDF.from_state_dict(payload["score_calibration"])
    model.eval().requires_grad_(False)
    return model, payload


def make_draft_pipeline(impl, runtime: dict, model, cfg: dict[str, Any], device: torch.device):
    steps = [int(value) for value in cfg["inference_draft_denoising_steps"]]
    warp = bool(cfg.get("inference_draft_warp_denoising_steps", True))
    pipeline = impl.make_pipeline(runtime, model.transformer, steps, warp, device)
    # The original constructor sets its generator back to three frames.
    pipeline.num_frame_per_block = int(cfg.get("wan_chunk_frames", 5))
    pipeline.generator.model.num_frame_per_block = pipeline.num_frame_per_block
    return pipeline

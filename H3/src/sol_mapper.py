"""Wan/H3 boundary around the unmodified released Sol-H3 Conv3D adapter."""
from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn

from third_party.sol_h3_adapter.model import FactorizedResidualBlock, build_model

SOL_MAPPER_FORMAT = "h3_wan_mapper_sol_v2"
SOL_ARCHITECTURE = "sol_h3_conv"
SOURCE_COMMIT = "144085566a866f9784f3798d4c8d1603f3adbccf"


def checkpoint_blocks(module: nn.Module, block_type: type) -> None:
    from functools import partial
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl, apply_activation_checkpointing, checkpoint_wrapper,
    )
    apply_activation_checkpointing(
        module,
        checkpoint_wrapper_fn=partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
        check_fn=lambda child: isinstance(child, block_type),
    )


def pack_wan_spatial(value: torch.Tensor) -> torch.Tensor:
    """BTCHW -> B(4C)TH/2W/2; the same spatial pixel-unshuffle as Sol."""
    if value.ndim != 5 or value.shape[-2] % 2 or value.shape[-1] % 2:
        raise ValueError("Wan mapper needs BTCHW with even spatial dimensions")
    batch, frames, channels, height, width = value.shape
    packed = F.pixel_unshuffle(value.reshape(batch * frames, channels, height, width), 2)
    return packed.reshape(batch, frames, channels * 4, height // 2, width // 2).permute(0, 2, 1, 3, 4).contiguous()


class SolWanH3Mapper(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.in_channels = int(cfg.get("wan_channels", 16))
        self.out_channels = int(cfg.get("target_channels", 24))
        self.mixed_precision = bool(cfg.get("mapper_mixed_precision", True))
        self.adapter = build_model({
            "model_type": "tiny", "in_channels": self.in_channels * 4,
            "out_channels": self.out_channels, "width": int(cfg.get("mapper_width", 752)),
            "num_blocks": int(cfg.get("mapper_blocks", 22)),
            "expansion": int(cfg.get("mapper_expansion", 2)), "groups": int(cfg.get("mapper_groups", 16)),
        })
        if bool(cfg.get("mapper_gradient_checkpointing", True)):
            checkpoint_blocks(self.adapter, FactorizedResidualBlock)
        self.freeze_affine()

    def forward(self, wan_latent: torch.Tensor) -> torch.Tensor:
        if wan_latent.ndim != 5 or wan_latent.shape[2] != self.in_channels:
            raise ValueError(f"expected [B,T,{self.in_channels},H,W], got {tuple(wan_latent.shape)}")
        packed = pack_wan_spatial(wan_latent.float())
        autocast = (torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.mixed_precision)
                    if packed.is_cuda else nullcontext())
        with autocast:
            mapped = self.adapter(packed)
        return mapped.permute(0, 2, 1, 3, 4)

    def freeze_affine(self) -> None:
        self.adapter.skip.requires_grad_(False)


def latent_objective(prediction: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Published Sol latent stage: MSE + .25 L1 + .10 temporal + .02 spatial."""
    error = prediction.float() - target.float()
    mse, l1 = error.square().mean(), error.abs().mean()
    temporal = error.diff(dim=1).abs().mean()
    spatial = .5 * (error.diff(dim=-2).abs().mean() + error.diff(dim=-1).abs().mean())
    return mse + .25 * l1 + .10 * temporal + .02 * spatial, {
        "mse": mse, "l1": l1, "temporal": temporal, "spatial": spatial,
    }


def decoder_objective(prediction, target, decode) -> tuple[torch.Tensor, dict]:
    """Published native stage: latent MSE + 160 clipped decoded-pixel MSE."""
    mse = F.mse_loss(prediction.float(), target.float())
    with torch.no_grad():
        teacher = decode(target).float().clamp(0, 1)
    pixels = decode(prediction).float().clamp(0, 1)
    if torch.is_grad_enabled() and prediction.requires_grad and not pixels.requires_grad:
        raise RuntimeError("H3 prediction decoder detached the mapper gradient")
    pixel_mse = F.mse_loss(pixels, teacher)
    return mse + 160.0 * pixel_mse, {"mse": mse, "pixel_mse": pixel_mse}


def prepare_h3_decoder(vae: nn.Module, *, activation_checkpointing: bool = True) -> nn.Module:
    """Keep the released H3 decoder math; remove its inference no_grad wrapper."""
    import inspect
    from types import MethodType
    vae.eval().requires_grad_(False)
    raw_decode = inspect.unwrap(type(vae).decode)
    vae.decode = MethodType(raw_decode, vae)
    if activation_checkpointing:
        blocks = getattr(vae.decoder, "transformer_blocks", None)
        if blocks is None or not len(blocks):
            raise ValueError("expected released H3 ViT decoder transformer_blocks")
        checkpoint_blocks(vae.decoder, type(blocks[0]))
    return vae


def decode_h3_float(vae: nn.Module, normalized: torch.Tensor) -> torch.Tensor:
    """BTCHW normalized H3 -> BCTHW RGB, with gradients and native tiling."""
    latent = normalized.permute(0, 2, 1, 3, 4).to(device=next(vae.parameters()).device, dtype=vae.param_dtype)
    latent = latent * vae.latents_std.to(latent).view(1, -1, 1, 1, 1) + vae.latents_mean.to(latent).view(1, -1, 1, 1, 1)
    return vae.processor.revert_tensor(vae.decode_base(latent))

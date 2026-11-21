"""Wan latent to H3 latent for one 5-frame chunk.

Time already matches. Space is halved (Wan stride 8, H3 stride 16) and the
channel count goes from 16 to 24. The skip is a 1x1 lift that copies the 16
Wan channels into the first 16 H3 channels; the residual branch starts at zero.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


MAPPER_FORMAT = "h3_wan_mapper_v1"


def mapper_checkpoint_format(cfg: dict) -> str:
    architecture = cfg.get("mapper_architecture", "v1")
    if architecture == "v1":
        return MAPPER_FORMAT
    if architecture == "sol_h3_conv":
        return "h3_wan_mapper_sol_v2"
    raise ValueError(f"unsupported mapper architecture: {architecture}")


def validate_mapper_format(payload: dict) -> None:
    expected = mapper_checkpoint_format(payload.get("config", {}))
    if payload.get("format") != expected:
        raise ValueError(f"mapper format/config mismatch: {payload.get('format')} != {expected}")


class ResBlock3d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels % 8:
            raise ValueError("mapper width must be divisible by 8")
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        hidden = self.conv1(F.silu(self.norm1(value)))
        hidden = self.conv2(F.silu(self.norm2(hidden)))
        return value + hidden


class LatentMapper(nn.Module):
    """Downsample space, then ``Conv3d -> ResBlocks -> Conv3d`` plus a 1x1 lift."""

    def __init__(self, in_channels: int = 16, out_channels: int = 24, width: int = 256, blocks: int = 4) -> None:
        super().__init__()
        if blocks < 1:
            raise ValueError("mapper blocks must be positive")
        if in_channels > out_channels:
            raise ValueError("the channel lift copies Wan channels into a wider H3 latent")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.in_conv = nn.Conv3d(in_channels, width, kernel_size=3, padding=1)
        self.blocks = nn.Sequential(*(ResBlock3d(width) for _ in range(blocks)))
        self.out_conv = nn.Conv3d(width, out_channels, kernel_size=3, padding=1)
        self.skip = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)
        with torch.no_grad():
            for channel in range(in_channels):
                self.skip.weight[channel, channel, 0, 0, 0] = 1

    def forward(self, wan_latent: torch.Tensor) -> torch.Tensor:
        """Map ``[B, T, 16, H, W]`` onto ``[B, T, 24, H/2, W/2]``."""
        if wan_latent.ndim != 5 or wan_latent.shape[2] != self.in_channels:
            raise ValueError(
                f"Wan latent must be [B, T, {self.in_channels}, H, W], got {tuple(wan_latent.shape)}"
            )
        if wan_latent.shape[-2] % 2 or wan_latent.shape[-1] % 2:
            raise ValueError(f"Wan latent spatial size must be even, got {tuple(wan_latent.shape[-2:])}")
        value = wan_latent.permute(0, 2, 1, 3, 4).float()
        time, height, width = value.shape[2], value.shape[3] // 2, value.shape[4] // 2
        value = F.interpolate(value, size=(time, height, width), mode="trilinear", align_corners=False)
        mapped = self.skip(value) + self.out_conv(self.blocks(self.in_conv(value)))
        return mapped.permute(0, 2, 1, 3, 4)

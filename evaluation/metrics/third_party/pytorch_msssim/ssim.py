# Copyright 2020 by Gongfan Fang, Zhejiang University.
# All rights reserved.
#
# Numerical SSIM implementation vendored from VainF/pytorch-msssim, revision
# b057b072dd869ae3f6b88543786f44d008315f69, under the MIT license in LICENSE.
# MS-SSIM-only functions are intentionally not included.

from __future__ import annotations

import warnings
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor


def _fspecial_gauss_1d(size: int, sigma: float) -> Tensor:
    r"""Create 1-D gauss kernel."""
    coords = torch.arange(size, dtype=torch.float)
    coords -= size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g /= g.sum()
    return g.unsqueeze(0).unsqueeze(0)


def gaussian_filter(input: Tensor, win: Tensor) -> Tensor:
    r"""Blur input with the upstream library's separable 1-D Gaussian kernel."""
    assert all(ws == 1 for ws in win.shape[1:-1]), win.shape
    if len(input.shape) == 4:
        conv = F.conv2d
    elif len(input.shape) == 5:
        conv = F.conv3d
    else:
        raise NotImplementedError(input.shape)

    channels = input.shape[1]
    out = input
    for index, size in enumerate(input.shape[2:]):
        if size >= win.shape[-1]:
            out = conv(out, weight=win.transpose(2 + index, -1), stride=1, padding=0, groups=channels)
        else:
            warnings.warn(
                f"Skipping Gaussian Smoothing at dimension 2+{index} for input: {input.shape} and win size: {win.shape[-1]}"
            )
    return out


def _ssim(
    x: Tensor,
    y: Tensor,
    data_range: float,
    win: Tensor,
    size_average: bool = True,
    K: Union[Tuple[float, float], List[float]] = (0.01, 0.03),
) -> Tuple[Tensor, Tensor]:
    """Calculate SSIM; copied from the upstream pytorch-msssim implementation."""
    del size_average  # The upstream helper always returns per-image values.
    k1, k2 = K
    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2
    win = win.to(x.device, dtype=x.dtype)

    mu1 = gaussian_filter(x, win)
    mu2 = gaussian_filter(y, win)
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    sigma1_sq = gaussian_filter(x * x, win) - mu1_sq
    sigma2_sq = gaussian_filter(y * y, win) - mu2_sq
    sigma12 = gaussian_filter(x * y, win) - mu1_mu2
    cs_map = (2 * sigma12 + c2) / (sigma1_sq + sigma2_sq + c2)
    ssim_map = ((2 * mu1_mu2 + c1) / (mu1_sq + mu2_sq + c1)) * cs_map
    return torch.flatten(ssim_map, 2).mean(-1), torch.flatten(cs_map, 2).mean(-1)


def ssim(
    x: Tensor,
    y: Tensor,
    data_range: float = 255,
    size_average: bool = True,
    win_size: int = 11,
    win_sigma: float = 1.5,
    win: Optional[Tensor] = None,
    K: Union[Tuple[float, float], List[float]] = (0.01, 0.03),
    nonnegative_ssim: bool = False,
) -> Tensor:
    """Upstream VainF SSIM API for 4-D or 5-D image batches."""
    if x.shape != y.shape:
        raise ValueError(f"Input images should have the same dimensions, but got {x.shape} and {y.shape}.")
    for dim in range(len(x.shape) - 1, 1, -1):
        x = x.squeeze(dim=dim)
        y = y.squeeze(dim=dim)
    if len(x.shape) not in (4, 5):
        raise ValueError(f"Input images should be 4-d or 5-d tensors, but got {x.shape}")
    if win is not None:
        win_size = win.shape[-1]
    if win_size % 2 != 1:
        raise ValueError("Window size should be odd.")
    if win is None:
        win = _fspecial_gauss_1d(win_size, win_sigma)
        win = win.repeat([x.shape[1]] + [1] * (len(x.shape) - 1))

    ssim_per_channel, _ = _ssim(x, y, data_range=data_range, win=win, size_average=False, K=K)
    if nonnegative_ssim:
        ssim_per_channel = torch.relu(ssim_per_channel)
    return ssim_per_channel.mean() if size_average else ssim_per_channel.mean(1)


class SSIM(torch.nn.Module):
    """Upstream module API; preserves and reuses the separable Gaussian kernel."""

    def __init__(
        self,
        data_range: float = 255,
        size_average: bool = True,
        win_size: int = 11,
        win_sigma: float = 1.5,
        channel: int = 3,
        spatial_dims: int = 2,
        K: Union[Tuple[float, float], List[float]] = (0.01, 0.03),
        nonnegative_ssim: bool = False,
    ) -> None:
        super().__init__()
        self.win = _fspecial_gauss_1d(win_size, win_sigma).repeat([channel, 1] + [1] * spatial_dims)
        self.size_average = size_average
        self.data_range = data_range
        self.K = K
        self.nonnegative_ssim = nonnegative_ssim

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        return ssim(
            x,
            y,
            data_range=self.data_range,
            size_average=self.size_average,
            win=self.win,
            K=self.K,
            nonnegative_ssim=self.nonnegative_ssim,
        )

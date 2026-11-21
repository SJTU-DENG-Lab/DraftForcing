"""NCTHW helpers and the collectives shared by every H3 rank."""
from __future__ import annotations

import torch
import torch.distributed as dist


def swap_time_channel(latent: torch.Tensor) -> torch.Tensor:
    """Swap time and channel: ``[B, T, C, H, W]`` and ``[B, C, T, H, W]``."""
    if latent.ndim != 5:
        raise ValueError(f"latent must have 5 dims, got {tuple(latent.shape)}")
    return latent.permute(0, 2, 1, 3, 4).contiguous()


def broadcast_tensor(value: torch.Tensor | None, *, src: int = 0, group=None) -> torch.Tensor:
    """Source rank sends one tensor. Other ranks pass None and receive it."""
    if not dist.is_initialized() or dist.get_world_size(group) == 1:
        if value is None:
            raise RuntimeError("broadcast_tensor needs a tensor on a single process")
        return value
    device = _cuda_device()
    if dist.get_rank() == src:
        if value is None:
            raise RuntimeError("source rank must provide the tensor to broadcast")
        payload = value.detach().to(device=device).contiguous()
        if payload.ndim > 6:
            raise ValueError(f"broadcast supports at most 6 dims, got {payload.ndim}")
        meta_list = [payload.ndim, *_pad(payload.shape, 6), _dtype_code(payload.dtype)]
        meta = torch.tensor(meta_list, device=device, dtype=torch.int64)
    else:
        meta = torch.empty(8, device=device, dtype=torch.int64)
    dist.broadcast(meta, src=src, group=group)
    ndim = int(meta[0].item())
    shape = tuple(int(item) for item in meta[1:1 + ndim].tolist())
    dtype = _dtype_from_code(int(meta[7].item()))
    if dist.get_rank() != src:
        payload = torch.empty(shape, device=meta.device, dtype=dtype)
    dist.broadcast(payload, src=src, group=group)
    return payload


def broadcast_flag(value: bool | None, device: torch.device | None = None, *, src: int = 0, group=None) -> bool:
    if not dist.is_initialized() or dist.get_world_size(group) == 1:
        if value is None:
            raise RuntimeError("broadcast_flag needs a value on a single process")
        return bool(value)
    target = device or _cuda_device()
    if dist.get_rank() == src:
        if value is None:
            raise RuntimeError("source rank must provide the flag to broadcast")
        flag = torch.tensor([1 if value else 0], device=target, dtype=torch.int32)
    else:
        flag = torch.empty(1, device=target, dtype=torch.int32)
    dist.broadcast(flag, src=src, group=group)
    return bool(int(flag.item()))


def _pad(shape: torch.Size, width: int) -> list[int]:
    values = [int(item) for item in shape]
    return values + [0] * (width - len(values))


def _cuda_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


_DTYPES = {
    0: torch.float32,
    1: torch.float16,
    2: torch.bfloat16,
    3: torch.int64,
    4: torch.int32,
    5: torch.uint8,
}


def _dtype_code(dtype: torch.dtype) -> int:
    for code, candidate in _DTYPES.items():
        if candidate == dtype:
            return code
    raise TypeError(f"cannot broadcast dtype {dtype}")


def _dtype_from_code(code: int) -> torch.dtype:
    try:
        return _DTYPES[code]
    except KeyError as exc:
        raise TypeError(f"unknown broadcast dtype code {code}") from exc

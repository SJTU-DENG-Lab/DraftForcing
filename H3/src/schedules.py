"""Flow-matching timesteps and the AdamW schedule used by the trainable pieces."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn


def shifted_sigma(
    cfg: dict[str, Any], count: int, device: torch.device, dtype: torch.dtype, frames: int = 5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use the final v9 sampler with the H3 chunk's frame count."""
    if int(frames) < 1:
        raise ValueError("a draft chunk needs at least one frame")
    from v9_reference import training_reference
    return training_reference().shifted_sigma(cfg, count, device, dtype, frames=int(frames))


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def build_adamw(
    model: nn.Module, cfg: dict[str, Any], extras: list[tuple[nn.Module, float]] | None = None,
) -> torch.optim.AdamW:
    """One AdamW. ``extras`` are additional ``(module, lr)`` groups on the same schedule."""
    betas = tuple(float(value) for value in cfg.get("betas", [0.9, 0.95]))
    groups = [{"params": trainable_parameters(model), "lr": float(cfg["lr"])}]
    for extra, lr in extras or []:
        groups.append({"params": trainable_parameters(extra), "lr": float(lr)})
    if not any(group["params"] for group in groups):
        raise RuntimeError("the model has no trainable parameters")
    return torch.optim.AdamW(
        groups, lr=float(cfg["lr"]), betas=betas, weight_decay=float(cfg.get("weight_decay", 0.01)),
    )


def make_scheduler(optimizer: torch.optim.Optimizer, cfg: dict[str, Any]):
    from v9_reference import training_reference
    return training_reference().make_scheduler(optimizer, cfg)


def mapper_scheduler(optimizer, cfg: dict, *, completed_steps: int = 0, state: dict | None = None):
    """Use the mapper horizon, including the first update after an old resume."""
    scheduler = make_scheduler(optimizer, {**cfg, "max_steps": int(cfg["mapper_max_steps"])})
    if scheduler is None:
        return None
    if state is not None:
        scheduler.load_state_dict(state)
    elif completed_steps:
        scheduler.last_epoch = int(completed_steps)
        scheduler._step_count = int(completed_steps) + 1
    # Loading AdamW/LambdaLR restores the old schedule's current LR, while the
    # lambda above has the corrected horizon. Recompute without advancing the
    # update counter so the very next optimizer update uses the corrected LR.
    rates = [base * scale(scheduler.last_epoch)
             for base, scale in zip(scheduler.base_lrs, scheduler.lr_lambdas)]
    for group, rate in zip(optimizer.param_groups, rates):
        group["lr"] = rate
    scheduler._last_lr = rates
    return scheduler

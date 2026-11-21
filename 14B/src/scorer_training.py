"""Shared v9 v4 on-policy distributed mechanics (no backbone imports).

The head uses explicit SUM reductions rather than DDP's gradient average:
different ranks may finish a rollout with different proposal counts. Each
record is divided by the global count, including on otherwise idle ranks.
"""
from __future__ import annotations

import torch
import torch.distributed as dist


def update_cdf(local, calibration, world, device):
    from discrepancy_head import FrozenEmpiricalCDF
    values = local.to(device=device, dtype=torch.float32).flatten()
    if world > 1:
        size = torch.tensor([values.numel()], device=device, dtype=torch.long)
        sizes = [torch.empty_like(size) for _ in range(world)]
        dist.all_gather(sizes, size)
        lengths = [int(value.item()) for value in sizes]
        padded = torch.zeros(max(lengths), device=device, dtype=torch.float32)
        padded[:values.numel()] = values
        gathered = [torch.empty_like(padded) for _ in range(world)]
        dist.all_gather(gathered, padded)
        values = torch.cat([value[:length] for value, length in zip(gathered, lengths)])
    values = values.cpu()
    if calibration is not None:
        values = torch.cat((calibration.sorted_rmse, values))
    return FrozenEmpiricalCDF.from_samples(values)


def global_proposal_count(local_count, world, device):
    count = torch.tensor(float(local_count), device=device)
    if world > 1:
        dist.all_reduce(count)
    return count


def synchronize_head_gradients(head, totals, world):
    """Original v4 gradient SUM, including ranks without local records."""
    if world > 1:
        for parameter in head.parameters():
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
            dist.all_reduce(parameter.grad)
        dist.all_reduce(totals)


def synchronize_head_parameters(head, world):
    if world > 1:
        for parameter in head.parameters():
            dist.broadcast(parameter.data, src=0)

"""Small helpers shared by the DDP training scripts."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from tqdm.auto import tqdm


def seed_everything(seed: int, rank: int) -> None:
    torch.manual_seed(seed + rank)
    torch.cuda.manual_seed(seed + rank)


def wrap(model: nn.Module, world: int, device: torch.device) -> nn.Module:
    if world == 1:
        return model
    return DistributedDataParallel(
        model, device_ids=[device.index], output_device=device.index,
        broadcast_buffers=False, find_unused_parameters=False,
    )


def unwrap(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DistributedDataParallel) else model


def reduce_mean(value: torch.Tensor, world: int) -> torch.Tensor:
    reduced = value.detach().float().clone()
    if world > 1:
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
        reduced = reduced / world
    return reduced


class TrainingProgress:
    """Rank-0 tqdm bar plus v9-style ``metrics.jsonl`` and timed log lines."""

    def __init__(
        self,
        output: Path,
        *,
        tag: str,
        max_steps: int,
        start_step: int,
        log_every: int,
        rank: int,
    ) -> None:
        self.tag = tag
        self.max_steps = int(max_steps)
        self.start_step = int(start_step)
        self.log_every = max(1, int(log_every))
        self.rank = int(rank)
        self.metrics_path = Path(output) / "metrics.jsonl"
        self._started = time.monotonic()
        self._interval_started = self._started
        self._bar = None
        if self.rank == 0:
            Path(output).mkdir(parents=True, exist_ok=True)
            self._bar = tqdm(
                total=self.max_steps,
                initial=self.start_step,
                desc=tag,
                dynamic_ncols=True,
                miniters=1,
            )

    def step(self, step: int, metrics: dict[str, Any], *, lr: float) -> None:
        if self.rank != 0:
            return
        now = time.monotonic()
        seconds = now - self._interval_started
        self._interval_started = now
        elapsed = now - self._started
        done = step + 1
        remaining = max(0, self.max_steps - done)
        completed = max(0, done - self.start_step)
        rate = completed / elapsed if elapsed > 0 else 0.0
        eta = remaining / rate if rate > 0 else 0.0
        record = {
            "step": int(step),
            "lr": float(lr),
            "seconds": float(seconds),
            "elapsed": float(elapsed),
            "eta": float(eta),
            **{key: float(value) for key, value in metrics.items()},
        }
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        if self._bar is not None:
            self._bar.n = min(done, self.max_steps)
            self._bar.refresh()
            self._bar.set_postfix(
                {key: f"{float(value):.4g}" for key, value in metrics.items()},
                refresh=False,
            )
        if step % self.log_every == 0 or done == self.max_steps:
            parts = " ".join(f"{key}={float(value):.6f}" for key, value in metrics.items())
            print(
                f"[{self.tag}] step={step}/{self.max_steps} {parts} "
                f"lr={lr:.3e} seconds={seconds:.2f} elapsed={elapsed:.1f}s eta={eta:.1f}s",
                flush=True,
            )

    def close(self) -> None:
        if self._bar is not None:
            self._bar.close()
            self._bar = None

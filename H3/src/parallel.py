"""Data shards are independent of the ranks collaborating on one H3 clip."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, TypeVar

T = TypeVar("T")


def shard_indices(count: int, rank: int, world: int) -> range:
    if count < 0 or world < 1 or not 0 <= rank < world:
        raise ValueError(f"invalid data shard: count={count}, rank={rank}, world={world}")
    return range(rank, count, world)


def padded_training_shard(items: Sequence[T], rank: int, world: int) -> list[T]:
    """Match DistributedSampler(drop_last=False), including datasets < world."""
    shard_indices(len(items), rank, world)
    if not items:
        raise ValueError("training dataset is empty")
    total = ((len(items) + world - 1) // world) * world
    padded = [items[index % len(items)] for index in range(total)]
    return padded[rank:total:world]


@dataclass(frozen=True)
class WorkerShard:
    rank: int = 0
    world: int = 1

    @classmethod
    def from_env(cls) -> "WorkerShard":
        value = cls(int(os.environ.get("H3_WORKER_RANK", "0")),
                    int(os.environ.get("H3_WORKER_WORLD_SIZE", "1")))
        shard_indices(0, value.rank, value.world)
        return value

    def indices(self, count: int) -> range:
        return shard_indices(count, self.rank, self.world)

    def runtime(self, output: Path) -> Path:
        root = output / "runtime"
        return root if self.world == 1 else root / f"worker_{self.rank:03d}"

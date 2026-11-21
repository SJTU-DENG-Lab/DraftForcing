import os

import torch
import torch.distributed as dist


def setup_distributed() -> tuple[int, int, torch.device]:
    world = int(os.environ.get("WORLD_SIZE", "1")); rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available(): raise RuntimeError("discrepancy-head training requires CUDA")
    visible_count = torch.cuda.device_count()
    if not 0 <= local_rank < visible_count:
        raise RuntimeError(
            f"rank {rank}: LOCAL_RANK={local_rank} is outside the {visible_count} visible CUDA devices; "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}"
        )
    torch.cuda.set_device(local_rank)
    if world > 1: dist.init_process_group("nccl")
    device = torch.device("cuda", local_rank)
    # Printed by every rank before a model allocation.  It makes a bad device
    # mapping immediately visible instead of surfacing later as a collective
    # OOM on physical GPU 0.
    print(
        f"[discrepancy-head] rank={rank}/{world} local_rank={local_rank} "
        f"cuda_device={torch.cuda.current_device()} visible={visible_count} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')} "
        f"name={torch.cuda.get_device_name(device)}",
        flush=True,
    )
    return rank, world, device

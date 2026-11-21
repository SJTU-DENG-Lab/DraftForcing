"""Shared paths, config loading, and atomic checkpoint writes.

Named ``h3_common`` so ``import common`` still resolves to Raven's package
after ``RAVEN_DIR`` is put on ``sys.path``.
"""
from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
import yaml


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
MY_DIR = REPO_ROOT / "my"
V9_DIR = REPO_ROOT / "14B" / "src"
SPEC_DIR = REPO_ROOT / "shared" / "wan"
RUNTIME_DIR = REPO_ROOT / "vendor" / "krea"
H3_ROOT = REPO_ROOT / "H3"
RAVEN_DIR = REPO_ROOT / "vendor" / "raven"
H3_MODEL_DIR = MY_DIR / "models" / "h3"
MODEL_DIR = MY_DIR / "models"


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def load_yaml(path: str | Path, _seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = Path(path).resolve()
    if path in _seen:
        raise ValueError(f"cyclic base_config: {path}")
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"config must be a mapping: {path}")
    base = value.pop("base_config", None)
    merged = {}
    for item in ([] if base is None else base if isinstance(base, list) else [base]):
        merged.update(load_yaml(path.parent / item, (*_seen, path)))
    merged.update(value)
    return merged


def atomic_torch_save(payload: dict[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Every rank writes this config before NCCL starts. A shared temp name
    # gets unlinked by another rank between write and replace.
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(content, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def setup_distributed() -> tuple[int, int, torch.device]:
    """One process per visible GPU, matching the v9 launch scripts."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world < 1 or not 0 <= rank < world:
        raise ValueError(f"invalid distributed rank={rank}, world={world}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(local)
    if world > 1 and not torch.distributed.is_initialized():
        torch.distributed.init_process_group(
            "nccl", timeout=timedelta(minutes=int(os.environ.get("H3_DDP_TIMEOUT_MINUTES", "30"))),
        )
    return rank, world, torch.device("cuda", local)


def sync_ranks(device: torch.device | None = None) -> None:
    """Align ranks on NCCL.

    Raven initializes ``cpu:gloo,cuda:nccl``. ``dist.barrier()`` then prefers
    the CPU backend, and on this multi-homed host those Gloo TCP pairs are
    reset (``Connection closed by peer``) while NCCL is still healthy.
    """
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return
    if torch.distributed.get_world_size() < 2:
        return
    if device is None or device.type != "cuda":
        device = torch.device("cuda", torch.cuda.current_device())
    token = torch.zeros(1, device=device)
    torch.distributed.all_reduce(token)


def finish_distributed() -> None:
    """Release communicators on successful exits; torchrun handles failures."""
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def ensure_wan_symlink() -> None:
    """Point the loader's relative ``wan_models`` path at ``my/models``."""
    link = REPO_ROOT / "wan_models"
    if link.is_symlink():
        if link.resolve() != MODEL_DIR.resolve():
            link.unlink()
            link.symlink_to(MODEL_DIR, target_is_directory=True)
        return
    if link.exists():
        raise FileExistsError(f"{link} is a real directory; refusing to replace it with a symlink")
    link.symlink_to(MODEL_DIR, target_is_directory=True)


def ensure_python_path() -> None:
    import sys

    # Insert in reverse priority order. The repository also has a model/
    # package; v9's model.py must resolve before that unrelated package.
    for path in reversed((HERE, V9_DIR, RUNTIME_DIR, REPO_ROOT)):
        text = str(path)
        if text in sys.path:
            sys.path.remove(text)
        sys.path.insert(0, text)
    ensure_runtime_utils()


def ensure_runtime_utils() -> None:
    """Share Raven and Wan's disjoint utils submodules without replacing caches."""
    import importlib.util
    import sys
    package = sys.modules.get("utils")
    raven_utils = RAVEN_DIR / "utils"
    if package is None:
        spec = importlib.util.spec_from_file_location(
            "utils", raven_utils / "__init__.py", submodule_search_locations=[str(raven_utils)],
        )
        package = importlib.util.module_from_spec(spec)
        sys.modules["utils"] = package
        spec.loader.exec_module(package)
    if not hasattr(package, "__path__"):
        raise ImportError("a non-package utils module shadows Raven/Wan utils")
    for path in (raven_utils, RUNTIME_DIR / "utils"):
        if str(path) not in package.__path__:
            package.__path__.append(str(path))


def ensure_fsdp2_exports() -> None:
    """Raven imports FSDP2 from ``torch.distributed.fsdp``.

    Torch 2.5 still keeps those symbols in ``torch.distributed._composable.fsdp``.
    This host's driver is 535, so the stack stays on the cu121 build.
    """
    import torch.distributed.fsdp as fsdp

    if hasattr(fsdp, "fully_shard") and hasattr(fsdp, "CPUOffloadPolicy"):
        return
    from torch.distributed._composable.fsdp import (
        CPUOffloadPolicy,
        FSDPModule,
        MixedPrecisionPolicy,
        fully_shard,
    )

    fsdp.CPUOffloadPolicy = CPUOffloadPolicy
    fsdp.FSDPModule = FSDPModule
    fsdp.MixedPrecisionPolicy = MixedPrecisionPolicy
    fsdp.fully_shard = fully_shard


def ensure_raven_path() -> None:
    """Put Raven first so ``import common`` loads Raven, not a local module."""
    import sys

    ensure_fsdp2_exports()
    if not RAVEN_DIR.is_dir():
        raise FileNotFoundError(f"Raven source is missing at {RAVEN_DIR}")
    text = str(RAVEN_DIR)
    if text in sys.path:
        sys.path.remove(text)
    sys.path.insert(0, text)
    ensure_runtime_utils()

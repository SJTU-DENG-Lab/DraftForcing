from __future__ import annotations

import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
MY_DIR = REPO_ROOT / "my"
SPEC_DIR = REPO_ROOT / "shared" / "wan"
if str(SPEC_DIR) not in sys.path:
    sys.path.insert(0, str(SPEC_DIR))

# H3 also has inference.py. Import the shared sampler by file, independently
# of caller sys.path and of a cached module named inference.
import importlib.util
_spec_name = "_self_forcing_speculative_inference"
if _spec_name not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_spec_name, SPEC_DIR / "inference.py")
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_spec_name] = _module
    _spec.loader.exec_module(_module)
speculative = sys.modules[_spec_name]

import noise_alignment as _noise_alignment
_noise_alignment.install_on(speculative.ChunkRunner)


def load_yaml(path: str | Path) -> dict:
    import yaml

    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return value


def draft_pruned_checkpoint_from_config(cfg: dict) -> Path | None:
    """Resolve an optional raw TinyFusion-pruned 1.3B base checkpoint."""
    value = str(cfg.get("draft_pruned_checkpoint", "")).strip()
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"draft_pruned_checkpoint not found: {path}")
    return path


def configured_draft_base_info(cfg: dict) -> dict[str, str]:
    """Return the concrete raw 1.3B base selected by a v9 config.

    Saving this alongside new LoRA checkpoints makes their base dependency
    explicit. Older checkpoints remain supported because their config still
    unambiguously selects either the official default or a raw-pruned base.
    """
    pruned = draft_pruned_checkpoint_from_config(cfg)
    if pruned is not None:
        return {"kind": "raw_tinyfusion_pruned", "path": str(pruned.resolve())}
    return {"kind": "official_self_forcing_1p3b", "path": str(speculative.DRAFT_CKPT.resolve())}


def load_configured_draft_transformer(runtime: dict, cfg: dict, device):
    """Load the official raw draft, or a self-contained raw-pruned draft.

    The latter is deliberately selected before v9 replaces self-attention, so
    v9 always installs its fresh fusion/context LoRA on exactly the exported
    raw block topology.
    """
    checkpoint = draft_pruned_checkpoint_from_config(cfg)
    if checkpoint is None:
        return speculative.load_transformer(
            runtime, speculative.DRAFT_CKPT, speculative.DRAFT_MODEL_NAME, False, device,
        )
    raise ValueError("This release uses the official Self-Forcing Wan 1.3B Draft base.")

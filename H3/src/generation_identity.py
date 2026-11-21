"""Match saved videos to the model, policy and inputs that generated them."""
from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path

from media import NATIVE_SAMPLING_VERSION, OUTPUT_DECODE_VERSION, stats_path
from commit_policy import INFERENCE_COMMIT_VERSION


def native_latent_path(root: Path, index: int, sample: int, prompt: str) -> Path:
    """Raven's prompt-key filename, scoped by job to avoid sample collisions."""
    key = hashlib.md5(prompt.encode("utf-8")).hexdigest()[:16]
    return root / f"p{index:05d}_s{sample:02d}" / f"{key}.pt"


def replay_latent_path(root: Path, index: int, sample: int, prompt: str) -> Path:
    path = native_latent_path(root, index, sample, prompt)
    if path.is_file():
        return path
    # Accept the original Raven flat, prompt-key dump for its one sample.
    legacy = root / path.name
    if sample == 0 and legacy.is_file():
        return legacy
    raise FileNotFoundError(f"missing video latent for this prompt/sample: {path}; generate joint with matching inputs first")


def file_revision(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute():
        from h3_common import resolve_path
        path = resolve_path(path)
    path = path.resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def run_identity(cfg: dict, args, *, limit: int | None, threshold: float | None) -> dict:
    """Build once on the group leader, after resolving checkpoint defaults."""
    from h3_common import H3_MODEL_DIR, resolve_path
    from paired_noise import inference_seed_policy

    mode = "target_only" if args.target_only else "paired_h3" if args.paired_target else "speculative"
    speculative = mode == "speculative"
    av_mode = getattr(args, "av_mode", "video_only")
    models = resolve_path(os.environ.get("H3_MODELS_DIR", cfg.get("h3_models_dir", H3_MODEL_DIR))).resolve()
    # File metadata is cheap even for multi-GB weights. Also catch replacement
    # of H3 weights at the same configured model directory.
    model_files = sorted(path for path in models.rglob("*") if path.is_file()
                         and path.suffix in {".safetensors", ".pt", ".bin", ".json", ".yaml"})
    identity = {
        "format": "h3_wan_generation_identity_v1",
        "config": cfg,
        "mode": mode,
        "target_commit": INFERENCE_COMMIT_VERSION,
        "sampling_seed_policy": inference_seed_policy(cfg, cfg.get("sampling_seed_policy")),
        "output_decode": OUTPUT_DECODE_VERSION if mode != "target_only" else "raven_native_decode_v2",
        "save_opening_target": bool(getattr(args, "save_opening_target", False)),
        "max_blocks": limit if speculative else None,
        "scorer_threshold": threshold if speculative else None,
        "scorer_policy": "anchor_gap_rmse_budget_v1" if speculative else None,
        "scorer_rmse_budget": cfg.get("scorer_rmse_budget", 0) if speculative else None,
        "scorer_rmse_budget_mode": cfg.get("scorer_rmse_budget_mode", "next_target") if speculative else None,
        "checkpoint": file_revision(args.checkpoint) if speculative else None,
        "mapper": file_revision(args.mapper) if speculative and args.mapper else None,
        "scorer": file_revision(args.scorer_checkpoint) if speculative and args.scorer_checkpoint else None,
        "h3_models": {"path": str(models), "files": [file_revision(path) for path in model_files]},
        "parallel": {
            "world_size": int(os.environ.get("WORLD_SIZE", "1")),
            "up_size": int(os.environ.get("H3_UP_SIZE", cfg.get("h3_up_size", 1))),
            "shard_size": int(os.environ.get("H3_SHARD_SIZE", cfg.get("h3_shard_size", 1))),
        },
    }
    if mode == "target_only":
        identity.update(target_sampling=NATIVE_SAMPLING_VERSION, av_mode=av_mode,
            video_provider=getattr(args, "video_provider", "target") if av_mode == "av_complete" else None,
            v2a_steps=int(getattr(args, "v2a_steps", 4)) if av_mode == "av_complete" else None,
            native_crf=18,
            latent_dump_dir=str(resolve_path(args.latent_dump_dir).resolve()) if getattr(args, "latent_dump_dir", "") else None)
    return identity


def video_identity(run: dict, *, prompt: str, condition: str, index: int, sample: int,
                   seed: int, naming_mode: str) -> dict:
    # Normalize through JSON so tuples and other YAML sequences compare to the
    # same representation after the generation statistics are read back.
    return json.loads(json.dumps({
        "run": run, "prompt": prompt, "conditioning_prompt": condition,
        "prompt_index": index, "sample_index": sample, "seed": seed,
        "naming_mode": naming_mode,
    }, ensure_ascii=False))


def matches_video(video: Path, identity: dict) -> bool:
    if not video.is_file():
        return False
    try:
        record = json.loads(stats_path(video).read_text(encoding="utf-8"))
        completed = (isinstance(record, dict) and record.get("generation_identity") == identity
                     and record.get("video_revision") == file_revision(video))
        if completed and identity.get("run", {}).get("latent_dump_dir"):
            dump = record.get("latent_dump")
            return isinstance(dump, dict) and dump == file_revision(dump["path"])
        return completed
    except (OSError, ValueError, KeyError):
        # Legacy records, missing metadata and interrupted writes regenerate.
        return False

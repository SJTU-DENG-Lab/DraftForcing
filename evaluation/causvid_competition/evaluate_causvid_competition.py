#!/usr/bin/env python3
"""CausVid main-table scorer: VBench competitions short-video evaluate().

Prompt file path must contain ``short_prompt_list``. Videos are paired to prompts
by sorted ``*.mp4`` path order, so use ``p00000_...`` / ``0001.mp4`` naming.
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("causvid_competition")

# vbench.utils reads this at import time. Point it at the local cache before
# any vbench import; otherwise subject_consistency tries to git-clone DINO.
_CACHE_ROOT = Path(__file__).resolve().parents[2] / "my" / "cache"
_VBENCH_CACHE = _CACHE_ROOT / "vbench_home" / ".cache" / "vbench"
os.environ.setdefault("VBENCH_CACHE_DIR", str(_VBENCH_CACHE))

DIMENSION_MAP = {
    "temporal_quality": [
        "subject_consistency",
        "background_consistency",
        "motion_smoothness",
        "dynamic_degree",
    ],
    "frame_wise_quality": ["aesthetic_quality", "imaging_quality"],
    "text_alignment": ["overall_consistency", "clip_score"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos-dir", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--name", type=str, default="")
    parser.add_argument(
        "--dimension",
        nargs="+",
        default=["temporal_quality", "frame_wise_quality", "text_alignment"],
    )
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def read_prompts(path: Path) -> list[str]:
    if "short_prompt_list" not in str(path):
        raise ValueError(
            "prompt file path must contain 'short_prompt_list' "
            "(CausVid / competitions short branch convention)"
        )
    prompts = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not prompts:
        raise ValueError(f"empty prompt file: {path}")
    return prompts


def list_videos(videos_dir: Path) -> list[Path]:
    videos = sorted(
        path for path in videos_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".mp4", ".gif", ".jpg", ".png"}
    )
    if not videos:
        raise FileNotFoundError(f"no videos in {videos_dir}")
    return videos


def build_full_info(videos: list[Path], prompts: list[str], dimensions: list[str], output: Path, name: str) -> Path:
    if len(videos) != len(prompts):
        raise ValueError(f"video count {len(videos)} != prompt count {len(prompts)}")
    payload = [
        {
            "prompt_en": prompt,
            "dimension": dimensions,
            "video_list": [str(video.resolve())],
        }
        for video, prompt in zip(videos, prompts)
    ]
    path = output / f"{name}_full_info.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _ensure_openai_clip():
    """OpenAI clip needs pkg_resources.packaging; shim it when setuptools is absent."""
    import sys
    import types

    if "pkg_resources" not in sys.modules:
        import packaging.version

        mod = types.ModuleType("pkg_resources")
        mod.packaging = packaging
        sys.modules["pkg_resources"] = mod
    import clip  # noqa: F401
    return clip


def compute_clip_score(json_dir: Path, device: torch.device) -> tuple[float, list[dict[str, Any]]]:
    """Short-path CLIP score matching competitions/clip_score.py."""
    clip = _ensure_openai_clip()
    from vbench.utils import clip_transform, load_dimension_info, read_frames_decord_by_fps

    download_root = Path(os.environ["VBENCH_CACHE_DIR"]) / "clip_model"
    if not (download_root / "ViT-B-32.pt").is_file():
        alt = _CACHE_ROOT / "huggingface" / "hub" / "models--dc-ai--vbench_pretrained_models"
        hits = list(alt.glob("**/clip_model/ViT-B-32.pt"))
        if hits:
            download_root = hits[0].parent
    clip_model, _ = clip.load("ViT-B/32", device=device, download_root=str(download_root))
    logger.info("Initialize CLIP success from %s", download_root)
    _, video_dict = load_dimension_info(str(json_dir), dimension="clip_score", lang="en")
    image_transform = clip_transform(224)
    sims: list[float] = []
    video_results: list[dict[str, Any]] = []
    for info in tqdm(video_dict, desc="clip_score"):
        text = clip.tokenize([info["prompt"]], truncate=True).to(device)
        with torch.no_grad():
            text_feature = F.normalize(clip_model.encode_text(text), dim=-1)
            for video_path in info["video_list"]:
                images = read_frames_decord_by_fps(video_path, num_frames=8, sample="middle")
                images = image_transform(images).to(device)
                image_features = F.normalize(clip_model.encode_image(images), dim=-1, p=2)
                video_sim = float(np.mean((image_features @ text_feature.T).detach().cpu().tolist()))
                sims.append(video_sim)
                video_results.append({"video_path": video_path, "video_results": video_sim})
    return float(np.mean(sims)), video_results


def compute_vbench_dimension(dimension: str, full_info: Path, device: torch.device) -> tuple[Any, Any]:
    from vbench.utils import init_submodules

    # background/aesthetic/overall import OpenAI clip, which imports pkg_resources.
    _ensure_openai_clip()
    if dimension == "clip_score":
        return compute_clip_score(full_info, device)
    submodules = init_submodules([dimension], local=True, read_frame=False)[dimension]
    module = importlib.import_module(f"vbench.{dimension}")
    evaluate_func = getattr(module, f"compute_{dimension}")
    return evaluate_func(str(full_info), device, submodules, imaging_quality_preprocessing_mode="longer")


def weighted_score(key: str, dim_results: dict[str, Any]) -> float:
    if key == "temporal_quality":
        return (
            1.0 * dim_results["subject_consistency"][0]
            + 1.0 * dim_results["background_consistency"][0]
            + 1.0 * dim_results["motion_smoothness"][0]
            + 0.5 * dim_results["dynamic_degree"][0]
        ) / 3.5
    if key == "frame_wise_quality":
        return (
            1.0 * dim_results["aesthetic_quality"][0]
            + 1.0 * dim_results["imaging_quality"][0]
        ) / 2.0
    if key == "text_alignment":
        return (
            1.0 * dim_results["overall_consistency"][0]
            + 1.0 * dim_results["clip_score"][0]
        ) / 2.0
    raise KeyError(key)


def flatten_score(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, (list, tuple)) and value:
        return flatten_score(value[0])
    raise TypeError(f"cannot read score from {type(value)}")


def main() -> None:
    args = parse_args()
    # Must run before any vbench dimension import; OpenAI clip needs pkg_resources.
    _ensure_openai_clip()
    if not torch.cuda.is_available() and str(args.device).startswith("cuda"):
        raise RuntimeError("CUDA required for CausVid competition scoring")
    device = torch.device(args.device if str(args.device) != "cuda" else "cuda:0")
    prompts = read_prompts(args.prompt_file.expanduser().resolve())
    videos_dir = args.videos_dir.expanduser().resolve()
    videos = list_videos(videos_dir)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or f"results_short_{datetime.now().strftime('%Y-%m-%d-%H:%M:%S')}"
    invalid = [dim for dim in args.dimension if dim not in DIMENSION_MAP]
    if invalid:
        raise ValueError(f"unknown dimensions: {invalid}")

    # Same local cache contract as evaluate_vbench.py --vbench-cache.
    os.environ.setdefault("HOME", str(_CACHE_ROOT / "vbench_home"))
    os.environ.setdefault("VBENCH_CACHE_DIR", str(_VBENCH_CACHE))

    results: dict[str, Any] = {}
    summary: dict[str, Any] = {
        "protocol": "causvid_main_table_v1",
        "videos_dir": str(videos_dir),
        "prompt_file": str(args.prompt_file.resolve()),
        "prompt_count": len(prompts),
        "video_count": len(videos),
        "dimensions": {},
    }
    for key in args.dimension:
        subdims = DIMENSION_MAP[key]
        full_info = build_full_info(videos, prompts, subdims, output_dir, f"{name}_{key}")
        dim_results: dict[str, Any] = {}
        for dimension in subdims:
            logger.info("scoring %s / %s", key, dimension)
            raw = compute_vbench_dimension(dimension, full_info, device)
            dim_results[dimension] = raw
        score = weighted_score(key, dim_results)
        results[key] = [score, dim_results]
        summary["dimensions"][key] = {
            "score": score,
            "subdimensions": {name: flatten_score(value) for name, value in dim_results.items()},
        }
        torch.cuda.empty_cache()

    result_path = output_dir / f"{name}_eval_results.json"
    summary_path = output_dir / "summary.json"
    result_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"saved {result_path}")
    print(f"saved {summary_path}")


if __name__ == "__main__":
    main()

"""Shared video writing and generation-stat records."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from commit_policy import INFERENCE_COMMIT_VERSION

STATS_FORMAT = "h3_wan_generation_stats_v1"
OUTPUT_DECODE_VERSION = "raw_selected_latents_v2"
NATIVE_SAMPLING_VERSION = "raven_native_rollout_v2"


def seed_for(base_seed: int, index: int, sample: int) -> int:
    return int(base_seed) + int(index) * 100000 + int(sample)


def video_name(prompt: str, index: int, sample: int, mode: str) -> str:
    if mode == "vbench":
        if "/" in prompt or "\\" in prompt or "\x00" in prompt:
            raise ValueError(f"VBench prompt cannot be a filename: {prompt!r}")
        name = f"{prompt}-{sample}.mp4"
        if len(name.encode("utf-8")) > 250:
            raise ValueError(f"VBench filename is too long: {prompt!r}")
        return name
    slug = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", prompt)
    slug = re.sub(r"\s+", " ", slug).strip().rstrip(".")[:80] or "prompt"
    return f"p{index:05d}_s{sample:02d}__{slug}.mp4"


def save_mp4(pixels, path: Path, fps: int) -> None:
    """Write uint8 ``[frames, 3, height, width]`` with torchvision."""
    import torch
    from torchvision.io import write_video

    video = pixels.detach().cpu()
    if video.dtype != torch.uint8:
        video = video.clamp(0, 255).round().to(torch.uint8)
    if video.ndim != 4 or video.shape[1] != 3:
        raise ValueError(f"pixels must be [T, 3, H, W], got {tuple(video.shape)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_video(str(path), video.permute(0, 2, 3, 1).contiguous(), fps=int(fps))


def save_native_mp4(frames, path: Path, fps: int, *, waveform=None, audio_sample_rate=None) -> None:
    """Use Raven's H.264/AAC writer and CRF=18, exactly as its validation loop."""
    import os
    from common import media as raven_media

    if waveform is not None:
        if audio_sample_rate is None or audio_sample_rate < 1:
            raise ValueError("audio waveform needs a positive sample rate")
        if waveform.shape[-1] / audio_sample_rate <= (frames.shape[2] - 1) / fps:
            raise ValueError("audio is too short; refusing to truncate evaluation video frames")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.mp4")
    try:
        raven_media.save_video(frames, temporary, fps=int(fps), nrow=1, crf=18,
            audio_tensor=waveform, audio_sample_rate=int(audio_sample_rate or 16000),
            normalize=True, value_range=(0, 1))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def first_frame_path(video: Path, directory: str = "first_frames") -> Path:
    return video.parent / directory / f"{video.stem}.png"


def save_first_frame(pixels, video: Path, directory: str = "first_frames") -> Path:
    """Lossless pre-MP4 image: video compression can change identical frames."""
    import os
    import torch
    from PIL import Image

    frame = pixels[0].detach().cpu()
    if frame.dtype != torch.uint8:
        frame = frame.clamp(0, 255).round().to(torch.uint8)
    path = first_frame_path(video, directory)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        Image.fromarray(frame.permute(1, 2, 0).contiguous().numpy()).save(temporary, format="PNG")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def save_json(payload: dict[str, Any], path: Path) -> None:
    from h3_common import atomic_text

    atomic_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def stats_path(video: Path) -> Path:
    return video.parent / "generation_stats" / f"{video.name}.json"


def generation_record(result, *, prompt: str, seed: int, video_name: str, policy: str) -> dict[str, Any]:
    total = len(result.blocks)
    draft = int(result.draft_blocks)
    target = int(result.target_blocks)
    eligible = int(getattr(result, "draftable", 0)) or max(total - 1, 1)
    return {
        "format": STATS_FORMAT,
        "target_commit": INFERENCE_COMMIT_VERSION,
        "video": video_name,
        "prompt": prompt,
        "seed": int(seed),
        "policy": policy,
        "selected_target_blocks": target,
        "selected_draft_blocks": draft,
        "draftable_blocks": eligible,
        "acceptance_rate_including_opening": (draft / total) if total else 0.0,
        "acceptance_rate_excluding_opening": draft / eligible if eligible else 0.0,
        "blocks": [
            {
                "index": int(block.index),
                "source": block.source,
                "accepted": bool(block.accepted),
                "predicted_score": block.predicted_score,
                "rmse": block.rmse,
                "scorer_details": getattr(block, "scorer_details", None),
            }
            for block in result.blocks
        ],
        "seconds": {key: float(value) for key, value in result.seconds.items()},
    }

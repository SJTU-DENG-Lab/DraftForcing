#!/usr/bin/env python3
"""Frame-aligned SSIM, PSNR, and LPIPS between two generated-video directories.

SSIM uses the vendored VainF/pytorch-msssim Gaussian-window implementation.
PSNR is the standard 8-bit peak-signal formula, evaluated per frame on GPU:
10 * log10(255^2 / MSE) over channels and pixels, the same definition as
skimage.metrics.peak_signal_noise_ratio and the official lpips.psnr helper.
LPIPS is the official Zhang et al. package (richzhang/PerceptualSimilarity),
lpips.LPIPS(net="vgg", version="0.1"), in FP32.  RGB frames are scaled with
that package's im2tensor mapping, uint8 / 127.5 - 1, into [-1, 1].

OpenCV decodes BGR.  Frames are swapped to RGB before scoring.  SSIM and PSNR
do not change under a shared channel permutation; LPIPS does, because the
VGG trunk was trained on RGB.

The two directories must use identical prompts, seeds, frame rate, and
intended video length for the comparison to be meaningful.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from third_party.pytorch_msssim import SSIM


# Dynamic-degree batch inference names videos as p000001_s00__<prompt>.mp4
# (v9, 6 digits) or p00000_s00__<prompt>.mp4 (H3, 5 digits). Matching this
# stable prefix permits comparison even if a prompt was sanitized differently
# by two generator versions. Other naming modes fall back to the complete stem.
INDEXED_NAME = re.compile(r"^(p\d{5,6}_s\d{2})(?:__.*)?$")
RESULT_FORMAT = "frame_aligned_video_ssim_psnr_lpips_v1"
DATA_RANGE = 255.0
REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True, help="target-only video directory")
    parser.add_argument("--candidate-dir", type=Path, required=True, help="video directory to compare")
    parser.add_argument("--output-dir", type=Path, required=True, help="directory for JSON results")
    parser.add_argument("--device", default="cuda", help="Torch device; default: cuda")
    parser.add_argument("--batch-size", type=int, default=8, help="decoded frames per SSIM/PSNR batch")
    parser.add_argument(
        "--lpips-batch-size",
        type=int,
        default=4,
        help="decoded frames per official VGG-LPIPS forward; VGG activations are larger than SSIM",
    )
    parser.add_argument("--overwrite", action="store_true", help="recompute videos already present in per_video.json")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size 必须为正整数")
    if args.lpips_batch_size < 1:
        parser.error("--lpips-batch-size 必须为正整数")
    return args


def video_key(path: Path) -> str:
    match = INDEXED_NAME.fullmatch(path.stem)
    return match.group(1) if match else path.stem


def index_videos(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"视频目录不存在: {directory}")
    indexed: dict[str, Path] = {}
    duplicates: dict[str, list[Path]] = {}
    for path in sorted(directory.glob("*.mp4")):
        key = video_key(path)
        if key in indexed:
            duplicates.setdefault(key, [indexed[key]]).append(path)
        else:
            indexed[key] = path
    if duplicates:
        preview = "; ".join(f"{key}: {[item.name for item in paths]}" for key, paths in list(duplicates.items())[:5])
        raise RuntimeError(f"目录中存在无法唯一匹配的视频 key: {preview}")
    return indexed


def read_frame(capture: Any, path: Path) -> np.ndarray | None:
    ok, frame = capture.read()
    if not ok:
        return None
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise RuntimeError(f"无法按三通道读取视频帧: {path}")
    return frame


def rgb_batch_from_bgr_frames(frames: list[np.ndarray]) -> torch.Tensor:
    """Stack OpenCV BGR uint8 frames into an NCHW RGB tensor still in 0..255."""
    batch = np.stack([frame[:, :, ::-1] for frame in frames], axis=0)
    return torch.from_numpy(np.ascontiguousarray(batch)).permute(0, 3, 1, 2)


def peak_signal_noise_ratio(candidate: torch.Tensor, reference: torch.Tensor, data_range: float = DATA_RANGE) -> torch.Tensor:
    """Per-image PSNR on GPU.

    This is the batched form of skimage.metrics.peak_signal_noise_ratio and of
    lpips.psnr: 10 * log10(data_range^2 / MSE), with MSE averaged over every
    channel and pixel.  Identical images return +inf, matching skimage.
    """
    if candidate.shape != reference.shape:
        raise ValueError(f"PSNR inputs must match, got {candidate.shape} and {reference.shape}")
    mse = (candidate - reference).pow(2).flatten(1).mean(1)
    score = torch.full_like(mse, float("inf"))
    valid = mse > 0
    if bool(valid.any()):
        score[valid] = 10.0 * torch.log10((data_range * data_range) / mse[valid])
    return score


def load_official_lpips(device: torch.device) -> torch.nn.Module:
    """Official VGG-LPIPS (Zhang et al.), the same trunk cached by H3/setup.sh models."""
    os.environ.setdefault("TORCH_HOME", str(REPO_ROOT / "my" / "models" / "lpips"))
    torch.hub.set_dir(str(Path(os.environ["TORCH_HOME"]) / "hub"))
    try:
        import lpips
    except ImportError as exc:
        raise RuntimeError(
            "LPIPS 需要官方 lpips 包（richzhang/PerceptualSimilarity）。"
            "请先运行 H3/setup.sh models，或 pip install lpips。"
        ) from exc
    metric = lpips.LPIPS(net="vgg", version="0.1").eval().to(device=device, dtype=torch.float32)
    metric.requires_grad_(False)
    return metric


class OfficialFrameMetrics:
    """SSIM, PSNR, and VGG-LPIPS for one decoded RGB batch."""

    def __init__(self, device: torch.device, lpips_batch_size: int) -> None:
        self.device = device
        self.lpips_batch_size = lpips_batch_size
        self.ssim = SSIM(
            data_range=DATA_RANGE,
            size_average=False,
            win_size=11,
            win_sigma=1.5,
            channel=3,
            K=(0.01, 0.03),
            # False is the upstream default and preserves TensorFlow/skimage
            # comparability rather than clamping genuine negative SSIM values.
            nonnegative_ssim=False,
        ).to(device).eval()
        self.lpips = load_official_lpips(device)

    def __call__(self, references: list[np.ndarray], candidates: list[np.ndarray]) -> tuple[list[float], list[float], list[float]]:
        """Return per-frame SSIM, PSNR, and LPIPS.  Inputs are BGR uint8 frames."""
        reference = rgb_batch_from_bgr_frames(references)
        candidate = rgb_batch_from_bgr_frames(candidates)
        autocast = (
            torch.autocast(device_type=self.device.type, enabled=False)
            if self.device.type in {"cuda", "cpu"}
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), autocast:
            reference = reference.to(device=self.device, dtype=torch.float32, non_blocking=True)
            candidate = candidate.to(device=self.device, dtype=torch.float32, non_blocking=True)
            ssim_scores = self.ssim(candidate, reference)
            psnr_scores = peak_signal_noise_ratio(candidate, reference)
            # Official im2tensor uses factor 255/2 and cent 1: uint8 / 127.5 - 1.
            reference_lpips = reference / 127.5 - 1.0
            candidate_lpips = candidate / 127.5 - 1.0
            lpips_parts = []
            for offset in range(0, reference_lpips.shape[0], self.lpips_batch_size):
                stop = offset + self.lpips_batch_size
                lpips_parts.append(self.lpips(candidate_lpips[offset:stop], reference_lpips[offset:stop]).flatten())
            lpips_scores = torch.cat(lpips_parts)
        return (
            _cpu_floats(ssim_scores),
            _cpu_floats(psnr_scores),
            _cpu_floats(lpips_scores),
        )


def _cpu_floats(values: torch.Tensor) -> list[float]:
    return [float(value) for value in values.detach().float().cpu().reshape(-1).tolist()]


def _frame_summary(prefix: str, scores: list[float]) -> dict[str, Any]:
    values = np.asarray(scores, dtype=np.float64)
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std_over_frames": float(np.std(values)),
        f"{prefix}_min_frame": float(np.min(values)),
        f"{prefix}_max_frame": float(np.max(values)),
        f"frame_{prefix}": scores,
    }


def psnr_summary(scores: list[float]) -> dict[str, Any]:
    """Aggregate per-frame PSNR without letting one exact match dominate.

    Identical frames have MSE 0, so the per-frame PSNR is +inf.  ``np.mean`` of
    a list containing +inf is +inf: one shared frame makes the video mean and
    the dataset summary infinite, even when every other frame is 10–25 dB.
    The reported mean uses only finite frames.  ``psnr_rgb_pooled`` is
    ``10*log10(255^2 / mean MSE)``, and an exact match contributes MSE 0.
    """
    values = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(values)
    if bool(finite.any()):
        finite_values = values[finite]
        mean = float(finite_values.mean())
        std = float(finite_values.std())
        minimum = float(finite_values.min())
        maximum = float(finite_values.max())
    else:
        mean = float("inf")
        std = float("nan")
        minimum = float("inf")
        maximum = float("inf")
    mse = np.zeros(values.shape, dtype=np.float64)
    mse[finite] = (DATA_RANGE ** 2) / np.power(10.0, values[finite] / 10.0)
    mean_mse = float(mse.mean()) if values.size else float("nan")
    pooled = float("inf") if not values.size or mean_mse == 0.0 else float(10.0 * math.log10((DATA_RANGE ** 2) / mean_mse))
    return {
        "psnr_rgb_mean": mean,
        "psnr_rgb_std_over_frames": std,
        "psnr_rgb_min_frame": minimum,
        "psnr_rgb_max_frame": maximum,
        "psnr_identical_frames": int(np.count_nonzero(~finite & (values > 0))),
        "psnr_finite_frames": int(finite.sum()),
        "psnr_rgb_pooled": pooled,
        "frame_psnr_rgb": scores,
    }


def refresh_psnr_aggregates(record: dict[str, Any]) -> None:
    """Rebuild video-level PSNR from saved frames, including resumed results."""
    frames = record.get("frame_psnr_rgb")
    if isinstance(frames, list) and frames:
        record.update(psnr_summary(frames))


def pooled_psnr(records: list[dict[str, Any]]) -> float:
    """Sequence PSNR from the mean MSE of every compared frame."""
    total_mse = 0.0
    total_frames = 0
    for record in records:
        frames = np.asarray(record["frame_psnr_rgb"], dtype=np.float64)
        finite = np.isfinite(frames)
        mse = np.zeros(frames.shape, dtype=np.float64)
        mse[finite] = (DATA_RANGE ** 2) / np.power(10.0, frames[finite] / 10.0)
        total_mse += float(mse.sum())
        total_frames += int(frames.size)
    if total_frames == 0 or total_mse == 0.0:
        return float("inf")
    return float(10.0 * math.log10((DATA_RANGE ** 2) / (total_mse / total_frames)))


def compare_video(
    reference_path: Path,
    candidate_path: Path,
    scorer: OfficialFrameMetrics,
    batch_size: int,
) -> dict[str, Any]:
    cv2 = _import_cv2()
    reference_cap = cv2.VideoCapture(str(reference_path))
    candidate_cap = cv2.VideoCapture(str(candidate_path))
    if not reference_cap.isOpened():
        raise RuntimeError(f"无法打开 target 视频: {reference_path}")
    if not candidate_cap.isOpened():
        raise RuntimeError(f"无法打开待测视频: {candidate_path}")
    try:
        ssim_scores: list[float] = []
        psnr_scores: list[float] = []
        lpips_scores: list[float] = []
        resized_frames = 0
        reference_size: list[int] | None = None
        candidate_size: list[int] | None = None
        pending_references: list[np.ndarray] = []
        pending_candidates: list[np.ndarray] = []
        while True:
            reference = read_frame(reference_cap, reference_path)
            candidate = read_frame(candidate_cap, candidate_path)
            if reference is None or candidate is None:
                break
            if reference_size is None:
                reference_size = [int(reference.shape[1]), int(reference.shape[0])]
                candidate_size = [int(candidate.shape[1]), int(candidate.shape[0])]
            if candidate.shape[:2] != reference.shape[:2]:
                interpolation = cv2.INTER_AREA if candidate.shape[0] > reference.shape[0] else cv2.INTER_LINEAR
                candidate = cv2.resize(candidate, (reference.shape[1], reference.shape[0]), interpolation=interpolation)
                resized_frames += 1
            pending_references.append(reference)
            pending_candidates.append(candidate)
            if len(pending_references) == batch_size:
                _extend_scores(scorer, pending_references, pending_candidates, ssim_scores, psnr_scores, lpips_scores)
                pending_references.clear()
                pending_candidates.clear()

        if pending_references:
            _extend_scores(scorer, pending_references, pending_candidates, ssim_scores, psnr_scores, lpips_scores)

        reference_frames = int(reference_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        candidate_frames = int(candidate_cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not ssim_scores:
            raise RuntimeError("没有可比较的共同视频帧")
        if not (len(ssim_scores) == len(psnr_scores) == len(lpips_scores)):
            raise RuntimeError(
                f"三个指标的帧数不一致: SSIM={len(ssim_scores)} PSNR={len(psnr_scores)} LPIPS={len(lpips_scores)}"
            )
        return {
            "reference_video": reference_path.name,
            "candidate_video": candidate_path.name,
            "reference_frames": reference_frames,
            "candidate_frames": candidate_frames,
            "compared_frames": len(ssim_scores),
            "frame_count_match": reference_frames == candidate_frames,
            "reference_size_wh": reference_size,
            "candidate_size_wh": candidate_size,
            "resized_candidate_frames": resized_frames,
            **_frame_summary("ssim_rgb", ssim_scores),
            **psnr_summary(psnr_scores),
            **_frame_summary("lpips_vgg", lpips_scores),
        }
    finally:
        reference_cap.release()
        candidate_cap.release()


def _extend_scores(
    scorer: OfficialFrameMetrics,
    references: list[np.ndarray],
    candidates: list[np.ndarray],
    ssim_scores: list[float],
    psnr_scores: list[float],
    lpips_scores: list[float],
) -> None:
    ssim_batch, psnr_batch, lpips_batch = scorer(references, candidates)
    ssim_scores.extend(ssim_batch)
    psnr_scores.extend(psnr_batch)
    lpips_scores.extend(lpips_batch)


def _import_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("读取视频需要 opencv-python（cv2）") from exc
    return cv2


def load_completed(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format") != RESULT_FORMAT:
        # A metric-backend change must never turn an otherwise resumable run
        # into an error.  Keep the old results for inspection, then create a
        # fresh current-format result rather than mixing incomparable scores.
        archive = path.with_name(f"{path.stem}.legacy.json")
        suffix = 1
        while archive.exists():
            archive = path.with_name(f"{path.stem}.legacy_{suffix}.json")
            suffix += 1
        os.replace(path, archive)
        print(
            f"已有结果格式 {payload.get('format')!r} 与当前 {RESULT_FORMAT!r} 不同；"
            f"已归档至 {archive}，将按 SSIM + PSNR + LPIPS 重新计算。",
            flush=True,
        )
        return {}
    return {item["key"]: item for item in payload.get("videos", [])}


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _dataset_means(records: list[dict[str, Any]], value_key: str, weight_key: str = "compared_frames") -> tuple[float, float]:
    values = np.asarray([record[value_key] for record in records], dtype=np.float64)
    weights = np.asarray([record[weight_key] for record in records], dtype=np.float64)
    return float(np.mean(values)), float(np.average(values, weights=weights))


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    reference = index_videos(args.reference_dir)
    candidate = index_videos(args.candidate_dir)
    keys = sorted(reference.keys() & candidate.keys())
    if not keys:
        raise RuntimeError("两个目录没有可匹配的 .mp4 视频；动态评测应至少匹配 pNNNNNN_sNN 前缀。")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_video_path = args.output_dir / "per_video.json"
    completed = {} if args.overwrite else load_completed(per_video_path)
    pending = [key for key in keys if key not in completed]
    scorer = None
    if pending:
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda 但当前 PyTorch 未检测到可用 CUDA；不要静默退回 CPU。")
        scorer = OfficialFrameMetrics(device, lpips_batch_size=args.lpips_batch_size)
    start = time.monotonic()
    print(
        "metrics: pytorch-msssim SSIM + PSNR(data_range=255) + "
        f"official lpips.LPIPS(net=vgg, version=0.1) on {device}; "
        f"batch_size={args.batch_size}; lpips_batch_size={args.lpips_batch_size}; "
        f"pending={len(pending)}/{len(keys)}",
        flush=True,
    )
    for index, key in enumerate(keys, start=1):
        if key not in completed:
            print(f"[{index}/{len(keys)}] {key}", flush=True)
            record = {
                "key": key,
                **compare_video(reference[key], candidate[key], scorer=scorer, batch_size=args.batch_size),
            }
            completed[key] = record
            identical = record["psnr_identical_frames"]
            identical_note = f" identical_frames={identical}" if identical else ""
            print(
                f"  SSIM={record['ssim_rgb_mean']:.6f}  "
                f"PSNR={record['psnr_rgb_mean']:.4f}{identical_note}  "
                f"LPIPS={record['lpips_vgg_mean']:.6f}",
                flush=True,
            )
            atomic_json(per_video_path, {"format": RESULT_FORMAT, "videos": [completed[item] for item in sorted(completed)]})

    records = [completed[key] for key in keys]
    for record in records:
        # Resumed videos may still store a mean poisoned by a single +inf frame.
        refresh_psnr_aggregates(record)
    finite_psnr_records = [record for record in records if record.get("psnr_finite_frames", 0) > 0]
    ssim_mean, ssim_weighted = _dataset_means(records, "ssim_rgb_mean")
    # A replayed clean video can be pixel-identical to the baseline. This is a
    # valid comparison: SSIM=1, PSNR=+inf, LPIPS=0, not an evaluation failure.
    psnr_mean, psnr_weighted = (
        _dataset_means(finite_psnr_records, "psnr_rgb_mean", weight_key="psnr_finite_frames")
        if finite_psnr_records else (float("inf"), float("inf"))
    )
    lpips_mean, lpips_weighted = _dataset_means(records, "lpips_vgg_mean")
    atomic_json(per_video_path, {"format": RESULT_FORMAT, "videos": [completed[item] for item in sorted(completed)]})
    summary = {
        "format": RESULT_FORMAT,
        "reference_dir": str(args.reference_dir.resolve()),
        "candidate_dir": str(args.candidate_dir.resolve()),
        "match_key": "pNNNNNN_sNN for indexed names; full filename stem otherwise",
        "matched_videos": len(records),
        "reference_only_videos": sorted(reference.keys() - candidate.keys()),
        "candidate_only_videos": sorted(candidate.keys() - reference.keys()),
        "videos_with_frame_count_mismatch": [record["key"] for record in records if not record["frame_count_match"]],
        "metrics": {
            "ssim": "pytorch-msssim RGB SSIM (Gaussian kernel, sigma=1.5, k1=0.01, k2=0.03, data_range=255)",
            "psnr": "per-frame PSNR, 10*log10(255^2/MSE). Exact matches are +inf in frame_psnr_rgb and are excluded from the mean; psnr_rgb_pooled uses mean MSE",
            "lpips": "official lpips.LPIPS(net='vgg', version='0.1'), FP32, RGB scaled by uint8/127.5-1",
        },
        "metric_backend": {
            "ssim": "VainF/pytorch-msssim@b057b072dd869ae3f6b88543786f44d008315f69",
            "psnr": "skimage.metrics.peak_signal_noise_ratio / lpips.psnr, data_range=255, batched on the eval device",
            "lpips": "richzhang/PerceptualSimilarity lpips.LPIPS(net='vgg', version='0.1')",
        },
        "resize": "candidate is resized to reference resolution when needed",
        "color": "OpenCV BGR frames are converted to RGB before all three metrics",
        "device": str(device),
        "batch_size": args.batch_size,
        "lpips_batch_size": args.lpips_batch_size,
        "mean_of_video_ssim": ssim_mean,
        "frame_weighted_mean_ssim": ssim_weighted,
        "mean_of_video_psnr": psnr_mean,
        "frame_weighted_mean_psnr": psnr_weighted,
        "pooled_psnr": pooled_psnr(records),
        "total_identical_frames": int(sum(record.get("psnr_identical_frames", 0) for record in records)),
        "videos_with_only_identical_frames": [
            record["key"] for record in records if record.get("psnr_finite_frames", 0) == 0
        ],
        "mean_of_video_lpips": lpips_mean,
        "frame_weighted_mean_lpips": lpips_weighted,
        "total_compared_frames": int(sum(record["compared_frames"] for record in records)),
        "elapsed_seconds": time.monotonic() - start,
        "per_video_json": str(per_video_path.resolve()),
    }
    atomic_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"video metric comparison failed: {error}", file=sys.stderr)
        raise

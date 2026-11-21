#!/usr/bin/env python3
"""Single-GPU VBench evaluation wrapper for one model.

All editable settings live in the calling shell script. This file supports:
- custom: arbitrary videos, official six custom-input dimensions
- standard: official prompt suite and all 16 dimensions
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import os
import shutil
import sys
import types
from pathlib import Path
from typing import Any

import torch

CUSTOM_DIMS = [
    "subject_consistency", "background_consistency", "motion_smoothness",
    "dynamic_degree", "aesthetic_quality", "imaging_quality",
]
STANDARD_DIMS = [
    "subject_consistency", "background_consistency", "temporal_flickering",
    "motion_smoothness", "dynamic_degree", "aesthetic_quality", "imaging_quality",
    "object_class", "multiple_objects", "human_action", "color",
    "spatial_relationship", "scene", "temporal_style", "appearance_style",
    "overall_consistency",
]
QUALITY_DIMS = [
    "subject_consistency", "background_consistency", "temporal_flickering",
    "motion_smoothness", "aesthetic_quality", "imaging_quality", "dynamic_degree",
]
SEMANTIC_DIMS = [
    "object_class", "multiple_objects", "human_action", "color",
    "spatial_relationship", "scene", "appearance_style", "temporal_style",
    "overall_consistency",
]
WEIGHTS = {dim: 1.0 for dim in STANDARD_DIMS}
WEIGHTS["dynamic_degree"] = 0.5
BOUNDS = {
    "subject_consistency": (0.1462, 1.0), "background_consistency": (0.2615, 1.0),
    "temporal_flickering": (0.6293, 1.0), "motion_smoothness": (0.706, 0.9975),
    "dynamic_degree": (0.0, 1.0), "aesthetic_quality": (0.0, 1.0),
    "imaging_quality": (0.0, 1.0), "object_class": (0.0, 1.0),
    "multiple_objects": (0.0, 1.0), "human_action": (0.0, 1.0),
    "color": (0.0, 1.0), "spatial_relationship": (0.0, 1.0),
    "scene": (0.0, 0.8222), "appearance_style": (0.0009, 0.2855),
    "temporal_style": (0.0, 0.364), "overall_consistency": (0.0, 0.364),
}


def enable_torch_load_compatibility() -> None:
    """Restore the pre-2.6 default for trusted VBench checkpoints.

    VBench currently has several internal ``torch.load`` calls without an
    explicit ``weights_only`` argument. PyTorch 2.6 changed that default to
    True, which prevents checkpoints such as AMT-S from being loaded.
    """
    if getattr(torch.load, "_vbench_weights_only_compat", False):
        return

    original_torch_load = torch.load

    @functools.wraps(original_torch_load)
    def compatible_torch_load(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("weights_only", False)
        return original_torch_load(*args, **kwargs)

    compatible_torch_load._vbench_weights_only_compat = True  # type: ignore[attr-defined]
    torch.load = compatible_torch_load


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("custom", "standard"), required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--videos-dir", required=True)
    p.add_argument("--prompt-json", default="")
    p.add_argument("--full-info", required=True)
    p.add_argument("--result-dir", required=True)
    p.add_argument("--dimensions", nargs="+", default=[])
    p.add_argument("--vbench-cache", required=True)
    p.add_argument("--custom-dimension-subdirs", action="store_true",
                   help="custom 模式下使用 <videos-dir>/<dimension>/ 与其中的 prompts.json。")
    p.add_argument("--no-summary", action="store_true",
                   help="完成本进程负责的维度后不写 summary.csv；用于多进程 worker。")
    p.add_argument("--summarize-only", action="store_true",
                   help="只从已有 *_eval_results.json 汇总 summary.csv，不初始化 CUDA/VBench。")
    p.add_argument("--skip-completed", action="store_true",
                   help="跳过已有有效正式结果 JSON 的维度；中断后可安全续跑。")
    p.add_argument("--scene-device", choices=("cuda", "cpu"), default="cuda",
                   help="scene 的 Tag2Text 设备；默认 CUDA/PPU，CPU 必须显式指定。")
    p.add_argument("--distributed", action="store_true",
                   help="由 torchrun 启动时启用 VBench 原生分布式分片与聚合。")
    return p.parse_args()


def extract_score(value: Any) -> float | None:
    if isinstance(value, list) and value:
        value = value[0]
    if isinstance(value, dict):
        for key in ("score", "overall", "average"):
            if isinstance(value.get(key), (int, float)):
                value = value[key]
                break
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def aggregate(scores: dict[str, float], dims: list[str]) -> float | None:
    if any(dim not in scores for dim in dims):
        return None
    numerator = 0.0
    denominator = 0.0
    for dim in dims:
        lo, hi = BOUNDS[dim]
        normalized = (scores[dim] - lo) / (hi - lo)
        numerator += normalized * WEIGHTS[dim]
        denominator += WEIGHTS[dim]
    return numerator / denominator


def summarize(result_dir: Path, model_name: str) -> None:
    scores: dict[str, float] = {}
    for path in result_dir.rglob("*_eval_results.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        for dim, value in data.items():
            if dim in STANDARD_DIMS:
                score = extract_score(value)
                if score is not None:
                    scores[dim] = score

    quality = aggregate(scores, QUALITY_DIMS)
    semantic = aggregate(scores, SEMANTIC_DIMS)
    total = None if quality is None or semantic is None else (4.0 * quality + semantic) / 5.0
    row: dict[str, Any] = {"model": model_name}
    row.update({dim: scores.get(dim, "") for dim in STANDARD_DIMS})
    row["quality_normalized"] = "" if quality is None else quality
    row["semantic_normalized"] = "" if semantic is None else semantic
    row["total_normalized"] = "" if total is None else total

    output = result_dir / "summary.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    print(json.dumps(row, indent=2, ensure_ascii=False))
    print(f"汇总结果: {output}")


def has_completed_dimension(result_dir: Path, model_name: str, dimension: str) -> bool:
    """A result is reusable only when its official JSON contains this dimension's score."""
    path = result_dir / dimension / f"{model_name}_eval_results.json"
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return isinstance(data, dict) and extract_score(data.get(dimension)) is not None


def enable_vbench_transformers_compatibility() -> None:
    """Bridge VBench Tag2Text's Transformers 4.15 API assumptions to modern Transformers."""
    try:
        import transformers.modeling_utils as modeling_utils
        from transformers import pytorch_utils
    except Exception:
        return
    for name in (
        "apply_chunking_to_forward",
        "find_pruneable_heads_and_indices",
        "prune_linear_layer",
    ):
        if not hasattr(modeling_utils, name) and hasattr(pytorch_utils, name):
            setattr(modeling_utils, name, getattr(pytorch_utils, name))

    # VBench's bundled BertLMHeadModel inherited generate() implicitly through
    # PreTrainedModel in old Transformers.  Since Transformers 4.50 that is no
    # longer true, so add the explicit mixin only to this legacy VBench class.
    try:
        from transformers.generation import GenerationMixin
        from vbench.third_party.tag2Text.med import BertLMHeadModel
        if not issubclass(BertLMHeadModel, GenerationMixin):
            BertLMHeadModel.__bases__ = (GenerationMixin,) + BertLMHeadModel.__bases__
    except Exception:
        return


def device_for_dimension(dimension: str, primary_device: torch.device, scene_device: str) -> torch.device:
    return torch.device("cpu") if dimension == "scene" and scene_device == "cpu" else primary_device


def prompts_for(full_info: Path, dimension: str) -> list[str]:
    data = json.loads(full_info.read_text(encoding="utf-8"))
    prompts: list[str] = []
    for item in data:
        prompt = item.get("prompt_en")
        if prompt and dimension in item.get("dimension", []) and prompt not in prompts:
            prompts.append(prompt)
    return prompts


def validate_standard_videos(videos_dir: Path, full_info: Path, dimension: str, samples: int) -> None:
    missing: list[str] = []
    prompts = prompts_for(full_info, dimension)
    for prompt in prompts:
        for index in range(samples):
            path = videos_dir / f"{prompt}-{index}.mp4"
            if not path.is_file():
                missing.append(path.name)
                if len(missing) >= 20:
                    break
        if len(missing) >= 20:
            break
    if missing:
        lines = "\n".join(f"  - {name}" for name in missing)
        raise FileNotFoundError(
            f"{dimension} 缺少标准命名视频（只列前 {len(missing)} 个）:\n{lines}"
        )
    print(f"{dimension}: {len(prompts)} prompts x {samples} samples 检查通过")


def get_prompt_from_name(path: Path) -> str:
    head, sep, tail = path.stem.rpartition("-")
    return head if sep and tail.isdigit() else path.stem


def filter_static_videos(videos_dir: Path, full_info: Path, raft_path: Path, output_dir: Path) -> Path:
    """Use VBench's bundled RAFT implementation to select five static videos per prompt."""
    import cv2
    import numpy as np
    from tqdm import tqdm
    from vbench.third_party.RAFT.core.raft import RAFT
    from vbench.third_party.RAFT.core.utils_core.utils import InputPadder

    if not raft_path.is_file():
        raise FileNotFoundError(f"RAFT 权重不存在: {raft_path}")

    class StaticFilter:
        def __init__(self) -> None:
            ns = argparse.Namespace(model=str(raft_path), small=False, mixed_precision=False, alternate_corr=False)
            model = torch.nn.DataParallel(RAFT(ns))
            model.load_state_dict(torch.load(raft_path, map_location="cpu", weights_only=False))
            self.model = model.module.cuda().eval()

        @staticmethod
        def read_frames(path: Path) -> list[torch.Tensor]:
            frames: list[torch.Tensor] = []
            cap = cv2.VideoCapture(str(path))
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(torch.from_numpy(frame).permute(2, 0, 1).float()[None].cuda())
            cap.release()
            if not frames:
                raise RuntimeError(f"无法读取视频: {path}")
            return frames

        @staticmethod
        def flow_score(flow: torch.Tensor) -> float:
            flow_np = flow[0].permute(1, 2, 0).cpu().numpy()
            radius = np.sqrt(np.square(flow_np[:, :, 0]) + np.square(flow_np[:, :, 1])).flatten()
            count = max(1, int(radius.size * 0.02))
            return float(np.mean(np.sort(radius)[-count:]))

        @staticmethod
        def is_static(scores: list[float], scale: int, frame_count: int) -> bool:
            threshold = 3.0 * (scale / 256.0)
            count_num = round(2 * (frame_count / 16.0))
            if sum(value > threshold for value in scores[:-2]) > count_num:
                return False
            return not any(value > threshold * count_num * 2 for value in scores[-2:])

        def infer(self, path: Path) -> bool:
            with torch.no_grad():
                frames = self.read_frames(path)
                first = frames[:-1] + [frames[0], frames[-1]]
                second = frames[1:] + [frames[-1], frames[0]]
                scores: list[float] = []
                for image1, image2 in zip(first, second):
                    padder = InputPadder(image1.shape)
                    image1, image2 = padder.pad(image1, image2)
                    _, flow = self.model(image1, image2, iters=20, test_mode=True)
                    scores.append(self.flow_score(flow))
                return self.is_static(scores, min(frames[0].shape[-2:]), len(frames))

    prompts = prompts_for(full_info, "temporal_flickering")
    selected: dict[str, list[Path]] = {prompt: [] for prompt in prompts}
    detector = StaticFilter()
    for path in tqdm(sorted(videos_dir.glob("*.mp4")), desc="筛选 temporal_flickering 静态视频"):
        prompt = get_prompt_from_name(path)
        if prompt in selected and len(selected[prompt]) < 5 and detector.infer(path):
            selected[prompt].append(path)

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for prompt, paths in selected.items():
        for index, source in enumerate(paths):
            shutil.copy2(source, output_dir / f"{prompt}-{index}.mp4")
    # Keep the official VBench static-filter behavior.  It retains at most five
    # RAFT-qualified static videos per temporal prompt and emits a warning when
    # fewer are available; it does not reject the whole benchmark run.  A model
    # may simply fail to produce enough static candidates from the 50 standard
    # candidates, which is an evaluation outcome rather than a generation error.
    insufficient = {prompt: paths for prompt, paths in selected.items() if len(paths) < 5}
    if insufficient:
        preview = "; ".join(
            f"{prompt}: {len(paths)}/5"
            for prompt, paths in list(insufficient.items())[:20]
        )
        print(
            f"警告：{len(insufficient)} 条 temporal_flickering prompt 未筛够 5 个静态视频；"
            f"将按官方 VBench static_filter 保留已筛出的候选继续评测。{preview}"
        )
    return output_dir


def enable_distributed_vbench_metadata_guard(vbench_class: type) -> None:
    """Make VBench's generated full-info JSON rank-0-only under torchrun.

    VBench's metric modules already shard their video lists and gather their
    per-video results.  Its wrapper, however, writes the same generated
    ``<model>_full_info.json`` from every rank.  Rank 0 creates it once and a
    barrier makes the identical path available to every metric worker.
    """
    original = vbench_class.build_full_info_json

    def guarded(self, videos_path, name, dimension_list, prompt_list=[],
                special_str='', verbose=False, mode='vbench_standard', **kwargs):
        output_path = os.path.join(self.output_path, name + "_full_info.json")
        if torch.distributed.get_rank() == 0:
            original(
                self, videos_path, name, dimension_list, prompt_list,
                special_str, verbose, mode, **kwargs,
            )
        torch.distributed.barrier()
        return output_path

    vbench_class.build_full_info_json = guarded


def main() -> None:
    args = parse_args()
    videos_dir = Path(args.videos_dir).expanduser().resolve()
    full_info = Path(args.full_info).expanduser().resolve()
    result_dir = Path(args.result_dir).expanduser().resolve()
    cache_dir = Path(args.vbench_cache).expanduser().resolve()
    if not videos_dir.is_dir():
        raise FileNotFoundError(f"视频目录不存在: {videos_dir}")
    if not full_info.is_file():
        raise FileNotFoundError(f"VBench_full_info.json 不存在: {full_info}")
    result_dir.mkdir(parents=True, exist_ok=True)

    # VBench reads this once while it is imported.  Set it before the
    # compatibility shim imports VBench's bundled Tag2Text modules, so every
    # official metric uses the project cache instead of ~/.cache/vbench.
    os.environ["VBENCH_CACHE_DIR"] = str(cache_dir)

    if args.summarize_only:
        summarize(result_dir, args.model_name)
        return
    if not args.dimensions:
        raise ValueError("至少指定一个 --dimensions，或使用 --summarize-only")
    if args.custom_dimension_subdirs and args.mode != "custom":
        raise ValueError("--custom-dimension-subdirs 只适用于 --mode custom")

    if args.mode == "custom":
        invalid = [dim for dim in args.dimensions if dim not in CUSTOM_DIMS]
        if invalid:
            raise ValueError(f"custom 模式只支持六维，以下维度不支持: {invalid}")
        if not args.custom_dimension_subdirs:
            prompt_json = Path(args.prompt_json).expanduser().resolve()
            if not prompt_json.is_file():
                raise FileNotFoundError(f"prompts.json 不存在: {prompt_json}")
            prompt_list = json.loads(prompt_json.read_text(encoding="utf-8"))
            if not isinstance(prompt_list, dict):
                raise TypeError("prompts.json 必须是 {视频绝对路径: prompt} 字典")
    else:
        invalid = [dim for dim in args.dimensions if dim not in STANDARD_DIMS]
        if invalid:
            raise ValueError(f"未知标准维度: {invalid}")
        prompt_list = []
        detectron_dims = {"object_class", "multiple_objects", "color", "spatial_relationship"}
        if detectron_dims.intersection(args.dimensions):
            try:
                import detectron2  # noqa: F401
            except Exception as exc:
                raise RuntimeError(
                    "所选标准维度需要 Detectron2。请在当前环境安装与 PyTorch/CUDA 匹配的版本。"
                ) from exc

    if args.skip_completed:
        completed = [
            dimension for dimension in args.dimensions
            if has_completed_dimension(result_dir, args.model_name, dimension)
        ]
        if completed:
            print(f"跳过已完成维度: {completed}")
        args.dimensions = [dimension for dimension in args.dimensions if dimension not in completed]
        if not args.dimensions:
            print("本 worker 的所有维度都已有有效结果，无需评测。")
            return

    if not torch.cuda.is_available():
        raise RuntimeError("当前脚本没有看到 CUDA。请检查 Shell 中的 GPU_ID。")

    if "subject_consistency" in args.dimensions:
        dino_weights = cache_dir / "dino_model/dino_vitbase16_pretrain.pth"
        if dino_weights.is_file():
            # DINO's local hubconf resolves the same weights via the torch hub cache.
            hub_weights = Path(torch.hub.get_dir()) / "checkpoints" / dino_weights.name
            hub_weights.parent.mkdir(parents=True, exist_ok=True)
            try:
                hub_weights.symlink_to(dino_weights.resolve())
            except FileExistsError:
                pass

    enable_torch_load_compatibility()
    enable_vbench_transformers_compatibility()

    try:
        import pkg_resources  # noqa: F401
    except ModuleNotFoundError:
        # OpenAI CLIP imports packaging from pkg_resources, removed in setuptools 82.
        import packaging.version

        shim = types.ModuleType("pkg_resources")
        shim.packaging = packaging
        sys.modules["pkg_resources"] = shim

    from vbench import VBench

    if args.mode == "standard":
        class StandardVBench(VBench):
            def build_full_info_json(self, videos_path, name, dimension_list, prompt_list=(),
                                     special_str="", verbose=False, mode="vbench_standard", **kwargs):
                # VBench 0.1.5 infers the extension from the first directory
                # entry, which can be our generation_stats directory.
                metadata = json.loads(Path(self.full_info_dir).read_text(encoding="utf-8"))
                dimensions = set(dimension_list)
                rows = []
                for item in metadata:
                    if dimensions.isdisjoint(item["dimension"]):
                        continue
                    prefix = item["prompt_en"] + special_str
                    samples = [Path(videos_path) / f"{prefix}-{i}.mp4" for i in range(5)]
                    item["video_list"] = [str(path) for path in samples if path.is_file()]
                    rows.append(item)
                destination = Path(self.output_path) / f"{name}_full_info.json"
                destination.write_text(json.dumps(rows, ensure_ascii=False, indent=4), encoding="utf-8")
                return str(destination)

        VBench = StandardVBench

    distributed = args.distributed
    if distributed:
        if args.summarize_only:
            raise ValueError("--distributed 不能与 --summarize-only 同时使用")
        if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
            raise RuntimeError("--distributed 必须通过 torchrun 启动")
        from vbench.distributed import dist_init
        dist_init()
        enable_distributed_vbench_metadata_guard(VBench)
    rank = torch.distributed.get_rank() if distributed else 0

    # The full-evaluation shell script uses one independent, single-GPU Python
    # process per worker.  VBench's dist_init() would make every independent
    # worker rank 0 and bind MASTER_PORT=29500, causing EADDRINUSE races.
    # VBench's local mode works without an initialized process group (world=1).
    device = torch.device("cuda", torch.cuda.current_device()) if distributed else torch.device("cuda:0")
    if rank == 0:
        print(f"VBench GPU: {torch.cuda.get_device_name(device)}")
        print(f"mode: {args.mode}")
        print(f"dimensions: {args.dimensions}")
        if distributed:
            print(f"VBench distributed workers: {torch.distributed.get_world_size()}")

    temporal_videos = videos_dir
    if args.mode == "standard" and "temporal_flickering" in args.dimensions:
        validate_standard_videos(videos_dir, full_info, "temporal_flickering", 25)
        raft_path = cache_dir / "raft_model/models/raft-things.pth"
        temporal_videos = filter_static_videos(
            videos_dir,
            full_info,
            raft_path,
            result_dir / "_temporal_filtered",
        )

    for dimension in args.dimensions:
        if args.mode == "custom" and args.custom_dimension_subdirs:
            dimension_videos = videos_dir / dimension
            prompt_json = dimension_videos / args.prompt_json
            if not dimension_videos.is_dir():
                raise FileNotFoundError(f"{dimension} 视频目录不存在: {dimension_videos}")
            if not prompt_json.is_file():
                raise FileNotFoundError(f"{dimension} 的 prompts.json 不存在: {prompt_json}")
            prompt_list = json.loads(prompt_json.read_text(encoding="utf-8"))
            if not isinstance(prompt_list, dict):
                raise TypeError(f"{prompt_json} 必须是 {{视频绝对路径: prompt}} 字典")
        else:
            dimension_videos = temporal_videos if dimension == "temporal_flickering" else videos_dir
        if args.mode == "standard" and dimension != "temporal_flickering":
            validate_standard_videos(videos_dir, full_info, dimension, 5)

        dimension_output = result_dir / dimension
        dimension_output.mkdir(parents=True, exist_ok=True)
        print("============================================================")
        print(f"评测模型: {args.model_name}")
        print(f"评测维度: {dimension}")
        print(f"视频目录: {dimension_videos}")
        print("============================================================")

        dimension_device = device_for_dimension(dimension, device, args.scene_device)
        if dimension_device.type == "cpu":
            print("scene 使用显式指定的 CPU。")
        evaluator = VBench(dimension_device, str(full_info), str(dimension_output))
        evaluator.evaluate(
            videos_path=str(dimension_videos),
            name=args.model_name,
            prompt_list=prompt_list,
            dimension_list=[dimension],
            local=True,
            mode="custom_input" if args.mode == "custom" else "vbench_standard",
            imaging_quality_preprocessing_mode="longer",
        )
        del evaluator
        torch.cuda.empty_cache()

    if distributed:
        torch.distributed.barrier()
    if not args.no_summary and rank == 0:
        summarize(result_dir, args.model_name)
    if distributed:
        torch.distributed.barrier()


if __name__ == "__main__":
    try:
        main()
    finally:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

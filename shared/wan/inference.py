#!/usr/bin/env python3
"""Krea Self-Forcing 14B target + official Self-Forcing 1.3B draft.

Two modes:
  target_only : run the 14B target with Krea's official CausalInferencePipeline.
  target_draft: target generates an anchor chunk, then the 1.3B draft generates K
                causal chunks; every accepted clean chunk is committed into BOTH
                models' KV caches before the next chunk.

The repository's existing paths and generation defaults are intentionally fixed:
  prompt file       my/prompts/vidprom_filtered_extended.txt
  output latent     21 frames
  chunk size        3 latent frames
  output video FPS  16
  resolution        480x832 (latent 60x104)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from discrepancy_head import (
    MULTIBRANCH_MOTION_SCORE_VARIANT,
    MOTION_COMPONENT_NAMES,
    MOTION_SCORE_VARIANTS,
    DiscrepancyHead,
    DiscrepancyHeadConfig,
    FrozenEmpiricalCDF,
    HiddenStateCapture,
)


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
MY_DIR = REPO_ROOT / "my"
RUNTIME_DIR = REPO_ROOT / "vendor" / "krea"
MODEL_DIR = MY_DIR / "models"
PROMPT_FILE = MY_DIR / "prompts" / "vidprom_filtered_extended.txt"
TARGET_CKPT = MY_DIR / "checkpoints" / "krea-realtime-video" / "krea-realtime-video-14b.safetensors"
DRAFT_CKPT = MY_DIR / "checkpoints" / "self-forcing" / "checkpoints" / "self_forcing_dmd.pt"
SHARED_MODEL_DIR = MODEL_DIR / "Wan2.1-T2V-1.3B"
T5_CKPT_PTH = SHARED_MODEL_DIR / "models_t5_umt5-xxl-enc-bf16.pth"
T5_CKPT_SAFETENSORS = SHARED_MODEL_DIR / "models_t5_umt5-xxl-enc-bf16.safetensors"
T5_TOKENIZER_DIR = SHARED_MODEL_DIR / "google" / "umt5-xxl"
VAE_CKPT = SHARED_MODEL_DIR / "Wan2.1_VAE.pth"

TARGET_MODEL_NAME = "Wan2.1-T2V-14B"
DRAFT_MODEL_NAME = "Wan2.1-T2V-1.3B"

NUM_OUTPUT_LATENT_FRAMES = 21
NUM_FRAME_PER_BLOCK = 3
NUM_BLOCKS = NUM_OUTPUT_LATENT_FRAMES // NUM_FRAME_PER_BLOCK
LATENT_CHANNELS = 16
LATENT_HEIGHT = 60
LATENT_WIDTH = 104
FPS = 16
TIMESTEP_SHIFT = 5.0
CONTEXT_NOISE = 0
LOCAL_ATTN_SIZE = -1

# Official schedules.
TARGET_DENOISING_STEPS = [1000, 937, 833, 625, 0]
TARGET_WARP_DENOISING_STEPS = False
DRAFT_DENOISING_STEPS = [1000, 750, 500, 250]
DRAFT_WARP_DENOISING_STEPS = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["target_only", "target_draft"], required=True)
    parser.add_argument("--prompt-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k", type=int, default=3, help="draft chunks after each target anchor; mixed mode only")
    parser.add_argument(
        "--output-tag", default="",
        help="可选输出目录标签；默认保持历史 target14b_draft1p3b_kK 路径不变",
    )
    parser.add_argument(
        "--discrepancy-head-checkpoint", default="",
        help="可选的轻量 discrepancy head checkpoint；启用后按预测误差接受 draft",
    )
    parser.add_argument(
        "--draft-accept-threshold", type=float, default=None,
        help="可选覆盖 checkpoint 的接受阈值（旧 rmse_log checkpoint 必填）",
    )
    parser.add_argument(
        "--framewise-scorer", action="store_true",
        help="逐帧接受 draft；partial accept 后从精确帧位置改由 target 继续生成",
    )
    return parser.parse_args()


def validate(args: argparse.Namespace) -> None:
    for path in (
        RUNTIME_DIR / "pipeline" / "causal_inference.py",
        RUNTIME_DIR / "utils" / "wan_wrapper.py",
        RUNTIME_DIR / "wan" / "modules" / "causal_model.py",
    ):
        if not path.is_file():
            raise FileNotFoundError(
                f"缺少 Krea 官方 runtime: {path}\n"
                f"先运行 bash scripts/check_krea_runtime.sh"
            )

    required_model_paths = [
        T5_TOKENIZER_DIR / "tokenizer_config.json",
        T5_TOKENIZER_DIR / "spiece.model",
        VAE_CKPT,
        MODEL_DIR / "Wan2.1-T2V-14B" / "config.json",
    ]
    if args.mode == "target_draft":
        required_model_paths.append(MODEL_DIR / "Wan2.1-T2V-1.3B" / "config.json")
    for path in required_model_paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Wan 官方基础模型下载不完整，缺少: {path}\n"
                f"请重新运行（会断点续传）: bash 14B/setup.sh models"
            )
    if not T5_CKPT_SAFETENSORS.is_file() and not T5_CKPT_PTH.is_file():
        raise FileNotFoundError(
            "Wan 官方基础模型下载不完整，缺少 UMT5 encoder；需要以下任一文件:\n"
            f"  {T5_CKPT_SAFETENSORS}\n"
            f"  {T5_CKPT_PTH}\n"
            "请重新运行（会断点续传）: bash 14B/setup.sh models"
        )

    required_transformers = [TARGET_MODEL_NAME]
    if args.mode == "target_draft":
        required_transformers.append(DRAFT_MODEL_NAME)
    for model_name in required_transformers:
        model_path = MODEL_DIR / model_name
        if not any(model_path.glob("diffusion_pytorch_model*.safetensors")):
            raise FileNotFoundError(
                f"Wan 官方基础模型下载不完整，{model_path} 中没有 transformer 权重\n"
                f"请重新运行（会断点续传）: bash 14B/setup.sh models"
            )

    if not TARGET_CKPT.is_file():
        raise FileNotFoundError(
            f"缺少 14B target checkpoint: {TARGET_CKPT}\n"
            f"运行 bash 14B/setup.sh models"
        )
    if args.mode == "target_draft" and not DRAFT_CKPT.is_file():
        raise FileNotFoundError(
            f"缺少 1.3B draft checkpoint: {DRAFT_CKPT}\n"
            f"运行 bash 14B/setup.sh models"
        )
    # Batch evaluation supplies its own prompt file.  Keep the original
    # interactive entrypoint strict without making VBench depend on vidprom.
    if getattr(args, "require_default_prompt", True) and not PROMPT_FILE.is_file():
        raise FileNotFoundError(
            f"缺少原仓库 prompt 文件: {PROMPT_FILE}\n"
            f"运行 bash 14B/setup.sh prompts"
        )
    if args.prompt_index < 0:
        raise ValueError("--prompt-index 必须 >= 0")
    if args.mode == "target_draft" and args.k < 1:
        raise ValueError("mixed 模式下 --k 必须 >= 1")
    output_tag = getattr(args, "output_tag", "")
    if output_tag and not all(char.isalnum() or char in "._-" for char in output_tag):
        raise ValueError("--output-tag 只能包含字母、数字、.、_、-")
    checkpoint = Path(getattr(args, "discrepancy_head_checkpoint", ""))
    threshold = getattr(args, "draft_accept_threshold", None)
    if checkpoint.name and args.mode != "target_draft":
        raise ValueError("discrepancy head 只适用于 --mode target_draft")
    if checkpoint.name and not checkpoint.is_file():
        raise FileNotFoundError(f"找不到 discrepancy head checkpoint: {checkpoint}")
    if checkpoint.name and threshold is not None and threshold < 0:
        raise ValueError("启用 discrepancy head 时 --draft-accept-threshold 必须 >= 0")
    if not checkpoint.name and threshold is not None:
        raise ValueError("--draft-accept-threshold 需要同时提供 --discrepancy-head-checkpoint")
    if getattr(args, "framewise_scorer", False) and not checkpoint.name:
        raise ValueError("--framewise-scorer 需要同时提供 --discrepancy-head-checkpoint")


def import_runtime() -> dict[str, Any]:
    # Krea's settings.py reads MODEL_FOLDER during import.
    os.environ["MODEL_FOLDER"] = str(MODEL_DIR.resolve())
    runtime_path = str(RUNTIME_DIR.resolve())
    if runtime_path not in sys.path:
        sys.path.insert(0, runtime_path)

    import torch
    from omegaconf import OmegaConf
    from pipeline.causal_inference import CausalInferencePipeline
    from safetensors.torch import load_file as safe_load_file
    from utils.wan_wrapper import WanDiffusionWrapper, WanVAEWrapper
    from wan.modules.t5 import umt5_xxl
    from wan.modules.tokenizers import HuggingfaceTokenizer

    return {
        "torch": torch,
        "OmegaConf": OmegaConf,
        "CausalInferencePipeline": CausalInferencePipeline,
        "safe_load_file": safe_load_file,
        "WanDiffusionWrapper": WanDiffusionWrapper,
        "WanVAEWrapper": WanVAEWrapper,
        "umt5_xxl": umt5_xxl,
        "HuggingfaceTokenizer": HuggingfaceTokenizer,
    }


def load_official_text_encoder(runtime: dict[str, Any], device: Any) -> Any:
    """Load Wan UMT5 in either repository-supported checkpoint format.

    The merged Self-Forcing download path provides ``.safetensors``.  Existing
    Wan-AI downloads in this repository provide ``.pth``.  Keep the Krea model
    implementation and tokenizer while accepting either asset without a manual
    conversion or rename.
    """
    torch = runtime["torch"]
    text_encoder = runtime["umt5_xxl"](
        encoder_only=True,
        return_tokenizer=False,
        dtype=torch.float32,
        device=torch.device("cpu"),
    ).eval().requires_grad_(False)
    if T5_CKPT_SAFETENSORS.is_file():
        state_dict = runtime["safe_load_file"](str(T5_CKPT_SAFETENSORS), device="cpu")
    elif T5_CKPT_PTH.is_file():
        state_dict = torch.load(T5_CKPT_PTH, map_location="cpu", weights_only=False)
    else:
        raise FileNotFoundError(
            f"UMT5 encoder not found: {T5_CKPT_SAFETENSORS} or {T5_CKPT_PTH}"
        )
    text_encoder.load_state_dict(state_dict)
    text_encoder.to(device=device, dtype=torch.bfloat16)
    tokenizer = runtime["HuggingfaceTokenizer"](
        name=str(T5_TOKENIZER_DIR),
        seq_len=512,
        clean="whitespace",
    )

    class OfficialWanTextEncoder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.text_encoder = text_encoder
            self.tokenizer = tokenizer

        def forward(self, text_prompts: list[str]) -> dict[str, Any]:
            ids, mask = self.tokenizer(
                text_prompts,
                return_mask=True,
                add_special_tokens=True,
            )
            ids = ids.to(device)
            mask = mask.to(device)
            seq_lens = mask.gt(0).sum(dim=1).long()
            context = self.text_encoder(ids, mask)
            for embeddings, seq_len in zip(context, seq_lens):
                embeddings[seq_len:] = 0.0
            return {"prompt_embeds": context}

    return OfficialWanTextEncoder().eval().requires_grad_(False)


def read_prompt(index: int) -> str:
    prompts = [line.strip() for line in PROMPT_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    if index >= len(prompts):
        raise IndexError(f"PROMPT_INDEX={index} 越界，prompt 文件只有 {len(prompts)} 条")
    return prompts[index]


def fix_fsdp_keys(state_dict: dict[str, Any]) -> dict[str, Any]:
    fixed: dict[str, Any] = {}
    for key, value in state_dict.items():
        if key.startswith("model._fsdp_wrapped_module."):
            key = key.replace("model._fsdp_wrapped_module.", "model.", 1)
        fixed[key] = value
    return fixed


def load_pytorch_generator_state(torch: Any, checkpoint_path: Path) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"不支持的 checkpoint 类型: {type(checkpoint)}")

    if "generator_ema" in checkpoint:
        state = checkpoint["generator_ema"]
    elif "generator" in checkpoint:
        state = checkpoint["generator"]
    elif checkpoint and all(hasattr(value, "shape") for value in checkpoint.values()):
        state = checkpoint
    else:
        raise KeyError(f"{checkpoint_path} 中找不到 generator_ema/generator state dict")

    if not isinstance(state, dict):
        raise TypeError(f"{checkpoint_path} 中 generator state 不是 dict")
    return fix_fsdp_keys(state)


def infer_model_name(state_dict: dict[str, Any], checkpoint_path: Path) -> str:
    key = "model.blocks.0.self_attn.k.weight"
    if key not in state_dict:
        raise KeyError(f"{checkpoint_path} 缺少 {key}")
    hidden_dim = int(state_dict[key].shape[0])
    if hidden_dim == 1536:
        return DRAFT_MODEL_NAME
    if hidden_dim == 5120:
        return TARGET_MODEL_NAME
    raise ValueError(f"无法识别 causal Wan hidden dim={hidden_dim}: {checkpoint_path}")


def load_transformer(
    runtime: dict[str, Any],
    checkpoint_path: Path,
    expected_model_name: str,
    fuse_qkv: bool,
    device: Any,
) -> Any:
    torch = runtime["torch"]
    WanDiffusionWrapper = runtime["WanDiffusionWrapper"]

    if checkpoint_path.suffix == ".safetensors":
        # Same checkpoint loading route as Krea's official release_server.py.
        state_dict = runtime["safe_load_file"](str(checkpoint_path), device="cuda")
    else:
        # Same state selection as the Self-Forcing inference script: generator_ema.
        state_dict = load_pytorch_generator_state(torch, checkpoint_path)

    model_name = infer_model_name(state_dict, checkpoint_path)
    if model_name != expected_model_name:
        raise ValueError(
            f"checkpoint/model 不匹配: {checkpoint_path} -> {model_name}, 期望 {expected_model_name}"
        )

    print(f"Loading {model_name}: {checkpoint_path}")
    transformer = WanDiffusionWrapper(
        model_name=model_name,
        timestep_shift=TIMESTEP_SHIFT,
        is_causal=True,
        local_attn_size=LOCAL_ATTN_SIZE,
        sink_size=0,
    )
    transformer.load_state_dict(state_dict, strict=True)
    del state_dict
    gc.collect()
    torch.cuda.empty_cache()

    transformer = transformer.to(dtype=torch.bfloat16)
    transformer.eval()
    transformer.requires_grad_(False)
    transformer.to(device)

    # Krea 14B's official release loader always fuses self-attention QKV.
    if fuse_qkv:
        for block in transformer.model.blocks:
            block.self_attn.fuse_projections()

    return transformer


def make_config(runtime: dict[str, Any], steps: list[int], warp: bool) -> Any:
    return runtime["OmegaConf"].create(
        {
            "denoising_step_list": steps,
            "warp_denoising_step": warp,
            "num_frame_per_block": NUM_FRAME_PER_BLOCK,
            "independent_first_frame": False,
            "context_noise": CONTEXT_NOISE,
            "model_kwargs": {"timestep_shift": TIMESTEP_SHIFT},
        }
    )


def make_pipeline(
    runtime: dict[str, Any],
    transformer: Any,
    steps: list[int],
    warp: bool,
    device: Any,
    text_encoder: Any | None = None,
    vae: Any | None = None,
) -> Any:
    torch = runtime["torch"]
    pipeline = runtime["CausalInferencePipeline"](
        make_config(runtime, steps, warp),
        device=device,
        generator=transformer,
        text_encoder=text_encoder if text_encoder is not None else torch.nn.Identity(),
        vae=vae if vae is not None else torch.nn.Identity(),
    )
    if pipeline.num_frame_per_block != NUM_FRAME_PER_BLOCK:
        raise RuntimeError(f"unexpected num_frame_per_block={pipeline.num_frame_per_block}")
    if pipeline.frame_seq_length != 1560:
        raise RuntimeError(f"unexpected frame_seq_length={pipeline.frame_seq_length}")
    return pipeline


def video_output_path(mode: str, prompt: str, k: int, output_tag: str = "") -> Path:
    if mode == "target_only":
        output_dir = MY_DIR / "output" / "self_forcing_speculative" / "target_14b"
    else:
        tag = f"_{output_tag}" if output_tag else ""
        output_dir = MY_DIR / "output" / "self_forcing_speculative" / f"target14b_draft1p3b{tag}_k{k}"
    output_dir.mkdir(parents=True, exist_ok=True)
    # Follow the repository's inference.py naming convention.
    return output_dir / f"{prompt[:100]}.mp4"


def save_video(torch: Any, video: Any, output_path: Path) -> None:
    from einops import rearrange
    from torchvision.io import write_video

    video = rearrange(video, "b t c h w -> b t h w c").cpu()
    write_video(str(output_path), 255.0 * video[0], fps=FPS)
    print(f"Saved: {output_path}")


def run_target_only(runtime: dict[str, Any], prompt: str, seed: int, device: Any, output_path: Path) -> None:
    """Use Krea's official CausalInferencePipeline for the unmodified 14B baseline."""
    torch = runtime["torch"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    target = load_transformer(
        runtime,
        TARGET_CKPT,
        TARGET_MODEL_NAME,
        fuse_qkv=True,
        device=device,
    )

    text_encoder = load_official_text_encoder(runtime, device)

    vae = runtime["WanVAEWrapper"]()
    vae.eval().to(dtype=torch.bfloat16)
    vae.requires_grad_(False)
    vae.to(device)

    pipeline = make_pipeline(
        runtime,
        target,
        TARGET_DENOISING_STEPS,
        TARGET_WARP_DENOISING_STEPS,
        device,
        text_encoder=text_encoder,
        vae=vae,
    )

    # Reset immediately before sampling so target-only and mixed runs start from the same base noise for the same seed.
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    noise = torch.randn(
        [1, NUM_OUTPUT_LATENT_FRAMES, LATENT_CHANNELS, LATENT_HEIGHT, LATENT_WIDTH],
        device=device,
        dtype=torch.bfloat16,
    )
    with torch.inference_mode():
        video = pipeline.inference(noise=noise, text_prompts=[prompt])
    save_video(torch, video, output_path)


@dataclass
class ChunkRunner:
    name: str
    transformer: Any
    pipeline: Any
    conditional_dict: dict[str, Any]
    torch: Any
    device: Any
    hidden_capture: HiddenStateCapture | None = None

    def enable_hidden_capture(self, layers: list[int] | tuple[int, ...]) -> None:
        if self.hidden_capture is not None:
            raise RuntimeError(f"{self.name}: hidden capture is already enabled")
        self.hidden_capture = HiddenStateCapture(self.transformer, layers)

    def disable_hidden_capture(self) -> None:
        if self.hidden_capture is not None:
            self.hidden_capture.close()
            self.hidden_capture = None

    def reset_cache(self, kv_cache_num_frames: int | None = None) -> None:
        if kv_cache_num_frames is not None:
            if kv_cache_num_frames < NUM_OUTPUT_LATENT_FRAMES:
                raise ValueError("KV cache cannot be shorter than the output video")
            self.pipeline.kv_cache_num_frames = int(kv_cache_num_frames)
        elif hasattr(self.pipeline, "kv_cache_num_frames"):
            del self.pipeline.kv_cache_num_frames
        self.pipeline._initialize_kv_cache(batch_size=1, dtype=self.torch.bfloat16, device=self.device)
        self.pipeline._initialize_crossattn_cache(batch_size=1, dtype=self.torch.bfloat16, device=self.device)
        # Krea's pinned upstream runtime always allocates its default 21-frame
        # cache. Some locally patched revisions happen to honour
        # ``kv_cache_num_frames``, but the environment-preparation script
        # deliberately restores the unmodified upstream runtime. Frame-prefix
        # sampling can start its final padded 3-frame proposal at latent frame
        # 19 or 20, therefore it needs 23 slots although it emits 21 frames.
        # Reserve those slots in this tracked wrapper, not in third-party code.
        if kv_cache_num_frames is not None:
            required_tokens = int(kv_cache_num_frames) * self.pipeline.frame_seq_length
            cache = self.pipeline.kv_cache1
            if not cache:
                raise RuntimeError(f"{self.name}: runtime did not initialize a KV cache")
            actual_tokens = int(cache[0]["k"].shape[1])
            if actual_tokens < required_tokens:
                for block_cache in cache:
                    for key in ("k", "v"):
                        old = block_cache[key]
                        shape = list(old.shape)
                        shape[1] = required_tokens
                        block_cache[key] = self.torch.zeros(
                            shape, dtype=old.dtype, device=old.device
                        ).contiguous()
                    block_cache["global_end_index"] = 0
                    block_cache["local_end_index"] = 0
                actual_tokens = required_tokens
            if actual_tokens < required_tokens:
                raise RuntimeError(
                    f"{self.name}: KV cache has {actual_tokens} tokens, but "
                    f"frame-prefix sampling needs {required_tokens}"
                )
            print(
                f"{self.name}: frame-prefix KV cache capacity="
                f"{actual_tokens // self.pipeline.frame_seq_length} frames "
                f"({actual_tokens} tokens)",
                flush=True,
            )
        self.pipeline.generator.model.block_mask = None

    def release_cache(self) -> None:
        self.pipeline.kv_cache1 = None
        self.pipeline.crossattn_cache = None

    def forward(self, latent: Any, timestep: Any, start_frame: int) -> tuple[Any, Any]:
        return self.transformer(
            noisy_image_or_video=latent,
            conditional_dict=self.conditional_dict,
            timestep=timestep,
            kv_cache=self.pipeline.kv_cache1,
            crossattn_cache=self.pipeline.crossattn_cache,
            current_start=start_frame * self.pipeline.frame_seq_length,
        )

    def generate_chunk(
        self, noise_chunk: Any, start_frame: int, capture_hidden: bool = False
    ) -> Any | tuple[Any, dict[int, Any]]:
        # This is the temporal block body of Krea/Self-Forcing CausalInferencePipeline.inference.
        num_frames = int(noise_chunk.shape[1])
        if not 1 <= num_frames <= NUM_FRAME_PER_BLOCK:
            raise ValueError(f"{self.name}: expected 1..{NUM_FRAME_PER_BLOCK} frames, got {num_frames}")
        noisy_input = noise_chunk
        denoised_pred = None
        for index, current_timestep in enumerate(self.pipeline.denoising_step_list):
            timestep = self.torch.ones(
                [1, num_frames], device=self.device, dtype=self.torch.int64
            ) * current_timestep
            should_capture = capture_hidden and index == len(self.pipeline.denoising_step_list) - 1
            if should_capture and self.hidden_capture is None:
                raise RuntimeError(f"{self.name}: capture requested but no hidden capture is enabled")
            with self.hidden_capture.record() if should_capture else nullcontext():
                _, denoised_pred = self.forward(noisy_input, timestep, start_frame)

            if index < len(self.pipeline.denoising_step_list) - 1:
                next_timestep = self.pipeline.denoising_step_list[index + 1]
                flat = denoised_pred.flatten(0, 1)
                noisy_input = self.pipeline.scheduler.add_noise(
                    flat,
                    self.torch.randn_like(flat),
                    next_timestep
                    * self.torch.ones(
                        [num_frames], device=self.device, dtype=self.torch.long
                    ),
                ).unflatten(0, denoised_pred.shape[:2])

        if denoised_pred is None:
            raise RuntimeError(f"{self.name}: empty denoising schedule")
        if capture_hidden:
            assert self.hidden_capture is not None
            return denoised_pred, self.hidden_capture.pop()
        return denoised_pred

    def commit_clean_chunk(
        self, clean_chunk: Any, start_frame: int, capture_hidden: bool = False
    ) -> dict[int, Any] | None:
        # Exactly the official Self-Forcing/Krea step 3.3: rerun t=0 to store clean KV.
        num_frames = int(clean_chunk.shape[1])
        if not 1 <= num_frames <= NUM_FRAME_PER_BLOCK:
            raise ValueError(f"{self.name}: expected 1..{NUM_FRAME_PER_BLOCK} frames, got {num_frames}")
        context_timestep = self.torch.ones(
            [1, num_frames], device=self.device, dtype=self.torch.int64
        ) * CONTEXT_NOISE
        if capture_hidden and self.hidden_capture is None:
            raise RuntimeError(f"{self.name}: capture requested but no hidden capture is enabled")
        with self.hidden_capture.record() if capture_hidden else nullcontext():
            self.forward(clean_chunk, context_timestep, start_frame)
        if capture_hidden:
            assert self.hidden_capture is not None
            return self.hidden_capture.pop()
        return None


@dataclass
class DiscrepancyScorer:
    """A loaded FP32 head and its calibrated deployment threshold."""

    head: DiscrepancyHead
    threshold: float
    score_calibration: FrozenEmpiricalCDF | None = None
    score_calibrations: dict[str, FrozenEmpiricalCDF] | None = None

    @property
    def config(self) -> DiscrepancyHeadConfig:
        return self.head.config

    def predict(
        self, target_history: Any, draft_current: Any,
        previous_clean_latent: Any | None = None,
    ) -> Any:
        if self.config.scorer_architecture == "v2":
            return self.head(target_history, draft_current)
        if self.config.scorer_architecture == "v3":
            if previous_clean_latent is None:
                raise ValueError("v3 scorer requires the previous clean latent for all proposal frames")
            return self.head(draft_current, previous_clean_latent)
        if self.config.current_input_type == "clean_latent":
            return self.head(target_history, draft_current)
        if self.config.draft_layer not in draft_current:
            raise KeyError(f"draft feature missing layer {self.config.draft_layer}")
        return self.head(target_history, draft_current[self.config.draft_layer])

    def score_details(self, prediction: Any) -> dict[str, list[float]]:
        """Expose final and branch scores without changing legacy checkpoints."""
        value = prediction.detach()
        if self.config.score_variant == MULTIBRANCH_MOTION_SCORE_VARIANT:
            if value.ndim != 3 or value.shape[0] != 1 or value.shape[-1] != 4:
                raise RuntimeError(f"multibranch scorer returned {tuple(value.shape)}, expected [1,3,4]")
            reconstruction, local, global_score, smooth = (value[0, :, index] for index in range(4))
            motion = (local + global_score + smooth) / 3.0
            # All four branch outputs are independently CDF-normalized scores.
            # Deployment uses their requested arithmetic mean, while chunkwise
            # acceptance still takes the worst temporal frame below.
            final = (reconstruction + local + global_score + smooth) / 4.0
            return {
                "frame_scores": [float(item) for item in final.tolist()],
                "reconstruction_scores": [float(item) for item in reconstruction.tolist()],
                "local_scores": [float(item) for item in local.tolist()],
                "global_scores": [float(item) for item in global_score.tolist()],
                "smooth_scores": [float(item) for item in smooth.tolist()],
                "motion_scores": [float(item) for item in motion.tolist()],
            }
        if self.config.score_variant == "motion_quantile_score_delta":
            if value.ndim != 3 or value.shape[0] != 1 or value.shape[-1] != 2:
                raise RuntimeError(f"motion scorer returned {tuple(value.shape)}, expected [1,3,2]")
            reconstruction = value[0, :, 0]
            motion = value[0, :, 1]
            final = reconstruction.minimum(motion)
            return {
                "frame_scores": [float(item) for item in final.tolist()],
                "reconstruction_scores": [float(item) for item in reconstruction.tolist()],
                "motion_scores": [float(item) for item in motion.tolist()],
            }
        return {"frame_scores": [float(item) for item in value.flatten().tolist()]}

    @staticmethod
    def format_score_details(details: dict[str, list[float]], valid_frames: int | None = None) -> str:
        """Human-readable branch values for interactive and evaluation logs."""
        suffix = slice(None, valid_frames)
        names = (
            ("reconstruction_scores", "rec"),
            ("local_scores", "local"),
            ("global_scores", "global"),
            ("smooth_scores", "smooth"),
            ("motion_scores", "motion"),
        )
        values = [f"{label}={details[key][suffix]}" for key, label in names if key in details]
        return "" if not values else ", " + ", ".join(values)

    @staticmethod
    def branch_score_record(
        details: dict[str, list[float]], valid_frames: int | None = None,
    ) -> dict[str, list[float] | None]:
        """Stable JSONL fields for all available per-frame head branches."""
        suffix = slice(None, valid_frames)
        return {
            key: (details[key][suffix] if key in details else None)
            for key in (
                "reconstruction_scores", "local_scores", "global_scores",
                "smooth_scores", "motion_scores",
            )
        }

    def accepts(self, frame_prediction: Any) -> tuple[bool, float, str]:
        """Apply the checkpoint's prediction semantics to the worst frame."""
        if self.config.score_variant == "rmse_log":
            worst = float(frame_prediction.max().item())
            return worst <= self.threshold, worst, "predicted_relative_rmse"
        scores = self.score_details(frame_prediction)["frame_scores"]
        worst = min(scores)
        score_name = (
            "predicted_min_mean_four_branch_score"
            if self.config.score_variant == MULTIBRANCH_MOTION_SCORE_VARIANT
            else "predicted_min_reconstruction_motion_score"
            if self.config.score_variant == "motion_quantile_score_delta"
            else "predicted_accept_score"
        )
        return worst >= self.threshold, worst, score_name

    def accepts_frame_prefix(self, frame_prediction: Any, valid_frames: int) -> tuple[int, list[float], list[bool], str]:
        """Accept the longest consecutive prefix of the valid draft frames."""
        if not 1 <= valid_frames <= NUM_FRAME_PER_BLOCK:
            raise ValueError(f"valid_frames must be in [1, {NUM_FRAME_PER_BLOCK}]")
        scores = self.score_details(frame_prediction)["frame_scores"]
        if len(scores) != NUM_FRAME_PER_BLOCK:
            raise RuntimeError(f"scorer returned {len(scores)} scores, expected {NUM_FRAME_PER_BLOCK}")
        if self.config.score_variant == "rmse_log":
            accepted = [score <= self.threshold for score in scores[:valid_frames]]
            score_name = "predicted_relative_rmse"
        else:
            accepted = [score >= self.threshold for score in scores[:valid_frames]]
            score_name = (
                "predicted_min_mean_four_branch_score"
                if self.config.score_variant == MULTIBRANCH_MOTION_SCORE_VARIANT
                else "predicted_min_reconstruction_motion_score"
                if self.config.score_variant == "motion_quantile_score_delta"
                else "predicted_accept_score"
            )
        prefix = 0
        for value in accepted:
            if not value: break
            prefix += 1
        return prefix, scores, accepted, score_name


def load_discrepancy_scorer(
    checkpoint_path: str | Path, threshold: float | None, device: Any
) -> DiscrepancyScorer:
    """Load the portable checkpoint emitted by ``train_discrepancy_head.py``."""
    import torch

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or state.get("format") != "self_forcing_discrepancy_head_v1":
        raise ValueError(f"not a self-forcing discrepancy-head checkpoint: {checkpoint_path}")
    config = DiscrepancyHeadConfig.from_dict(state["head_config"])
    if threshold is None:
        threshold = config.score_accept_threshold
    if threshold is None:
        raise ValueError(
            "这个旧 rmse_log checkpoint 未保存接受阈值；请显式传入 --draft-accept-threshold"
        )
    if config.score_variant != "rmse_log" and not 0 <= threshold <= 1:
        raise ValueError("score head 的接受阈值必须在 [0,1]")
    if config.score_variant == "rmse_log" and threshold < 0:
        raise ValueError("rmse_log 的接受阈值必须 >= 0")
    head = DiscrepancyHead(config).to(device=device, dtype=torch.float32)
    head.load_state_dict(state["head"])
    head.eval().requires_grad_(False)
    score_calibration = None
    score_calibrations = None
    if config.score_variant in {"quantile_score_delta", *MOTION_SCORE_VARIANTS}:
        calibration_states = state.get("score_calibrations")
        if calibration_states is None:
            legacy = state.get("score_calibration")
            calibration_states = None if legacy is None else {"reconstruction": legacy}
        if not isinstance(calibration_states, dict):
            raise ValueError("quantile-score checkpoint 缺少冻结的 CDF")
        if state.get("score_calibration_frozen") is False:
            raise ValueError("quantile-score checkpoint 的 CDF 仍在更新，不能用于正式推理")
        score_calibrations = {
            name: FrozenEmpiricalCDF.from_state_dict(value)
            for name, value in calibration_states.items()
        }
        required = {"reconstruction"}
        if config.score_variant in MOTION_SCORE_VARIANTS:
            required.update(MOTION_COMPONENT_NAMES)
        if not required.issubset(score_calibrations):
            raise ValueError(f"checkpoint 缺少 CDF: {sorted(required - score_calibrations.keys())}")
        score_calibration = score_calibrations["reconstruction"]
    return DiscrepancyScorer(
        head=head, threshold=float(threshold), score_calibration=score_calibration,
        score_calibrations=score_calibrations,
    )


def encode_prompt_to_cpu(runtime: dict[str, Any], prompt: str, device: Any) -> dict[str, Any]:
    torch = runtime["torch"]
    text_encoder = load_official_text_encoder(runtime, device)
    with torch.inference_mode():
        conditional_dict = text_encoder(text_prompts=[prompt])
        cpu_dict = {
            key: value.to(device="cpu", dtype=torch.bfloat16).contiguous()
            for key, value in conditional_dict.items()
        }
    del text_encoder, conditional_dict
    gc.collect()
    torch.cuda.empty_cache()
    return cpu_dict


def block_producer(block_index: int, k: int) -> str:
    # T, D x K, T, D x K, ... ; block 0 is always the target anchor.
    return "target" if block_index % (k + 1) == 0 else "draft"


def sample_target_draft_chunks(
    target: ChunkRunner,
    draft: ChunkRunner,
    noise: Any,
    k: int,
    scorer: DiscrepancyScorer | None = None,
    decision_log: list[dict[str, Any]] | None = None,
) -> tuple[list[Any], list[str], list[float | None]]:
    """Generate the seven chunks and commit the selected clean history.

    With no scorer this is the original fixed ``T,DxK`` policy.  With a scorer,
    the first chunk and every fallback are target anchors; up to ``K`` draft
    chunks are accepted only when their predicted *chunk maximum* relative RMSE
    is no greater than the calibrated threshold.
    """
    if scorer is not None:
        target.enable_hidden_capture(scorer.config.target_layers)
        draft.enable_hidden_capture([scorer.config.draft_layer])
    try:
        clean_chunks: list[Any] = []
        producers: list[str] = []
        scores: list[float | None] = []
        target_history: dict[int, Any] | None = None
        accepted_since_target = k
        for block_index in range(NUM_BLOCKS):
            start_frame = block_index * NUM_FRAME_PER_BLOCK
            end_frame = start_frame + NUM_FRAME_PER_BLOCK
            if scorer is None:
                producer_name = block_producer(block_index, k)
                producer = target if producer_name == "target" else draft
                print(
                    f"block {block_index + 1}/{NUM_BLOCKS}: "
                    f"latent[{start_frame}:{end_frame}] <- {producer_name}"
                )
                clean_chunk = producer.generate_chunk(noise[:, start_frame:end_frame], start_frame)
                score = None
            elif block_index == 0 or accepted_since_target >= k:
                print(
                    f"block {block_index + 1}/{NUM_BLOCKS}: "
                    f"latent[{start_frame}:{end_frame}] <- target anchor"
                )
                clean_chunk = target.generate_chunk(noise[:, start_frame:end_frame], start_frame)
                producer_name, score, accepted_since_target = "target", None, 0
                if decision_log is not None:
                    decision_log.append({
                        "block": block_index + 1,
                        "latent_range": [start_frame, end_frame],
                        "candidate": "target_anchor",
                        "result": "target",
                        "frame_scores": None,
                        "block_score": None,
                        "threshold": scorer.threshold,
                        "accepted": None,
                    })
            else:
                if target_history is None:
                    raise RuntimeError("discrepancy scorer has no committed target history")
                draft_chunk, draft_hidden = draft.generate_chunk(
                    noise[:, start_frame:end_frame], start_frame, capture_hidden=True
                )
                predicted = scorer.predict(target_history, draft_hidden)
                accepted, score, score_name = scorer.accepts(predicted)
                details = scorer.score_details(predicted)
                frame_scores = details["frame_scores"]
                if accepted:
                    clean_chunk, producer_name = draft_chunk, "draft(accepted)"
                    accepted_since_target += 1
                else:
                    # The candidate's denoising forwards only occupy the current
                    # cache slot.  This clean target commit below overwrites it
                    # before either model reads the next position.
                    clean_chunk = target.generate_chunk(noise[:, start_frame:end_frame], start_frame)
                    producer_name, accepted_since_target = "target(fallback)", 0
                if decision_log is not None:
                    decision_log.append({
                        "block": block_index + 1,
                        "latent_range": [start_frame, end_frame],
                        "candidate": "draft",
                        "result": producer_name,
                        "frame_scores": frame_scores,
                        **scorer.branch_score_record(details),
                        "block_score": float(score),
                        "score_name": score_name,
                        "threshold": scorer.threshold,
                        "accepted": bool(accepted),
                        "accepted_draft_count_after": accepted_since_target,
                    })
                print(
                    f"block {block_index + 1}/{NUM_BLOCKS}: "
                    f"latent[{start_frame}:{end_frame}] <- {producer_name}; "
                    f"{score_name}={score:.6f}, threshold={scorer.threshold:.6f}"
                    + scorer.format_score_details(details)
                )

            target_hidden = target.commit_clean_chunk(
                clean_chunk, start_frame, capture_hidden=scorer is not None
            )
            draft.commit_clean_chunk(clean_chunk, start_frame)
            if scorer is not None:
                if target_hidden is None:
                    raise RuntimeError("target clean commit did not return hidden states")
                target_history = target_hidden
            clean_chunks.append(clean_chunk)
            producers.append(producer_name)
            scores.append(score)
        return clean_chunks, producers, scores
    finally:
        if scorer is not None:
            target.disable_hidden_capture()
            draft.disable_hidden_capture()


def sample_target_draft_framewise_prefix(
    target: ChunkRunner,
    draft: ChunkRunner,
    noise: Any,
    k: int,
    scorer: DiscrepancyScorer,
    decision_log: list[dict[str, Any]] | None = None,
) -> tuple[list[Any], list[str], list[float | None]]:
    """Greedy frame-prefix acceptance with a target anchor after every partial.

    A draft always proposes a full three-frame chunk because that is the head's
    training layout.  Only its consecutive accepted prefix is committed.  If
    the prefix is shorter than the valid chunk, the next call starts exactly at
    that frame and is a *new* full target chunk; rejected draft frames are never
    replaced by a same-position target chunk.  The target anchor restores the
    head's required complete three-frame target-history feature before draft is
    scored again.  At the physical end only, independent Gaussian noise pads a
    short final call to three frames and padded output is discarded.
    """
    target.enable_hidden_capture(scorer.config.target_layers)
    draft.enable_hidden_capture([scorer.config.draft_layer])
    try:
        clean_chunks: list[Any] = []
        producers: list[str] = []
        scores: list[float | None] = []
        target_history: dict[int, Any] | None = None
        accepted_full_drafts = k  # Force the initial target anchor.
        current_frame = 0
        step = 0
        padded_noise: dict[tuple[int, int], Any] = {}

        def full_noise_at_current(valid_frames: int) -> tuple[Any, int]:
            actual = noise[:, current_frame:current_frame + valid_frames]
            padding = NUM_FRAME_PER_BLOCK - valid_frames
            if padding == 0:
                return actual, 0
            key = (current_frame, valid_frames)
            if key not in padded_noise:
                padded_noise[key] = target.torch.randn(
                    [1, padding, LATENT_CHANNELS, LATENT_HEIGHT, LATENT_WIDTH],
                    device=noise.device, dtype=noise.dtype,
                )
            return target.torch.cat((actual, padded_noise[key]), dim=1), padding

        while current_frame < NUM_OUTPUT_LATENT_FRAMES:
            step += 1
            valid_frames = min(NUM_FRAME_PER_BLOCK, NUM_OUTPUT_LATENT_FRAMES - current_frame)
            proposal_noise, tail_padding_frames = full_noise_at_current(valid_frames)
            start_frame = current_frame
            if target_history is None or accepted_full_drafts >= k:
                target_chunk = target.generate_chunk(proposal_noise, start_frame)
                emitted = target_chunk[:, :valid_frames]
                clean_chunks.append(emitted)
                producers.append(f"target({valid_frames}f)")
                current_frame += valid_frames
                accepted_full_drafts = 0
                record = {
                    "step": step,
                    "latent_range": [start_frame, current_frame],
                    "candidate": "target_anchor",
                    "result": "target",
                    "acceptance_policy": "frame_prefix",
                    "tail_padding_frames": tail_padding_frames,
                    "selected_target_frames": valid_frames,
                    "selected_draft_frames": 0,
                    "target_model_calls": 1,
                    "draft_model_calls": 0,
                }
                print(
                    f"step {step}: latent[{start_frame}:{current_frame}] <- target anchor "
                    f"(generated 3f, tail_pad={tail_padding_frames})"
                )
                # There is no later draft at a physical tail, hence no need to
                # cache or capture padded, non-emitted frames.
                if current_frame < NUM_OUTPUT_LATENT_FRAMES:
                    target_hidden = target.commit_clean_chunk(target_chunk, start_frame, capture_hidden=True)
                    draft.commit_clean_chunk(target_chunk, start_frame)
                    if target_hidden is None:
                        raise RuntimeError("target anchor did not return hidden states")
                    target_history = target_hidden
                score = None
            else:
                draft_chunk, draft_hidden = draft.generate_chunk(
                    proposal_noise, start_frame, capture_hidden=True
                )
                prediction = scorer.predict(target_history, draft_hidden)
                details = scorer.score_details(prediction)
                accepted_prefix, frame_scores, frame_accepted, score_name = scorer.accepts_frame_prefix(
                    prediction, valid_frames
                )
                fully_accepted = accepted_prefix == valid_frames
                if accepted_prefix:
                    prefix = draft_chunk[:, :accepted_prefix]
                    clean_chunks.append(prefix)
                    producers.append(f"draft({accepted_prefix}f)")
                    # Partial commits deliberately do not request target hidden
                    # states: the head only accepts complete 3-frame histories.
                    if not fully_accepted:
                        target.commit_clean_chunk(prefix, start_frame)
                        draft.commit_clean_chunk(prefix, start_frame)
                    current_frame += accepted_prefix
                if fully_accepted:
                    accepted_full_drafts += 1
                    if current_frame < NUM_OUTPUT_LATENT_FRAMES:
                        # valid_frames is three whenever another frame remains.
                        target_hidden = target.commit_clean_chunk(draft_chunk, start_frame, capture_hidden=True)
                        draft.commit_clean_chunk(draft_chunk, start_frame)
                        if target_hidden is None:
                            raise RuntimeError("accepted draft did not return target hidden states")
                        target_history = target_hidden
                    result = "draft_full"
                else:
                    # The next loop generates a fresh target chunk from exactly
                    # current_frame, rather than regenerating this proposal's tail.
                    accepted_full_drafts = k
                    target_history = None
                    result = "draft_prefix" if accepted_prefix else "draft_rejected"
                record = {
                    "step": step,
                    "latent_range": [start_frame, start_frame + valid_frames],
                    "candidate": "draft",
                    "result": result,
                    "acceptance_policy": "frame_prefix",
                    "frame_scores": frame_scores[:valid_frames],
                    **scorer.branch_score_record(details, valid_frames),
                    "frame_accepted": frame_accepted,
                    "accepted_prefix_frames": accepted_prefix,
                    "score_name": score_name,
                    "threshold": scorer.threshold,
                    "tail_padding_frames": tail_padding_frames,
                    "selected_target_frames": 0,
                    "selected_draft_frames": accepted_prefix,
                    "target_model_calls": 0,
                    "draft_model_calls": 1,
                    "full_draft_streak_after": accepted_full_drafts,
                }
                print(
                    f"step {step}: draft latent[{start_frame}:{start_frame + valid_frames}] "
                    f"scores={frame_scores[:valid_frames]}, accepted={frame_accepted}, "
                    f"prefix={accepted_prefix}, result={result}"
                    + scorer.format_score_details(details, valid_frames)
                )
                score = sum(frame_scores[:valid_frames]) / valid_frames
            if decision_log is not None:
                decision_log.append(record)
            scores.append(score)
        return clean_chunks, producers, scores
    finally:
        target.disable_hidden_capture()
        draft.disable_hidden_capture()


def summarize_target_draft_generation(
    producers: list[str], decision_log: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Return both emitted-chunk and actual model-call counts for one video.

    A rejected scorer proposal consumes one draft call *and* one target fallback
    call, while only the fallback appears in the emitted video.  Keeping both
    counts prevents an apparent draft ratio from hiding rejected-proposal cost.
    """
    framewise = decision_log is not None and any(
        record.get("acceptance_policy") == "frame_prefix" for record in decision_log
    )
    selected_target = sum(producer.startswith("target") for producer in producers)
    selected_draft = sum(producer.startswith("draft") for producer in producers)
    if framewise:
        selected_target_frames = sum(int(record.get("selected_target_frames", 0)) for record in decision_log)
        selected_draft_frames = sum(int(record.get("selected_draft_frames", 0)) for record in decision_log)
        target_calls = sum(int(record.get("target_model_calls", 0)) for record in decision_log)
        draft_attempts = sum(int(record.get("draft_model_calls", 0)) for record in decision_log)
        accepted_draft_chunks = sum(record.get("result") == "draft_full" for record in decision_log)
        rejected_draft = sum(
            record.get("candidate") == "draft" and record.get("result") != "draft_full"
            for record in decision_log
        )
    else:
        selected_target_frames = selected_target * NUM_FRAME_PER_BLOCK
        selected_draft_frames = selected_draft * NUM_FRAME_PER_BLOCK
        target_calls = selected_target
        draft_attempts = (
            sum(record.get("candidate") == "draft" for record in decision_log)
            if decision_log is not None else selected_draft
        )
        accepted_draft_chunks = selected_draft
        rejected_draft = (
            sum(
                record.get("candidate") == "draft" and not record.get("accepted")
                for record in decision_log
            ) if decision_log is not None else 0
        )
    return {
        "selected_target_chunks": selected_target,
        "selected_draft_chunks": selected_draft,
        "selected_total_chunks": len(producers),
        "selected_target_frames": selected_target_frames,
        "selected_draft_frames": selected_draft_frames,
        "selected_total_frames": selected_target_frames + selected_draft_frames,
        "selected_target_chunk_equivalents": selected_target_frames / NUM_FRAME_PER_BLOCK,
        "selected_draft_chunk_equivalents": selected_draft_frames / NUM_FRAME_PER_BLOCK,
        "accepted_draft_frames": selected_draft_frames,
        "target_model_calls": target_calls,
        "draft_model_calls": draft_attempts,
        "total_model_calls": target_calls + draft_attempts,
        "accepted_draft_chunks": accepted_draft_chunks,
        "rejected_draft_proposals": rejected_draft,
        "producer_sequence": producers,
    }


def write_generation_stats(path: Path, record: dict[str, Any]) -> None:
    """Atomically persist a single video's target/draft accounting record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_decision_log(
    path: Path, metadata: dict[str, Any], decisions: list[dict[str, Any]],
) -> None:
    """Atomically write one JSONL record per scorer decision, plus metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps({"type": "metadata", **metadata}, ensure_ascii=False) + "\n")
        for decision in decisions:
            stream.write(json.dumps(decision, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def generation_stats_path_for_video(output_path: Path) -> Path:
    """Keep per-video accounting JSON separate from MP4 and latent files."""
    return output_path.parent / "generation_stats" / f"{output_path.name}.json"


def run_target_draft(
    runtime: dict[str, Any], prompt: str, seed: int, k: int, device: Any, output_path: Path,
    scorer: DiscrepancyScorer | None = None,
    decision_log_path: Path | None = None,
    generation_stats_path: Path | None = None,
    framewise_scorer: bool = False,
) -> None:
    torch = runtime["torch"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Encode once, then free UMT5 before the 14B + 1.3B transformers and both KV caches coexist.
    prompt_cpu = encode_prompt_to_cpu(runtime, prompt, device)

    target_transformer = load_transformer(
        runtime,
        TARGET_CKPT,
        TARGET_MODEL_NAME,
        fuse_qkv=True,
        device=device,
    )
    draft_transformer = load_transformer(
        runtime,
        DRAFT_CKPT,
        DRAFT_MODEL_NAME,
        fuse_qkv=False,
        device=device,
    )

    target_pipeline = make_pipeline(
        runtime,
        target_transformer,
        TARGET_DENOISING_STEPS,
        TARGET_WARP_DENOISING_STEPS,
        device,
    )
    draft_pipeline = make_pipeline(
        runtime,
        draft_transformer,
        DRAFT_DENOISING_STEPS,
        DRAFT_WARP_DENOISING_STEPS,
        device,
    )

    conditional_dict = {
        key: value.to(device=device, dtype=torch.bfloat16).contiguous()
        for key, value in prompt_cpu.items()
    }
    target = ChunkRunner("target", target_transformer, target_pipeline, conditional_dict, torch, device)
    draft = ChunkRunner("draft", draft_transformer, draft_pipeline, conditional_dict, torch, device)
    framewise_cache_frames = NUM_OUTPUT_LATENT_FRAMES + NUM_FRAME_PER_BLOCK - 1
    target.reset_cache(framewise_cache_frames if framewise_scorer else None)
    draft.reset_cache(framewise_cache_frames if framewise_scorer else None)

    # Reset immediately before sampling so the initial 21-frame noise matches the target-only baseline for the same seed.
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    noise = torch.randn(
        [1, NUM_OUTPUT_LATENT_FRAMES, LATENT_CHANNELS, LATENT_HEIGHT, LATENT_WIDTH],
        device=device,
        dtype=torch.bfloat16,
    )

    decision_log: list[dict[str, Any]] | None = [] if scorer is not None else None
    with torch.inference_mode():
        if framewise_scorer:
            if scorer is None:
                raise ValueError("--framewise-scorer 需要 --discrepancy-head-checkpoint")
            clean_chunks, producers, _ = sample_target_draft_framewise_prefix(
                target, draft, noise, k, scorer, decision_log
            )
        else:
            clean_chunks, producers, _ = sample_target_draft_chunks(
                target, draft, noise, k, scorer, decision_log
            )

    latents = torch.cat(clean_chunks, dim=1)
    if latents.shape[1] != NUM_OUTPUT_LATENT_FRAMES:
        raise RuntimeError(f"unexpected latent length: {latents.shape[1]}")
    print("producer sequence:", " -> ".join(producers))

    if generation_stats_path is not None:
        stats = summarize_target_draft_generation(producers, decision_log)
        stats.update({
            "format": "self_forcing_generation_chunk_stats_v1",
            "video": output_path.name,
            "prompt": prompt,
            "seed": seed,
            "k": k,
            "score_variant": scorer.config.score_variant if scorer is not None else None,
            "threshold": scorer.threshold if scorer is not None else None,
            "acceptance_policy": "frame_prefix" if framewise_scorer else "worst_frame_per_chunk",
        })
        write_generation_stats(generation_stats_path, stats)
        print(
            "chunk stats: "
            f"selected target_frames={stats['selected_target_frames']}, "
            f"draft_frames={stats['selected_draft_frames']}; "
            f"calls target={stats['target_model_calls']}, "
            f"draft={stats['draft_model_calls']}"
        )

    if decision_log_path is not None and decision_log is not None:
        write_decision_log(decision_log_path, {
            "prompt": prompt,
            "seed": seed,
            "k": k,
            "score_variant": scorer.config.score_variant if scorer is not None else None,
            "threshold": scorer.threshold if scorer is not None else None,
            "acceptance_policy": "frame_prefix" if framewise_scorer else "worst_frame_per_chunk",
        }, decision_log)
        print(f"decision log: {decision_log_path}")

    target.release_cache()
    draft.release_cache()
    del target, draft, target_pipeline, draft_pipeline, noise, clean_chunks
    gc.collect()
    torch.cuda.empty_cache()

    vae = runtime["WanVAEWrapper"]()
    vae.eval().to(dtype=torch.bfloat16)
    vae.requires_grad_(False)
    vae.to(device)
    with torch.inference_mode():
        video = vae.decode_to_pixel(latents, use_cache=False)
        video = (video * 0.5 + 0.5).clamp(0, 1)
    if hasattr(vae.model, "clear_cache"):
        vae.model.clear_cache()
    save_video(torch, video, output_path)


def main() -> None:
    args = parse_args()
    validate(args)
    runtime = import_runtime()
    torch = runtime["torch"]
    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA GPU")

    device = torch.device("cuda")
    prompt = read_prompt(args.prompt_index)
    output_path = video_output_path(args.mode, prompt, args.k, args.output_tag)

    print(f"prompt index: {args.prompt_index}")
    print(f"prompt: {prompt}")
    print(f"seed: {args.seed}")
    print(f"fixed latent frames: {NUM_OUTPUT_LATENT_FRAMES}")
    print(f"fixed chunk size: {NUM_FRAME_PER_BLOCK}")
    print(f"fixed FPS: {FPS}")

    if args.mode == "target_only":
        if args.framewise_scorer:
            raise ValueError("--framewise-scorer 只适用于 --mode target_draft")
        run_target_only(runtime, prompt, args.seed, device, output_path)
    else:
        print(f"K: {args.k}")
        scorer = None
        if args.discrepancy_head_checkpoint:
            scorer = load_discrepancy_scorer(
                args.discrepancy_head_checkpoint, args.draft_accept_threshold, device
            )
            print(
                "discrepancy head: "
                f"{args.discrepancy_head_checkpoint}; accept threshold={scorer.threshold}"
            )
            if scorer.score_calibration is not None:
                boundary = scorer.score_calibration.rmse_at_score_threshold(scorer.threshold)
                print(
                    "reconstruction quantile calibration: "
                    f"samples={scorer.score_calibration.sorted_rmse.numel()}; "
                    f"threshold corresponds to reconstruction RMSE≈{boundary:.6f}"
                )
        decision_log_path = output_path.with_suffix(".decisions.jsonl") if scorer is not None else None
        generation_stats_path = generation_stats_path_for_video(output_path)
        run_target_draft(
            runtime, prompt, args.seed, args.k, device, output_path, scorer,
            decision_log_path, generation_stats_path, args.framewise_scorer,
        )


if __name__ == "__main__":
    main()

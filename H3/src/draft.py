"""Wan1.3B draft conditioned on aligned H3 history.

The backbone, LoRA, and per-layer fusion are the v9 draft. This module changes
the forward contract to one 5-frame chunk, which is one H3 full chunk. The
base Wan weights do not encode the chunk length; ``num_frame_per_block`` is a
runtime attribute, and this attention path does not use v9's fast-context
cache (that cache multiplies positions by 3).
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import torch
from torch import nn

from h3_common import V9_DIR, ensure_python_path, resolve_path
from feature_fusion import added_fusion_parameter_names, fusion_config, install_h3_fusion


TRAINING_FORMAT = "h3_wan_draft_checkpoint_v1"
FINAL_FORMAT = "h3_wan_draft_final_v1"
CHUNK_FRAMES = 5
_LINEAR_FORWARD = nn.Linear.forward
_H20_LINEAR_GUARD = False


def install_h20_linear_guard() -> None:
    """Run oversized bf16/fp16 GEMMs in fp32 on this H20.

    CUDA 12.1 cuBLAS raises SIGFPE when both the output rows and the reduction
    dim are large (Wan FFN 8960x1536 and the 9216x1536 time projection). The
    same shape in fp32 completes. Rank-32 LoRA stays on the half kernel.
    """
    global _H20_LINEAR_GUARD
    if _H20_LINEAR_GUARD:
        return
    half = (torch.bfloat16, torch.float16)

    def forward(self: nn.Linear, value: torch.Tensor) -> torch.Tensor:
        weight = self.weight
        autocast_half = torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() in half
        if (
            value.is_cuda
            and weight.ndim == 2
            and weight.shape[0] >= 1760
            and weight.shape[1] >= 513
            and (weight.dtype in half or autocast_half)
        ):
            out_dtype = torch.get_autocast_gpu_dtype() if autocast_half else weight.dtype
            bias = None if self.bias is None else self.bias.float()
            with torch.autocast("cuda", enabled=False):
                projected = torch.nn.functional.linear(value.float(), weight.float(), bias)
            return projected.to(dtype=out_dtype)
        return _LINEAR_FORWARD(self, value)

    nn.Linear.forward = forward
    _H20_LINEAR_GUARD = True


def _import_v9():
    ensure_python_path()
    import sys
    if str(V9_DIR) not in sys.path:
        sys.path.insert(0, str(V9_DIR))
    from model import SelfForcingV9Draft, adapter_spec_from_config, draft_layer_stride_from_config
    from runtime import configured_draft_base_info, load_configured_draft_transformer, speculative as impl
    return (
        SelfForcingV9Draft, adapter_spec_from_config, draft_layer_stride_from_config,
        configured_draft_base_info, load_configured_draft_transformer, impl,
    )


class H3WanDraft(nn.Module):
    """Thin owner around the v9 draft so callers do not touch its attention."""

    def __init__(self, inner: nn.Module, chunk_frames: int = CHUNK_FRAMES) -> None:
        super().__init__()
        self.inner = inner
        self.chunk_frames = int(chunk_frames)
        self.mixed_precision = True
        self.history_cache_bytes = 1024 * 1024 * 1024
        self.native_history = hasattr(inner, "h3_feature_adapter")
        self._cache_shared_features = False
        self._shared_history_cache = None
        if self.chunk_frames < 1:
            raise ValueError("chunk_frames must be positive")

    @property
    def blocks(self):
        return self.inner.blocks

    @property
    def transformer(self):
        return self.inner.transformer

    def configure_trainable(self, scope: str, freeze_interfaces: bool = True) -> None:
        self.inner.configure_trainable(scope, freeze_interfaces)
        if self.native_history:
            # v9 first freezes the whole inner model and only enables its
            # per-block fusion/LoRA. Explicitly enable the shared adapter too.
            self.inner.h3_feature_adapter.requires_grad_(True).float()

    def parameters(self, recurse: bool = True):
        return self.inner.parameters(recurse)

    def named_parameters(self, prefix: str = "", recurse: bool = True):
        return self.inner.named_parameters(prefix, recurse)

    def state_dict(self, *args, **kwargs):
        return self.inner.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, strict: bool = True):
        return self.inner.load_state_dict(state_dict, strict=strict)

    def train(self, mode: bool = True):
        self.inner.train(mode)
        return super().train(mode)

    def eval(self):
        return self.train(False)

    def set_history(
        self, contexts: list[torch.Tensor] | tuple[torch.Tensor, ...],
        history_frames: tuple[int, ...],
    ) -> None:
        for block in self.blocks:
            block.self_attn.set_history(contexts, history_frames)

    def clear_history(self) -> None:
        self._shared_history_cache = None
        for block in self.blocks:
            block.self_attn.clear_history()

    def prepare_history(self, contexts, history_frames, output_dtype):
        if not self.native_history:
            return contexts
        signature = (tuple((id(value), value.shape, value.stride()) for value in contexts),
                     tuple(history_frames), output_dtype)
        use_cache = self._cache_shared_features and not self.training and not torch.is_grad_enabled()
        if use_cache and self._shared_history_cache is not None:
            saved_signature, _inputs, prepared = self._shared_history_cache
            if signature == saved_signature:
                return prepared
        adapter = self.inner.h3_feature_adapter
        source_tokens = adapter.source_hw[0] * adapter.source_hw[1]
        target_tokens = adapter.target_hw[0] * adapter.target_hw[1]
        groups = {}
        for index, (value, frames) in enumerate(zip(contexts, history_frames)):
            if value.ndim != 3 or value.shape[1] != frames * source_tokens:
                raise ValueError("raw H3 history must match its native spatial grid and prefix length")
            key = (value.untyped_storage().data_ptr(), value.storage_offset(), value.stride())
            groups.setdefault(key, []).append(index)
        prepared = [None] * len(contexts)
        for indices in groups.values():
            longest = max(indices, key=lambda index: history_frames[index])
            # Never convolve across trajectories. Prefix equivalence follows
            # from channel-only norms, tokenwise MLPs and left-padded time conv.
            complete = adapter(contexts[longest], output_dtype)
            for index in indices:
                prepared[index] = complete[:, :history_frames[index] * target_tokens]
        if use_cache:
            self._shared_history_cache = (signature, tuple(contexts), prepared)
        return prepared

    @contextmanager
    def cached_history(self):
        """Reuse history projections inside one frozen chunk, then release them."""
        attentions = [block.self_attn for block in self.blocks]
        enabled = not self.training and not torch.is_grad_enabled()
        budget = {"remaining": self.history_cache_bytes}
        self.clear_history()
        self._cache_shared_features = enabled
        for attention in attentions:
            attention.cache_history = enabled
            attention.cache_budget = budget
        try:
            yield
        finally:
            self._cache_shared_features = False
            for attention in attentions:
                attention.cache_history = False
                attention.cache_budget = None
            self.clear_history()

    def forward(
        self, noisy_chunk: torch.Tensor, timestep: torch.Tensor, prompt_embeds: torch.Tensor,
        contexts: list[torch.Tensor] | tuple[torch.Tensor, ...],
        history_frames: list[int] | tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        frames = self.chunk_frames
        if noisy_chunk.ndim != 5 or noisy_chunk.shape[1] != frames:
            raise ValueError(f"noisy_chunk must be [B, {frames}, C, H, W]")
        batch = noisy_chunk.shape[0]
        history = tuple(int(value) for value in history_frames)
        if len(history) != batch or len(contexts) != batch:
            raise ValueError("history must contain one entry per packed chunk")
        if timestep.shape != (batch, frames):
            raise ValueError(f"timestep must be [B, {frames}]")
        cache = [None] * len(self.blocks)
        autocast = torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.mixed_precision) if noisy_chunk.is_cuda else nullcontext()
        with autocast:
            prepared = self.prepare_history(contexts, history, noisy_chunk.dtype)
            self.set_history(prepared, history)
            return self._forward_packed(noisy_chunk, timestep, prompt_embeds, cache)

    def _forward_packed(self, packed, packed_timestep, prompt_embeds, cache):
        flow, prediction = self.transformer(
            noisy_image_or_video=packed,
            conditional_dict={"prompt_embeds": prompt_embeds},
            timestep=packed_timestep,
            kv_cache=cache,
            crossattn_cache=[None] * len(self.blocks),
            current_start=0,
        )
        frames = self.chunk_frames
        return flow[:, -frames:], prediction[:, -frames:]


def _set_chunk_frames(transformer: nn.Module, frames: int) -> None:
    seen = []
    current: Any = transformer
    for _ in range(4):
        seen.append(current)
        if hasattr(current, "num_frame_per_block"):
            current.num_frame_per_block = int(frames)
        current = getattr(current, "model", None)
        if current is None or current in seen:
            break


def build_draft(runtime: dict, cfg: dict, device: torch.device, *, adapter_override: dict | None = None) -> H3WanDraft:
    install_h20_linear_guard()
    from history_adapter import install_h3_attention

    (
        SelfForcingV9Draft, adapter_spec_from_config, draft_layer_stride_from_config,
        _base, load_configured_draft_transformer, _impl,
    ) = _import_v9()
    frames = int(cfg.get("wan_chunk_frames", CHUNK_FRAMES))
    transformer = load_configured_draft_transformer(runtime, cfg, device)
    _set_chunk_frames(transformer, frames)
    if not bool(cfg.get("mixed_precision", True)):
        transformer.to(dtype=torch.float32)
    transformer.model.gradient_checkpointing = bool(cfg.get("gradient_checkpointing", True))
    spec = adapter_override if adapter_override is not None else adapter_spec_from_config(cfg)
    inner = SelfForcingV9Draft(
        transformer, int(cfg["target_dim"]), [int(value) for value in cfg["target_layers"]],
        draft_layer_stride=draft_layer_stride_from_config(cfg),
        adapter_spec=spec,
    ).to(device)
    install_h3_attention(inner)
    # New modules are registered under inner so DDP, optimizer, checkpoints
    # and the existing canonical weight hashing all own them automatically.
    install_h3_fusion(inner, cfg)
    inner.to(device)
    model = H3WanDraft(inner, frames)
    model.mixed_precision = bool(cfg.get("mixed_precision", True))
    model.target_history_source = str(cfg.get("target_history_source", "offline_features"))
    if model.target_history_source not in {"live_target_commit", "offline_features"}:
        raise ValueError("invalid target_history_source")
    cache_mb = int(cfg.get("draft_history_cache_mb", 1024))
    if cache_mb < 0:
        raise ValueError("draft_history_cache_mb must be >= 0")
    model.history_cache_bytes = cache_mb * 1024 * 1024
    return model


def trainable_state(model: H3WanDraft) -> dict[str, torch.Tensor]:
    names = {name for name, parameter in model.inner.named_parameters() if parameter.requires_grad}
    return {name: value.detach().cpu() for name, value in model.inner.state_dict().items() if name in names}


def canonicalize_draft(model, cfg):
    """Use the same merged, materialized weights for Final and LoRA inference."""
    from merge_lora import materialize_adaln_deltas, merge_lora_children
    merge_lora_children(model.inner)
    materialize_adaln_deltas(model.inner)
    dtype = torch.bfloat16 if bool(cfg.get("mixed_precision", True)) else torch.float32
    model.inner.to(dtype=dtype).eval().requires_grad_(False)
    model.eval()
    return model


def final_block_count(payload):
    """Old H3 exports lack topology; their complete state still defines it."""
    prefix = "transformer.model.blocks."
    indices = {int(key[len(prefix):].split(".")[0]) for key in payload["model"] if key.startswith(prefix)}
    if not indices or indices != set(range(len(indices))):
        raise ValueError("final draft block state is missing or non-contiguous")
    count = len(indices)
    declared = payload.get("draft_topology", {}).get("num_blocks", count)
    if declared != count:
        raise ValueError("final topology does not match its full model state")
    return count


def load_draft_checkpoint(path: str | Path, cfg: dict, device: torch.device, *, for_training=False,
                          upgrade_fusion=False) -> tuple[H3WanDraft, dict[str, Any]]:
    """Load either a LoRA training checkpoint or a merged final draft."""
    payload = torch.load(resolve_path(path), map_location="cpu", weights_only=False)
    kind = payload.get("format")
    saved = dict(payload.get("config", cfg))
    allowed_missing = set()
    if upgrade_fusion:
        if (not for_training or kind != TRAINING_FORMAT
                or fusion_config(saved)["history_fusion"] != "v9"
                or fusion_config(cfg)["history_fusion"] != "enhanced_v1"):
            raise ValueError("only an explicit training warm start may upgrade v9 fusion to enhanced_v1")
        saved.update(fusion_config(cfg))
        saved["h3_fusion_gradient_checkpointing"] = bool(cfg.get("h3_fusion_gradient_checkpointing", True))
    from geometry import geometry_from_config
    if geometry_from_config(saved) != geometry_from_config(cfg):
        raise ValueError("checkpoint/runtime geometry differs")
    for key in ("target_layers", "target_dim", "draft_dim"):
        if saved.get(key) != cfg.get(key):
            raise ValueError(f"checkpoint/runtime mismatch: {key}")
    # Cache capacity is a runtime memory setting, not checkpoint architecture.
    if "draft_history_cache_mb" in cfg:
        saved["draft_history_cache_mb"] = cfg["draft_history_cache_mb"]
    if kind == FINAL_FORMAT:
        if for_training:
            raise ValueError("training resume needs a LoRA training checkpoint")
        saved = dict(saved)
        saved["adapter_type"] = "full"
        saved["enhanced_lora"] = False
        runtime = _import_v9()[-1].import_runtime()
        # Reuse v9's architecture-only construction, with the exact saved count.
        from final_checkpoint import _meta_draft_wrapper
        from history_adapter import install_h3_attention
        install_h20_linear_guard()
        count = final_block_count(payload)
        transformer = _meta_draft_wrapper(runtime, num_blocks=count, cfg=saved)
        _set_chunk_frames(transformer, int(saved.get("wan_chunk_frames", CHUNK_FRAMES)))
        inner_type = _import_v9()[0]
        with torch.device("meta"):
            inner = inner_type(transformer, int(saved["target_dim"]), saved["target_layers"],
                               draft_layer_stride=1, adapter_spec={"adapter_type": "full"})
            install_h3_attention(inner)
            install_h3_fusion(inner, saved)
        model = H3WanDraft(inner, int(saved.get("wan_chunk_frames", CHUNK_FRAMES)))
        missing, unexpected = model.inner.load_state_dict(payload["model"], strict=True, assign=True)
        if missing or unexpected:
            raise RuntimeError(f"final draft mismatch: missing={missing}, unexpected={unexpected}")
        model.to(device=device)
        model.mixed_precision = bool(saved.get("mixed_precision", True))
        model.target_history_source = str(saved.get("target_history_source", "offline_features"))
        model.history_cache_bytes = int(saved.get("draft_history_cache_mb", 1024)) * 1024 * 1024
        transformer.model.gradient_checkpointing = bool(saved.get("gradient_checkpointing", True))
    elif kind == TRAINING_FORMAT:
        runtime = _import_v9()[-1].import_runtime()
        model = build_draft(runtime, saved, device)
        model.configure_trainable(
            str(saved.get("trainable_scope", "attention")),
            bool(saved.get("freeze_draft_interfaces", True)),
        )
        if upgrade_fusion:
            allowed_missing = added_fusion_parameter_names(model.inner)
        missing, unexpected = model.load_state_dict(payload["trainable"], strict=False)
        trainable_names = {name for name, parameter in model.inner.named_parameters() if parameter.requires_grad}
        bad = [name for name in missing if name in trainable_names and name not in allowed_missing]
        if bad or unexpected:
            raise RuntimeError(f"draft checkpoint mismatch: missing={bad}, unexpected={unexpected}")
    else:
        raise ValueError(f"unrecognized draft checkpoint format: {kind}")
    if not for_training:
        canonicalize_draft(model, saved)
    model.noise_pairing = str(cfg.get("noise_pairing", "independent_v1"))
    from paired_noise import NOISE_PAIRING
    if model.noise_pairing not in {NOISE_PAIRING, "independent_v1"}:
        raise ValueError("unsupported noise_pairing")
    model.eval()
    return model, payload

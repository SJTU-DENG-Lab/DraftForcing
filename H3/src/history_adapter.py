"""Align H3 hidden tokens onto Wan's grid, then inject them as K/V.

The baseline uses parameter-free spatial alignment and v9 block fusion. With
enhanced_v1, Draft performs shared learned alignment first, then this exact
attention path consumes the enhanced per-block fusion. Both retain Wan's
history token count, self-attention/context K/V projections and RoPE.

One Wan forward is one H3 chunk, so there is no second clean Wan chunk packed
in front of the noisy frames.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from geometry import Geometry


def align_hidden(
    tokens: torch.Tensor,
    source_thw: tuple[int, int, int],
    target_thw: tuple[int, int, int],
) -> torch.Tensor:
    """Resample ``[source_t * source_h * source_w, dim]`` onto the target grid.

    Token order is time-major, then height, then width.
    """
    if tokens.ndim != 2:
        raise ValueError("hidden tokens must be [tokens, dim]")
    source_t, source_h, source_w = source_thw
    target_t, target_h, target_w = target_thw
    source_tokens = source_t * source_h * source_w
    if tokens.shape[0] != source_tokens or min(source_thw) < 1 or min(target_thw) < 1:
        raise ValueError(
            f"cannot align {tuple(tokens.shape)} from {source_thw} onto {target_thw}"
        )
    if source_thw == target_thw:
        return tokens
    volume = tokens.view(1, source_t, source_h, source_w, tokens.shape[-1])
    volume = volume.permute(0, 4, 1, 2, 3).float()
    resized = F.interpolate(
        volume, size=(target_t, target_h, target_w), mode="trilinear", align_corners=False,
    )
    return resized.permute(0, 2, 3, 4, 1).reshape(target_t * target_h * target_w, tokens.shape[-1]).to(tokens.dtype)


def stack_aligned_history(
    layer_tokens: list[torch.Tensor],
    source_thw: tuple[int, int, int],
    target_thw: tuple[int, int, int],
) -> torch.Tensor:
    """Return ``[layers, target_tokens, dim]`` for one Wan forward."""
    if not layer_tokens:
        raise ValueError("H3 history needs at least one layer")
    aligned = [align_hidden(tokens, source_thw, target_thw) for tokens in layer_tokens]
    return torch.stack(aligned, dim=0)


def history_thw(geometry: Geometry, frames: int, *, target: bool) -> tuple[int, int, int]:
    height, width = geometry.target_patch_hw if target else geometry.wan_patch_hw
    return frames, height, width


def _sdpa(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Attention on ``[1, tokens, heads, dim]`` tensors."""
    output = F.scaled_dot_product_attention(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
    )
    return output.transpose(1, 2)


class H3HistoryAttention(nn.Module):
    """v9 heterogeneous attention. H3 alignment is applied before this module."""

    def __init__(
        self, q: nn.Module, k: nn.Module, v: nn.Module, o: nn.Module,
        context_k: nn.Module, context_v: nn.Module, fusion: nn.Module,
        norm_q: nn.Module, norm_k: nn.Module, dim: int, num_heads: int, head_dim: int,
    ) -> None:
        super().__init__()
        self.q, self.k, self.v, self.o = q, k, v, o
        self.context_k, self.context_v = context_k, context_v
        self.fusion = fusion
        self.norm_q, self.norm_k = norm_q, norm_k
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self._contexts: tuple[torch.Tensor, ...] | None = None
        self._history_frames: tuple[int, ...] | None = None
        self.cache_history = False
        self.cache_budget: dict[str, int] | None = None
        self._context_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    def set_history(
        self, contexts: list[torch.Tensor] | tuple[torch.Tensor, ...],
        history_frames: tuple[int, ...],
    ) -> None:
        if len(contexts) != len(history_frames):
            raise ValueError("each packed chunk needs its own H3 history")
        if (self._contexts is None or len(contexts) != len(self._contexts)
                or any(left is not right for left, right in zip(contexts, self._contexts))
                or tuple(history_frames) != self._history_frames):
            self._context_cache.clear()
        self._contexts = tuple(contexts)
        self._history_frames = tuple(int(value) for value in history_frames)

    def clear_history(self) -> None:
        self._contexts = None
        self._history_frames = None
        self._context_cache.clear()

    def forward(
        self, x: torch.Tensor, seq_lens: torch.Tensor, grid_sizes: torch.Tensor,
        freqs: torch.Tensor, block_mask: Any, kv_cache: Any = None,
        current_start: int = 0, cache_start: int | None = None,
    ) -> torch.Tensor:
        del seq_lens, block_mask, kv_cache, current_start, cache_start
        if self._contexts is None or self._history_frames is None:
            raise RuntimeError("H3 history was not installed before the Wan forward")
        batch, _tokens, _dim = x.shape
        if len(self._contexts) != batch:
            raise ValueError("H3 history batch does not match the Wan batch")
        if batch > 1:
            return self._forward_packed(x, grid_sizes, freqs)
        outputs = [
            self._forward_one(
                x[index:index + 1], grid_sizes[index:index + 1], freqs,
                self._contexts[index], self._history_frames[index],
            )
            for index in range(batch)
        ]
        return torch.cat(outputs, dim=0)

    def _forward_packed(self, x, grid_sizes, freqs):
        """Use v9's shared prefix projection and isolated varlen FA kernel."""
        from model import V9HeterogeneousSelfAttention
        if x.is_cuda:
            try:
                from flash_attn import flash_attn_varlen_func  # noqa: F401
            except ImportError as exc:
                raise RuntimeError("packed H3 position training requires FlashAttention-2") from exc
        # Prefixes of one trajectory are views with the same storage, offset
        # and layer stride. Separate trajectories never share these keys.
        keys = [(c.untyped_storage().data_ptr(), c.storage_offset(), c.stride())
                for c in self._contexts]
        groups = {key: index for index, key in enumerate(dict.fromkeys(keys))}
        self._target_layers = self._contexts
        self._positions = self._history_frames
        self._context_frame_starts = self._history_frames
        self._context_group_ids = tuple(groups[key] for key in keys)
        self._capture_scorer_history = False
        try:
            return V9HeterogeneousSelfAttention.forward(self, x, None, grid_sizes, freqs, None)
        finally:
            # Keep original H3 history until backward/checkpoint recomputation;
            # these aliases hold no cross-step autograd cache.
            self._target_layers = self._positions = self._context_group_ids = None
            self._context_frame_starts = None

    def _forward_one(
        self, x: torch.Tensor, grid: torch.Tensor, freqs: torch.Tensor,
        context: torch.Tensor, history_frames: int,
    ) -> torch.Tensor:
        from wan.modules.causal_model import causal_rope_apply

        spatial_h, spatial_w = int(grid[0, 1]), int(grid[0, 2])
        tokens_per_frame = spatial_h * spatial_w
        tokens = x.shape[1]
        if tokens_per_frame < 1 or tokens % tokens_per_frame:
            raise ValueError("Wan tokens are not a whole number of frames")
        expected_context = history_frames * tokens_per_frame
        if context.ndim != 3 or context.shape[1] != expected_context:
            raise ValueError(
                f"aligned H3 history has {tuple(context.shape)}, expected "
                f"[layers, {expected_context}, dim]"
            )

        heads = self.num_heads
        query = self.norm_q(self.q(x)).view(1, tokens, heads, self.head_dim)
        key = self.norm_k(self.k(x)).view(1, tokens, heads, self.head_dim)
        value = self.v(x).view(1, tokens, heads, self.head_dim)
        query = causal_rope_apply(query, grid, freqs, start_frame=history_frames).type_as(value)
        key = causal_rope_apply(key, grid, freqs, start_frame=history_frames).type_as(value)

        # The rollout opens this cache only for a single eval/no-grad chunk.
        # Training (including checkpoint recomputation) always builds fresh K/V.
        use_cache = self.cache_history and not self.training and not torch.is_grad_enabled()
        cache_key = (id(context), history_frames, spatial_h, spatial_w, x.dtype, value.dtype,
                     grid.device, grid.dtype, id(freqs))
        cached = self._context_cache.get(cache_key) if use_cache else None
        if expected_context and cached is not None:
            context_key, context_value = cached
        elif expected_context:
            fused = self.fusion(context.unsqueeze(0)).squeeze(0).to(dtype=x.dtype)
            context_key = self.norm_k(self.context_k(fused)).view(1, expected_context, heads, self.head_dim)
            context_value = self.context_v(fused).view(1, expected_context, heads, self.head_dim)
            context_grid = torch.tensor(
                [[history_frames, spatial_h, spatial_w]], device=grid.device, dtype=grid.dtype,
            )
            context_key = causal_rope_apply(
                context_key, context_grid, freqs, start_frame=0,
            ).type_as(value)
            context_value = context_value.type_as(value)
            if use_cache:
                size = sum(tensor.numel() * tensor.element_size() for tensor in (context_key, context_value))
                if self.cache_budget is None or size <= self.cache_budget["remaining"]:
                    self._context_cache[cache_key] = (context_key, context_value)
                    if self.cache_budget is not None:
                        self.cache_budget["remaining"] -= size
        else:
            context_key = key[:, :0]
            context_value = value[:, :0]
        attended = _sdpa(
            query, torch.cat([context_key, key], dim=1), torch.cat([context_value, value], dim=1),
        )
        return self.o(attended.reshape(1, tokens, self.dim))


def install_h3_attention(model: nn.Module) -> None:
    """Swap each v9 self-attention for the H3 history attention, keeping weights."""
    for block in model.blocks:
        source = block.self_attn
        taken = {
            name: source._modules.pop(name)
            for name in ("q", "k", "v", "o", "context_k", "context_v", "fusion", "norm_q", "norm_k")
        }
        block.self_attn = H3HistoryAttention(
            taken["q"], taken["k"], taken["v"], taken["o"],
            taken["context_k"], taken["context_v"], taken["fusion"],
            taken["norm_q"], taken["norm_k"],
            dim=int(source.dim), num_heads=int(source.num_heads), head_dim=int(source.head_dim),
        )

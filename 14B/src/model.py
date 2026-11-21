from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils import parametrize


RUNTIME_DIR = Path(__file__).resolve().parents[2] / "vendor" / "krea"
if str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))

from wan.modules.attention import attention  # noqa: E402
from wan.modules.causal_model import causal_rope_apply  # noqa: E402


ADAPTER_TYPES = frozenset({"full", "lora"})


def packed_flash_attention_varlen(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    cu_seqlens_q: torch.Tensor, cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int, max_seqlen_k: int,
) -> torch.Tensor:
    """Run FlashAttention-2 on already-packed, isolated ragged sequences.

    This intentionally lives in v9's own tracked module rather than in the
    pinned Krea runtime.  The runtime preparation script checks out the
    official Krea revision, so importing a helper patched into its
    ``wan.modules.attention`` would make v9 depend on an untracked local edit.
    The cumulative lengths preserve the same strict per-position isolation as
    the former helper: a query segment cannot attend to any other segment.
    """
    try:
        from flash_attn import flash_attn_varlen_func
    except ImportError as exc:
        raise RuntimeError("packed varlen attention requires FlashAttention") from exc
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("packed q/k/v must be [tokens, heads, head_dim]")
    if k.shape != v.shape or q.shape[1:] != k.shape[1:]:
        raise ValueError("packed q/k/v head dimensions must agree")
    if cu_seqlens_q.dtype != torch.int32 or cu_seqlens_k.dtype != torch.int32:
        raise ValueError("packed cumulative lengths must be int32")
    output_dtype = q.dtype
    kernel_dtype = torch.bfloat16
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        q, k, v = q.to(kernel_dtype), k.to(kernel_dtype), v.to(kernel_dtype)
    return flash_attn_varlen_func(
        q=q, k=k, v=v,
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=int(max_seqlen_q), max_seqlen_k=int(max_seqlen_k),
        dropout_p=0.0, causal=False, window_size=(-1, -1), deterministic=False,
    ).to(output_dtype)


def adapter_spec_from_config(cfg: dict[str, Any]) -> dict[str, float | int | str | bool]:
    """Return the architecture-relevant adapter settings from a config.

    ``full`` preserves the original v9 training behaviour.  ``lora`` has two
    *independent* adapter families: Q/K/V/O of the reused 1.3B self-attention,
    and K/V of the target-history branch.  The latter is deliberately not
    shared with the former: it has a different attention role despite starting
    from the corresponding pretrained 1.3B projection.  ``enhanced_lora``
    additionally adapts both MLP linears and learns a zero-init AdaLN
    modulation delta in every retained draft block.
    """
    adapter_type = str(cfg.get("adapter_type", "full"))
    if adapter_type not in ADAPTER_TYPES:
        raise ValueError(f"adapter_type must be one of {sorted(ADAPTER_TYPES)}")
    if adapter_type == "full":
        return {"adapter_type": "full"}

    def positive_int(key: str, default: int) -> int:
        value = cfg.get(key, default)
        if isinstance(value, bool) or int(value) < 1:
            raise ValueError(f"{key} must be a positive integer")
        return int(value)

    def positive_float(key: str, default: float) -> float:
        value = float(cfg.get(key, default))
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be a finite positive number")
        return value

    dropout = float(cfg.get("lora_dropout", 0.0))
    if not math.isfinite(dropout) or not 0.0 <= dropout < 1.0:
        raise ValueError("lora_dropout must be in [0, 1)")
    enhanced = cfg.get("enhanced_lora", False)
    if not isinstance(enhanced, bool):
        raise ValueError("enhanced_lora must be a boolean")
    return {
        "adapter_type": "lora",
        "self_attention_lora_rank": positive_int("self_attention_lora_rank", 16),
        "self_attention_lora_alpha": positive_float("self_attention_lora_alpha", 16.0),
        "target_context_lora_rank": positive_int("target_context_lora_rank", 16),
        "target_context_lora_alpha": positive_float("target_context_lora_alpha", 16.0),
        "lora_dropout": dropout,
        "enhanced_lora": enhanced,
        # Kept in the architecture spec even while disabled so a checkpoint
        # cannot be accidentally resumed with a different enhanced setup.
        "mlp_lora_rank": positive_int("mlp_lora_rank", 32),
        "mlp_lora_alpha": positive_float("mlp_lora_alpha", 32.0),
    }


class LoRALinear(nn.Module):
    """Frozen pretrained linear projection plus a trainable, zero-init LoRA.

    The wrapper owns the original projection rather than copying it, so the
    base parameter is exactly the official 1.3B parameter already loaded by
    Self-Forcing.  ``lora_up`` starts at zero, making the initial model exactly
    identical to the pretrained draft.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRA requires nn.Linear, got {type(base).__name__}")
        if rank > min(base.in_features, base.out_features):
            raise ValueError(
                f"LoRA rank={rank} exceeds projection dimensions "
                f"{base.in_features}x{base.out_features}"
            )
        self.base = base
        self.rank = int(rank)
        self.scale = float(alpha) / self.rank
        self.dropout = nn.Dropout(float(dropout)) if dropout else nn.Identity()
        self.lora_down = nn.Parameter(torch.empty(self.rank, base.in_features))
        self.lora_up = nn.Parameter(torch.zeros(base.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_down, a=math.sqrt(5.0))
        self.base.requires_grad_(False)

    @property
    def weight(self) -> torch.Tensor:
        """Compatibility with callers that inspect a projection's weight."""
        return self.base.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def set_lora_trainable(self) -> None:
        self.base.requires_grad_(False)
        self.lora_down.requires_grad_(True)
        self.lora_up.requires_grad_(True)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        base = self.base(value)
        update = F.linear(F.linear(self.dropout(value), self.lora_down), self.lora_up)
        return base + update.to(base.dtype) * self.scale


class AdaLNModulationDelta(nn.Module):
    """Zero-init residual for a block's pretrained AdaLN modulation tensor.

    AdaLN modulation is a direct ``[1, 6, dim]`` parameter rather than a
    linear projection, so LoRA is not the appropriate parameterization.  A
    small additive delta preserves the exact pretrained model at initialization
    while allowing the retained blocks to re-balance their attention/MLP
    shifts, scales, and residual gates after depth pruning.
    """

    def __init__(self, reference: torch.Tensor) -> None:
        super().__init__()
        self.delta = nn.Parameter(torch.zeros_like(reference, dtype=torch.float32))

    def forward(self, original: torch.Tensor) -> torch.Tensor:
        # Keep the causal block's original compute dtype.  The parameter stays
        # FP32 (via configure_trainable) for AdamW master-weight updates.
        return original + self.delta.to(dtype=original.dtype)


def resolve_draft_block_indices(total_layers: int, layer_stride: int) -> tuple[int, ...]:
    """Return the original 1.3B blocks retained by a stride-pruned draft.

    A stride of one is the existing full 30-block draft.  For a stride of k,
    retain original blocks ``0, k, 2k, ...``.  We deliberately do not append a
    special final block: that would make the parameter count depend on a
    remainder and would no longer mean "keep one every k blocks".
    """
    if total_layers < 1:
        raise ValueError("draft transformer has no blocks")
    if layer_stride < 1:
        raise ValueError("draft_layer_stride must be a positive integer")
    return tuple(range(0, total_layers, layer_stride))


def draft_layer_stride_from_config(cfg: dict[str, Any]) -> int:
    value = cfg.get("draft_layer_stride", 1)
    # bool is an int subclass but is never a meaningful architecture value.
    if isinstance(value, bool):
        raise ValueError("draft_layer_stride must be a positive integer, not a boolean")
    stride = int(value)
    if stride < 1:
        raise ValueError("draft_layer_stride must be a positive integer")
    return stride


class ParameterFreeRMSNorm(nn.Module):
    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(value.float().square().mean(dim=-1, keepdim=True) + self.eps)
        return value * scale.to(value.dtype)


class UnequalWidthV9Fusion(nn.Module):
    """DFlare/v9 scalar layer mixing with the unavoidable width adapter."""

    def __init__(self, target_dim: int, draft_dim: int, num_layers: int) -> None:
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(num_layers))
        self.projection = nn.Linear(target_dim, draft_dim, bias=False)
        # v9/DFlare has exactly one parameter-free RMSNorm after the scalar
        # target-layer mixture. With unequal widths the mandatory projection
        # is applied first, then this single norm defines the 1.3B context.
        self.norm = ParameterFreeRMSNorm()
        nn.init.normal_(self.projection.weight, std=target_dim ** -0.5)

    def forward(self, layers: torch.Tensor) -> torch.Tensor:
        # [B, target_layers, tokens, target_dim]
        if layers.ndim != 4 or layers.shape[1] != self.layer_logits.numel():
            raise ValueError("target layers must be [B,L,T,D] and match fusion logits")
        weights = self.layer_logits.softmax(dim=0).to(layers.dtype)
        mixed = (layers * weights[None, :, None, None]).sum(dim=1)
        return self.norm(self.projection(mixed))


class V9HeterogeneousSelfAttention(nn.Module):
    """A pretrained 1.3B self-attention plus v9 target-context K/V."""

    def __init__(self, source: nn.Module, target_dim: int, target_layers: int,
                 adapter_spec: dict[str, float | int | str | bool]) -> None:
        super().__init__()
        self.dim = int(source.dim)
        self.num_heads = int(source.num_heads)
        self.head_dim = int(source.head_dim)
        # Reuse the exact Self-Forcing 1.3B modules and weights.  For LoRA,
        # self-attention and target-history K/V receive separate adapter
        # parameters; neither set is shared between projections or blocks.
        context_k = copy.deepcopy(source.k)
        context_v = copy.deepcopy(source.v)
        if adapter_spec["adapter_type"] == "lora":
            rank = int(adapter_spec["self_attention_lora_rank"])
            alpha = float(adapter_spec["self_attention_lora_alpha"])
            dropout = float(adapter_spec["lora_dropout"])
            self.q = LoRALinear(source.q, rank, alpha, dropout)
            self.k = LoRALinear(source.k, rank, alpha, dropout)
            self.v = LoRALinear(source.v, rank, alpha, dropout)
            self.o = LoRALinear(source.o, rank, alpha, dropout)
            context_rank = int(adapter_spec["target_context_lora_rank"])
            context_alpha = float(adapter_spec["target_context_lora_alpha"])
            self.context_k = LoRALinear(context_k, context_rank, context_alpha, dropout)
            self.context_v = LoRALinear(context_v, context_rank, context_alpha, dropout)
        else:
            self.q, self.k, self.v, self.o = source.q, source.k, source.v, source.o
            self.context_k = context_k
            self.context_v = context_v
        self.norm_q, self.norm_k = source.norm_q, source.norm_k
        self.fusion = UnequalWidthV9Fusion(target_dim, self.dim, target_layers)
        self._target_layers: tuple[torch.Tensor, ...] | None = None
        self._positions: tuple[int, ...] | None = None
        self._context_group_ids: tuple[int, ...] | None = None
        self._capture_scorer_history = False
        self._scorer_history: torch.Tensor | None = None

    def enable_scorer_history_capture(self) -> None:
        self._capture_scorer_history = True
        self._scorer_history = None

    def pop_scorer_history(self) -> torch.Tensor:
        value = self._scorer_history
        self._capture_scorer_history = False
        self._scorer_history = None
        if value is None:
            raise RuntimeError("final draft block did not capture fused scorer history")
        return value

    def set_target_context(self, layers: list[torch.Tensor] | tuple[torch.Tensor, ...],
                           positions: tuple[int, ...],
                           context_group_ids: tuple[int, ...] | None = None) -> None:
        if len(layers) != len(positions):
            raise ValueError("target context must have one ragged prefix per draft item")
        if context_group_ids is None:
            context_group_ids = tuple(range(len(layers)))
        if len(context_group_ids) != len(layers):
            raise ValueError("target-context group IDs must have one entry per draft item")
        self._target_layers = tuple(layers)
        self._positions = positions
        self._context_group_ids = context_group_ids

    def clear_target_context(self) -> None:
        self._target_layers = None
        self._positions = None
        self._context_group_ids = None

    def forward(
        self, x: torch.Tensor, seq_lens: torch.Tensor, grid_sizes: torch.Tensor,
        freqs: torch.Tensor, block_mask: Any, kv_cache: Any = None,
        current_start: int = 0, cache_start: int | None = None,
    ) -> torch.Tensor:
        del seq_lens, block_mask, kv_cache, cache_start
        if (self._target_layers is None or self._positions is None
                or self._context_group_ids is None):
            raise RuntimeError("target context was not installed before draft forward")
        batch, tokens, _ = x.shape
        heads = self.num_heads
        q = self.norm_q(self.q(x)).view(batch, tokens, heads, self.head_dim)
        kd = self.norm_k(self.k(x)).view(batch, tokens, heads, self.head_dim)
        vd = self.v(x).view(batch, tokens, heads, self.head_dim)

        # ``grid_sizes`` is deliberately a CPU metadata tensor in the upstream
        # causal model.  Keep all lengths as Python integers: constructing a
        # CUDA length tensor and then calling ``.item()`` once per packed item
        # introduced a device synchronization in every draft block.
        spatial_h, spatial_w = (int(grid_sizes[0, 1]), int(grid_sizes[0, 2]))
        tokens_per_frame = spatial_h * spatial_w
        # Inference may start a new proposal after accepting only 1-2 frames.
        # Fractional chunk positions encode that exact latent-frame offset;
        # integer training/chunkwise positions keep their original meaning.
        # H3 supplies exact frame offsets for its five-frame chunks. Ordinary
        # v9 callers keep the established three-frame/fractional-position rule.
        frame_starts = getattr(self, "_context_frame_starts", None)
        if frame_starts is None:
            frame_starts = tuple(round(position * 3) for position in self._positions)
        context_lengths = tuple(frame * tokens_per_frame for frame in frame_starts)
        del current_start
        if len(self._target_layers) != batch:
            raise ValueError("target context batch does not match draft batch")

        # A trajectory selected at several positions has nested prefixes
        # (T0, T0:T1, ...).  The training input supplies those as views into a
        # shared maximal prefix.  Fuse/project that maximal prefix once, then
        # slice it for each position.  All operations below are tokenwise, so
        # this is mathematically identical to processing every prefix alone.
        # Non-zero LoRA dropout deliberately gives every former projection
        # call an independent stochastic mask.  Do not share nested prefixes
        # in that uncommon training configuration; the default and documented
        # LoRA setup has dropout=0 and takes the reuse path below.
        reuse_prefixes = not (
            self.training
            and any(
                isinstance(module, LoRALinear) and not isinstance(module.dropout, nn.Identity)
                for module in (self.context_k, self.context_v)
            )
        )
        group_ids = self._context_group_ids if reuse_prefixes else tuple(range(batch))
        groups: dict[int, list[int]] = {}
        for index, group_id in enumerate(group_ids):
            groups.setdefault(group_id, []).append(index)
        group_bases: dict[int, torch.Tensor] = {}
        for group_id, indices in groups.items():
            longest = max(indices, key=lambda index: context_lengths[index])
            group_bases[group_id] = self._target_layers[longest]
        for index, target_layers in enumerate(self._target_layers):
            valid = context_lengths[index]
            if target_layers.ndim != 3 or target_layers.shape[1] != valid:
                raise ValueError(
                    f"target context item {index} has shape {tuple(target_layers.shape)}, "
                    f"expected [layers, {valid}, dim]"
                )
        group_order = tuple(groups)
        group_offsets: dict[int, tuple[int, int]] = {}
        offset = 0
        for group_id in group_order:
            base = group_bases[group_id]
            expected = context_lengths[max(groups[group_id], key=lambda index: context_lengths[index])]
            if base.ndim != 3 or base.shape[1] != expected:
                raise ValueError("target-context group maximum prefix is malformed")
            group_offsets[group_id] = (offset, offset + expected)
            offset += expected
        packed_layers = torch.cat([group_bases[group_id] for group_id in group_order], dim=1)
        packed_context = self.fusion(packed_layers.unsqueeze(0)).squeeze(0)
        if self._capture_scorer_history:
            pooled = []
            for index in range(batch):
                valid = context_lengths[index]
                if valid < tokens_per_frame or valid % tokens_per_frame:
                    raise RuntimeError("v2 scorer history must contain complete committed frames")
                group_start, _ = group_offsets[group_ids[index]]
                complete = packed_context[group_start:group_start + valid]
                pooled.append(complete.reshape(
                    1, valid // tokens_per_frame, tokens_per_frame, self.dim
                ).mean(dim=2))
            if len({value.shape[1] for value in pooled}) != 1:
                raise RuntimeError("batched v2 scorer capture requires equal history lengths")
            self._scorer_history = torch.cat(pooled, dim=0)
        packed_k = self.norm_k(self.context_k(packed_context)).view(
            1, offset, heads, self.head_dim
        )
        packed_v = self.context_v(packed_context).view(1, offset, heads, self.head_dim)

        # RoPE target history once per independent trajectory, then expose the
        # same prefixes that the unoptimized code gave to each position.
        roped_context_k: dict[int, torch.Tensor] = {}
        for group_id in group_order:
            start, end = group_offsets[group_id]
            frames = (end - start) // tokens_per_frame
            context_grid = torch.tensor(
                [[frames, spatial_h, spatial_w]],
                device=grid_sizes.device, dtype=grid_sizes.dtype,
            )
            roped_context_k[group_id] = causal_rope_apply(
                packed_k[:, start:end], context_grid, freqs, start_frame=0
            ).type_as(vd)

        query_segments = []
        key_segments = []
        value_segments = []
        key_lengths = []
        for index in range(batch):
            start_frame = frame_starts[index]
            valid = context_lengths[index]
            group_start, _ = group_offsets[group_ids[index]]
            query_segments.append(causal_rope_apply(
                q[index:index + 1], grid_sizes[index:index + 1], freqs,
                start_frame=start_frame,
            ).type_as(vd))
            draft_key = causal_rope_apply(
                kd[index:index + 1], grid_sizes[index:index + 1], freqs,
                start_frame=start_frame,
            ).type_as(vd)
            context_key = roped_context_k[group_ids[index]][:, :valid]
            context_value = packed_v[:, group_start:group_start + valid].type_as(vd)
            key_segments.append(torch.cat([context_key, draft_key], dim=1))
            value_segments.append(torch.cat([context_value, vd[index:index + 1]], dim=1))
            key_lengths.append(valid + tokens)

        # ``cu_seqlens`` defines independent sequences inside one varlen FA
        # kernel.  Thus no query can read another position's target prefix or
        # draft tokens, while avoiding both dense masks and padded K/V tensors.
        key_offsets = [0]
        for length in key_lengths:
            key_offsets.append(key_offsets[-1] + length)
        try:
            packed_result = packed_flash_attention_varlen(
                torch.cat(query_segments, dim=1).squeeze(0),
                torch.cat(key_segments, dim=1).squeeze(0),
                torch.cat(value_segments, dim=1).squeeze(0),
                torch.arange(batch + 1, device=x.device, dtype=torch.int32) * tokens,
                torch.tensor(key_offsets, device=x.device, dtype=torch.int32),
                tokens, max(key_lengths),
            )
            result = packed_result.view(batch, tokens, heads, self.head_dim)
        except RuntimeError as error:
            # CPU/debug installations may intentionally lack FlashAttention.
            # Keep the exact isolated reference path rather than silently
            # allocating a dense attention mask.
            if "requires FlashAttention" not in str(error):
                raise
            result = torch.cat([
                attention(query, key, value)
                for query, key, value in zip(query_segments, key_segments, value_segments)
            ], dim=0)
        return self.o(result.flatten(2))


class SelfForcingV9Draft(nn.Module):
    """Adapt a full or stride-pruned official 1.3B Self-Forcing draft."""

    def __init__(self, transformer: nn.Module, target_dim: int, target_layers: list[int],
                 draft_layer_stride: int = 1,
                 adapter_spec: dict[str, float | int | str | bool] | None = None) -> None:
        super().__init__()
        self.transformer = transformer
        self.adapter_spec = {"adapter_type": "full"} if adapter_spec is None else dict(adapter_spec)
        if self.adapter_spec.get("adapter_type") not in ADAPTER_TYPES:
            raise ValueError("invalid adapter specification")
        self.target_layer_indices = tuple(int(x) for x in target_layers)
        original_blocks = list(self.transformer.model.blocks)
        self.original_draft_num_layers = len(original_blocks)
        self.draft_layer_stride = int(draft_layer_stride)
        self.draft_block_indices = resolve_draft_block_indices(
            self.original_draft_num_layers, self.draft_layer_stride
        )
        # Retain modules themselves rather than cloning them: every retained
        # block starts from the corresponding official Self-Forcing 1.3B
        # weights, while discarded blocks are no longer registered and release
        # their parameters.  The causal model uses ``self.blocks`` dynamically,
        # but keep its metadata truthful for downstream tools/checkpoints.
        self.transformer.model.blocks = nn.ModuleList(
            [original_blocks[index] for index in self.draft_block_indices]
        )
        self.transformer.model.num_layers = len(self.draft_block_indices)
        for block in self.transformer.model.blocks:
            replacement = V9HeterogeneousSelfAttention(
                block.self_attn, target_dim, len(self.target_layer_indices), self.adapter_spec
            )
            replacement.to(
                device=block.self_attn.q.weight.device,
                dtype=block.self_attn.q.weight.dtype,
            )
            block.self_attn = replacement
            if self.adapter_spec.get("adapter_type") == "lora" and bool(
                self.adapter_spec.get("enhanced_lora", False)
            ):
                self._install_enhanced_lora(block)

    def _install_enhanced_lora(self, block: nn.Module) -> None:
        """Add optional MLP LoRA plus a zero-init AdaLN residual to one block."""
        if not isinstance(block.ffn, nn.Sequential) or len(block.ffn) != 3:
            raise TypeError("expected the official CausalWan block MLP [fc1, GELU, fc2]")
        rank = int(self.adapter_spec["mlp_lora_rank"])
        alpha = float(self.adapter_spec["mlp_lora_alpha"])
        dropout = float(self.adapter_spec["lora_dropout"])
        for index in (0, 2):
            if not isinstance(block.ffn[index], nn.Linear):
                raise TypeError(f"expected MLP ffn[{index}] to be nn.Linear")
            block.ffn[index] = LoRALinear(block.ffn[index], rank, alpha, dropout)
        if parametrize.is_parametrized(block, "modulation"):
            raise RuntimeError("draft block modulation is already parametrized")
        parametrize.register_parametrization(
            block, "modulation", AdaLNModulationDelta(block.modulation)
        )

    @property
    def blocks(self):
        return self.transformer.model.blocks

    def set_target_context(self, target_layers: list[torch.Tensor] | tuple[torch.Tensor, ...],
                           positions: tuple[int, ...],
                           context_group_ids: tuple[int, ...] | None = None) -> None:
        for block in self.blocks:
            block.self_attn.set_target_context(target_layers, positions, context_group_ids)

    def clear_target_context(self) -> None:
        for block in self.blocks:
            block.self_attn.clear_target_context()

    def enable_scorer_history_capture(self) -> None:
        """Capture only the final retained block's already-computed context."""
        self.blocks[-1].self_attn.enable_scorer_history_capture()

    def pop_scorer_history(self) -> torch.Tensor:
        return self.blocks[-1].self_attn.pop_scorer_history()

    def configure_trainable(self, scope: str, freeze_interfaces: bool = True) -> None:
        self.requires_grad_(False)
        if scope not in {"attention", "all"}:
            raise ValueError("trainable_scope must be 'attention' or 'all'")
        if self.adapter_spec["adapter_type"] == "lora":
            if scope != "attention":
                raise ValueError("LoRA mode requires trainable_scope=attention; base parameters stay frozen")
            for block in self.blocks:
                attention = block.self_attn
                for module in (attention.q, attention.k, attention.v, attention.o,
                               attention.context_k, attention.context_v):
                    if not isinstance(module, LoRALinear):
                        raise RuntimeError("LoRA adapter was not installed on every required K/V/Q/O projection")
                    module.set_lora_trainable()
                if bool(self.adapter_spec.get("enhanced_lora", False)):
                    for index in (0, 2):
                        module = block.ffn[index]
                        if not isinstance(module, LoRALinear):
                            raise RuntimeError("enhanced LoRA was not installed on every required MLP fc1/fc2")
                        module.set_lora_trainable()
                    try:
                        modulation_delta = block.parametrizations.modulation[0].delta
                    except (AttributeError, IndexError) as exc:
                        raise RuntimeError("enhanced LoRA is missing the AdaLN modulation delta") from exc
                    modulation_delta.requires_grad_(True)
                # These are the v9-specific parameters, not pretrained 1.3B
                # weights: they remain full-parameter trainable in LoRA mode.
                attention.fusion.requires_grad_(True)
            # Text cross-attention, patch/time embeddings, output head,
            # RMSNorms, and every original linear base stay frozen. Enhanced
            # LoRA additionally trains only ffn[0]/ffn[2] adapters and the
            # small AdaLN delta; it does not unfreeze their base weights.
        else:
            for block in self.blocks:
                if scope == "all":
                    block.requires_grad_(True)
                else:
                    for module in (block.self_attn.q, block.self_attn.k, block.self_attn.v,
                                   block.self_attn.o, block.self_attn.norm_q, block.self_attn.norm_k,
                                   block.cross_attn):
                        module.requires_grad_(True)
                block.self_attn.context_k.requires_grad_(True)
                block.self_attn.context_v.requires_grad_(True)
                block.self_attn.fusion.requires_grad_(True)
        if self.adapter_spec["adapter_type"] == "full" and scope == "all" and freeze_interfaces:
            for module in (self.transformer.model.patch_embedding,
                           self.transformer.model.time_embedding,
                           self.transformer.model.time_projection,
                           self.transformer.model.text_embedding,
                           self.transformer.model.head):
                module.requires_grad_(False)
        # AdamW master parameters must not remain BF16. Autocast still uses
        # BF16 compute while the trainable weights and optimizer states are FP32.
        for parameter in self.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.float()

    def forward(
        self, noisy_chunk: torch.Tensor, timestep: torch.Tensor,
        prompt_embeds: torch.Tensor, target_layers: list[torch.Tensor] | tuple[torch.Tensor, ...],
        positions: torch.Tensor | Sequence[int | float],
        context_group_ids: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if noisy_chunk.ndim != 5 or noisy_chunk.shape[1] != 3:
            raise ValueError("noisy_chunk must be [K,3,C,H,W]")
        if len(target_layers) != noisy_chunk.shape[0]:
            raise ValueError("target_layers must contain one ragged [L,T,D] context per packed chunk")
        if isinstance(positions, torch.Tensor):
            if positions.shape != (noisy_chunk.shape[0],):
                raise ValueError("positions must have one entry per packed chunk")
            position_values = tuple(float(value) for value in positions.detach().cpu().tolist())
        else:
            position_values = tuple(float(value) for value in positions)
        if len(position_values) != noisy_chunk.shape[0]:
            raise ValueError("positions must have one entry per packed chunk")
        group_values = None if context_group_ids is None else tuple(int(value) for value in context_group_ids)
        self.set_target_context(target_layers, position_values, group_values)
        # The caller clears context after backward. This is required because
        # gradient-checkpoint recomputation reads the same per-position context.
        cache = [None] * len(self.blocks)
        return self.transformer(
            noisy_image_or_video=noisy_chunk,
            conditional_dict={"prompt_embeds": prompt_embeds},
            timestep=timestep,
            kv_cache=cache,
            crossattn_cache=[None] * len(self.blocks),
            current_start=0,
        )

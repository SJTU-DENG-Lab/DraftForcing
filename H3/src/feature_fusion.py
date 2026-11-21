"""H3-native causal adapter, residual spatial alignment, and v9 block fusion.

Only history feature preparation changes. The original attention projections,
their LoRA adapters, RoPE and packed attention implementation are retained.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from geometry import geometry_from_config


def fusion_config(cfg: dict) -> dict:
    variant = str(cfg.get("history_fusion", "v9"))
    if variant == "v9":
        return {"history_fusion": variant}
    if variant != "enhanced_v1":
        raise ValueError(f"unsupported history_fusion: {variant}")
    result = {"history_fusion": variant,
              "h3_adapter_dim": int(cfg.get("h3_adapter_dim", 384)),
              "h3_adapter_expansion": int(cfg.get("h3_adapter_expansion", 2)),
              "h3_adapter_temporal_kernel": int(cfg.get("h3_adapter_temporal_kernel", 3)),
              "h3_gate_dim": int(cfg.get("h3_gate_dim", 128)),
              "h3_fusion_mlp_dim": int(cfg.get("h3_fusion_mlp_dim", 384))}
    if any(value < 1 for key, value in result.items() if key != "history_fusion"):
        raise ValueError("fusion dimensions and temporal kernel must be positive")
    return result


class SharedH3FeatureAdapter(nn.Module):
    """Process each trajectory separately on its native grid, across all layers.

    Return [L, Wan tokens, target_dim + gate_dim]. The appended gate features
    are shared intermediates, never attention tokens or context K/V channels.
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        spec = fusion_config(cfg)
        geometry = geometry_from_config(cfg)
        self.source_hw = geometry.target_patch_hw
        self.target_hw = geometry.wan_patch_hw
        if self.target_hw != tuple(2 * size for size in self.source_hw):
            raise ValueError("enhanced fusion requires a spatial scale of exactly two")
        self.target_dim = int(cfg["target_dim"])
        self.num_layers = len(cfg["target_layers"])
        width = spec["h3_adapter_dim"]
        expansion = spec["h3_adapter_expansion"]
        self.temporal_kernel = spec["h3_adapter_temporal_kernel"]
        self.activation_checkpointing = bool(cfg.get("h3_fusion_gradient_checkpointing", True))
        self.layer_norm_weight = nn.Parameter(torch.ones(self.num_layers, self.target_dim))
        self.down = nn.Linear(self.target_dim, width, bias=False)
        self.spatial = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.temporal = nn.Conv1d(width, width, self.temporal_kernel, groups=width)
        self.nonlinear_down = nn.Linear(width, width * expansion, bias=False)
        self.nonlinear_up = nn.Linear(width * expansion, width, bias=False)
        self.up = nn.Linear(width, self.target_dim, bias=False)
        self.spatial_expand = nn.Linear(width, width * 4, bias=False)
        self.spatial_restore = nn.Linear(width, self.target_dim, bias=False)
        self.gate_projection = nn.Linear(self.target_dim, spec["h3_gate_dim"], bias=False)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.spatial_restore.weight)

    def forward(self, native: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
        if (native.ndim != 3 or native.shape[0] != self.num_layers
                or native.shape[-1] != self.target_dim
                or native.shape[1] < 1
                or native.shape[1] % (self.source_hw[0] * self.source_hw[1])):
            raise ValueError("enhanced fusion expects complete H3-native [layers,tokens,dim] frames")
        if native.dtype != torch.float32:
            raise ValueError("keep native H3 history in FP32 until learned alignment has completed")
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(lambda value: self._forward(value, output_dtype), native, use_reentrant=False)
        return self._forward(native, output_dtype)

    def _forward(self, native: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
        layers, _, channels = native.shape
        height, width = self.source_hw
        frames = native.shape[1] // (height * width)
        # RMSNorm over channels only: no normalization over time or trajectories.
        normalized = F.rms_norm(native, (channels,), eps=1e-6)
        normalized = normalized * self.layer_norm_weight.float()[:, None, :]
        low = self.down(normalized.to(self.down.weight.dtype)).reshape(layers, frames, height, width, -1)
        bottleneck = low.shape[-1]
        spatial = self.spatial(low.permute(0, 1, 4, 2, 3).reshape(layers * frames, bottleneck, height, width))
        temporal = spatial.reshape(layers, frames, bottleneck, height, width)
        temporal = temporal.permute(0, 3, 4, 2, 1).reshape(layers * height * width, bottleneck, frames)
        temporal = self.temporal(F.pad(temporal, (self.temporal_kernel - 1, 0)))
        temporal = temporal.reshape(layers, height, width, bottleneck, frames).permute(0, 4, 1, 2, 3)
        low = low + self.nonlinear_up(F.silu(self.nonlinear_down(temporal)))
        adapted = native.reshape(layers, frames, height, width, channels) + self.up(low).float()
        baseline = F.interpolate(adapted.permute(0, 4, 1, 2, 3),
                                 size=(frames, *self.target_hw), mode="trilinear", align_corners=False)
        expanded = self.spatial_expand(low).permute(0, 1, 4, 2, 3)
        expanded = F.pixel_shuffle(expanded.reshape(layers * frames, bottleneck * 4, height, width), 2)
        expanded = expanded.reshape(layers, frames, bottleneck, *self.target_hw).permute(0, 1, 3, 4, 2)
        aligned = (baseline.permute(0, 2, 3, 4, 1) + self.spatial_restore(expanded).float())
        aligned = aligned.reshape(layers, -1, channels).to(output_dtype)
        gates = self.gate_projection(aligned.to(self.gate_projection.weight.dtype)).to(output_dtype)
        return torch.cat((aligned, gates), dim=-1)


class EnhancedBlockFusion(nn.Module):
    """Preserve v9 parameter names and add zero-init dynamic gates and MLP."""

    def __init__(self, original: nn.Module, cfg: dict) -> None:
        super().__init__()
        spec = fusion_config(cfg)
        self.layer_logits = original.layer_logits
        self.projection = original.projection
        self.norm = original.norm
        self.target_dim = self.projection.in_features
        self.gate_dim = spec["h3_gate_dim"]
        self.layer_gate = nn.Parameter(torch.zeros(self.layer_logits.numel(), self.gate_dim))
        self.residual_down = nn.Linear(self.projection.out_features, spec["h3_fusion_mlp_dim"], bias=False)
        self.residual_up = nn.Linear(spec["h3_fusion_mlp_dim"], self.projection.out_features, bias=False)
        nn.init.zeros_(self.residual_up.weight)

    def forward(self, layers: torch.Tensor) -> torch.Tensor:
        if (layers.ndim != 4 or layers.shape[1] != self.layer_logits.numel()
                or layers.shape[-1] != self.target_dim + self.gate_dim):
            raise ValueError("enhanced block fusion needs aligned H3 and shared gate features")
        values, features = layers.split((self.target_dim, self.gate_dim), dim=-1)
        scores = self.layer_logits[None, :, None] + (
            features.float() * self.layer_gate.float()[None, :, None, :]).sum(dim=-1)
        weights = scores.softmax(dim=1).to(values.dtype)
        mixed = (values * weights[..., None]).sum(dim=1)
        base = self.norm(self.projection(mixed))
        return base + self.residual_up(F.silu(self.residual_down(base)))


def install_h3_fusion(inner: nn.Module, cfg: dict) -> None:
    if fusion_config(cfg)["history_fusion"] == "v9":
        return
    if hasattr(inner, "h3_feature_adapter"):
        raise ValueError("shared H3 feature adapter was installed twice")
    inner.h3_feature_adapter = SharedH3FeatureAdapter(cfg)
    for block in inner.blocks:
        block.self_attn.fusion = EnhancedBlockFusion(block.self_attn.fusion, cfg)


def added_fusion_parameter_names(inner: nn.Module) -> set[str]:
    """Only these missing weights may be zero-initialized in a legacy warm start."""
    return {name for name, _ in inner.named_parameters()
            if name.startswith("h3_feature_adapter.") or any(
                suffix in name for suffix in (".fusion.layer_gate", ".fusion.residual_down.", ".fusion.residual_up."))}

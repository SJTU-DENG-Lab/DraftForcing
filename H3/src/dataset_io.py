"""Quantized H3 hidden history and the paired-trajectory sample format."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from geometry import Geometry, same_geometry


FORMAT = "h3_wan_pair_v1"
QUANTIZATION = "symmetric_int8_per_block_channel_v1"
SCORER_FORMAT = "h3_wan_scorer_example_v2"
SCORER_RUN_FORMAT = "h3_wan_scorer_run_v1"
CHUNK_LATENT_LAYOUT = "h3_chunk_reencode_v1"
WAN_LAYOUT = "wan_chunk_pixels_v1"
PIXEL_FORMAT = "h3_wan_pixels_v2"
WAN_SIDECAR_FORMAT = "h3_wan_encoding_v1"


def load_cpu(path: Path) -> dict[str, Any]:
    """Map tensor storages lazily; old non-zip Torch files still load normally.

    Callers treat mapped tensors as read-only. Shape validation does not page
    in the hidden history; slicing touches only the requested prefix/latents.
    """
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except RuntimeError as error:
        if "mmap can only be used" not in str(error):
            raise
        return torch.load(path, map_location="cpu", weights_only=False)


def wan_sidecar_path(path: Path) -> Path:
    return path.parent.parent / "wan" / path.name


def source_revision(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _embedded_wan_ready(path: Path) -> bool:
    """Read only the zip pickle header; unfinished H3 saves have no Wan key."""
    import zipfile
    try:
        with zipfile.ZipFile(path) as archive:
            name = next(item for item in archive.namelist() if item.endswith("data.pkl"))
            payload = archive.read(name)
    except (OSError, EOFError, zipfile.BadZipFile, StopIteration, RuntimeError):
        return False
    return b"wan_latents" in payload and WAN_LAYOUT.encode() in payload


def wan_pair_ready(path: Path) -> bool:
    """A sample is trainable once its Wan encoding is durable and matches this H3 file."""
    sidecar = wan_sidecar_path(path)
    if sidecar.is_file():
        try:
            encoded = load_cpu(sidecar)
        except (OSError, EOFError, RuntimeError):
            encoded = {}
        wan = encoded.get("wan_latents")
        embeds = encoded.get("prompt_embeds")
        if (encoded.get("format") == WAN_SIDECAR_FORMAT
                and tuple(encoded.get("source_revision", ())) == source_revision(path)
                and isinstance(wan, torch.Tensor)
                and encoded.get("wan_layout") == WAN_LAYOUT
                and isinstance(embeds, torch.Tensor)):
            return True
    return _embedded_wan_ready(path)


def load_pair(path: Path) -> dict[str, Any]:
    """Read both legacy combined samples and H3 samples with a Wan sidecar."""
    sample = load_cpu(path)
    sidecar = wan_sidecar_path(path)
    if sidecar.is_file():
        encoded = load_cpu(sidecar)
        if encoded.get("format") != WAN_SIDECAR_FORMAT:
            raise ValueError(f"{sidecar} is not a {WAN_SIDECAR_FORMAT} file")
        # A regenerated/repaired H3 sample must never reuse old Wan labels.
        if tuple(encoded.get("source_revision", ())) == source_revision(path):
            for key in ("wan_latents", "prompt_embeds", "wan_layout"):
                sample[key] = encoded[key]
    return sample


def save_wan_sidecar(sample: dict[str, Any], path: Path) -> None:
    from h3_common import atomic_torch_save

    atomic_torch_save({
        "format": WAN_SIDECAR_FORMAT,
        "source_revision": source_revision(path),
        **{key: sample[key] for key in ("wan_latents", "prompt_embeds", "wan_layout")},
    }, wan_sidecar_path(path))


def sample_path(root: Path, index: int) -> Path:
    return root / "samples" / f"p{index:06d}_s000.pt"


def pixel_path(root: Path, index: int) -> Path:
    return root / "pixels" / f"p{index:06d}_s000.pt"


def quantize_blocks(blocks: torch.Tensor) -> dict[str, torch.Tensor | str]:
    """Quantize ``[blocks, tokens, dim]`` with one positive scale per channel."""
    if blocks.ndim != 3:
        raise ValueError("hidden blocks must be [blocks, tokens, dim]")
    values, scales = [], []
    for block in blocks.detach().float().cpu():
        # A few H3 channels overflow to inf in bf16. An inf scale dequantizes
        # as NaN and poisons draft training; those entries are stored as zero.
        block = torch.where(torch.isfinite(block), block, torch.zeros_like(block))
        scale = block.abs().amax(dim=0).clamp_min(1e-8) / 127.0
        values.append((block / scale).round().clamp(-127, 127).to(torch.int8))
        scales.append(scale)
    return {
        "quantization": QUANTIZATION,
        "values": torch.stack(values),
        "scales": torch.stack(scales),
    }


def as_stored_hidden(blocks: torch.Tensor) -> torch.Tensor:
    """Replay the training-sample round trip on ``[chunks, tokens, dim]``.

    Saving casts H3 activations to FP16, replaces non-finite values with zero,
    then stores symmetric INT8. Online drafts must read that same tensor.
    Keeping the raw FP16 Inf would feed the draft values training never saw.
    """
    payload = quantize_blocks(blocks)
    scales = payload["scales"].float()
    scales = torch.where(torch.isfinite(scales), scales, torch.zeros_like(scales))
    return payload["values"].float() * scales[:, None, :]


def dequantize_prefix(payload: dict[str, Any], num_blocks: int) -> torch.Tensor:
    """Return ``[num_blocks * tokens, dim]`` in token-major order."""
    if payload.get("quantization") != QUANTIZATION:
        raise ValueError("unsupported H3 hidden quantization")
    values = payload["values"][:num_blocks]
    scales = payload["scales"][:num_blocks].float()
    if values.shape[0] < num_blocks:
        raise ValueError(f"need {num_blocks} hidden blocks, found {values.shape[0]}")
    # Existing samples stored inf scales for overflowed channels. The int8
    # value there is 0, so the recoverable activation is 0, not NaN.
    scales = torch.where(torch.isfinite(scales), scales, torch.zeros_like(scales))
    decoded = values.float() * scales[:, None, :]
    return decoded.reshape(-1, decoded.shape[-1])


def scorer_run_record(
    *, checkpoint: str, draft_step: int | None, mapper_source: str, scorer_checkpoint: str,
    scorer_threshold: float | None, max_blocks: int, on_policy: bool,
) -> dict[str, Any]:
    """Identity of one scorer-label run. A later run may skip only an exact match."""
    return {
        "format": SCORER_RUN_FORMAT,
        "draft_checkpoint": str(checkpoint),
        "draft_step": None if draft_step is None else int(draft_step),
        "mapper_source": str(mapper_source),
        "scorer_checkpoint": str(scorer_checkpoint),
        "scorer_threshold": None if scorer_threshold is None else float(scorer_threshold),
        "rollout_max_blocks": int(max_blocks),
        "on_policy": bool(on_policy),
    }


def same_scorer_run(saved: Any, expected: dict[str, Any]) -> bool:
    return isinstance(saved, dict) and saved == expected


def hidden_key(layer: int) -> str:
    return str(int(layer))


def save_hidden(layers: dict[int, torch.Tensor]) -> dict[str, dict[str, torch.Tensor | str]]:
    return {hidden_key(layer): quantize_blocks(value) for layer, value in layers.items()}


def load_hidden_prefix(sample: dict[str, Any], layer: int, num_blocks: int) -> torch.Tensor:
    payload = sample["h3_hidden"][hidden_key(layer)]
    return dequantize_prefix(payload, num_blocks)


def native_history(sample: dict[str, Any], layers: list[int], num_blocks: int, geometry: Geometry,
                   *, device: torch.device | str = "cpu") -> torch.Tensor:
    """Read FP32 dequantized native H3 tokens, without any learned processing.

    The dataset format stays unchanged; spatial adaptation belongs to Draft's
    autograd graph. Keep the same quantization inversion as aligned_history.
    """
    if not layers or num_blocks < 1:
        raise ValueError("native history requires layers and a positive prefix length")
    count = num_blocks * geometry.target_tokens_per_full_chunk
    result = torch.empty(len(layers), count, int(sample["target_dim"]), device=device, dtype=torch.float32)
    for index, layer in enumerate(layers):
        tokens = load_hidden_prefix(sample, layer, num_blocks)
        if tokens.shape != result[index].shape:
            raise ValueError("native H3 hidden tokens do not match the configured geometry")
        result[index].copy_(tokens)
    return result


def aligned_history(
    sample: dict[str, Any], layers: list[int], num_blocks: int, geometry: Geometry,
    *, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Align one block at a time with the original CPU FP32 interpolation.

    Time is unchanged, so trilinear interpolation never mixes adjacent
    chunks. Copy each result directly into its final dtype/device instead of
    materializing the entire multi-layer FP32 history and a stacked copy.
    """
    from history_adapter import align_hidden, history_thw

    if not layers or num_blocks < 1:
        raise ValueError("aligned history requires layers and a positive prefix length")
    frames = geometry.full_chunk_latents
    target_thw = history_thw(geometry, frames, target=False)
    block_tokens = frames * target_thw[1] * target_thw[2]
    result = torch.empty(
        len(layers), num_blocks * block_tokens, int(sample["target_dim"]), device=device, dtype=dtype,
    )
    for index, layer in enumerate(layers):
        payload = sample["h3_hidden"][hidden_key(layer)]
        if payload.get("quantization") != QUANTIZATION:
            raise ValueError("unsupported H3 hidden quantization")
        if payload["values"].shape[0] < num_blocks:
            raise ValueError(f"need {num_blocks} hidden blocks, found {payload['values'].shape[0]}")
        for block in range(num_blocks):
            one = {**payload, "values": payload["values"][block:block + 1],
                   "scales": payload["scales"][block:block + 1]}
            tokens = dequantize_prefix(one, 1)
            aligned = align_hidden(tokens, history_thw(geometry, frames, target=True), target_thw)
            result[index, block * block_tokens:(block + 1) * block_tokens].copy_(aligned)
    return result


def validate_pair(sample: dict[str, Any], path: Path, geometry: Geometry, layers: list[int], *, need_wan: bool) -> None:
    if sample.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} sample")
    if sample.get("latent_layout") != CHUNK_LATENT_LAYOUT:
        raise ValueError(
            f"{path} latent_layout={sample.get('latent_layout')!r}; "
            f"expected per-chunk re-encode {CHUNK_LATENT_LAYOUT}"
        )
    if not same_geometry(sample.get("geometry", {}), geometry):
        raise ValueError(f"{path} was built with a different geometry")
    full = sample.get("h3_full_latents")
    tail = sample.get("h3_tail_latent")
    expected_full = (
        geometry.full_chunks, geometry.full_chunk_latents,
        geometry.target_channels, *geometry.target_latent_hw,
    )
    expected_tail = (geometry.tail_latents, geometry.target_channels, *geometry.target_latent_hw)
    if not isinstance(full, torch.Tensor) or tuple(full.shape) != expected_full:
        raise ValueError(f"{path} h3_full_latents must be {expected_full}")
    if not isinstance(tail, torch.Tensor) or tuple(tail.shape) != expected_tail:
        raise ValueError(f"{path} h3_tail_latent must be {expected_tail}")
    saved_layers = [int(value) for value in sample.get("target_layers", [])]
    if saved_layers != [int(value) for value in layers]:
        raise ValueError(f"{path} target layers {saved_layers} do not match the config")
    for layer in layers:
        payload = sample["h3_hidden"][hidden_key(layer)]
        values = payload["values"]
        expected_hidden = (
            geometry.full_chunks, geometry.target_tokens_per_full_chunk, int(sample["target_dim"]),
        )
        if tuple(values.shape) != expected_hidden:
            raise ValueError(f"{path} hidden layer {layer} has shape {tuple(values.shape)}")
    if need_wan:
        wan = sample.get("wan_latents")
        expected_wan = (
            geometry.full_chunks, geometry.wan_chunk_frames,
            geometry.wan_channels, *geometry.wan_latent_hw,
        )
        embeds = sample.get("prompt_embeds")
        if not isinstance(wan, torch.Tensor) or tuple(wan.shape) != expected_wan:
            raise ValueError(f"{path} wan_latents must be {expected_wan}")
        if sample.get("wan_layout") != WAN_LAYOUT:
            raise ValueError(f"{path} wan_layout={sample.get('wan_layout')!r}; expected {WAN_LAYOUT}")
        if not isinstance(embeds, torch.Tensor) or embeds.ndim != 3 or embeds.shape[0] != 1:
            raise ValueError(f"{path} is missing Wan prompt_embeds")

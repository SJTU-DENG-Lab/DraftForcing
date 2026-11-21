"""Raven-H3 target session and native Target evaluation.

The four calls match the old MAGI session: generate one or more chunks, decode,
encode, and clean-commit a prefix so the draft can read layer hiddens. Audio
rows stay empty during training/speculation. Pure Target evaluation calls
Raven's original video_only/joint/av_complete rollout and media decoder.
"""
from __future__ import annotations

import hashlib
import importlib
import os
import re
import time
from pathlib import Path
from typing import Any

import torch

from geometry import Geometry, geometry_from_config
from h3_common import H3_MODEL_DIR, H3_ROOT, RAVEN_DIR, atomic_text, ensure_raven_path, resolve_path
from latent_layout import broadcast_flag, broadcast_tensor


def _stable_seed(prompt: str) -> int:
    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


def _models_dir(cfg: dict[str, Any]) -> Path:
    """Resolve H3 weights from the repo root, not from the process cwd."""
    chosen = os.environ.get("H3_MODELS_DIR", cfg.get("h3_models_dir", H3_MODEL_DIR))
    path = Path(chosen)
    if not path.is_absolute():
        path = resolve_path(path)
    return path.resolve()


def _chunk_token_counts(cfg: dict[str, Any]) -> tuple[int, int]:
    """Packed rows of one full chunk and of the tail. Video-only has no audio rows."""
    geometry = geometry_from_config(cfg)
    patch_h, patch_w = geometry.target_patch_hw
    frame_tokens = patch_h * patch_w
    return geometry.full_chunk_latents * frame_tokens, geometry.tail_latents * frame_tokens


def _require_up_size(requested: int, world: int, full_tokens: int, tail_tokens: int) -> int:
    """Keep Ulysses size only when it divides the world and every chunk.

    H3 slices each chunk across the Ulysses group and does not pad rows.
    At 480×832 a full chunk is 1950 tokens, which 4 does not divide.
    """
    if requested < 1 or world < 1:
        raise ValueError("H3 UP size and world size must be positive")
    # Preserve the single-GPU smoke default. Other incompatible requests fail
    # explicitly rather than silently disabling Ulysses.
    if world == 1:
        requested = 1
    # Official projects/minimax_h3/configs/dit.yaml specifies 56 heads.
    if world % requested or 56 % requested:
        raise ValueError(f"H3_UP_SIZE={requested} must divide world={world} and 56 attention heads")
    if full_tokens % requested == 0 and tail_tokens % requested == 0:
        return requested
    legal = [
        size for size in range(1, world + 1)
        if world % size == 0 and full_tokens % size == 0 and tail_tokens % size == 0 and 56 % size == 0
    ]
    raise RuntimeError(
        f"H3_UP_SIZE={requested} does not divide chunk tokens "
        f"(full={full_tokens}, tail={tail_tokens}). Legal sizes for this world: {legal}"
    )


def _require_shard_size(requested: int, world: int) -> int:
    # Explicit cooperative settings can be reused by smaller workers.
    if requested < 1 or world < 1:
        raise ValueError("H3 shard size and world size must be positive")
    size = min(requested, world)
    if world % size:
        raise ValueError(f"H3_SHARD_SIZE={size} must divide this worker's world={world}")
    return size


def _render_config(cfg: dict[str, Any], destination: Path, prompt_file: Path, output_dir: Path,
                   *, independent: bool = False, av_mode: str = "video_only",
                   video_provider: str = "target", v2a_steps: int = 4) -> None:
    if av_mode not in {"video_only", "joint", "av_complete"}:
        raise ValueError(f"unsupported Raven AV mode: {av_mode}")
    if video_provider not in {"target", "file"} or v2a_steps < 1:
        raise ValueError("native Target needs video_provider=target/file and positive v2a_steps")
    variant = cfg.get("h3_target_variant", "raven_streaming")
    if variant != "raven_streaming":
        raise ValueError(f"unsupported h3_target_variant: {variant}")
    template = H3_ROOT / "configs" / "raven_runtime.yaml"
    world = 1 if independent else int(os.environ.get("WORLD_SIZE", "1"))
    up = 1 if independent else int(os.environ.get("H3_UP_SIZE", cfg.get("h3_up_size", 1)))
    shard = 1 if independent else int(os.environ.get("H3_SHARD_SIZE", cfg.get("h3_shard_size", 1)))
    full_tokens, tail_tokens = _chunk_token_counts(cfg)
    up = _require_up_size(up, world, full_tokens, tail_tokens)
    shard = _require_shard_size(shard, world)
    models = _models_dir(cfg)
    values = {
        "SEED": int(cfg.get("seed", 0)),
        "NUM_FRAMES": int(cfg["num_frames"]),
        "HEIGHT": int(cfg["video_height"]),
        "WIDTH": int(cfg["video_width"]),
        "PROMPT_FILE": prompt_file.resolve(),
        "NUM_PROMPTS": 1,
        "UP_SIZE": up,
        "SHARD_SIZE": shard,
        "V2A_STEPS": v2a_steps,
        "AV_MODE": av_mode,
        "OUTPUT_DIR": output_dir.resolve(),
        "DATA_MODULE": ("projects.minimax_h3.data.causal_text_only_video_only" if av_mode == "video_only"
                        else "projects.minimax_h3.data.causal_text_only"),
        "DATA_CLASS": "CausalTextOnlyVideoOnlyDataset" if av_mode == "video_only" else "CausalTextOnlyT2AVDataset",
        "VIDEO_PROVIDER": video_provider,
        "LATENT_DUMP_DIR": "null",
        # The per-job replay directory is assigned before native_rollout().
        "VIDEO_LATENTS_DIR": output_dir.resolve() if av_mode == "av_complete" and video_provider == "file" else "null",
        "STATS_DIR": "null",
        "MODELS_DIR": models.resolve(),
    }
    text = template.read_text(encoding="utf-8")
    for key, value in values.items():
        text = text.replace(f"__{key}__", str(value))
    # ``__inherit__`` is a real Raven config key, so only uppercase tokens count.
    leftover = sorted(set(re.findall(r"__[A-Z][A-Z0-9_]*__", text)))
    if leftover:
        raise RuntimeError(f"unfilled H3 config placeholder in {template}: {leftover}")
    atomic_text(destination, text)


def _unwrap(module: torch.nn.Module) -> torch.nn.Module:
    current = module
    seen: set[int] = set()
    while id(current) not in seen:
        seen.add(id(current))
        nxt = getattr(current, "_fsdp_wrapped_module", None) or getattr(current, "module", None)
        if nxt is None or nxt is current:
            break
        current = nxt
    return current


def _dit_blocks(backbone: torch.nn.Module) -> list[torch.nn.Module]:
    for candidate in (backbone, _unwrap(backbone)):
        dit = getattr(candidate, "dit", None)
        blocks = getattr(dit, "blocks", None)
        if blocks is not None:
            return list(blocks)
    raise RuntimeError("H3 backbone has no dit.blocks; cannot capture clean-commit hiddens")


def _gather_sequence(tensor: torch.Tensor) -> torch.Tensor:
    from common.distributed.unified_parallel import (
        get_unified_parallel_group,
        get_unified_parallel_world_size,
    )

    world = int(get_unified_parallel_world_size() or 1)
    if world <= 1:
        return tensor
    parts = [torch.empty_like(tensor) for _ in range(world)]
    torch.distributed.all_gather(parts, tensor.contiguous(), group=get_unified_parallel_group())
    dim = 1 if tensor.ndim == 3 else 0
    return torch.cat(parts, dim=dim)


class H3Session:
    """Raven target, collective within this session's process group.

    Training sessions use a singleton process group and session-local rank 0
    on EVERY training rank. Inference retains the collaborative H3 world.

    FSDP2 uses version counters during unshard. Public calls explicitly disable
    inference_mode, then disable autograd, even if the caller enabled it. The
    decorator order matters: inference_mode(False) can re-enable grad mode.
    """

    def __init__(self, engine: Any, geometry: Geometry, layers: list[int], rank: int,
                 *, group=None, independent: bool = False, target_variant: str = "raven_streaming") -> None:
        self.engine = engine
        self.meta = engine.meta
        self.models = engine.models
        self.geometry = geometry
        self.layers = [int(layer) for layer in layers]
        self.rank = int(rank)
        self.group = group
        self.independent = bool(independent)
        self.target_variant = target_variant
        self.hidden_owner = 0
        self._prompt: str | None = None
        self._inputs = None
        self._cache = None
        self._video_eps: torch.Tensor | None = None
        self._legacy_video_eps: torch.Tensor | None = None
        self.whole_video_noise = None
        self._native_clean = False
        self._cached_latent_frames = -1
        self._video: torch.Tensor | None = None
        self._committed_frames = 0
        self._hidden_parts: dict[int, list[torch.Tensor]] = {}
        self._hidden_cache: dict[int, torch.Tensor] | None = None
        self._hidden_cache_key: tuple | None = None

    def _device(self) -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    @property
    def backbone(self) -> torch.nn.Module:
        return self.models["backbone"]

    def _broadcast_optional(self, value: torch.Tensor | None, *, src: int = 0) -> torch.Tensor | None:
        source = torch.distributed.get_global_rank(self.group, src) if self.group is not None else src
        present = broadcast_flag(value is not None if self.rank == src else None,
                                 self._device(), src=source, group=self.group)
        if not present:
            return None
        return broadcast_tensor(value if self.rank == src else None, src=source, group=self.group)

    def _prepare(self, prompt: str, *, initialize_eps: bool = True) -> None:
        device = self._device()
        if self._prompt != prompt or self._inputs is None:
            self._inputs = self.meta._validation_inputs(self.engine.config, self.models, [prompt])
            self.meta.sampling_timesteps.set_timesteps(seqlen=self._inputs.seqlens, device=device)
            layout = self._inputs.layouts[0]
            if int(layout.latent_shape[1]) != self.geometry.target_latent_frames:
                raise RuntimeError(
                    f"H3 packed {layout.latent_shape[1]} video latents, geometry expects "
                    f"{self.geometry.target_latent_frames}"
                )
            if layout.audio_shape[2] != 0:
                raise RuntimeError("video_only layout still has audio rows")
            self._legacy_video_eps = None
            self._prompt = prompt
            self._cache = None
            self._cached_latent_frames = -1
        if initialize_eps:
            if self._legacy_video_eps is None:
                from common.seed import RandomState
                rng = RandomState(_stable_seed(prompt))
                self._legacy_video_eps = torch.empty(self._inputs.layouts[0].latent_shape, device=device).normal_(
                    generator=rng.torch_cuda_generator)
            self._video_eps = self._legacy_video_eps

    def _new_cache(self):
        from utils.naive_cache import NaiveCache

        inputs = self._inputs
        pad = self.meta._sp_size() > 1
        batch = inputs.batch_size
        self._cache = NaiveCache(
            self.meta._num_layers(self.backbone),
            batch + (1 if pad else 0),
            sink=list(inputs.sinks) + ([0] if pad else []),
            window_size=list(inputs.window_sizes) + ([0] if pad else []),
        )
        self.meta._text_cache_fill(self.backbone, inputs, self._cache)
        self._cached_latent_frames = 0

    def _chunk_video(self, video: torch.Tensor, index: int) -> torch.Tensor:
        start, stop = self.geometry.latent_range(index)
        return video[:, start:stop]

    def _chunk_eps(self, index: int) -> torch.Tensor:
        start, stop = self.geometry.latent_range(index)
        return self._video_eps[:, start:stop]

    def _empty_audio(self) -> torch.Tensor:
        shape = self._inputs.layouts[0].audio_shape
        return torch.zeros(shape, device=self._device())

    def _clean_commit(self, index: int, video: torch.Tensor, capture: dict[int, list[torch.Tensor]] | None) -> None:
        if not self.geometry.commits_history(index):
            return
        chunk = self._inputs.layouts[0].chunks[index]
        if chunk.clean_start is None:
            raise RuntimeError(f"H3 chunk {index} has no clean copy to commit")
        grab = _HiddenGrab(self.layers) if capture is not None else None
        if grab is not None:
            grab.install(self.backbone)
        zeros = torch.zeros(self._inputs.batch_size, device=self._device())
        audio = self._empty_audio()
        try:
            self.meta._chunk_forward(
                self.backbone, self._inputs, chunk_index=index, role="clean",
                video_rows_source=[self._chunk_video(video, index)],
                audio_rows_source=[audio],
                video_timesteps=zeros, audio_timesteps=zeros,
                cache=self._cache, update_cache=True,
                video_eps_source=[self._chunk_eps(index)],
                audio_eps_source=[audio],
            )
        finally:
            if grab is not None:
                grab.close()
        if capture is not None and grab is not None:
            tokens = grab.gathered_video_tokens(
                int(chunk.video_rows), keep=self.rank == getattr(self, "hidden_owner", 0),
                keep_on_device=self.independent,
            )
            for layer, matrix in tokens.items():
                capture.setdefault(layer, []).append(matrix)

    def _rebuild(self, prompt: str, prefix: torch.Tensor | None, capture: bool) -> dict[int, torch.Tensor] | None:
        self._native_clean = False
        self.whole_video_noise = None
        self._hidden_cache = None
        self._hidden_cache_key = None
        self._prepare(prompt)
        self._new_cache()
        captured: dict[int, list[torch.Tensor]] | None = {} if capture else None
        if prefix is None:
            self._video = None
            self._committed_frames = 0
            self._hidden_parts = {}
            return None
        prefix = prefix.to(device=self._device(), dtype=torch.bfloat16)
        video = prefix[0]
        blocks = self.geometry.prefix_blocks(int(video.shape[1]))
        for index in range(blocks):
            self._clean_commit(index, video, captured if self.geometry.commits_history(index) else None)
        self._cached_latent_frames = int(video.shape[1])
        self._video = video.detach()
        self._committed_frames = int(video.shape[1])
        self._hidden_parts = {layer: list(pieces) for layer, pieces in (captured or {}).items()}
        if not capture or self.rank != 0:
            return None
        if captured is None:
            return None
        return self.captured_hidden()

    def _invalidate_trajectory(self) -> None:
        """Drop KV left by a native multi-chunk sample.

        Its cache and hidden bookkeeping cannot be reused as an incremental
        trajectory. Inference opens a fresh cache before selecting chunks.
        """
        self._cache = None
        self._video = None
        self._committed_frames = 0
        self._hidden_parts = {}
        self._hidden_cache = None
        self._hidden_cache_key = None
        self._cached_latent_frames = -1
        self.whole_video_noise = None

    def _denoise_chunk(self, index: int, rng: Any, paired_noise=None) -> torch.Tensor:
        length = self.geometry.block_latent_frames(index)
        layout = self._inputs.layouts[0]
        channels, _time, height, width = layout.latent_shape
        noise = (paired_noise(0)[1][0] if paired_noise is not None else
                 torch.empty(channels, length, height, width, device=self._device()).normal_(
                     generator=rng.torch_cuda_generator))
        audio = self._empty_audio()
        optional = {} if paired_noise is None else {"paired_noise": paired_noise}
        return self.meta._denoise_video_only(
            self.backbone, self._inputs, self._cache, index,
            [noise], [audio[:, :, 0:0]], self.meta.sampling_timesteps.timesteps, rng,
            **optional,
        )[0]

    @torch.inference_mode(False)
    @torch.no_grad()
    def start_trajectory(self, prompt: str, *, seed: int | None = None,
                         draft_steps: int = 0, pair_draft: bool = True,
                         seed_policy: str | None = None, native_clean: bool = False) -> None:
        """Open an empty KV cache. Later chunks are committed one at a time."""
        if native_clean:
            from paired_noise import inference_seed_policy
            seed_policy = inference_seed_policy(override=seed_policy)
            if seed is None:
                raise ValueError("native clean inference needs an explicit video seed")
        elif seed_policy is None:
            seed_policy = "whole_video_v1"  # Preserve the existing training API.
        self.whole_video_noise = None
        self._native_clean = bool(native_clean)
        if seed is None:
            self._prepare(prompt)
        else:
            from paired_noise import CHUNK_RNG_REPLAY, WHOLE_VIDEO_SEED, ChunkReplayNoise, WholeVideoNoise
            self._prepare(prompt, initialize_eps=False)
            if type(self.meta.sampler).__name__ != "ConsistencySampler":
                raise ValueError("whole-video noise reservations require Raven's ConsistencySampler")
            if seed_policy not in {CHUNK_RNG_REPLAY, WHOLE_VIDEO_SEED}:
                raise ValueError("indexed noise needs whole_video_v1 or chunk_rng_replay_v1")
            noise_cls = ChunkReplayNoise if seed_policy == CHUNK_RNG_REPLAY else WholeVideoNoise
            self.whole_video_noise = noise_cls(
                self.geometry, seed, self._device(), int(self.meta.sampling_timesteps.timesteps.numel()),
                draft_steps=draft_steps, pair_draft=pair_draft,
            )
            self._video_eps = self.whole_video_noise.video_eps
        self._new_cache()
        self._video = None
        self._committed_frames = 0
        self._hidden_parts = {layer: [] for layer in self.layers}
        self._hidden_cache = None
        self._hidden_cache_key = None

    @torch.inference_mode(False)
    @torch.no_grad()
    def sample_next(self, seed: int, *, paired_noise: bool = False) -> torch.Tensor:
        """Sample the next chunk from the committed KV. Does not write that KV."""
        if self._cache is None or self._inputs is None:
            raise RuntimeError("sample_next requires start_trajectory or commit_history")
        index = self.geometry.prefix_blocks(self._committed_frames)
        if index >= self.geometry.num_blocks:
            raise RuntimeError("H3 trajectory has no block left to sample")
        if self.whole_video_noise is not None:
            noise = self.whole_video_noise
            if int(seed) != noise.seed:
                raise ValueError("whole-video sampling must pass the video seed, without block offsets")
            if paired_noise and not noise.pair_draft:
                raise ValueError("whole-video Draft/Target pairing differs from the trajectory configuration")
            chunk = self._denoise_chunk(index, noise.rng, noise.target_source(index))
            return chunk.unsqueeze(0) if self._native_clean else chunk.unsqueeze(0).to(dtype=torch.bfloat16)
        from common.seed import RandomState
        stream = None
        if paired_noise:
            from paired_noise import PairedNoise
            if not self.geometry.is_draftable(index):
                raise ValueError("paired noise is only defined for full Draft chunks")
            if type(self.meta.sampler).__name__ != "ConsistencySampler":
                raise ValueError("paired H3 noise requires the native ConsistencySampler")
            stream = PairedNoise(self.geometry, seed, self._device())
        chunk = self._denoise_chunk(index, RandomState(int(seed)), stream)
        return chunk.unsqueeze(0) if self._native_clean else chunk.unsqueeze(0).to(dtype=torch.bfloat16)

    @torch.inference_mode(False)
    @torch.no_grad()
    def commit_selected(self, chunk: torch.Tensor | None, *, src: int = 0) -> None:
        """Clean-commit one chosen chunk and append its hidden states."""
        chunk = self._broadcast_optional(chunk if self.rank == src else None, src=src)
        if chunk is None:
            raise RuntimeError("commit_selected requires a latent chunk")
        if self._cache is None or self._inputs is None:
            raise RuntimeError("commit_selected requires an open trajectory")
        # Native Raven commits the sampler's x0 directly. Quantizing it before
        # the clean forward also changes the cache, even without a VAE roundtrip.
        chunk = chunk.to(device=self._device()) if self._native_clean else chunk.to(
            device=self._device(), dtype=torch.bfloat16)
        index = self.geometry.prefix_blocks(self._committed_frames)
        expected = self.geometry.block_latent_frames(index)
        if int(chunk.shape[2]) != expected:
            raise RuntimeError(
                f"block {index} commit has {chunk.shape[2]} frames, geometry expects {expected}"
            )
        piece = chunk[0]
        self._video = piece if self._video is None else torch.cat((self._video, piece), dim=1)
        capture = self._hidden_parts if self.geometry.commits_history(index) else None
        self._clean_commit(index, self._video, capture)
        self._committed_frames = int(self._video.shape[1])
        self._cached_latent_frames = self._committed_frames

    def committed_latent(self) -> torch.Tensor | None:
        """Committed prefix as ``[1, C, T, H, W]``, or None before the first commit."""
        if self._video is None:
            return None
        return self._video.unsqueeze(0)

    def release_trajectory(self) -> None:
        """Release frozen target KV/hidden after training prefixes are prepared."""
        self._invalidate_trajectory()

    def captured_hidden(self) -> dict[int, torch.Tensor] | None:
        """Clean-commit hiddens on hidden_owner, [chunks, tokens, dim] per layer."""
        if self.rank != getattr(self, "hidden_owner", 0) or not self._hidden_parts:
            return None
        if any(len(pieces) == 0 for pieces in self._hidden_parts.values()):
            return None
        key = tuple((layer, tuple(id(piece) for piece in pieces))
                    for layer, pieces in self._hidden_parts.items())
        if key != self._hidden_cache_key:
            self._hidden_cache = {
                layer: torch.stack(pieces, dim=0).to(dtype=torch.float16).cpu()
                for layer, pieces in self._hidden_parts.items()
            }
            self._hidden_cache_key = key
        return self._hidden_cache

    def live_hidden(self) -> dict[int, torch.Tensor] | None:
        """Unquantized clean-commit features for final32 history and Anchor Gap."""
        if self.rank != getattr(self, "hidden_owner", 0) or not self._hidden_parts or any(not x for x in self._hidden_parts.values()):
            return None
        return {layer: torch.stack(pieces, dim=0) for layer, pieces in self._hidden_parts.items()}

    @torch.inference_mode(False)
    @torch.no_grad()
    def generate_blocks(self, prompt: str, prefix: torch.Tensor | None, new_blocks: int, seed: int) -> torch.Tensor:
        """Sample ``new_blocks`` chunks. ``prefix`` is the committed NCTHW latent, or None."""
        from common.seed import RandomState

        prefix = self._broadcast_optional(prefix if self.rank == 0 else prefix)
        if prefix is not None:
            prefix = prefix.to(device=self._device(), dtype=torch.bfloat16)
        if new_blocks < 1:
            raise ValueError("new_blocks must be positive")
        self._rebuild(prompt, prefix, capture=False)
        start = 0 if prefix is None else self.geometry.prefix_blocks(int(prefix.shape[2]))
        if start + new_blocks > self.geometry.num_blocks:
            raise ValueError(f"cannot generate {new_blocks} chunks from block {start}")
        rng = RandomState(int(seed))
        produced = []
        video = None if prefix is None else prefix[0]
        try:
            for offset in range(new_blocks):
                index = start + offset
                chunk = self._denoise_chunk(index, rng)
                produced.append(chunk)
                video = chunk if video is None else torch.cat((video, chunk), dim=1)
                self._clean_commit(index, video, None)
            return torch.cat(produced, dim=1).unsqueeze(0).to(dtype=torch.bfloat16)
        finally:
            # Incremental sampling commits raw diffusion only for chunks inside this
            # call. The persistent trajectory cache stays with commit_selected.
            self._invalidate_trajectory()

    @torch.inference_mode(False)
    @torch.no_grad()
    def native_rollout(self, prompt: str, seed: int, *, seed_policy: str | None = None):
        """Use Raven's original rollout and decode for a whole Target clip.

        Causal models always reset their private RNG per output chunk. Keep
        native model/sampler/cache calls; the leader decodes as Raven validate.
        """
        from paired_noise import inference_seed_policy, native_chunk_rng

        seed_policy = inference_seed_policy({"h3_target_variant": self.target_variant}, seed_policy)
        from common.seed import RandomState

        device = self._device()
        if self.geometry.fps != 24:
            raise ValueError("native Raven's shared audio/video clock requires fps=24")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        self._invalidate_trajectory()
        inputs = self.meta._validation_inputs(self.engine.config, self.models, [prompt])
        layout = inputs.layouts[0]
        expected = (self.geometry.target_channels, self.geometry.target_latent_frames,
                    *self.geometry.target_latent_hw)
        if tuple(layout.latent_shape) != expected or len(layout.chunks) != self.geometry.num_blocks:
            raise RuntimeError("native Raven layout does not match the configured H3 geometry")
        mode = self.meta.av_mode
        if (mode == "video_only") != (layout.audio_shape[2] == 0):
            raise RuntimeError("native AV mode and audio-row layout disagree")
        rng = RandomState(int(seed))
        with native_chunk_rng(self.meta, rng, seed, self.geometry):
            latents, _ = self.meta._rollout_latents(self.backbone, inputs, rng,
                                                  keep_trajectory=False, rngs=[rng])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        sampled = time.perf_counter()
        frames = waveform = None
        if self.rank == 0:
            frames, waveform = self.meta._decode_latents(self.models, latents, index=0)
            if frames.ndim == 4:
                frames = frames.unsqueeze(0)
            expected_frames = (1, 3, self.geometry.num_frames,
                               self.geometry.video_height, self.geometry.video_width)
            if tuple(frames.shape) != expected_frames:
                raise RuntimeError(f"native H3 decode returned {tuple(frames.shape)}, expected {expected_frames}")
            if mode != "video_only" and (waveform is None or waveform.ndim != 2 or waveform.shape[-1] == 0):
                raise RuntimeError("native audio mode did not decode an audio waveform")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        decoded = time.perf_counter()
        return latents, frames, waveform, {"target": sampled - started,
            "decode": decoded - sampled, "total": decoded - started}

    @torch.inference_mode(False)
    @torch.no_grad()
    def commit_history(self, latent: torch.Tensor | None, prompt: str) -> dict[int, torch.Tensor] | None:
        """Replay the clean prefix and return per-layer hiddens on rank 0.

        Each value is ``[full_chunks, tokens, dim]``. The tail is not included.
        """
        latent = self._broadcast_optional(latent if self.rank == 0 else latent)
        return self._rebuild(prompt, latent, capture=True)

    @torch.inference_mode(False)
    @torch.no_grad()
    def decode(self, latent: torch.Tensor | None) -> torch.Tensor:
        """Decode NCTHW latents to uint8 ``[frames, 3, height, width]`` on every rank."""
        latent = self._broadcast_optional(latent if self.rank == 0 else latent)
        if self.rank == 0:
            pixels = _decode_video(self.models["video_vae"], latent)
        else:
            pixels = None
        return self._broadcast_optional(pixels)

    @torch.inference_mode(False)
    @torch.no_grad()
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """Encode uint8 ``[frames, 3, height, width]`` to a normalized NCTHW latent."""
        if self.rank == 0:
            if self.whole_video_noise is None:
                latent = _encode_video(self.models["video_vae"], pixels, self.geometry)
            else:
                # VAE posterior APIs do not accept a generator. Use Raven's
                # scoped RNG fork so extra labels cannot perturb later blocks.
                from common.seed import combine_seed, local_seed
                block = self.geometry.prefix_blocks(self._committed_frames)
                # Raven local_seed also seeds NumPy's legacy RNG, whose seed
                # range is uint32, whereas combine_seed returns a 63-bit value.
                posterior_seed = combine_seed(self.whole_video_noise.seed, "h3_vae_encode", block) % (2**32)
                with local_seed(posterior_seed):
                    latent = _encode_video(self.models["video_vae"], pixels, self.geometry)
        else:
            latent = None
        return self._broadcast_optional(latent)


class _HiddenGrab:
    def __init__(self, layers: list[int]) -> None:
        self.layers = {int(layer) for layer in layers}
        self.buffers: dict[int, torch.Tensor] = {}
        self.handles: list[Any] = []

    def install(self, backbone: torch.nn.Module) -> None:
        for index, block in enumerate(_dit_blocks(backbone)):
            if index in self.layers:
                self.handles.append(block.register_forward_hook(self._make(index)))

    def _make(self, index: int):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            self.buffers[index] = tensor.detach()
        return hook

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def gathered_video_tokens(self, video_rows: int, *, keep: bool = True,
                             keep_on_device: bool = False) -> dict[int, torch.Tensor]:
        missing = self.layers.difference(self.buffers)
        if missing:
            raise RuntimeError(f"clean commit did not reach H3 layers {sorted(missing)}")
        tokens = {}
        for layer, local in self.buffers.items():
            full = _gather_sequence(local)
            matrix = full[0] if full.ndim == 3 else full
            if matrix.shape[0] < video_rows:
                raise RuntimeError(
                    f"layer {layer} gathered {matrix.shape[0]} tokens, chunk has {video_rows} video rows"
                )
            # Keep the original Ulysses collective/order on every rank. Only
            # the global owner copies activations to CPU and retains them.
            if keep:
                # Keep native BF16 for live history. captured_hidden() still
                # performs the legacy FP16 cast for existing offline datasets.
                # Live training keeps ordinary detached BF16 tensors on GPU,
                # like v9; dataset/inference retain their existing CPU path.
                tokens[layer] = matrix[:video_rows].clone() if keep_on_device else matrix[:video_rows].cpu()
        self.buffers.clear()
        return tokens


def _decode_video(vae: torch.nn.Module, latent: torch.Tensor) -> torch.Tensor:
    if latent.ndim != 5 or latent.shape[0] != 1:
        raise ValueError(f"H3 latent must be [1, C, T, H, W], got {tuple(latent.shape)}")
    # Rollout stores latents on CPU. A single-rank worker does not broadcast
    # them onto CUDA, and Conv3d then selects the CPU-only slow_conv3d kernel.
    device = next(vae.parameters()).device
    video = latent.to(device=device, dtype=vae.param_dtype)
    video = video * vae.latents_std.to(video).view(1, -1, 1, 1, 1) + vae.latents_mean.to(video).view(1, -1, 1, 1, 1)
    frames = vae.processor.revert_tensor(vae.decode_base(video))
    if frames.ndim == 5:
        frames = frames[0]
    if frames.shape[0] == 3:
        frames = frames.permute(1, 0, 2, 3)
    if frames.ndim != 4 or frames.shape[1] != 3:
        raise RuntimeError(f"unexpected H3 decode shape {tuple(frames.shape)}")
    return frames.detach().clamp(0, 1).mul(255).round().to(torch.uint8)


def _encode_video(vae: torch.nn.Module, pixels: torch.Tensor, geometry: Geometry) -> torch.Tensor:
    if pixels.ndim != 4 or pixels.shape[1] != 3:
        raise ValueError(f"pixels must be [T, 3, H, W], got {tuple(pixels.shape)}")
    array = pixels.detach().cpu().permute(0, 2, 3, 1).contiguous().numpy()
    frame_count = int(pixels.shape[0])
    # Native encode trims to 17n+5 and its shortest legal clip is one full chunk
    # plus the tail (22 frames). A bare 5-frame tail is 17*0+5, so the length
    # check alone would select native encode and then fail the trim. That tail
    # uses the same encode_prefix path as an isolated 17-frame chunk.
    minimum_native = geometry.full_chunk_pixels + geometry.tail_pixels
    valid = (
        frame_count >= minimum_native
        and (frame_count - geometry.tail_pixels) % geometry.full_chunk_pixels == 0
    )
    # MiniMaxH3VideoVAE.encode is the raw CNN encoder. The clip API, including
    # encode_prefix, is encode_videos and returns one [C, T, H, W] latent.
    if valid:
        encoded = vae.encode_videos([array])
        latent = _as_video_latent(encoded[0], geometry)
        wanted = _latent_count_for_pixels(frame_count, geometry)
        if int(latent.shape[1]) != wanted:
            raise RuntimeError(f"H3 encode produced {latent.shape[1]} frames, geometry expects {wanted}")
    else:
        encoded, _pads = vae.encode_videos([array], encode_prefix=True)
        latent = _as_video_latent(encoded[0], geometry)
        # Continuation pads the front. Keep the trailing latents that cover this pixel span.
        wanted = _latent_count_for_pixels(frame_count, geometry)
        if latent.shape[1] < wanted:
            raise RuntimeError(f"H3 encode produced {latent.shape[1]} frames, need {wanted}")
        latent = latent[:, -wanted:]
    normalized = (latent - vae.latents_mean.to(latent).view(-1, 1, 1, 1)) / vae.latents_std.to(latent).view(-1, 1, 1, 1)
    return normalized.unsqueeze(0).to(dtype=torch.bfloat16)


def _as_video_latent(latent: torch.Tensor, geometry: Geometry) -> torch.Tensor:
    """``encode_videos`` returns one ``[C, T, H, W]`` clip, not a batch."""
    if latent.ndim == 5 and latent.shape[0] == 1:
        latent = latent[0]
    if latent.ndim != 4 or int(latent.shape[0]) != geometry.target_channels:
        raise RuntimeError(
            f"H3 encode_videos latent must be [C, T, H, W] with C={geometry.target_channels}, "
            f"got {tuple(latent.shape)}"
        )
    return latent


def _latent_count_for_pixels(frame_count: int, geometry: Geometry) -> int:
    if frame_count == geometry.num_frames:
        return geometry.target_latent_frames
    if frame_count % geometry.full_chunk_pixels == 0:
        return (frame_count // geometry.full_chunk_pixels) * geometry.full_chunk_latents
    if frame_count == geometry.tail_pixels:
        return geometry.tail_latents
    full, extra = divmod(frame_count, geometry.full_chunk_pixels)
    if extra != geometry.tail_pixels:
        raise ValueError(f"{frame_count} pixels is not a prefix of the H3 chunk table")
    return full * geometry.full_chunk_latents + geometry.tail_latents


@torch.no_grad()
def load_video_vae(cfg: dict[str, Any], work_dir: Path, device: torch.device, *, for_training: bool = False) -> torch.nn.Module:
    """Build only the video VAE using the target session's exact model config.

    Reconstruction needs neither the DiT nor either text/audio model. Keep
    Raven's weight loader, latent statistics, tiling and decode autocast.
    """
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    rendered = work_dir / "h3_vae_config.yaml"
    _render_config(cfg, rendered, work_dir / "unused_prompt.txt", work_dir,
                   independent=True)
    ensure_raven_path()
    os.chdir(RAVEN_DIR)
    from common.config import CfgNode
    from common.model import build_model

    model_config = CfgNode.from_file(rendered).models.video_vae
    model_config.placement.device = str(device)
    if for_training:
        # Dedicated frozen-decoder training instance. Preserve the official
        # runtime plugin while allowing input gradients and Sol's BF16 autocast.
        model_config.runtime.param_dtype = "bfloat16"
        for plugin in model_config.runtime.get("plugins", []):
            if plugin.get("class_name") == "AutocastNoGradWrapper" and "decode_base" in plugin.get("functions", []):
                plugin.grad_enabled = True
                plugin.autocast.dtype = "bfloat16"
    return build_model("video_vae", model_config)["model"]


@torch.inference_mode(False)
@torch.no_grad()
def open_session(cfg: dict[str, Any], work_dir: Path, *, independent: bool = False,
                 av_mode: str = "video_only", video_provider: str = "target", v2a_steps: int = 4) -> H3Session:
    """Build Raven on every rank; training/speculative defaults remain video-only."""
    variant = cfg.get("h3_target_variant", "raven_streaming")
    if variant != "raven_streaming":
        raise ValueError(f"unsupported h3_target_variant: {variant}")
    if independent and av_mode != "video_only":
        raise ValueError("independent training sessions require the video-only layout")
    if torch.cuda.is_initialized():
        raise RuntimeError("open_session must run before any CUDA call so Raven can configure NCCL")
    work_dir = Path(work_dir)
    if independent:
        work_dir = work_dir / f"rank_{int(os.environ.get('RANK', '0')):03d}"
    work_dir.mkdir(parents=True, exist_ok=True)
    prompt_file = work_dir / "h3_prompt_placeholder.txt"
    if not prompt_file.is_file():
        atomic_text(prompt_file, "placeholder\n")
    rendered = work_dir / "h3_video_only.yaml"
    _render_config(cfg, rendered, prompt_file, work_dir / "h3_run", independent=independent,
                   av_mode=av_mode, video_provider=video_provider, v2a_steps=v2a_steps)
    ensure_raven_path()
    os.chdir(RAVEN_DIR)
    from common.config import CfgNode
    from common.distributed.init import configure_distributed
    from common.engine import BaseEngine
    from common.logging import configure_logging
    from common.persistence import configure_persistence, resolve_run_dirs

    config = CfgNode.from_file(rendered)
    if independent:
        # Keep native precision, wrapping and offload; only isolate its mesh.
        for model_config in config.models.values():
            fsdp = model_config.get("placement", {}).get("fsdp")
            if fsdp is not None:
                fsdp["independent_replica"] = True
    config = resolve_run_dirs(config, rendered)
    config = configure_logging(config)
    config = configure_distributed(config)
    config = configure_persistence(config, rendered, [])
    meta_cls = getattr(importlib.import_module(config.meta_model.module), config.meta_model.class_name)
    engine = BaseEngine(config, meta_cls(config))
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    group = None
    if independent:
        from common.model.placement import get_independent_replica_mesh
        group = get_independent_replica_mesh().get_group()
        rank = torch.distributed.get_rank(group)
    geometry = geometry_from_config(cfg)
    layers = [int(value) for value in cfg["target_layers"]]
    return H3Session(engine, geometry, layers, rank, group=group, independent=independent,
                     target_variant=variant)

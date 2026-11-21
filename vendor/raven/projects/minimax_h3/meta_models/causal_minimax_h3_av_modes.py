# SPDX-License-Identifier: Apache-2.0
"""Three ways to run RAVEN-H3 when only the VIDEO stream is to be accelerated.

``CausalMiniMaxH3AVModes`` subclasses the stock validation-only meta model and
changes *only* how one media chunk is produced.  The KV-cache bookkeeping, text
cache fill, packed row layout, per-row timestep table and clean-commit rule are
the unmodified parent helpers.

``meta_model.av_mode``

``joint``       The released behaviour: audio and video rows of a chunk are
                denoised together (4 NFE) and then committed (1 clean forward).
                Used as the quality / cost reference.  Optionally dumps the
                resulting latents (``latent_dump_dir``) so ``av_complete`` can
                replay the *same* video.

``video_only``  Approach 1.  The packed sequence contains NO audio rows at all
                (the dataset class must be ``CausalTextOnlyVideoOnlyDataset``).
                Only video is denoised and committed; no audio is produced and
                the mp4 is silent.  The released LoRA was trained with audio
                rows in context, so this is a distribution shift whose cost has
                to be measured, not assumed.

``av_complete`` Approach 2.  Audio rows are kept.  The video chunk comes from a
                *video provider* (a stand-in for the accepted draft chunk).  The
                target then generates only the audio of that chunk with the
                video rows presented as clean context (timestep 0, i.e. the
                parent's 0.999*x0+0.001*eps clean augmentation, using the very
                eps that the later commit uses), and finally commits video +
                generated audio as clean rows.

                ``meta_model.video_provider``
                    ``file``     video latents dumped by a ``joint`` run
                                 (``video_latents_dir``); isolates the audio
                                 quality of video-conditioned generation.
                    ``target``   the target itself denoises the chunk jointly,
                                 keeps the VIDEO, throws its audio away and
                                 regenerates audio from the clean video.  An
                                 ablation of "decoupled audio" vs "joint".
                    ``external`` call ``set_video_provider(fn)``; this is the
                                 hook for the 1.3B draft.

Cost model (full-chunk DiT forwards per chunk, counted by this class):

    joint                      N_video + 1                   (N = 4)
    video_only                 N_video + 1                   (audio rows are ~1%
                                                             of the rows, so
                                                             each forward is
                                                             only marginally
                                                             cheaper)
    av_complete (file/external) N_audio_v2a + 1
    av_complete (target)       N_video + N_audio_v2a + 1

``av_complete`` as implemented is EXACT but not cheap per forward: every audio
NFE still runs all rows of the chunk, because video rows attend bidirectionally
to the (noisy) audio rows inside a chunk, so their hidden states are not
reusable across NFEs.  The saving comes from using fewer audio NFEs
(``diffusion.v2a_audio_sampling_timesteps``) -- a quality/speed trade-off that
this class makes measurable via ``stats``.  An audio-rows-only query path would
need an approximation inside the DiT attention and is intentionally not
implemented here.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

import projects.minimax_h3.meta_models.causal_minimax_h3_base as _base
from common.distributed import ops
from common.distributed.ops import get_device
from common.logging import get_logger
from projects.minimax_h3.meta_models.causal_minimax_h3_base import (
    CausalMiniMaxH3Base,
    ForwardInput,
    _RolloutX0s,
)
from utils.naive_cache import NaiveCache

logger = get_logger()

AV_MODES = ("joint", "video_only", "av_complete")
VIDEO_PROVIDERS = ("file", "target", "external")

VideoProvider = Callable[[int, dict[str, Any]], Sequence[torch.Tensor]]


# ``_chunk_forward`` unpacks the audio logits of every chunk, and the stock
# helper rejects ``audio_t <= 0``.  A video-only chunk legitimately has zero
# audio rows, so give that one case an explicit empty result and delegate every
# other call unchanged.
_stock_unpack_audio = _base.minimax_h3_unpack_audio_tokens


def _unpack_audio_allowing_empty(rows: torch.Tensor, *, audio_t: int, audio_channel: int):
    if int(audio_t) == 0 and rows.shape[0] == 0:
        return rows.new_zeros((int(audio_channel), int(rows.shape[-1]), 0))
    return _stock_unpack_audio(rows, audio_t=audio_t, audio_channel=audio_channel)


_base.minimax_h3_unpack_audio_tokens = _unpack_audio_allowing_empty


def prompt_key(prompt: str) -> str:
    """Stable file key shared by the dump (joint) and replay (av_complete) runs."""
    return hashlib.md5(prompt.encode("utf-8")).hexdigest()[:16]


class CausalMiniMaxH3AVModes(CausalMiniMaxH3Base):
    def __init__(self, config: Any) -> None:
        super().__init__(config)
        meta = config.meta_model
        self.av_mode: str = str(meta.get("av_mode", "joint"))
        if self.av_mode not in AV_MODES:
            raise ValueError(f"meta_model.av_mode must be one of {AV_MODES}, got {self.av_mode!r}")
        self.video_provider_name: str = str(meta.get("video_provider", "file"))
        if self.video_provider_name not in VIDEO_PROVIDERS:
            raise ValueError(f"meta_model.video_provider must be one of {VIDEO_PROVIDERS}")
        self.latent_dump_dir = meta.get("latent_dump_dir", None)
        self.video_latents_dir = meta.get("video_latents_dir", None)
        self.stats_dir = meta.get("stats_dir", None)
        if self.av_mode == "av_complete" and self.video_provider_name == "file":
            if not self.video_latents_dir:
                raise ValueError("av_complete with video_provider=file needs meta_model.video_latents_dir")

        # Audio grid used for the video-conditioned audio NFEs.  Defaults to the
        # regular audio grid; override to trade audio quality for speed.
        self.v2a_audio_timesteps = self._diffusion.get(
            "v2a_audio_sampling_timesteps", self.audio_sampling_timesteps
        )
        self._external_provider: VideoProvider | None = None
        self._active_prompts: list[str] = []
        self._counts = {"noise": 0, "clean": 0}

    # ------------------------------------------------------------------
    # Hooks used by the validation driver
    # ------------------------------------------------------------------

    def set_video_provider(self, provider: VideoProvider) -> None:
        """Hook for the draft: ``provider(chunk_index, ctx) -> [C,t,H,W] per sample``.

        ``ctx`` carries ``inputs``, ``prompts``, ``backbone`` and ``cache`` (the
        live KV cache holding the text and every committed chunk).
        """
        self._external_provider = provider

    def _validation_inputs(self, config: Any, models: dict[str, Any], prompts: Sequence[str]):
        # Remember which prompt each batch row is: the latent dump / replay is
        # keyed by prompt text, not by rank-local order.
        self._active_prompts = [str(prompt) for prompt in prompts]
        return super()._validation_inputs(config, models, prompts)

    def _chunk_forward(self, model: Any, inputs: ForwardInput, *, chunk_index: int, role: str, **kwargs: Any):
        self._counts[role] += 1
        return super()._chunk_forward(model, inputs, chunk_index=chunk_index, role=role, **kwargs)

    @staticmethod
    def _decode_latents(models: dict[str, Any], latents: _RolloutX0s, index: int = 0):
        if latents.audio[index].shape[-1] > 0:
            return _base.CausalMiniMaxH3Base._decode_latents(models, latents, index=index)
        video_vae = models["video_vae"]
        video = latents.video[index].unsqueeze(0).to(dtype=video_vae.param_dtype)
        video = video * video_vae.latents_std.to(video).view(1, -1, 1, 1, 1) + video_vae.latents_mean.to(
            video
        ).view(1, -1, 1, 1, 1)
        frames = video_vae.processor.revert_tensor(video_vae.decode_base(video))
        return frames, None  # silent clip

    # ------------------------------------------------------------------
    # Rollout dispatch
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _rollout_latents(
        self,
        backbone: Any,
        inputs: ForwardInput,
        rng: Any,
        *,
        keep_trajectory: bool,
        rngs: Sequence[Any] | None = None,
        trajectory_x0_chunks: Any = None,
    ):
        self._counts = {"noise": 0, "clean": 0}
        device = get_device()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()

        if self.av_mode == "joint":
            result = super()._rollout_latents(
                backbone, inputs, rng, keep_trajectory=keep_trajectory, rngs=rngs,
                trajectory_x0_chunks=trajectory_x0_chunks,
            )
        else:
            assert not keep_trajectory and trajectory_x0_chunks is None, (
                "av_mode != joint is an inference-only path"
            )
            result = (self._rollout_modes(backbone, inputs, rng, rngs), [])

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        self._record(result[0], inputs, elapsed)
        return result

    # ------------------------------------------------------------------
    # video_only / av_complete rollout
    # ------------------------------------------------------------------

    def _rollout_modes(self, backbone: Any, inputs: ForwardInput, rng: Any, rngs: Sequence[Any] | None):
        device = get_device()
        batch = inputs.batch_size
        sample_rngs = rngs if rngs is not None else [rng] * batch
        step_rng = rngs if rngs is not None else rng

        # Same draw order as the parent, so for one seed the first draw (the
        # video noise) is identical across modes.
        def draw(shape_of) -> list[torch.Tensor]:
            return [
                torch.empty(shape_of(layout), device=device).normal_(generator=self._generator(sample_rngs[i]))
                for i, layout in enumerate(inputs.layouts)
            ]

        video_noises = draw(lambda layout: layout.latent_shape)
        audio_noises = draw(lambda layout: layout.audio_shape)
        video_eps = draw(lambda layout: layout.latent_shape)
        audio_eps = draw(lambda layout: layout.audio_shape)

        self.sampling_timesteps.set_timesteps(seqlen=inputs.seqlens, device=device)
        self.audio_sampling_timesteps.set_timesteps(seqlen=inputs.seqlens, device=device)
        self.v2a_audio_timesteps.set_timesteps(seqlen=inputs.seqlens, device=device)
        video_grid = self.sampling_timesteps.timesteps
        joint_audio_grid = self.audio_sampling_timesteps.timesteps
        v2a_grid = self.v2a_audio_timesteps.timesteps
        for name, grid in (("video", video_grid), ("audio", joint_audio_grid), ("v2a audio", v2a_grid)):
            assert grid.dim() == 1, f"dynamic-shift {name} grid is not supported"
        if self.av_mode == "video_only":
            assert all(layout.audio_shape[2] == 0 for layout in inputs.layouts), (
                "video_only needs data.class_name = CausalTextOnlyVideoOnlyDataset (zero audio rows)"
            )
        else:
            assert all(layout.audio_shape[2] > 0 for layout in inputs.layouts), (
                "av_complete needs the audio-bearing CausalTextOnlyT2AVDataset layout"
            )

        pad_sample = self._sp_size() > 1
        cache = NaiveCache(
            self._num_layers(backbone),
            batch + (1 if pad_sample else 0),
            sink=list(inputs.sinks) + ([0] if pad_sample else []),
            window_size=list(inputs.window_sizes) + ([0] if pad_sample else []),
        )
        self._text_cache_fill(backbone, inputs, cache)

        video_x0s = [torch.zeros_like(noise) for noise in video_noises]
        audio_x0s = [torch.zeros_like(noise) for noise in audio_noises]
        zeros = torch.zeros(batch, device=device)

        for chunk_index in range(len(inputs.layouts[0].chunks)):
            chunks = [layout.chunks[chunk_index] for layout in inputs.layouts]
            video_slice = lambda tensors: [  # noqa: E731
                tensors[i][:, c.video_start : c.video_stop] for i, c in enumerate(chunks)
            ]
            audio_slice = lambda tensors: [  # noqa: E731
                tensors[i][:, :, c.audio_start : c.audio_stop] for i, c in enumerate(chunks)
            ]

            if self.av_mode == "video_only":
                chunk_video = self._denoise_video_only(
                    backbone, inputs, cache, chunk_index, video_slice(video_noises),
                    audio_slice(audio_noises), video_grid, step_rng,
                )
                chunk_audio = audio_slice(audio_noises)  # zero rows
            else:
                chunk_video = self._provide_video(
                    backbone, inputs, cache, chunk_index, chunks, video_noises, audio_noises,
                    video_grid, joint_audio_grid, step_rng,
                )
                chunk_audio = self._audio_given_video(
                    backbone, inputs, cache, chunk_index, chunk_video, video_slice(video_eps),
                    audio_slice(audio_noises), audio_slice(audio_eps), v2a_grid, step_rng,
                )

            for i, chunk in enumerate(chunks):
                video_x0s[i][:, chunk.video_start : chunk.video_stop] = chunk_video[i]
                audio_x0s[i][:, :, chunk.audio_start : chunk.audio_stop] = chunk_audio[i]

            if chunks[0].clean_start is None:
                continue  # last chunk: nothing reads its history
            self._chunk_forward(
                backbone, inputs, chunk_index=chunk_index, role="clean",
                video_rows_source=chunk_video, audio_rows_source=chunk_audio,
                video_timesteps=zeros, audio_timesteps=zeros, cache=cache, update_cache=True,
                video_eps_source=video_slice(video_eps), audio_eps_source=audio_slice(audio_eps),
            )

        return _RolloutX0s(video=video_x0s, audio=audio_x0s, video_eps=video_eps, audio_eps=audio_eps)

    def _denoise_video_only(
        self, backbone, inputs, cache, chunk_index, video_xts, audio_xts, video_grid, step_rng,
        paired_noise=None,
    ) -> list[torch.Tensor]:
        device = get_device()
        batch = inputs.batch_size
        zeros = torch.zeros(batch, device=device)
        for step in range(int(video_grid.numel())):
            video_t = video_grid[step].expand(batch).to(device)
            video_s = self.sampling_timesteps.get_next_timesteps(video_t)
            video_pred, _ = self._chunk_forward(
                backbone, inputs, chunk_index=chunk_index, role="noise",
                video_rows_source=video_xts, audio_rows_source=audio_xts,
                video_timesteps=video_t, audio_timesteps=zeros, cache=cache, update_cache=False,
            )
            supplied = {} if paired_noise is None else {"noise": [paired_noise(step + 1)[1][0]]}
            video_xts = self.sampler.step_to(
                pred=video_pred, x_t=video_xts, t=video_t, s=video_s,
                rng=step_rng, seqlens=inputs.seqlens,
                **supplied,
            )
        return video_xts

    def _provide_video(
        self, backbone, inputs, cache, chunk_index, chunks, video_noises, audio_noises,
        video_grid, joint_audio_grid, step_rng,
    ) -> list[torch.Tensor]:
        """Return this chunk's clean video latents ``[C,t,H,W]`` per sample."""
        name = self.video_provider_name
        if name == "file":
            return [
                self._load_dumped_video(self._active_prompts[i], inputs.layouts[i])[
                    :, chunk.video_start : chunk.video_stop
                ].to(get_device())
                for i, chunk in enumerate(chunks)
            ]
        if name == "external":
            if self._external_provider is None:
                raise RuntimeError("video_provider=external but set_video_provider() was never called")
            ctx = {"inputs": inputs, "prompts": self._active_prompts, "backbone": backbone, "cache": cache}
            return list(self._external_provider(chunk_index, ctx))

        # name == "target": ordinary joint denoise; keep video, discard audio.
        device = get_device()
        batch = inputs.batch_size
        assert video_grid.numel() == joint_audio_grid.numel(), "joint denoise needs equal video/audio steps"
        video_xts = [video_noises[i][:, c.video_start : c.video_stop] for i, c in enumerate(chunks)]
        audio_xts = [audio_noises[i][:, :, c.audio_start : c.audio_stop] for i, c in enumerate(chunks)]
        for step in range(int(video_grid.numel())):
            video_t = video_grid[step].expand(batch).to(device)
            audio_t = joint_audio_grid[step].expand(batch).to(device)
            video_s = self.sampling_timesteps.get_next_timesteps(video_t)
            audio_s = self.audio_sampling_timesteps.get_next_timesteps(audio_t)
            video_pred, audio_pred = self._chunk_forward(
                backbone, inputs, chunk_index=chunk_index, role="noise",
                video_rows_source=video_xts, audio_rows_source=audio_xts,
                video_timesteps=video_t, audio_timesteps=audio_t, cache=cache, update_cache=False,
            )
            video_xts = self.sampler.step_to(
                pred=video_pred, x_t=video_xts, t=video_t, s=video_s, rng=step_rng, seqlens=inputs.seqlens,
            )
            audio_xts = self.sampler.step_to(
                pred=audio_pred, x_t=audio_xts, t=audio_t, s=audio_s, rng=step_rng, seqlens=inputs.seqlens,
            )
        return video_xts

    def _audio_given_video(
        self, backbone, inputs, cache, chunk_index, clean_video, video_eps_chunk,
        audio_xts, audio_eps_chunk, v2a_grid, step_rng,
    ) -> list[torch.Tensor]:
        """Denoise this chunk's audio while its video rows are held clean.

        Video rows carry timestep 0, which ``MiniMaxH3X0Model`` maps to its clean
        constant and noises as ``0.999*x0 + 0.001*eps`` -- identical to the later
        commit because the same ``video_eps`` rows are passed.  Audio rows carry
        the audio grid's sigma.  The video logits are ignored.
        """
        device = get_device()
        batch = inputs.batch_size
        zeros = torch.zeros(batch, device=device)
        for step in range(int(v2a_grid.numel())):
            audio_t = v2a_grid[step].expand(batch).to(device)
            audio_s = self.v2a_audio_timesteps.get_next_timesteps(audio_t)
            _, audio_pred = self._chunk_forward(
                backbone, inputs, chunk_index=chunk_index, role="noise",
                video_rows_source=clean_video, audio_rows_source=audio_xts,
                video_timesteps=zeros, audio_timesteps=audio_t, cache=cache, update_cache=False,
                video_eps_source=video_eps_chunk, audio_eps_source=audio_eps_chunk,
            )
            audio_xts = self.sampler.step_to(
                pred=audio_pred, x_t=audio_xts, t=audio_t, s=audio_s, rng=step_rng, seqlens=inputs.seqlens,
            )
        return audio_xts

    # ------------------------------------------------------------------
    # Latent dump / replay and statistics
    # ------------------------------------------------------------------

    def _load_dumped_video(self, prompt: str, layout: Any) -> torch.Tensor:
        path = Path(self.video_latents_dir) / f"{prompt_key(prompt)}.pt"
        if not path.is_file():
            raise FileNotFoundError(
                f"no dumped video latents for this prompt: {path}. Run the joint mode first with the same prompts."
            )
        video = torch.load(path, map_location="cpu")["video"]
        assert tuple(video.shape) == tuple(layout.latent_shape), (
            f"dumped latent shape {tuple(video.shape)} != layout {tuple(layout.latent_shape)}"
        )
        return video

    def _is_group_main(self) -> bool:
        return ops.get_rank() % self._sp_size() == 0

    def _record(self, latents: _RolloutX0s, inputs: ForwardInput, seconds: float) -> None:
        if not self._is_group_main():
            return
        rank = ops.get_rank()
        if self.latent_dump_dir:
            out = Path(self.latent_dump_dir)
            out.mkdir(parents=True, exist_ok=True)
            for i, prompt in enumerate(self._active_prompts):
                target = out / f"{prompt_key(prompt)}.pt"
                temporary = out / f".{target.name}.rank{rank}.tmp"
                torch.save(
                    {"prompt": prompt, "video": latents.video[i].float().cpu(),
                     "audio": latents.audio[i].float().cpu()},
                    temporary,
                )
                temporary.replace(target)
        if self.stats_dir:
            out = Path(self.stats_dir)
            out.mkdir(parents=True, exist_ok=True)
            record = {
                "av_mode": self.av_mode,
                "video_provider": self.video_provider_name if self.av_mode == "av_complete" else None,
                "prompts": [prompt_key(p) for p in self._active_prompts],
                "batch_size": inputs.batch_size,
                "num_chunks": len(inputs.layouts[0].chunks),
                "noise_forwards": self._counts["noise"],
                "clean_forwards": self._counts["clean"],
                "total_chunk_forwards": self._counts["noise"] + self._counts["clean"],
                "seconds": seconds,
            }
            with (out / f"rank{rank}_stats.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
        logger.info(
            "[%s] chunk forwards: noise=%d clean=%d, %.1fs",
            self.av_mode, self._counts["noise"], self._counts["clean"], seconds,
        )


__all__ = ["CausalMiniMaxH3AVModes", "prompt_key"]

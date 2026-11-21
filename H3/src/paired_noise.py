"""Coupled Gaussian noise for the two native latent spaces.

Four orthonormal Haar coordinates of each 2x2 Wan cell supply up to 4*C
independent H3 channels. This is a fixed isometry, not the nonlinear learned
mapper: both marginal noises remain iid N(0,1). The initial draw and each
overlapping re-noise draw are paired by ordinal. Native timesteps and sampler
formulas are unchanged. Cross-VAE coupling is an explicit H3 adaptation;
it cannot make the two different VAEs the same model.
"""
import os
import hashlib
from contextlib import contextmanager
from types import SimpleNamespace

import torch

NOISE_PAIRING = "haar_gaussian_v1"
WHOLE_VIDEO_SEED = "whole_video_v1"
PER_BLOCK_SEED = "per_block_v1"
CHUNK_RNG_REPLAY = "chunk_rng_replay_v1"
SEED_POLICIES = (CHUNK_RNG_REPLAY, WHOLE_VIDEO_SEED, PER_BLOCK_SEED)
INFERENCE_SEED_POLICIES = ("auto", CHUNK_RNG_REPLAY, WHOLE_VIDEO_SEED)


def inference_seed_policy(cfg=None, override=None):
    """Mandatory inference contract, independent of legacy YAML/environment.

    Only the original dense bidirectional H3 has no autoregressive chunks.
    Training/data collection continue to use sampling_seed_policy below.
    """
    expected = WHOLE_VIDEO_SEED if (cfg or {}).get("h3_target_variant") == "original" else CHUNK_RNG_REPLAY
    if override not in (None, "", "auto", expected):
        raise ValueError(f"inference requires sampling_seed_policy={expected}; got {override}")
    return expected


def configure_inference_seed_policy(cfg, override=None):
    return dict(cfg, sampling_seed_policy=inference_seed_policy(cfg, override))


def sampling_seed_policy(cfg=None):
    """Legacy/training resolver; inference uses the mandatory resolver above."""
    default = WHOLE_VIDEO_SEED if (cfg or {}).get("h3_target_variant") == "original" else CHUNK_RNG_REPLAY
    value = os.environ.get("SAMPLING_SEED_POLICY", (cfg or {}).get("sampling_seed_policy", default))
    if value not in SEED_POLICIES:
        raise ValueError(f"sampling_seed_policy must be one of {SEED_POLICIES}")
    return value


def configure_seed_policy(cfg, override=""):
    if override:
        if override not in SEED_POLICIES:
            raise ValueError(f"unsupported sampling seed policy: {override}")
        cfg["sampling_seed_policy"] = override
    else:
        cfg["sampling_seed_policy"] = sampling_seed_policy(cfg)
    if cfg.get("h3_target_variant") == "original" and cfg["sampling_seed_policy"] != WHOLE_VIDEO_SEED:
        raise ValueError("original bidirectional H3 has no causal chunks; use whole_video_v1")
    return cfg


def chunk_seed(seed, start):
    """Exactly the v9-new Target chunk seed, measured in latent frames."""
    key = f"{CHUNK_RNG_REPLAY}:{int(seed)}:{int(start)}".encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (2**63 - 1)


def _draft_seed(seed, start, ordinal):
    # H3/Wan need independent complementary Haar coordinates, in addition to
    # the paired Target coordinates. Their seed never includes schedule length.
    key = f"{CHUNK_RNG_REPLAY}:{int(seed)}:{int(start)}:wan:{int(ordinal)}".encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (2**63 - 1)


@contextmanager
def native_chunk_rng(meta, rng, seed, geometry):
    """Replay chunk RNG inside Raven's native video/joint/independent-AV loops.

    Keep native initial video/audio/eps draws and every model/sampler/cache call.
    Only reset its private generator at the first noisy forward of each chunk.
    """
    original = meta._chunk_forward
    previous = None

    def forward(*args, **kwargs):
        nonlocal previous
        block = int(kwargs["chunk_index"])
        if kwargs["role"] == "noise" and block != previous:
            start, _ = geometry.latent_range(block)
            # Use Raven's own device-aware generator selection (also CPU probes).
            generator = meta._generator(rng) if hasattr(meta, "_generator") else rng.torch_cuda_generator
            generator.manual_seed(chunk_seed(seed, start))
            previous = block
        return original(*args, **kwargs)

    meta._chunk_forward = forward
    try:
        yield
    finally:
        meta._chunk_forward = original


def project_wan_noise(noise, target_channels=24):
    """[B,T,C,2H,2W] -> [B,C_target,T,H,W] with orthonormal rows."""
    if noise.ndim != 5 or noise.shape[-2] % 2 or noise.shape[-1] % 2:
        raise ValueError("paired noise requires an even Wan spatial grid")
    if not 0 < target_channels <= 4 * noise.shape[2]:
        raise ValueError("not enough orthogonal Wan coordinates for H3 noise")
    a, b = noise[..., 0::2, 0::2].float(), noise[..., 0::2, 1::2].float()
    c, d = noise[..., 1::2, 0::2].float(), noise[..., 1::2, 1::2].float()
    basis = torch.cat(((a+b+c+d)*0.5, (a+b-c-d)*0.5,
                       (a-b+c-d)*0.5, (a-b-c+d)*0.5), dim=2)
    return basis[:, :, :target_channels].permute(0, 2, 1, 3, 4).contiguous()


def condition_wan_noise(independent, target):
    """Fill orthonormal Haar coordinates with native H3 noise; retain the rest.

    Native Target noise remains unchanged. Independent complementary Gaussian
    coordinates make Wan iid N(0,1), with exactly the existing Haar coupling
    in real arithmetic (FP32 roundoff applies to the inverse transform).
    """
    if target.ndim != 5 or independent.ndim != 5:
        raise ValueError("conditional Haar noise needs BTCHW Wan and BCTHW H3")
    batch, frames, channels, height, width = independent.shape
    if height % 2 or width % 2 or target.shape[:1] != independent.shape[:1]:
        raise ValueError("conditional Haar noise geometry differs")
    if target.shape[2:] != (frames, height // 2, width // 2) or not 0 < target.shape[1] <= 4 * channels:
        raise ValueError("conditional Haar noise channel/time/spatial geometry differs")
    coordinates = project_wan_noise(independent, channels * 4).permute(0, 2, 1, 3, 4)
    coordinates = torch.cat((target.float().permute(0, 2, 1, 3, 4), coordinates[:, :, target.shape[1]:]), dim=2)
    q0, q1, q2, q3 = coordinates.chunk(4, dim=2)
    result = torch.empty_like(independent, dtype=torch.float32)
    result[..., 0::2, 0::2] = (q0 + q1 + q2 + q3) * .5
    result[..., 0::2, 1::2] = (q0 + q1 - q2 - q3) * .5
    result[..., 1::2, 0::2] = (q0 - q1 + q2 - q3) * .5
    result[..., 1::2, 1::2] = (q0 - q1 - q2 + q3) * .5
    return result


class WholeVideoNoise:
    """One seeded generator; immutable, branch-independent noise by block/step.

    Draw Target initial noise and clean eps in native video-only Raven order,
    then ALL Target sampler draws in chunk-major/step-major order, including
    the final step. Wan draws come afterwards and cannot perturb Target RNG.
    Reading a proposal, rejection fallback or extra label consumes no RNG.
    """
    def __init__(self, geometry, seed, device, target_steps, draft_steps=0, *, pair_draft=True):
        if target_steps < 1 or draft_steps < 0:
            raise ValueError("invalid whole-video sampling step counts")
        self.geometry, self.seed, self.device = geometry, int(seed), torch.device(device)
        self.target_steps, self.draft_steps = int(target_steps), int(draft_steps)
        self.pair_draft = bool(pair_draft)
        generator = torch.Generator(device=self.device).manual_seed(self.seed)
        self.rng = SimpleNamespace(torch_cuda_generator=generator)
        g = geometry
        shape = (g.target_channels, g.target_latent_frames, *g.target_latent_hw)
        self.initial = torch.empty(shape, device=self.device, dtype=torch.float32).normal_(generator=generator)
        # Native video_only has empty audio noise/eps, which consume no RNG.
        self.video_eps = torch.empty(shape, device=self.device, dtype=torch.float32).normal_(generator=generator)
        self.renoise = []
        for block in range(g.num_blocks):
            chunk_shape = (g.target_channels, g.block_latent_frames(block), *g.target_latent_hw)
            self.renoise.append(tuple(torch.randn(chunk_shape, device=self.device, dtype=torch.float32,
                                                 generator=generator) for _ in range(self.target_steps)))
        self.wan = []
        for ordinal in range(self.draft_steps):
            value = torch.randn(1, g.target_latent_frames, g.wan_channels, *g.wan_latent_hw,
                                device=self.device, dtype=torch.float32, generator=generator)
            if self.pair_draft and ordinal <= self.target_steps:
                target = (self.initial if ordinal == 0 else
                          torch.cat([noises[ordinal - 1] for noises in self.renoise], dim=1))
                value = condition_wan_noise(value, target.unsqueeze(0))
            self.wan.append(value)

    def target(self, block, ordinal):
        if not 0 <= block < self.geometry.num_blocks or not 0 <= ordinal <= self.target_steps:
            raise ValueError("whole-video Target noise index is outside the reserved table")
        if ordinal == 0:
            start, stop = self.geometry.latent_range(block)
            return self.initial[:, start:stop].unsqueeze(0)
        return self.renoise[block][ordinal - 1].unsqueeze(0)

    def target_source(self, block):
        return lambda ordinal: (None, self.target(block, ordinal))

    def draft_source(self, block):
        if not self.geometry.is_draftable(block):
            raise ValueError("whole-video Wan noise is only used for draftable full chunks")
        start, stop = self.geometry.latent_range(block)
        def source(ordinal):
            if not 0 <= ordinal < self.draft_steps:
                raise ValueError("whole-video Wan noise step was not reserved")
            target = self.target(block, ordinal) if ordinal <= self.target_steps else None
            return self.wan[ordinal][:, start:stop], target
        return source


class ChunkReplayNoise(WholeVideoNoise):
    """Whole-video initial noise, then independent v9-style chunk RNG streams.

    Target and Wan draws are indexed and immutable. Schedule length, reading
    order, extra labels and fallback cannot change any later chunk's noise.
    Target initial/eps retain native video-only order. Overlapping denoise draws
    retain the existing Haar coupling; Wan's complement has a separate stream.
    """
    def __init__(self, geometry, seed, device, target_steps, draft_steps=0, *, pair_draft=True):
        if target_steps < 1 or draft_steps < 0:
            raise ValueError("invalid chunk sampling step counts")
        self.geometry, self.seed, self.device = geometry, int(seed), torch.device(device)
        self.target_steps, self.draft_steps = int(target_steps), int(draft_steps)
        self.pair_draft = bool(pair_draft)
        generator = torch.Generator(device=self.device).manual_seed(self.seed)
        self.rng = SimpleNamespace(torch_cuda_generator=generator)
        g = geometry
        shape = (g.target_channels, g.target_latent_frames, *g.target_latent_hw)
        self.initial = torch.empty(shape, device=self.device, dtype=torch.float32).normal_(generator=generator)
        self.video_eps = torch.empty(shape, device=self.device, dtype=torch.float32).normal_(generator=generator)
        self.renoise, self._wan_by_block = [], {}
        initial_wan = None
        if self.draft_steps:
            # Preserve whole-video initial sampling on BOTH latent grids.
            stream = torch.Generator(device=self.device).manual_seed(_draft_seed(self.seed, 0, 0))
            initial_wan = torch.randn(1, g.target_latent_frames, g.wan_channels, *g.wan_latent_hw,
                                      device=self.device, dtype=torch.float32, generator=stream)
            if self.pair_draft:
                initial_wan = condition_wan_noise(initial_wan, self.initial.unsqueeze(0))
        for block in range(g.num_blocks):
            start, stop = g.latent_range(block)
            stream = torch.Generator(device=self.device).manual_seed(chunk_seed(self.seed, start))
            chunk_shape = (g.target_channels, stop - start, *g.target_latent_hw)
            self.renoise.append(tuple(torch.randn(chunk_shape, device=self.device, dtype=torch.float32,
                                                 generator=stream) for _ in range(self.target_steps)))
            if not g.is_draftable(block):
                continue
            draws = []
            for ordinal in range(self.draft_steps):
                if ordinal == 0:
                    draws.append(initial_wan[:, start:stop])
                    continue
                stream = torch.Generator(device=self.device).manual_seed(_draft_seed(self.seed, start, ordinal))
                value = torch.randn(1, g.full_chunk_latents, g.wan_channels, *g.wan_latent_hw,
                                    device=self.device, dtype=torch.float32, generator=stream)
                if self.pair_draft and ordinal <= self.target_steps:
                    value = condition_wan_noise(value, self.target(block, ordinal))
                draws.append(value)
            self._wan_by_block[block] = tuple(draws)

    def draft_source(self, block):
        if not self.geometry.is_draftable(block):
            raise ValueError("Wan noise is only used for draftable full chunks")
        def source(ordinal):
            if not 0 <= ordinal < self.draft_steps:
                raise ValueError("Wan noise step was not reserved")
            target = self.target(block, ordinal) if ordinal <= self.target_steps else None
            return self._wan_by_block[block][ordinal], target
        return source


class PairedNoise:
    """Separate indexed streams keep label generation from advancing Draft RNG."""
    def __init__(self, geometry, seed, device):
        self.geometry, self.seed, self.device = geometry, int(seed), torch.device(device)

    def __call__(self, index):
        generator = torch.Generator(device=self.device)
        generator.manual_seed((self.seed + int(index) * 1000003) % (2**63 - 1))
        g = self.geometry
        wan = torch.randn(1, g.wan_chunk_frames, g.wan_channels, *g.wan_latent_hw,
                          generator=generator, device=self.device, dtype=torch.float32)
        return wan, project_wan_noise(wan, g.target_channels)

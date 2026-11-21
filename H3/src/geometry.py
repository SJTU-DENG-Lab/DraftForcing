"""Frame layout shared by Raven-H3 video-only and a 5-frame Wan draft.

An H3 video must be ``17n+5`` pixels. That is ``n`` full chunks of 17 pixels
(5 video latents) plus one tail of 5 pixels (2 video latents). The draft learns
only the full chunk. Each 17-pixel window is encoded by itself with Wan's
causal VAE, which yields ``(17-1)//4+1 = 5`` latents, so the mapper sees the
same temporal length on both sides. The tail stays on H3.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Geometry:
    video_height: int
    video_width: int
    num_frames: int
    fps: int
    target_channels: int = 24
    wan_channels: int = 16
    full_chunk_pixels: int = 17
    full_chunk_latents: int = 5
    tail_pixels: int = 5
    tail_latents: int = 2
    target_patch_t: int = 1
    target_patch: int = 2
    wan_patch: int = 2
    target_spatial_stride: int = 16
    wan_spatial_stride: int = 8

    def validate(self) -> None:
        if self.full_chunk_pixels != 17 or self.full_chunk_latents != 5:
            raise ValueError("an H3 full chunk is 17 pixels and 5 video latents")
        if self.tail_pixels != 5 or self.tail_latents != 2:
            raise ValueError("an H3 tail is 5 pixels and 2 video latents")
        if self.num_frames < 22 or (self.num_frames - self.tail_pixels) % self.full_chunk_pixels:
            raise ValueError("num_frames must be 17n+5 with n>=1")
        if (self.full_chunk_pixels - 1) // 4 + 1 != self.full_chunk_latents:
            raise ValueError("a standalone 17-frame Wan encode must be 5 latents")
        if self.video_height % 32 or self.video_width % 32:
            raise ValueError("H3 height and width must be multiples of 32")
        if self.video_height % self.target_spatial_stride or self.video_width % self.target_spatial_stride:
            raise ValueError("frame size is not divisible by the H3 VAE stride")
        if self.video_height % self.wan_spatial_stride or self.video_width % self.wan_spatial_stride:
            raise ValueError("frame size is not divisible by the Wan VAE stride")
        target_h, target_w = self.target_latent_hw
        wan_h, wan_w = self.wan_latent_hw
        if target_h % self.target_patch or target_w % self.target_patch:
            raise ValueError("H3 patch does not divide the H3 latent")
        if wan_h % self.wan_patch or wan_w % self.wan_patch:
            raise ValueError("Wan patch does not divide the Wan latent")
        if self.fps < 1:
            raise ValueError("fps must be positive")
        if self.target_latent_frames != self.full_chunks * self.full_chunk_latents + self.tail_latents:
            raise ValueError("H3 latent length does not match the chunk table")

    @property
    def full_chunks(self) -> int:
        return (self.num_frames - self.tail_pixels) // self.full_chunk_pixels

    @property
    def num_blocks(self) -> int:
        return self.full_chunks + 1

    @property
    def num_draftable(self) -> int:
        """Full chunks after the opening block. The tail is never drafted."""
        return self.full_chunks - 1

    @property
    def wan_chunk_frames(self) -> int:
        return self.full_chunk_latents

    @property
    def target_latent_frames(self) -> int:
        return ((self.num_frames - self.tail_pixels) // self.full_chunk_pixels) * self.full_chunk_latents + self.tail_latents

    @property
    def target_latent_hw(self) -> tuple[int, int]:
        return (
            self.video_height // self.target_spatial_stride,
            self.video_width // self.target_spatial_stride,
        )

    @property
    def wan_latent_hw(self) -> tuple[int, int]:
        return (
            self.video_height // self.wan_spatial_stride,
            self.video_width // self.wan_spatial_stride,
        )

    @property
    def target_patch_hw(self) -> tuple[int, int]:
        height, width = self.target_latent_hw
        return height // self.target_patch, width // self.target_patch

    @property
    def wan_patch_hw(self) -> tuple[int, int]:
        height, width = self.wan_latent_hw
        return height // self.wan_patch, width // self.wan_patch

    @property
    def target_tokens_per_full_chunk(self) -> int:
        patch_h, patch_w = self.target_patch_hw
        return self.full_chunk_latents * patch_h * patch_w

    def block_latent_frames(self, index: int) -> int:
        self._check_block(index)
        if index == self.full_chunks:
            return self.tail_latents
        return self.full_chunk_latents

    def block_pixels(self, index: int) -> int:
        self._check_block(index)
        if index == self.full_chunks:
            return self.tail_pixels
        return self.full_chunk_pixels

    def pixel_range(self, index: int) -> tuple[int, int]:
        start = index * self.full_chunk_pixels
        return start, start + self.block_pixels(index)

    def latent_range(self, index: int) -> tuple[int, int]:
        if index < self.full_chunks:
            start = index * self.full_chunk_latents
            return start, start + self.full_chunk_latents
        start = self.full_chunks * self.full_chunk_latents
        return start, start + self.tail_latents

    def is_tail(self, index: int) -> bool:
        self._check_block(index)
        return index == self.full_chunks

    def is_draftable(self, index: int) -> bool:
        return 0 < index < self.full_chunks

    def commits_history(self, index: int) -> bool:
        """The tail has no reader, so H3 does not write its KV."""
        return not self.is_tail(index)

    def history_latent_frames(self, index: int) -> int:
        """Latent frames already committed when drafting this full chunk."""
        if not self.is_draftable(index):
            raise ValueError(f"block {index} is not a draft block")
        return index * self.full_chunk_latents

    def prefix_blocks(self, latent_frames: int) -> int:
        """How many whole blocks a prefix of ``latent_frames`` contains."""
        remaining = int(latent_frames)
        count = 0
        for index in range(self.num_blocks):
            length = self.block_latent_frames(index)
            if remaining == 0:
                return count
            if remaining < length:
                raise ValueError(f"latent prefix {latent_frames} ends inside block {index}")
            remaining -= length
            count += 1
        if remaining:
            raise ValueError(f"latent prefix {latent_frames} is longer than the clip")
        return count

    def _check_block(self, index: int) -> None:
        if not 0 <= index < self.num_blocks:
            raise ValueError(f"block {index} is outside 0..{self.num_blocks - 1}")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def geometry_from_config(cfg: dict[str, Any]) -> Geometry:
    geometry = Geometry(
        video_height=int(cfg.get("video_height", 480)),
        video_width=int(cfg.get("video_width", 832)),
        num_frames=int(cfg.get("num_frames", 141)),
        fps=int(cfg.get("fps", 24)),
        target_channels=int(cfg.get("target_channels", 24)),
        wan_channels=int(cfg.get("wan_channels", 16)),
        full_chunk_pixels=int(cfg.get("full_chunk_pixels", 17)),
        full_chunk_latents=int(cfg.get("full_chunk_latents", 5)),
        tail_pixels=int(cfg.get("tail_pixels", 5)),
        tail_latents=int(cfg.get("tail_latents", 2)),
        target_patch=int(cfg.get("target_patch", 2)),
        wan_patch=int(cfg.get("wan_patch", 2)),
        target_spatial_stride=int(cfg.get("target_spatial_stride", 16)),
        wan_spatial_stride=int(cfg.get("wan_spatial_stride", 8)),
    )
    geometry.validate()
    return geometry


def same_geometry(saved: dict[str, Any], current: Geometry) -> bool:
    return dict(saved) == current.as_dict()

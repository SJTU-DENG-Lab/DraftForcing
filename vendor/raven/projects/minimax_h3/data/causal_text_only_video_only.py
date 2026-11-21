# SPDX-License-Identifier: Apache-2.0
"""Chunk-packed layout with NO audio rows at all (approach 1: video only).

``CausalTextOnlyT2AVDataset`` lays every chunk out as ``[audio rows | video
rows]``.  This subclass keeps everything else (text split, 5-latent video
chunks, sink/window masks, RoPE positions of the video rows) and simply gives
every chunk zero audio latents, so a chunk is ``[video rows]`` only.

Why this is a faithful "delete the audio rows" and not a re-derivation:

* ``_audio_chunk_ranges(latent_t, 0)`` yields ``(0, 0)`` for every chunk, so the
  parent's ``_pack_sample`` emits empty audio index ranges, empty audio
  positions and ``audio_rows == 0`` in every split length.
* The video positions never depended on the audio rows (audio and video share a
  *clock*, not a position counter), so video RoPE is bit-identical to the
  audio-bearing layout.
* Attention masks are built from split lengths only, so they shrink by exactly
  the removed rows.

Only ``audio_t`` / ``audio_shape`` are changed after the parent initialiser.
"""

from __future__ import annotations

from projects.minimax_h3.data.causal_text_only import (
    _AUDIO_CHANNELS,
    CausalTextOnlyT2AVDataset,
)


class CausalTextOnlyVideoOnlyDataset(CausalTextOnlyT2AVDataset):
    """Same packer as the parent, with the audio stream removed."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.audio_t = 0
        self.audio_shape = (_AUDIO_CHANNELS, self.audio_latent_channels, 0)


__all__ = ["CausalTextOnlyVideoOnlyDataset"]

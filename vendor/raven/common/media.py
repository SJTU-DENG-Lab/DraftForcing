"""Media helpers for writing local visual artifacts."""

from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path

import torch
import torchvision

def _video_tensor_to_uint8_frames(
    tensor: torch.Tensor,
    *,
    nrow: int = 8,
    normalize: bool = True,
    value_range: tuple[float, float] = (-1, 1),
):
    """Convert a ``[B, C, T, H, W]`` tensor into ``[T, H, W, C]`` uint8 frames."""
    tensor = tensor.clamp(min=value_range[0], max=value_range[1])
    tensor = torch.stack(
        [
            torchvision.utils.make_grid(
                frame,
                nrow=nrow,
                normalize=normalize,
                value_range=value_range,
            )
            for frame in tensor.unbind(2)
        ],
        dim=1,
    ).permute(1, 2, 3, 0)
    return (tensor * 255).type(torch.uint8).cpu().numpy()


def save_image(
    tensor: torch.Tensor,
    path: str | Path,
    *,
    nrow: int = 8,
    normalize: bool = True,
    value_range: tuple[float, float] = (-1, 1),
) -> None:
    """Write an image tensor to a file (format from the path suffix, e.g. ``.png``).

    Args:
        tensor: Image tensor with shape ``[B, C, H, W]`` and values expected in
            ``[-1, 1]`` by default. Batch items are arranged with
            ``torchvision.utils.make_grid`` using ``nrow`` -- the same grid and
            normalization semantics as :func:`save_video` frames. Single images
            must be unsqueezed to ``B=1`` by the caller.
        path: Local output path.
        nrow: Number of batch items per grid row.
        normalize: Passed to ``make_grid``.
        value_range: Clamp and normalization range; always passed explicitly so
            brightness stays comparable across calls (never per-tensor min-max).
    """
    if tensor.ndim != 4:
        raise ValueError(f"Expected an image tensor [B, C, H, W], got shape {tuple(tensor.shape)}")
    tensor = tensor.clamp(min=value_range[0], max=value_range[1])
    torchvision.utils.save_image(
        tensor,
        str(path),
        nrow=nrow,
        normalize=normalize,
        value_range=value_range,
    )


def save_video(
    tensor: torch.Tensor,
    path: str | Path,
    *,
    fps: int = 16,
    nrow: int = 8,
    crf: int = 18,
    audio: str | Path | None = None,
    audio_tensor: torch.Tensor | None = None,
    audio_sample_rate: int = 16000,
    normalize: bool = True,
    value_range: tuple[float, float] = (-1, 1),
) -> None:
    """Save H.264/AAC through PyAV; no command-line ffmpeg is required.

    Input video is [B, C, T, H, W]. Optional audio is [T], [C, T],
    or a file path. With audio, output stops at the shorter stream.
    """
    import av
    import numpy as np

    if audio is not None and audio_tensor is not None:
        raise ValueError("Only one of audio and audio_tensor can be provided.")
    if fps <= 0:
        raise ValueError("fps must be positive.")
    frames = _video_tensor_to_uint8_frames(
        tensor, nrow=nrow, normalize=normalize, value_range=value_range,
    )
    frame_count, height, width, channels = frames.shape
    if channels != 3 or frame_count == 0:
        raise ValueError("Expected nonempty RGB video frames.")
    if height % 2 or width % 2:
        raise ValueError("H.264 yuv420p requires even frame dimensions.")

    # Resample to a common AAC rate, using the libraries bundled with PyAV.
    samples = None
    rate = 48000
    layout = "stereo"
    if audio_tensor is not None:
        waveform = audio_tensor.detach().cpu().float()
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
        elif waveform.ndim != 2:
            raise ValueError(f"Expected audio [T] or [C, T], got {tuple(waveform.shape)}")
        if waveform.shape[0] > waveform.shape[1] and waveform.shape[1] <= 8:
            waveform = waveform.transpose(0, 1)
        channel_layouts = {1: "mono", 2: "stereo", 3: "2.1", 4: "quad",
                           5: "5.0", 6: "5.1", 7: "6.1", 8: "7.1"}
        layout = channel_layouts.get(waveform.shape[0])
        if layout is None or waveform.shape[1] == 0 or audio_sample_rate <= 0:
            raise ValueError("Audio must contain samples, 1–8 channels and a positive sample rate.")
        frame = av.AudioFrame.from_ndarray(
            np.ascontiguousarray(waveform.numpy()), format="fltp", layout=layout,
        )
        frame.sample_rate = audio_sample_rate
        resampler = av.AudioResampler(format="fltp", layout=layout, rate=rate)
        converted = resampler.resample(frame) + resampler.resample(None)
        samples = np.concatenate([item.to_ndarray() for item in converted], axis=1)
    elif audio is not None:
        resampler = av.AudioResampler(format="fltp", layout=layout, rate=rate)
        converted = []
        with av.open(str(audio)) as source:
            for frame in source.decode(audio=0):
                converted.extend(resampler.resample(frame))
            converted.extend(resampler.resample(None))
        if not converted:
            raise ValueError(f"No audio samples found in {audio}")
        samples = np.concatenate([item.to_ndarray() for item in converted], axis=1)

    if samples is not None:
        sample_count = min(samples.shape[1], int(frame_count * rate / fps))
        if sample_count == 0:
            raise ValueError("Audio is too short to encode.")
        samples = samples[:, :sample_count]
        frame_count = min(frame_count, math.ceil(sample_count * fps / rate))

    with av.open(str(path), mode="w") as container:
        video_stream = container.add_stream("libx264", rate=Fraction(str(fps)))
        video_stream.width = width
        video_stream.height = height
        video_stream.pix_fmt = "yuv420p"
        video_stream.options = {"crf": str(crf)}
        audio_stream = None
        if samples is not None:
            audio_stream = container.add_stream("aac", rate=rate)
            audio_stream.layout = layout

        audio_cursor = 0
        for index, pixels in enumerate(frames[:frame_count]):
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = index
            frame.time_base = Fraction(1, 1) / Fraction(str(fps))
            for packet in video_stream.encode(frame):
                container.mux(packet)
            # Interleave audio with video and give both a zero-based clock.
            if audio_stream is not None:
                end = min(samples.shape[1], int((index + 1) * rate / fps))
                while audio_cursor < end:
                    stop = min(end, audio_cursor + 1024)
                    audio_frame = av.AudioFrame.from_ndarray(
                        np.ascontiguousarray(samples[:, audio_cursor:stop]),
                        format="fltp", layout=layout,
                    )
                    audio_frame.sample_rate = rate
                    audio_frame.pts = audio_cursor
                    audio_frame.time_base = Fraction(1, rate)
                    for packet in audio_stream.encode(audio_frame):
                        container.mux(packet)
                    audio_cursor = stop
        for packet in video_stream.encode(None):
            container.mux(packet)
        if audio_stream is not None:
            for packet in audio_stream.encode(None):
                container.mux(packet)

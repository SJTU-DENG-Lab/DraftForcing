#!/usr/bin/env python3
"""Cache H3 posterior modes from the existing RGB chunks without changing v1 data."""
import argparse
import json
from pathlib import Path
from types import MethodType

import torch

from build_dataset import load_chunk_pixels
from dataset_io import load_cpu, load_pair, source_revision
from geometry import geometry_from_config
from h3_common import atomic_text, atomic_torch_save, load_yaml, resolve_path
from h3_runtime import _encode_video, load_video_vae
from sol_mapper import decode_h3_float, prepare_h3_decoder

MODE_FORMAT = "h3_wan_mapper_posterior_modes_v1"


@torch.no_grad()
def encode_base_mode(self, value, process_image=False):
    # Released AutoencoderKLLegacy.encode_base, with posterior.sample() replaced
    # by its mode (Gaussian mean). Temporal padding/tiling stay in native APIs.
    if self.use_3d_conv and value.ndim == 4:
        value = value.unsqueeze(2)
    moments = self._adaptive_encode(value) if process_image or not self.use_3d_conv else self.encode_temporal(value)
    latent = moments.float().chunk(2, dim=1)[0]
    if process_image and self.use_3d_conv:
        latent = self.trim_code(latent, 1)
    return latent


def use_posterior_mode(vae):
    vae.encode_base = MethodType(encode_base_mode, vae)
    return vae


def mode_path(cfg, source):
    return resolve_path(cfg["mapper_mode_cache"]) / "samples" / Path(source).name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--check-ready", action="store_true")
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    root = resolve_path(cfg["data_path"])
    cache = resolve_path(cfg["mapper_mode_cache"])
    files = sorted((root / "samples").glob("p*_s000.pt"))
    geometry = geometry_from_config(cfg)
    if args.check_ready:
        for source in files:
            if load_pair(source).get("wan_latents") is None:
                continue
            destination = mode_path(cfg, source)
            if not destination.exists():
                raise SystemExit(1)
            saved = load_cpu(destination)
            pixels = root / "pixels" / source.name
            if (saved.get("format") != MODE_FORMAT or saved.get("source_revision") != list(source_revision(source))
                    or saved.get("pixel_revision") != list(source_revision(pixels)) or saved.get("geometry") != geometry.as_dict()):
                raise SystemExit(1)
        raise SystemExit(0 if files and (cache / "decoder_gradient_verified.json").exists() else 1)
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    vae = use_posterior_mode(load_video_vae(cfg, cache / "runtime" / f"worker_{args.rank:03d}", device, for_training=True))
    vae.eval().requires_grad_(False)
    done = 0
    for index in range(args.rank, len(files), args.world_size):
        source = files[index]
        pair = load_pair(source)
        if pair.get("wan_latents") is None:
            continue
        pixels = root / "pixels" / source.name
        destination = mode_path(cfg, source)
        revision = list(source_revision(source))
        pixel_revision = list(source_revision(pixels))
        if destination.exists():
            saved = load_cpu(destination)
            if (saved.get("format") != MODE_FORMAT or saved.get("source_revision") != revision
                    or saved.get("pixel_revision") != pixel_revision or saved.get("geometry") != geometry.as_dict()):
                raise ValueError(f"stale mode cache {destination}; use a new mapper_mode_cache")
        else:
            chunks = load_chunk_pixels(pixels, geometry)
            targets = []
            for block in range(geometry.full_chunks):
                with torch.no_grad():
                    target = _encode_video(vae, chunks[block], geometry).permute(0, 2, 1, 3, 4)[0]
                targets.append(target.half().cpu())
            saved = {"format": MODE_FORMAT, "source_revision": revision, "pixel_revision": pixel_revision,
                     "geometry": geometry.as_dict(), "posterior": "mode", "h3_full_latents": torch.stack(targets)}
            atomic_torch_save(saved, destination)
        if args.rank == 0 and not (cache / "decoder_gradient_verified.json").exists():
            prepare_h3_decoder(vae, activation_checkpointing=True)
            probe = saved["h3_full_latents"][0:1].to(device=device, dtype=torch.float32).requires_grad_(True)
            pixels_out = decode_h3_float(vae, probe).float()
            if not pixels_out.requires_grad:
                raise RuntimeError("H3 decoder runtime still disables gradients")
            pixels_out.square().mean().backward()
            norm = float(probe.grad.float().norm()) if probe.grad is not None else 0.0
            if not torch.isfinite(torch.tensor(norm)) or norm <= 0:
                raise RuntimeError("native frozen H3 decoder does not return finite nonzero input gradients")
            if any(p.grad is not None or p.requires_grad for p in vae.parameters()):
                raise RuntimeError("frozen H3 decoder parameters were updated")
            atomic_text(cache / "decoder_gradient_verified.json", json.dumps({"input_grad_norm": norm,
                "vae_weights_frozen": True, "full_grid": list(pixels_out.shape),
                "posterior": "mode", "source": str(source)}, indent=2)+"\n")
            print(f"[mode cache] real H3 decoder gradient verified: {norm}", flush=True)
            del probe, pixels_out
        done += 1
        if done % 10 == 0 or done == 1:
            print(f"[mode cache {args.rank}] encoded {done} videos; {source.name}", flush=True)
    print(f"[mode cache {args.rank}] completed {done} videos", flush=True)


if __name__ == "__main__":
    main()

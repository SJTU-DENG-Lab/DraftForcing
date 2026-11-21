#!/usr/bin/env python3
"""Build clean 14B trajectories and full spatial target features offline."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from runtime import MY_DIR, load_yaml, speculative as impl


FORMAT_OFFLINE = "self_forcing_v9_draft_dataset_v2"
FORMAT_LIVE = "self_forcing_v9_draft_dataset_v3"
HISTORY_SOURCES = frozenset({"offline_features", "live_target_commit"})
FEATURE_QUANTIZATION = "symmetric_int8_per_chunk_channel_v1"


def quantize_feature_chunks(chunks: list[torch.Tensor]) -> dict[str, torch.Tensor | str]:
    values, scales = [], []
    for chunk in chunks:
        value = chunk.squeeze(0).float()
        scale = value.abs().amax(dim=0).clamp_min(1e-8) / 127.0
        values.append((value / scale).round().clamp(-127, 127).to(torch.int8))
        scales.append(scale.to(torch.bfloat16))
    return {
        "quantization": FEATURE_QUANTIZATION,
        "values": torch.stack(values),
        "scales": torch.stack(scales),
    }


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompts-file", default="my/prompts/vidprom_filtered_extended.txt")
    parser.add_argument("--start-prompt", type=int, default=0)
    parser.add_argument("--num-prompts", type=int, default=2000)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def progress(done: int, total: int, started: float, rank: int) -> None:
    elapsed = max(time.monotonic() - started, 1e-6)
    rate = done / elapsed
    eta = (total - done) / rate if rate else 0.0
    print(
        f"\r[rank {rank}] {done}/{total} {rate:.3f} sample/s ETA={eta / 60:.1f}m",
        end="\n" if done == total else "", flush=True,
    )


def history_source(cfg: dict) -> str:
    source = str(cfg.get("target_history_source", "live_target_commit"))
    if source not in HISTORY_SOURCES:
        raise ValueError(f"target_history_source must be one of {sorted(HISTORY_SOURCES)}")
    return source


def feature_spec(cfg: dict, layers: list[int], source: str) -> dict:
    return {
        "source": source,
        "model_name": impl.TARGET_MODEL_NAME,
        "checkpoint_name": impl.TARGET_CKPT.name,
        "layers": layers,
        "dim": int(cfg["target_dim"]),
        "num_chunks": impl.NUM_BLOCKS,
        "frames_per_chunk": impl.NUM_FRAME_PER_BLOCK,
        "tokens_per_chunk": 3 * 30 * 52,
        "quantization": FEATURE_QUANTIZATION if source == "offline_features" else None,
        "target_commit_timestep": impl.CONTEXT_NOISE,
    }


def main() -> None:
    a = args()
    cfg = load_yaml(a.config)
    layers = [int(x) for x in cfg["target_layers"]]
    source = history_source(cfg)
    if not layers or len(set(layers)) != len(layers):
        raise ValueError("target_layers must be non-empty and unique")
    if int(cfg.get("chunk_size", 3)) != impl.NUM_FRAME_PER_BLOCK:
        raise ValueError("this runtime requires chunk_size=3")
    if (source == "offline_features"
            and str(cfg.get("target_feature_storage", "int8_per_channel")) != "int8_per_channel"):
        raise ValueError("target_feature_storage currently must be int8_per_channel")
    prompts_path = Path(a.prompts_file)
    if not prompts_path.is_absolute():
        prompts_path = impl.REPO_ROOT / prompts_path
    prompts = [x.strip() for x in prompts_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    end = min(len(prompts), a.start_prompt + a.num_prompts) if a.num_prompts else len(prompts)
    indices = [i for i in range(a.start_prompt, end) if i % a.world_size == a.rank]
    output = Path(a.output)
    samples_dir, conditions_dir = output / "samples", output / "conditions"
    samples_dir.mkdir(parents=True, exist_ok=True)
    conditions_dir.mkdir(parents=True, exist_ok=True)

    impl.validate(SimpleNamespace(
        mode="target_only", prompt_index=0, k=1, require_default_prompt=False,
        discrepancy_head_checkpoint="", draft_accept_threshold=None,
    ))
    runtime = impl.import_runtime()
    device = torch.device("cuda")
    encoder = impl.load_official_text_encoder(runtime, device)
    with torch.inference_mode():
        for index in indices:
            path = conditions_dir / f"p{index:06d}.pt"
            if path.exists() and not a.overwrite:
                continue
            condition = encoder(text_prompts=[prompts[index]])
            temporary = path.with_suffix(".tmp")
            torch.save({k: v.cpu().to(torch.bfloat16) for k, v in condition.items()}, temporary)
            os.replace(temporary, path)
    del encoder
    impl.gc.collect()
    torch.cuda.empty_cache()

    transformer = impl.load_transformer(
        runtime, impl.TARGET_CKPT, impl.TARGET_MODEL_NAME, True, device
    )
    pipeline = impl.make_pipeline(
        runtime, transformer, impl.TARGET_DENOISING_STEPS,
        impl.TARGET_WARP_DENOISING_STEPS, device,
    )
    started = time.monotonic()
    for completed, index in enumerate(indices, 1):
        sample_path = samples_dir / f"p{index:06d}_s000.pt"
        if sample_path.exists() and not a.overwrite:
            old = torch.load(sample_path, map_location="cpu", weights_only=False)
            expected_format = FORMAT_OFFLINE if source == "offline_features" else FORMAT_LIVE
            reusable = (
                old.get("format") == expected_format
                and old.get("prompt") == prompts[index]
                and old.get("prompt_index") == index
            )
            # Offline samples contain layer-specific 14B hidden features, so
            # those metadata must match exactly.  Live samples contain only
            # target latents; their 14B history is captured at train time with
            # the *current* target_layers configuration and is layer-agnostic.
            if source == "offline_features":
                reusable = reusable and (
                    old.get("target_layers") == layers
                    and old.get("target_feature_spec") == feature_spec(cfg, layers, source)
                )
            if reusable:
                progress(completed, len(indices), started, a.rank)
                continue
        condition_cpu = torch.load(
            conditions_dir / f"p{index:06d}.pt", map_location="cpu", weights_only=True
        )
        condition = {k: v.to(device=device, dtype=torch.bfloat16) for k, v in condition_cpu.items()}
        runner = impl.ChunkRunner("target", transformer, pipeline, condition, torch, device)
        runner.reset_cache()
        if source == "offline_features":
            runner.enable_hidden_capture(layers)
        seed = a.base_seed + index * 100000
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        import noise_alignment as aligned
        noise = torch.randn(
            [1, impl.NUM_OUTPUT_LATENT_FRAMES, impl.LATENT_CHANNELS,
             impl.LATENT_HEIGHT, impl.LATENT_WIDTH],
            device=device, dtype=torch.bfloat16,
        )
        aligned.start_video(seed, noise)
        chunks: list[torch.Tensor] = []
        features: dict[int, list[torch.Tensor]] | None = (
            {layer: [] for layer in layers} if source == "offline_features" else None
        )
        try:
            with torch.inference_mode():
                for block in range(impl.NUM_BLOCKS):
                    start = block * impl.NUM_FRAME_PER_BLOCK
                    clean = runner.generate_chunk(noise[:, start:start + 3], start)
                    hidden = runner.commit_clean_chunk(
                        clean, start, capture_hidden=source == "offline_features"
                    )
                    chunks.append(clean.cpu())
                    if source == "offline_features":
                        if hidden is None or features is None:
                            raise RuntimeError("14B hidden capture returned nothing")
                        for layer in layers:
                            features[layer].append(hidden[layer].cpu().to(torch.bfloat16))
        finally:
            runner.disable_hidden_capture()
            runner.release_cache()
        payload = {
            "format": FORMAT_OFFLINE if source == "offline_features" else FORMAT_LIVE,
            "prompt": prompts[index],
            "prompt_index": index,
            "seed": seed,
            "prompt_embeds": condition_cpu["prompt_embeds"].to(torch.bfloat16),
            "target_chunks": torch.cat(chunks, dim=0),
            "chunk_size": impl.NUM_FRAME_PER_BLOCK,
        }
        if source == "offline_features":
            if features is None:
                raise AssertionError("offline features were not collected")
            payload.update({
                "target_layers": layers,
                "target_feature_spec": feature_spec(cfg, layers, source),
                "target_features": {
                    layer: quantize_feature_chunks(features[layer]) for layer in layers
                },
                "feature_layout": "layer->{values:[chunks,tokens,dim],scales:[chunks,dim]}",
                "target_feature_storage": "int8_per_channel",
            })
        if bool(cfg.get("use_saved_generation_noise", False)):
            payload["generation_noise"] = noise.cpu()
        temporary = sample_path.with_suffix(".tmp")
        torch.save(payload, temporary)
        os.replace(temporary, sample_path)
        del payload, condition, noise, chunks, features
        torch.cuda.empty_cache()
        progress(completed, len(indices), started, a.rank)


if __name__ == "__main__":
    main()

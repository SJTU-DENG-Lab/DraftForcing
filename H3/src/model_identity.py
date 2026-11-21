"""Checkpoint compatibility for aligned training and online scorer deployment."""
import hashlib
import os
from pathlib import Path

import torch

from geometry import geometry_from_config
from h3_common import H3_MODEL_DIR, resolve_path
from feature_fusion import fusion_config


ARCHITECTURE_KEYS = (
    "target_layers", "target_dim", "draft_dim", "draft_layer_stride", "adapter_type",
    "self_attention_lora_rank", "self_attention_lora_alpha", "target_context_lora_rank",
    "target_context_lora_alpha", "lora_dropout", "enhanced_lora", "mlp_lora_rank",
    "mlp_lora_alpha", "freeze_draft_interfaces", "trainable_scope", "draft_pruned_checkpoint",
    "mapper_width", "mapper_blocks", "mapper_architecture", "mapper_expansion", "mapper_groups",
    "mapper_mixed_precision", "wan_chunk_frames",
    "mixed_precision", "gradient_checkpointing",
)
OBJECTIVE_KEYS = (
    "flow_loss_weight", "delta_loss_weight", "motion_loss_boost", "alpha_pixel_l2",
    "alpha_pixel_lpips", "lpips_warmup_steps", "pixel_loss_crop_h", "pixel_loss_crop_w", "mapper_loss_weight",
    "mapper_anchor_weight", "positions_per_sample", "target_kv_reuse_steps", "lr",
    "mapper_lr", "betas", "weight_decay", "lr_scheduler", "warmup_ratio", "max_steps",
    "timestep_shift", "fixed_timestep", "shared_timestep_per_chunk",
    "sample_inference_draft_timesteps_only", "inference_draft_denoising_steps",
    "inference_draft_warp_denoising_steps", "gradient_accumulation_steps", "batch_size",
    "seed", "max_grad_norm", "use_saved_generation_noise",
    "mapper_max_grad_norm",
    "mapper_frozen",
)


def validate_draft_resume(payload, cfg, *, warm_start=False, replace_mapper=False, world=None):
    from draft import TRAINING_FORMAT
    saved = payload.get("config", {})
    if payload.get("format") != TRAINING_FORMAT or not isinstance(payload.get("mapper"), dict):
        raise ValueError("initialization requires a training draft checkpoint with embedded mapper")
    if replace_mapper and not warm_start:
        raise ValueError("replacing the mapper requires a warm start with a fresh optimizer")
    changed = [key for key in ARCHITECTURE_KEYS if saved.get(key) != cfg.get(key)
               and not (replace_mapper and key.startswith("mapper_"))]
    saved_fusion, current_fusion = fusion_config(saved), fusion_config(cfg)
    upgrade_fusion = (warm_start and saved_fusion["history_fusion"] == "v9"
                      and current_fusion["history_fusion"] == "enhanced_v1")
    if saved_fusion != current_fusion and not upgrade_fusion:
        changed.append("history_fusion")
    if geometry_from_config(saved) != geometry_from_config(cfg): changed.append("geometry")
    if not warm_start:
        changed += [key for key in OBJECTIVE_KEYS if saved.get(key) != cfg.get(key)]
        if saved.get("target_history_source", "offline_features") != cfg.get("target_history_source", "live_target_commit"):
            changed.append("target_history_source")
        version = payload.get("training_objective")
        frozen = cfg.get("mapper_frozen") is True
        versions = ({"final32_frozen_sol_mapper_ddp_v4"} if frozen else
                    {"final32_plus_mapper_ddp_v3", "final32_plus_mapper_v2"})
        if version not in versions:
            changed.append("training_objective")
        if frozen and payload.get("mapper_frozen") is not True:
            changed.append("mapper_frozen")
        saved_world = (saved.get("reference_data_parallel_size") if version == "final32_plus_mapper_v2"
                       else payload.get("data_parallel_world_size"))
        # v2 serially averaged the same independent batches. With equal global
        # sample count/objective, DDP can retain its optimizer and schedule.
        if version == "final32_plus_mapper_v2" and (world is None or saved_world != world):
            changed.append("data_parallel_world_size")
        elif world is not None and saved_world != world:
            changed.append("data_parallel_world_size")
    if changed:
        raise ValueError(f"checkpoint/config mismatch: {sorted(set(changed))}; for a new objective use RESUME=scratch WARM_START=<training checkpoint>")


def file_sha256(path):
    digest = hashlib.sha256()
    with resolve_path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_sha256(state):
    digest = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(str((key, str(value.dtype), tuple(value.shape))).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _target_models_dir(cfg):
    return resolve_path(os.environ.get("H3_MODELS_DIR", cfg.get("h3_models_dir", H3_MODEL_DIR))).resolve()


def target_identity(cfg):
    from generation_identity import file_revision
    root = _target_models_dir(cfg)
    return [file_revision(path) for path in sorted(root.rglob("*"))
            if path.is_file() and path.suffix in {".safetensors", ".pt", ".bin", ".json", ".yaml"}]


def _matches_relocated_release_target(saved_files, root):
    """Use the historical scorer's existing file metadata after a cache move."""
    fl2va = Path("MiniMax-H3/FL2VA")
    index = fl2va / "transformer/model.safetensors.index.json"
    recorded_index = next((Path(entry["path"]) for entry in saved_files
                           if Path(entry["path"]).parts[-len(index.parts):] == index.parts), None)
    if recorded_index is None:
        return False
    previous_root = recorded_index.parents[len(index.parts) - 1]
    if root == previous_root:
        return False

    sharded_dirs = {fl2va / "transformer", fl2va / "text_encoder"}
    standalone_weights = {
        fl2va / "video_vae/source/model.safetensors",
        Path("MiniMax-H3/audio_vae/diffusion_pytorch_model.safetensors"),
        Path("mvp-lab/MiniMax-H3-RAVEN-Streaming-LoRA/minimax_h3_raven_streaming_lora_4nfe_preview.safetensors"),
    }
    for entry in saved_files:
        recorded = Path(entry["path"])
        if not recorded.is_relative_to(previous_root):
            continue
        relative = recorded.relative_to(previous_root)
        if relative in standalone_weights or (relative.parent in sharded_dirs and relative.suffix == ".safetensors"):
            path = root / relative
            if not path.is_file() or path.stat().st_size != entry["size"]:
                return False
    return (root / index).is_file()


def draft_identity(checkpoint, payload, cfg, *, model=None):
    saved = payload["config"]
    if not isinstance(payload.get("mapper"), dict):
        raise ValueError("v4 scorer requires a draft checkpoint with its paired mapper embedded")
    if geometry_from_config(saved) != geometry_from_config(cfg):
        raise ValueError("draft/H3 runtime geometry differs")
    for key in ("target_layers", "target_dim", "draft_dim"):
        if saved[key] != cfg[key]: raise ValueError(f"draft/runtime mismatch: {key}")
    hashes = [file_sha256(checkpoint)]
    source = payload.get("source_training_checkpoint")
    verified_source = None
    if source and resolve_path(source).is_file():
        source_hash = file_sha256(source)
        if payload.get("source_training_sha256") == source_hash:
            hashes.append(source_hash)
            verified_source = source_hash
    base_hash = payload.get("source_draft_base_sha256")
    if base_hash is None:
        from draft import _import_v9
        base = payload.get("draft_base") or _import_v9()[3](saved)
        base_hash = file_sha256(base["path"]) if resolve_path(base["path"]).is_file() else None
    identity = {"draft_sha256": hashes[0], "compatible_draft_sha256": sorted(set(hashes)),
            "verified_source_sha256": verified_source,
            "mapper_sha256": state_sha256(payload["mapper"]),
            "geometry": geometry_from_config(saved).as_dict(),
            "history_source": saved.get("target_history_source", "offline_features"),
            "draft_base_sha256": base_hash,
            "target_layers": saved["target_layers"],
            "draft_schedule": {key: saved.get(key) for key in
                ("inference_draft_denoising_steps", "inference_draft_warp_denoising_steps", "timestep_shift")},
            "effective_draft_sha256": state_sha256(model.state_dict()) if model is not None else None,
            "inference_precision": "bf16" if bool(saved.get("mixed_precision", True)) else "fp32",
            "sampler_policy": {"noise_pairing": cfg.get("noise_pairing", "independent_v1"),
                               "draft_timestep": "v9_integer_v1"},
            "h3_target": target_identity(cfg)}
    if fusion_config(saved)["history_fusion"] != "v9":
        identity["history_fusion"] = fusion_config(saved)
    return identity


def validate_scorer_identity(saved, current, *, checkpoint=None, scorer_path=None, cfg=None):
    if not isinstance(saved, dict):
        raise ValueError("scorer has no draft/mapper identity; retrain with 11_train_scorer.sh")
    # Actual canonical runtime weights decide compatibility, never path aliases.
    compatible = (saved.get("effective_draft_sha256") is not None
                  and saved["effective_draft_sha256"] == current.get("effective_draft_sha256"))
    if not compatible:
        raise ValueError("scorer lacks matching canonical Draft weights; retrain legacy heads with RESUME=scratch")
    for key in current.keys() - {"draft_sha256", "compatible_draft_sha256", "verified_source_sha256", "draft_base_sha256", "h3_target"}:
        if saved.get(key) != current[key]:
            raise ValueError(f"scorer model/policy mismatch: {key}")
    if "h3_target" in current and saved.get("h3_target") != current["h3_target"]:
        if not (checkpoint and Path(checkpoint).name in {"draft_step_0008499.pt", "RAVEN-H3_Draft.pt"}
                and scorer_path and Path(scorer_path).name in {"scorer_step_0000539.pt", "RAVEN-H3_Verifier.pt"}
                and cfg is not None and current.get("draft_sha256")
                and current["draft_sha256"] == saved.get("draft_sha256")
                and _matches_relocated_release_target(saved.get("h3_target") or [], _target_models_dir(cfg))):
            raise ValueError("scorer model/policy mismatch: h3_target")

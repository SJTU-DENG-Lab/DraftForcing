"""Original v9 draft loss/sampling functions, shared with heterogeneous targets.

Moving these functions out of train.py avoids loading a backbone merely to
compute a loss. The default sampler remains 3-frame and loss forms unchanged.
"""
from __future__ import annotations
import math
import os
import random
from pathlib import Path
from typing import Any
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]


def shifted_sigma(cfg: dict, count: int, device: torch.device,
                  dtype: torch.dtype, frames: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    # Match the draft sampler exactly when requested: during every training
    # position choose uniformly from the four discrete denoising timesteps used
    # by inference, instead of sampling a continuous shifted time.
    if bool(cfg.get("sample_inference_draft_timesteps_only", False)):
        steps = [int(value) for value in cfg["inference_draft_denoising_steps"]]
        if len(steps) != 4 or any(value < 0 or value > 1000 for value in steps):
            raise ValueError(
                "sample_inference_draft_timesteps_only requires exactly four "
                "inference_draft_denoising_steps in [0, 1000]"
            )
        # CausalInferencePipeline warps the *logical* schedule index through
        # FlowMatchScheduler.timesteps when inference_draft_warp_denoising_steps
        # is true.  The denoiser sees that warped float timestep and its input
        # has the same warped sigma.  Training must use the identical pair.
        logical = torch.tensor(steps, device=device, dtype=torch.float32)
        if bool(cfg.get("inference_draft_warp_denoising_steps", False)):
            logical_sigma = logical / 1000.0
            shift = float(cfg.get("timestep_shift", 5.0))
            choices = 1000.0 * shift * logical_sigma / (1.0 + (shift - 1.0) * logical_sigma)
        else:
            choices = logical
        if bool(cfg.get("shared_timestep_per_chunk", True)):
            timestep = choices[torch.randint(len(steps), (count, 1), device=device)].expand(count, frames)
        else:
            timestep = choices[torch.randint(len(steps), (count, frames), device=device)]
        return timestep, timestep.to(dtype) / 1000.0
    fixed = int(cfg.get("fixed_timestep", -1))
    if fixed >= 0:
        timestep = torch.full((count, frames), fixed, device=device, dtype=torch.long)
        return timestep, timestep.to(dtype) / 1000.0
    uniform = torch.rand((count, 1), device=device, dtype=torch.float32)
    shift = float(cfg.get("timestep_shift", 5.0))
    sigma = shift * uniform / (1.0 + (shift - 1.0) * uniform)
    if bool(cfg.get("shared_timestep_per_chunk", True)):
        sigma = sigma.expand(count, frames)
    else:
        uniform = torch.rand((count, frames), device=device, dtype=torch.float32)
        sigma = shift * uniform / (1.0 + (shift - 1.0) * uniform)
    return (sigma * 1000.0).round().long(), sigma.to(dtype)


def pixel_loss_weights(cfg: dict) -> tuple[float, float]:
    """Return PS-SR's two pixel-space clarity-loss weights."""
    l2_weight = float(cfg.get("alpha_pixel_l2", 0.0))
    lpips_weight = float(cfg.get("alpha_pixel_lpips", 0.0))
    if l2_weight < 0.0 or lpips_weight < 0.0:
        raise ValueError("alpha_pixel_l2 and alpha_pixel_lpips must be non-negative")
    return l2_weight, lpips_weight


def load_pixel_loss_modules(
    runtime: dict[str, Any], cfg: dict, device: torch.device, dtype: torch.dtype,
) -> tuple[Any | None, torch.nn.Module | None]:
    """Load the frozen modules used by PS-SR only when their losses are active.

    PS-SR decodes one random latent-space crop and applies pixel MSE plus
    frame-wise VGG-LPIPS.  The target here is the saved 14B target trajectory,
    so no additional image/video dataset needs to be stored.
    """
    l2_weight, lpips_weight = pixel_loss_weights(cfg)
    if l2_weight == 0.0 and lpips_weight == 0.0:
        return None, None
    vae = runtime["WanVAEWrapper"]().eval().to(device=device, dtype=dtype)
    vae.requires_grad_(False)
    if lpips_weight == 0.0:
        return vae, None
    try:
        # Keep the torchvision VGG-16 trunk downloaded by 14B/setup.sh models
        # in the repository model directory even when train.py is launched
        # directly rather than through 02_train.sh.
        os.environ.setdefault("TORCH_HOME", str(REPO_ROOT / "my" / "models" / "lpips"))
        torch.hub.set_dir(str(Path(os.environ["TORCH_HOME"]) / "hub"))
        import lpips
    except ImportError as exc:
        raise RuntimeError(
            "alpha_pixel_lpips > 0 requires the `lpips` package (the PS-SR "
            "implementation uses lpips.LPIPS(net='vgg') as well)"
        ) from exc
    perceptual = lpips.LPIPS(net="vgg").eval().to(device=device, dtype=torch.float32)
    perceptual.requires_grad_(False)
    return vae, perceptual


def ps_sr_pixel_losses(
    prediction_x0: torch.Tensor, target: torch.Tensor, vae: Any,
    perceptual: torch.nn.Module | None, cfg: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The exact two clarity-loss forms used for PS-SR draft training.

    The original paper uses the HQ video as target.  In v9 the clean 14B
    trajectory is the training target already, hence its frozen VAE decode is
    the equivalent pixel-space supervision.  The same crop is used for every
    packed position in a micro-step, matching PS-SR's one random crop call.
    """
    l2_weight, lpips_weight = pixel_loss_weights(cfg)
    if l2_weight == 0.0 and lpips_weight == 0.0:
        return prediction_x0.new_zeros(()), prediction_x0.new_zeros(())
    crop_h = int(cfg.get("pixel_loss_crop_h", 20))
    crop_w = int(cfg.get("pixel_loss_crop_w", 20))
    _, _, _, latent_h, latent_w = prediction_x0.shape
    if crop_h < 1 or crop_w < 1 or crop_h > latent_h or crop_w > latent_w:
        raise ValueError(
            f"pixel loss crop ({crop_h}, {crop_w}) does not fit latent "
            f"shape ({latent_h}, {latent_w})"
        )
    top = random.randint(0, latent_h - crop_h)
    left = random.randint(0, latent_w - crop_w)
    prediction_crop = prediction_x0[..., top:top + crop_h, left:left + crop_w]
    target_crop = target[..., top:top + crop_h, left:left + crop_w]

    # VAE parameters remain frozen, but this must not be inference_mode: the
    # decoder's Jacobian carries the pixel losses back into the draft output.
    prediction_video = vae.decode_to_pixel(prediction_crop.to(dtype=next(vae.parameters()).dtype), use_cache=False)
    with torch.no_grad():
        target_video = vae.decode_to_pixel(target_crop.to(dtype=next(vae.parameters()).dtype), use_cache=False)
    pixel_l2 = (
        F.mse_loss(prediction_video.float(), target_video.float().detach())
        if l2_weight > 0.0 else prediction_video.new_zeros(())
    )
    if lpips_weight == 0.0:
        return pixel_l2, pixel_l2.new_zeros(())
    if perceptual is None:
        raise RuntimeError("alpha_pixel_lpips > 0 but the LPIPS model was not loaded")

    # WanVAEWrapper returns [B, T, C, H, W].  Flattening B and T is the same
    # per-frame VGG-LPIPS calculation as PS-SR's permute+reshape formulation.
    prediction_frames = prediction_video.flatten(0, 1).float()
    target_frames = target_video.flatten(0, 1).float().detach()
    with torch.autocast(device_type="cuda", enabled=False):
        pixel_lpips = perceptual(prediction_frames, target_frames).mean()
    return pixel_l2, pixel_lpips


def draft_loss_terms(
    flow: torch.Tensor, prediction_x0: torch.Tensor, noise: torch.Tensor,
    target: torch.Tensor, previous: torch.Tensor, cfg: dict,
    pixel_vae: Any | None = None, pixel_perceptual: torch.nn.Module | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Shared v9 objective; geometry is supplied by the caller, loss forms stay identical."""
    flow_target = noise - target
    flow_error = F.mse_loss(flow.float(), flow_target.float(), reduction="none")
    motion = (target - previous).abs().mean(dim=2, keepdim=True).float()
    motion = motion / motion.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    motion_weight = (1.0 + float(cfg.get("motion_loss_boost", 3.0)) * motion).clamp(1.0, 5.0)
    flow_loss = (flow_error * motion_weight).mean()

    pred_previous = torch.cat([previous, prediction_x0[:, :-1]], dim=1)
    target_previous = torch.cat([previous, target[:, :-1]], dim=1)
    delta_loss = torch.sqrt(
        ((prediction_x0 - pred_previous).float() - (target - target_previous).float()).square()
        + 1e-6
    ).mean()
    pixel_l2_weight, pixel_lpips_weight = pixel_loss_weights(cfg)
    if pixel_l2_weight > 0.0 or pixel_lpips_weight > 0.0:
        if pixel_vae is None:
            raise RuntimeError("PS-SR pixel losses are enabled but the frozen VAE was not loaded")
        pixel_l2, pixel_lpips = ps_sr_pixel_losses(
            prediction_x0, target, pixel_vae, pixel_perceptual, cfg,
        )
    else:
        pixel_l2 = flow_loss.new_zeros(())
        pixel_lpips = flow_loss.new_zeros(())
    loss = (
        float(cfg.get("flow_loss_weight", 1.0)) * flow_loss
        + float(cfg.get("delta_loss_weight", 1.0)) * delta_loss
        + pixel_l2_weight * pixel_l2
        + pixel_lpips_weight * pixel_lpips
    )
    return loss, {"flow_loss": flow_loss, "delta_loss": delta_loss,
                  "pixel_l2_loss": pixel_l2, "pixel_lpips_loss": pixel_lpips}


def make_scheduler(optimizer: torch.optim.Optimizer, cfg: dict):
    kind = str(cfg.get("lr_scheduler", "constant"))
    if kind == "constant":
        return None
    if kind != "cosine":
        raise ValueError("lr_scheduler must be 'constant' or 'cosine'")
    max_steps = int(cfg["max_steps"])
    warmup = max(1, int(round(max_steps * float(cfg.get("warmup_ratio", 0.04)))))

    def scale(step: int) -> float:
        if step < warmup:
            return float(step + 1) / warmup
        progress = min(1.0, (step - warmup + 1) / max(1, max_steps - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)



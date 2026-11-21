#!/usr/bin/env python3
"""Fully on-policy v1-architecture RMSE scorer for a frozen final v9 Draft.

The current head chooses accepted history. An independently generated target
chunk from that same history supplies the relative-RMSE label. No saved target
trajectory or oracle acceptance decision enters the rollout. By default every
draft proposal updates the shared CDF and head before the next proposal. A
configurable proposal accumulation interval retains the original score loss.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist

from batch_inference import noise_for
from final_checkpoint import load_final_draft, load_final_payload
from infer import generate_draft_chunk, paired_target_chunk, parse_draft_chunks_after_target, target_context, target_draft_step_indices
from runtime import load_yaml, speculative as impl
from anchor_gap_head import DiscrepancyHead, DiscrepancyHeadConfig, FrozenEmpiricalCDF, HiddenStateCapture
from scorer_distributed import setup_distributed
from anchor_gap_config import head_config, project_relative
from anchor_history import ANCHOR_ARCHITECTURE, TargetAnchorState
from v9_discrepancy_runtime import make_target_pipeline, make_v9_draft_pipeline, resolve_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", default="")
    return parser.parse_args()


def pooled_cpu(head: DiscrepancyHead, values: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
    # Store exactly the original v1's spatially pooled inputs, not giant raw
    # target/draft token tensors or any backbone autograd graph.
    with torch.inference_mode(False), torch.no_grad():
        return {layer: head._pool_spatial(value).detach().cpu().clone()
                for layer, value in values.items()}


def rollout(target: Any, model: Any, draft_pipeline: Any, capture: Any,
            head: DiscrepancyHead, prompt: torch.Tensor, noise: torch.Tensor,
            cfg: dict[str, Any], device: torch.device,
            decisions: list[dict]) -> Iterator[list[dict]]:
    layers = list(head.config.target_layers)
    cadence = parse_draft_chunks_after_target(str(cfg.get("draft_chunks_after_target", "all")))
    framewise = bool(cfg.get("framewise_acceptance", False))
    anchor_mode = head.config.scorer_architecture == ANCHOR_ARCHITECTURE
    if anchor_mode and (framewise or int(cfg.get("target_draft_steps", 0)) != 0):
        raise ValueError("anchor training requires whole chunks and pure Draft proposals")
    anchor_state = TargetAnchorState()
    hybrid_steps = int(cfg.get("target_draft_steps", 0))
    update_every = int(cfg.get("draft_proposals_per_update", 1))
    target.enable_hidden_capture(layers)
    target.reset_cache(impl.NUM_OUTPUT_LATENT_FRAMES + impl.NUM_FRAME_PER_BLOCK - 1
                       if framewise else None)
    feature_chunks: dict[int, list[torch.Tensor]] = {layer: [] for layer in layers}
    history: dict[int, torch.Tensor] | None = None
    records: list[dict] = []
    start = consecutive = 0
    pending_target = None
    head.eval()
    try:
        while start < impl.NUM_OUTPUT_LATENT_FRAMES:
            valid = min(impl.NUM_FRAME_PER_BLOCK, impl.NUM_OUTPUT_LATENT_FRAMES - start)
            proposal_noise = noise[:, start:start + valid]
            pad = impl.NUM_FRAME_PER_BLOCK - valid
            with torch.inference_mode():
                if pad:
                    proposal_noise = torch.cat((proposal_noise, torch.randn_like(noise[:, :pad])), dim=1)
            force_target = history is None or (cadence != "all" and consecutive >= cadence)
            if force_target:
                with torch.inference_mode():
                    clean = pending_target if pending_target is not None else target.generate_chunk(proposal_noise, start)
                pending_target = None
                emitted = clean[:, :valid]
                decisions.append({"latent_range": [start, start + valid], "producer": "target",
                                  "accepted_prefix_frames": 0})
                consecutive = 0
            else:
                cpu_state, device_state = torch.get_rng_state(), torch.cuda.get_rng_state(device)
                with torch.inference_mode():
                    proposal_result = generate_draft_chunk(
                        model, draft_pipeline, proposal_noise, prompt,
                        target_context(feature_chunks, layers), start / impl.NUM_FRAME_PER_BLOCK,
                        target_runner=target, target_draft_steps=hybrid_steps,
                        return_step_sources=True, draft_capture=capture,
                    )
                    if head.config.current_input_type == "clean_latent":
                        proposal, sources = proposal_result
                    else:
                        proposal, sources, hidden = proposal_result
                    target_chunk = paired_target_chunk(target, proposal_noise, start, cpu_state, device_state)
                    raw_rmse = DiscrepancyHead.relative_rmse(
                        proposal[:, :valid], target_chunk[:, :valid], head.config.eps,
                    )
                current = (proposal.detach().cpu().clone() if head.config.current_input_type == "clean_latent"
                           else pooled_cpu(head, hidden)[head.config.draft_layer])
                # history and current are normal detached tensors. The policy
                # has exactly the same inputs that will later receive gradients.
                head.eval()  # Training may have updated the head at the previous yield.
                anchor_inputs = anchor_state.inputs(start // impl.NUM_FRAME_PER_BLOCK, device) if anchor_mode else {}
                with torch.no_grad():
                    prediction = head({layer: value.to(device) for layer, value in history.items()},
                                      current.to(device), **anchor_inputs)[:, :valid]
                passing = (prediction[0] >= head.config.score_accept_threshold).cpu().tolist()
                prefix = 0
                for item in passing:
                    if not item:
                        break
                    prefix += 1
                if not framewise:
                    prefix = valid if all(passing) else 0
                decisions.append({
                    "latent_range": [start, start + valid], "producer": "draft" if prefix == valid else
                    "draft_prefix" if prefix else "draft_rejected",
                    "policy_scores": prediction[0].cpu().tolist(), "frame_passing": passing,
                    "policy_chunk_score": float(prediction.min().item()),
                    "threshold": head.config.score_accept_threshold,
                    "accepted_prefix_frames": prefix, "valid_frames": valid,
                    "raw_rmse": raw_rmse[0].cpu().tolist(), "tail_padding_frames": pad,
                    "denoising_step_sources": sources,
                    **(anchor_state.metadata(start // impl.NUM_FRAME_PER_BLOCK) if anchor_mode else {}),
                })
                records.append({"history": history, "current": current,
                                "rmse": raw_rmse.detach().cpu().clone(), "valid": valid,
                                "decision": decisions[-1]})
                if anchor_mode:
                    records[-1].update(anchor_history=anchor_state.hidden,
                                       anchor_gap=anchor_inputs["anchor_gap"])
                if framewise:
                    emitted = proposal[:, :prefix]
                    if prefix < valid:
                        history = None
                        if prefix == 0:
                            pending_target = target_chunk
                    consecutive = consecutive + 1 if prefix == valid else 0
                else:
                    emitted = proposal[:, :valid] if prefix == valid else target_chunk[:, :valid]
                    decisions[-1]["producer"] = "draft" if prefix == valid else "target(fallback)"
                    consecutive = consecutive + 1 if prefix == valid else 0
            if emitted.shape[1]:
                if framewise and start + emitted.shape[1] == impl.NUM_OUTPUT_LATENT_FRAMES:
                    # Frame-prefix inference does not commit the terminal tail:
                    # no later proposal can read its KV/hidden states.
                    start += emitted.shape[1]
                else:
                    with torch.inference_mode():
                        committed = target.commit_clean_chunk(emitted, start, capture_hidden=True)
                    if committed is None:
                        raise RuntimeError("target clean commit did not capture history")
                    for layer in layers:
                        feature_chunks[layer].append(committed[layer])
                    if anchor_mode:
                        snapshot = pooled_cpu(head, committed)
                        anchor_state.commit(snapshot, start // impl.NUM_FRAME_PER_BLOCK,
                                            decisions[-1]["producer"])
                    start += emitted.shape[1]
                    if start < impl.NUM_OUTPUT_LATENT_FRAMES and (not framewise or force_target or prefix == valid):
                        history = snapshot if anchor_mode else pooled_cpu(head, committed)
            # Yield outside all inference/no-grad scopes, after committing the
            # selected output. The next proposal uses the newly updated head.
            if update_every > 0 and len(records) >= update_every:
                yield records
                records = []
        if records:  # Flush a short final group; zero means one full-rollout update.
            yield records
    finally:
        target.disable_hidden_capture()
        target.release_cache()
        model.clear_target_context()


def update_cdf(local: torch.Tensor, calibration: FrozenEmpiricalCDF | None,
               world: int, device: torch.device) -> FrozenEmpiricalCDF:
    values = local.to(device=device, dtype=torch.float32).flatten()
    if world > 1:
        size = torch.tensor([values.numel()], device=device, dtype=torch.long)
        sizes = [torch.empty_like(size) for _ in range(world)]
        dist.all_gather(sizes, size)
        lengths = [int(value.item()) for value in sizes]
        padded = torch.zeros(max(lengths), device=device, dtype=torch.float32)
        padded[:values.numel()] = values
        gathered = [torch.empty_like(padded) for _ in range(world)]
        dist.all_gather(gathered, padded)
        values = torch.cat([value[:length] for value, length in zip(gathered, lengths)])
    values = values.cpu()
    if calibration is not None:
        values = torch.cat((calibration.sorted_rmse, values))
    return FrozenEmpiricalCDF.from_samples(values)


def save(path: Path, head: Any, optimizer: Any, step: int, calibration: Any,
         metadata: dict, cfg: dict, optimizer_updates: int) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save({
        "format": "self_forcing_discrepancy_head_v1", "training_version": cfg["scorer_training_version"],
        "head_config": head.config.to_dict(), "head": head.state_dict(),
        "optimizer": optimizer.state_dict(), "step": step,
        "optimizer_updates": optimizer_updates,
        "score_calibration": calibration.state_dict(),
        "score_calibrations": {"reconstruction": calibration.state_dict()},
        # The exported snapshot is fixed and deployable even though future
        # training steps continue updating their own CDF state.
        "score_calibration_frozen": True, "training_cdf_updates_continuously": True,
        "v9_final_draft": metadata, "on_policy_config": cfg,
    }, temporary)
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    version = cfg.get("scorer_training_version")
    expected_arch = ANCHOR_ARCHITECTURE if version == ANCHOR_ARCHITECTURE else "v1"
    if (version not in {"v4", "v5", ANCHOR_ARCHITECTURE} or cfg.get("scorer_architecture") != expected_arch
            or cfg.get("score_variant") != "quantile_score_delta"):
        raise ValueError("training version/architecture mismatch or non-quantile RMSE output")
    if version == ANCHOR_ARCHITECTURE and (
        cfg.get("framewise_acceptance", False) or int(cfg.get("target_draft_steps", 0)) != 0
    ):
        raise ValueError("anchor training requires whole chunks and pure Draft proposals")
    expected_input = "clean_latent" if version == "v5" else "hidden_state"
    if cfg.get("current_input_type", "hidden_state") != expected_input:
        raise ValueError(f"{version} requires current_input_type={expected_input}")
    if int(cfg.get("draft_proposals_per_update", 1)) < 0:
        raise ValueError("draft_proposals_per_update must be >= 0 (0 means a full rollout)")
    rank, world, device = setup_distributed()
    output = resolve_path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    model_cfg = load_yaml(args.model_config)
    final_path = resolve_path(args.checkpoint).resolve()
    files = sorted((resolve_path(cfg["prompt_dataset_path"]) / "samples").glob("p*_s*.pt"))
    if not files:
        raise FileNotFoundError("no prompt samples found; an existing v9 draft/head dataset can be reused")
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    runtime = impl.import_runtime()
    payload = load_final_payload(final_path)
    model = load_final_draft(runtime, payload, model_cfg, device)
    draft_layer = int(cfg.get("draft_layer", -1))
    if draft_layer == -1:
        draft_layer = len(model.blocks) - 1
    head_raw = {**model_cfg, **cfg, "draft_layer": draft_layer}
    config = head_config(SimpleNamespace(**head_raw))
    head = DiscrepancyHead(config).to(device=device, dtype=torch.float32)
    print(f"Anchor Gap training head: {DiscrepancyHead.__module__}", flush=True)
    metadata = {"checkpoint": project_relative(final_path), "config": project_relative(args.model_config),
                "num_blocks": len(model.blocks),
                "source_training_checkpoint": project_relative(payload["source_training_checkpoint"])
                if payload.get("source_training_checkpoint") else ""}
    del payload
    optimizer = torch.optim.AdamW(head.parameters(), lr=float(cfg.get("lr", 1e-4)),
        betas=tuple(cfg.get("betas", [0.9, 0.999])), weight_decay=float(cfg.get("weight_decay", 0.01)))
    start = 0
    optimizer_updates = 0
    calibration = None
    if args.resume:
        state = torch.load(resolve_path(args.resume), map_location="cpu", weights_only=False)
        if state.get("training_version") != version or DiscrepancyHeadConfig.from_dict(state["head_config"]) != config:
            raise ValueError(f"resume must be a matching {version} head checkpoint")
        if resolve_path(state.get("v9_final_draft", {}).get("checkpoint", "")).resolve() != final_path:
            raise ValueError("resume final Draft differs from the configured checkpoint")
        saved_policy = state.get("on_policy_config", {})
        policy_keys = ["draft_chunks_after_target", "framewise_acceptance", "target_draft_steps", "seed"]
        if version == ANCHOR_ARCHITECTURE:
            policy_keys.append("draft_proposals_per_update")
        for key in policy_keys:
            if saved_policy.get(key) != cfg.get(key):
                raise ValueError(f"resume on-policy setting changed: {key}")
        head.load_state_dict(state["head"]); optimizer.load_state_dict(state["optimizer"])
        calibration = FrozenEmpiricalCDF.from_state_dict(state["score_calibrations"]["reconstruction"])
        start = int(state["step"]) + 1
        optimizer_updates = int(state.get("optimizer_updates", start))
    if world > 1:
        for parameter in head.parameters():
            dist.broadcast(parameter.data, src=0)
    target_transformer = impl.load_transformer(runtime, impl.TARGET_CKPT, impl.TARGET_MODEL_NAME, True, device)
    target_pipeline = make_target_pipeline(runtime, target_transformer, model_cfg, device)
    draft_pipeline = make_v9_draft_pipeline(runtime, model, model_cfg, device)
    if len(draft_pipeline.denoising_step_list) - 1 in target_draft_step_indices(
            len(draft_pipeline.denoising_step_list), int(cfg.get("target_draft_steps", 0))):
        raise ValueError("v4/v5 scorer needs the final denoising call from Draft")
    capture = (HiddenStateCapture(model.transformer, [config.draft_layer])
               if expected_input == "hidden_state" else None)
    if rank == 0:
        import yaml
        (output / "config.yaml").write_text(yaml.safe_dump({**cfg, "model_config": metadata["config"],
            "v9_final_checkpoint": metadata["checkpoint"]}, sort_keys=False), encoding="utf-8")
        print(f"{version} on-policy RMSE; current={expected_input}; resume_step={start}; optimizer_updates={optimizer_updates}; "
              f"draft_proposals_per_update={cfg.get('draft_proposals_per_update', 1)}; "
              f"prompt samples={len(files)}; head={config.scorer_architecture}; CDF=continuous", flush=True)
    max_steps = int(cfg.get("max_steps", 10000))
    try:
        for step in range(start, max_steps):
            started = time.monotonic()
            path = files[(step * world + rank) % len(files)]
            sample = torch.load(path, map_location="cpu", weights_only=False)
            prompt = sample["prompt_embeds"].to(device=device, dtype=torch.bfloat16)
            prompt_text = sample.get("prompt", "")
            del sample
            target = impl.ChunkRunner(f"{version}_on_policy_target", target_transformer, target_pipeline,
                {"prompt_embeds": prompt}, torch, device)
            noise = noise_for(seed + step * world + rank, device)
            decisions: list[dict] = []
            trajectory = rollout(target, model, draft_pipeline, capture, head, prompt, noise, cfg, device, decisions)
            update_index = logged_decisions = 0
            try:
                while True:
                    update_started = time.monotonic()
                    records = next(trajectory, [])
                    # Framewise acceptance/cadence can produce different numbers
                    # of proposals across ranks. Finished ranks keep participating
                    # with empty batches until every rank finishes this rollout.
                    count = torch.tensor(float(len(records)), device=device)
                    if world > 1:
                        dist.all_reduce(count)
                    if count.item() == 0:
                        break
                    local_rmse = (torch.cat([record["rmse"].flatten() for record in records])
                                  if records else torch.empty(0, dtype=torch.float32))
                    calibration = update_cdf(local_rmse, calibration, world, device)
                    head.train(); optimizer.zero_grad(set_to_none=True)
                    totals = torch.zeros(3, device=device)
                    reference = calibration.sorted_rmse.to(device)
                    for record in records:
                        anchor_inputs = ({
                            "anchor_hidden": {layer: value.to(device) for layer, value in record["anchor_history"].items()},
                            "anchor_gap": record["anchor_gap"],
                        } if config.scorer_architecture == ANCHOR_ARCHITECTURE else {})
                        prediction = head({layer: value.to(device) for layer, value in record["history"].items()},
                                          record["current"].to(device), **anchor_inputs)[:, :record["valid"]]
                        raw = record["rmse"].to(device)
                        loss, logs = head.loss(prediction, raw, calibration, score_reference=reference)
                        (loss / count).backward()
                        totals += torch.stack((loss.detach(), logs["absolute_loss"], logs["delta_loss"]))
                        decision = record["decision"]
                        decision["policy_optimizer_update"] = optimizer_updates
                        decision["rmse_label_scores"] = calibration.score(raw, reference)[0].tolist()
                        decision["label_chunk_score"] = min(decision["rmse_label_scores"])
                        decision["loss"] = float(loss.detach().item())
                        decision["optimizer_update"] = optimizer_updates + 1
                    if world > 1:
                        for parameter in head.parameters():
                            if parameter.grad is None:
                                parameter.grad = torch.zeros_like(parameter)
                            dist.all_reduce(parameter.grad)
                        dist.all_reduce(totals)
                    clip = float(cfg.get("grad_clip_norm", 1.0))
                    if clip > 0:
                        torch.nn.utils.clip_grad_norm_(head.parameters(), clip)
                    optimizer.step()
                    optimizer_updates += 1
                    update_index += 1
                    if rank == 0 and step % int(cfg.get("log_every", 1)) == 0:
                        metrics = {"step": step, "update_in_rollout": update_index,
                            "optimizer_updates": optimizer_updates,
                            "loss": float((totals[0] / count).item()),
                            "absolute_loss": float((totals[1] / count).item()),
                            "delta_loss": float((totals[2] / count).item()),
                            "seconds": time.monotonic() - update_started,
                            "sample": path.name, "prompt": prompt_text,
                            "global_proposals": int(count.item()), "cdf_updating": True,
                            "cdf_samples": int(calibration.sorted_rmse.numel()),
                            "decisions": decisions[logged_decisions:]}
                        with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(metrics, ensure_ascii=False) + "\n")
                        print(json.dumps(metrics, ensure_ascii=False), flush=True)
                    logged_decisions = len(decisions)
                    del records
            finally:
                # Explicit close releases target KV/hooks even if updating the
                # head failed while the trajectory generator was suspended.
                trajectory.close()
            if rank == 0 and step % int(cfg.get("log_every", 1)) == 0:
                summary = {"step": step, "optimizer_updates": optimizer_updates,
                    "updates_in_rollout": update_index, "seconds": time.monotonic() - started,
                    "sample": path.name, "prompt": prompt_text, "decisions": decisions}
                with (output / "rollouts.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(summary, ensure_ascii=False) + "\n")
                print(f"[{version}] rollout_step={step} complete; updates={update_index}; "
                      f"optimizer_updates={optimizer_updates}; seconds={summary['seconds']:.2f}", flush=True)
            if rank == 0 and ((step + 1) % int(cfg.get("save_every", 500)) == 0 or step + 1 == max_steps):
                save(output / f"discrepancy_head_step_{step:07d}.pt", head, optimizer, step, calibration,
                     metadata, cfg, optimizer_updates)
            del records, decisions, prompt, noise, target
    finally:
        if capture is not None:
            capture.close()
        model.clear_target_context()
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

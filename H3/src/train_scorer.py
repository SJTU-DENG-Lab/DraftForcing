#!/usr/bin/env python3
"""Anchor Gap on-policy training. Acceptance uses the score threshold only.

Every rank owns an independent H3 target, frozen Wan draft/mapper and v9
head. CDF labels and head gradients use the original v4 global reductions.
max_steps counts complete rollout batches; optimizer_updates counts updates.
No offline scorer labels are consumed.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import json

import torch

from dataset_io import load_pair
from draft import load_draft_checkpoint
from h3_common import atomic_text, atomic_torch_save, load_yaml, resolve_path, setup_distributed, sync_ranks
from latent_layout import swap_time_channel
from model_identity import draft_identity, validate_scorer_identity
from rollout import (_draft_on_rank0, draft_history, reencode_block, require_reencode,
                     start_sampling_trajectory, target_block_seed)
from scorer import ANCHOR_ARCHITECTURE, BlockScorer, EmpiricalCDF, SCORER_CHECKPOINT_FORMAT, SCORE_VARIANT, parse_block_limit, relative_rmse
from scorer_policy import ScorerPolicy
from train_util import TrainingProgress, seed_everything
from wan_runtime import load_paired_mapper, make_draft_pipeline, prepare_process, require_frozen_sol_mapper
from v9_reference import scorer_training_reference


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dataset", default="", help="prompt samples only, never offline scorer labels")
    parser.add_argument("--resume", default="")
    return parser.parse_args()


def normal_cpu(value):
    # An inference tensor must not enter the trainable head's backward graph.
    with torch.inference_mode(False), torch.no_grad():
        if isinstance(value, dict): return {key: normal_cpu(item) for key, item in value.items()}
        return value.detach().cpu().clone()


def on_policy_rollout(session, model, pipeline, mapper, head, prompt, prompt_embeds, *, seed, cfg):
    """Commit decisions before yielding; the next proposal sees the newly updated head."""
    limit = parse_block_limit(cfg.get("draft_chunks_after_target", "all"))
    every = int(cfg.get("draft_proposals_per_update", 1))
    threshold = float(cfg.get("score_accept_threshold", 0.5))
    require_reencode(bool(cfg.get("reencode_target_commits", True)))
    pending, count = [], 0
    # v9-final-new trains on the score threshold only. The predicted-RMSE
    # budget remains an inference policy and does not gate these proposals.
    policy = ScorerPolicy(head, threshold, limit, budget=0,
                          mode=cfg.get("scorer_rmse_budget_mode", "next_target"))
    # Explicit legacy configs keep their old training seed policy.
    seed_policy = start_sampling_trajectory(
        session, prompt, seed, seed_policy=cfg.get("sampling_seed_policy", "per_block_v1"),
        draft_steps=len(pipeline.denoising_step_list) if pipeline is not None else 0,
        pair_draft=cfg.get("noise_pairing") == "haar_gaussian_v1")
    try:
        for block in range(session.geometry.num_blocks):
            propose = session.geometry.is_draftable(block) and policy.can_propose()
            chunk_seed = target_block_seed(seed, block, seed_policy)
            if propose:
                head.eval()
                with torch.no_grad():
                    mapped, scores, *_timings, features = _draft_on_rank0(
                        session, model, pipeline, mapper, head, prompt_embeds,
                        draft_history(session, model), seed, block, return_history=True,
                        scorer_inputs=policy.inputs(block, prompt_embeds.device if prompt_embeds is not None else None),
                    )
                # Same local committed history and coupled Gaussian draws.
                from paired_noise import NOISE_PAIRING
                paired = cfg.get("noise_pairing") == NOISE_PAIRING
                diffusion = (session.sample_next(chunk_seed, paired_noise=True) if paired
                             else session.sample_next(chunk_seed))
                target = reencode_block(session, diffusion, True, session.committed_latent())
                accepted = policy.decide(scores, block)
                with torch.no_grad():
                    error = relative_rmse(mapped, swap_time_channel(target), float(cfg.get("scorer_eps", 1e-6)))
                record = {"history": normal_cpu(features["history"]),
                          "current": normal_cpu(features["current"]), "rmse": normal_cpu(error),
                          "block": block, "accepted": bool(accepted), "scores": scores.tolist()}
                if policy.anchor_mode:
                    record.update(anchor_history=normal_cpu(features["anchor_history"]),
                                  anchor_gap=features["anchor_gap"])
                pending.append(record)
                chosen = swap_time_channel(mapped) if accepted else target
                count += 1
            else:
                policy.decision = {}
                diffusion = session.sample_next(chunk_seed)
                chosen = reencode_block(session, diffusion, True, session.committed_latent())
            session.commit_selected(chosen)
            anchor_history = (head.previous_history(session.live_hidden(), next(head.parameters()).device)
                              if policy.anchor_mode and (not propose or not accepted)
                              and session.geometry.commits_history(block) else None)
            policy.commit(block, "draft" if propose and accepted else
                          "target(fallback)" if propose else "target", anchor_history)
            if propose:
                record["decision"] = dict(policy.decision)
            if propose and every > 0 and count >= every:
                yield pending
                pending, count = [], 0
        if count:
            yield pending
    finally:
        session.release_trajectory()
        model.clear_history()


def update_head(head, optimizer, records, calibration, cfg, device, *, world=1, count=None):
    """The same global record mean and explicit gradient SUM as v9 v4.

    Finished ranks still join CDF/gradient collectives with zero local records.
    DDP's averaging is intentionally not used for these unequal local counts.
    """
    ref = scorer_training_reference()
    if count is None:
        count = ref.global_proposal_count(len(records), world, device)
    if count.item() <= 0:
        raise ValueError("cannot update the scorer without global proposals")
    errors = (torch.cat([record["rmse"].reshape(-1) for record in records])
              if records else torch.empty(0, dtype=torch.float32))
    calibration = ref.update_cdf(errors, calibration, world, device)
    head.score_calibration = calibration
    reference = calibration.sorted_rmse.to(device)
    head.train()
    optimizer.zero_grad(set_to_none=True)
    totals = torch.zeros(3, device=device)
    for record in records:
        anchor_inputs = ({"anchor_hidden": {k: v.to(device) for k, v in record["anchor_history"].items()},
                          "anchor_gap": record["anchor_gap"]}
                         if head.config.scorer_architecture == ANCHOR_ARCHITECTURE else {})
        prediction = head({k: v.to(device) for k, v in record["history"].items()}, record["current"].to(device),
                          **anchor_inputs)
        loss, logs = head.loss(prediction, record["rmse"].to(device), calibration, score_reference=reference)
        (loss / count).backward()
        totals += torch.stack((loss.detach(), logs["absolute_loss"], logs["delta_loss"]))
    ref.synchronize_head_gradients(head, totals, world)
    clip = float(cfg.get("grad_clip_norm", 1.0))
    if clip > 0: torch.nn.utils.clip_grad_norm_(head.parameters(), clip)
    optimizer.step()
    return calibration, (totals / count).cpu().tolist()


def main():
    args = parse_args()
    cfg = load_yaml(args.config)
    # Keep the reference Anchor Gap/v4 hyperparameter names in inherited YAML.
    for original, local in (("draft_layer", "scorer_draft_layer"), ("hidden_dim", "scorer_hidden"),
                            ("num_heads", "scorer_num_heads"), ("pooled_height", "scorer_pooled_height"),
                            ("pooled_width", "scorer_pooled_width"), ("eps", "scorer_eps")):
        if original in cfg:
            cfg[local] = cfg[original]
    version = cfg.get("scorer_training_version")
    architecture = ANCHOR_ARCHITECTURE if version == ANCHOR_ARCHITECTURE else "v1"
    if version not in {"v4", ANCHOR_ARCHITECTURE} or cfg.get("scorer_architecture") != architecture or cfg.get("score_variant") != SCORE_VARIANT:
        raise ValueError("use config_scorer_anchor_gap.yaml; training version/architecture must match")
    if bool(cfg.get("framewise_acceptance", False)) or int(cfg.get("target_draft_steps", 0)):
        raise ValueError("H3 supports whole-chunk acceptance with native H3 fallback; framewise/hybrid options must stay disabled")
    if int(cfg.get("draft_proposals_per_update", 1)) < 0:
        raise ValueError("draft_proposals_per_update must be >= 0")
    if cfg.get("lr_scheduler", "constant") != "constant":
        raise ValueError("v4 head uses a constant learning rate")
    from paired_noise import NOISE_PAIRING
    if cfg.get("noise_pairing") != NOISE_PAIRING:
        raise ValueError("v4 H3 labels require paired Gaussian noise")
    output = resolve_path(args.output)
    from h3_runtime import open_session
    session = open_session(cfg, output / "runtime", independent=True)  # before CUDA initialization
    rank, world, device = setup_distributed()
    if "scorer_trajectory_batch_size" in cfg and int(cfg["scorer_trajectory_batch_size"]) != world:
        raise ValueError("scorer_trajectory_batch_size is retired; GPU_IDS controls the actual rollout batch")
    seed_everything(int(cfg.get("seed", 0)), rank)
    random.seed(int(cfg.get("seed", 0)) + rank)
    dataset = resolve_path(args.dataset or cfg["prompt_dataset_path"])
    files = sorted((dataset / "samples").glob("p*_s*.pt"))
    if not files: raise FileNotFoundError(f"no prompt samples in {dataset}")
    if session.geometry.num_draftable < 1:
        raise ValueError("scorer training needs at least one draftable full chunk")
    identity = None
    calibration = None
    step = optimizer_updates = 0
    impl = prepare_process()
    runtime = impl.import_runtime()
    model, payload = load_draft_checkpoint(args.checkpoint, cfg, device)
    require_frozen_sol_mapper(payload)
    model.eval().requires_grad_(False)
    mapper = load_paired_mapper(payload, device)[0]
    mapper.eval().requires_grad_(False)
    pipeline = make_draft_pipeline(impl, runtime, model, payload["config"], device)
    if rank == 0:
        identity = draft_identity(args.checkpoint, payload, cfg, model=model)
    selected = int(cfg.get("scorer_draft_layer", -1))
    if selected == -1: selected = len(model.blocks) - 1
    if not 0 <= selected < len(model.blocks): raise ValueError("scorer draft layer is outside draft topology")
    cfg["scorer_draft_layer"] = selected
    head = BlockScorer(cfg).to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(head.parameters(), lr=float(cfg["lr"]),
                                  betas=tuple(cfg["betas"]), weight_decay=float(cfg["weight_decay"]))
    if args.resume:
        state = torch.load(resolve_path(args.resume), map_location="cpu", weights_only=False)
        if state.get("format") != SCORER_CHECKPOINT_FORMAT or state.get("training_version") != version:
            raise ValueError("resume requires the same scorer architecture; use RESUME=scratch for Anchor Gap")
        if rank == 0:
            validate_scorer_identity(state.get("draft_identity"), identity)
        saved = state["config"]
        for key in ("target_layers", "target_dim", "draft_dim", "scorer_draft_layer", "scorer_hidden",
                    "scorer_num_heads", "scorer_pooled_height", "scorer_pooled_width", "scorer_eps",
                    "score_variant", "score_delta_loss_weight", "score_accept_threshold",
                    "draft_chunks_after_target", "framewise_acceptance", "target_draft_steps", "seed",
                    "draft_proposals_per_update", "lr", "betas", "weight_decay", "grad_clip_norm", "noise_pairing",
                    "scorer_architecture", "sampling_seed_policy", "scorer_rmse_budget", "scorer_rmse_budget_mode"):
            if saved.get(key) != cfg.get(key): raise ValueError(f"resume scorer/policy setting changed: {key}")
        saved_world = state.get("data_parallel_world_size", saved.get("scorer_trajectory_batch_size"))
        if saved_world != world:
            raise ValueError("resume scorer rollout batch differs from the actual data-parallel world")
        if state.get("prompt_dataset") != str(dataset.resolve()):
            raise ValueError("resume prompt dataset differs")
        head.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        calibration = EmpiricalCDF.from_state_dict(state["score_calibration"])
        head.score_calibration = calibration
        step = int(state["step"]) + 1
        optimizer_updates = int(state["optimizer_updates"])
        del state
    del payload
    ref = scorer_training_reference()
    ref.synchronize_head_parameters(head, world)
    if rank == 0:
        import yaml
        atomic_text(output / "config.yaml", yaml.safe_dump(cfg, sort_keys=False))
        print(f"Scorer {version}: {world} independent H3/Draft/Mapper/head replicas; "
              "1 online trajectory/rank; global CDF and proposal-mean gradients; "
              f"resume_step={step}, optimizer_updates={optimizer_updates}", flush=True)
    progress = TrainingProgress(output, tag="scorer", max_steps=int(cfg["max_steps"]), start_step=step,
                                log_every=int(cfg["log_every"]), rank=rank)
    try:
        for step in range(step, int(cfg["max_steps"])):
            # Only prompt text/embeddings are read; saved target trajectories are never used.
            index = step * world + rank
            sample = load_pair(files[index % len(files)])
            prompt = str(sample["prompt"])
            if not isinstance(sample.get("prompt_embeds"), torch.Tensor):
                raise ValueError("sample has no Wan prompt embedding; complete 01's Wan stage first")
            prompt_embeds = sample["prompt_embeds"].to(device=device, dtype=torch.bfloat16)
            del sample
            trajectory = on_policy_rollout(session, model, pipeline, mapper, head, prompt, prompt_embeds,
                                          seed=int(cfg["seed"]) + index, cfg=cfg)
            metrics = []
            try:
                while True:
                    records = next(trajectory, [])
                    count = ref.global_proposal_count(len(records), world, device)
                    if count.item() == 0:
                        break
                    calibration, values = update_head(head, optimizer, records, calibration, cfg, device,
                                                      world=world, count=count)
                    optimizer_updates += 1
                    metrics.append(values)
                    if rank == 0:
                        if step % int(cfg["log_every"]) == 0:
                            with (output / "updates.jsonl").open("a") as handle:
                                handle.write(json.dumps({"step": step, "optimizer_updates": optimizer_updates,
                                    "loss": values[0], "global_proposals": int(count.item()),
                                    "cdf_samples": calibration.sorted_rmse.numel(),
                                    "decisions": [{k: record[k] for k in ("block", "accepted", "scores", "decision") if k in record}
                                                  for record in records]}) + "\n")
                    # The next local proposal uses the just-synchronized head.
            finally:
                trajectory.close()
            if rank == 0:
                if not metrics: raise RuntimeError("rollout generated no scorer proposals")
                values = torch.tensor(metrics).mean(0).tolist()
                progress.step(step, {"loss": values[0], "absolute_loss": values[1], "delta_loss": values[2],
                                    "optimizer_updates": optimizer_updates, "cdf_samples": calibration.sorted_rmse.numel()},
                              lr=float(optimizer.param_groups[0]["lr"]))
                if (step + 1) % int(cfg["save_every"]) == 0 or step + 1 == int(cfg["max_steps"]):
                    atomic_torch_save({"format": SCORER_CHECKPOINT_FORMAT, "training_version": version,
                        "step": step, "optimizer_updates": optimizer_updates, "config": cfg,
                        "score_variant": SCORE_VARIANT, "suggested_threshold": cfg["score_accept_threshold"],
                        "draft_identity": identity, "prompt_dataset": str(dataset.resolve()),
                        "score_calibration": calibration.state_dict(), "score_calibration_frozen": True,
                        "training_cdf_updates_continuously": True,
                        "data_parallel_world_size": world, "target_parallelism": "independent_replica_per_rank",
                        "model": {k: v.detach().cpu() for k, v in head.state_dict().items()},
                        "optimizer": optimizer.state_dict()}, output / f"scorer_step_{step:07d}.pt")
            if world > 1: sync_ranks(device)
    finally:
        progress.close()


if __name__ == "__main__":
    main()
    from h3_common import finish_distributed
    finish_distributed()

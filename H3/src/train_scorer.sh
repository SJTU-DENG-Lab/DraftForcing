#!/usr/bin/env bash
# v9 Anchor Gap on-policy rollout: one H3/Draft/frozen Sol mapper/head per GPU.
# Global CDF and proposal-mean gradient SUM; update before the next proposal.
#
# Resume:
#   RESUME=<path>   use that scorer checkpoint
#   RESUME=latest   (default) newest scorer_step_*.pt under OUTPUT, else scratch
#   RESUME=scratch  force a fresh run
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"
CONFIG="${CONFIG:-$ROOT/H3/configs/scorer.yaml}"
OUTPUT="${OUTPUT:-$ROOT/my/logs/h3_wan_speculative/scorer_sol_fusion_anchor_gap_budget16_batch8}"
DATASET="${DATASET:-$ROOT/my/dataset/h3_wan_speculative}"
CHECKPOINT="${CHECKPOINT:-$ROOT/my/checkpoints/h3-wan-speculative/h3_wan_draft_sol_fusion_final.pt}"
RESUME="${RESUME:-latest}"
GPU_IDS="${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
mkdir -p "$OUTPUT"
[[ -f "$CHECKPOINT" ]] || { echo "缺少 draft checkpoint: $CHECKPOINT" >&2; exit 1; }
extra=(--dataset "$DATASET" --checkpoint "$CHECKPOINT")
if [[ "$RESUME" == "scratch" || "$RESUME" == "none" ]]; then
  printf 'RESUME=%s, training from scratch.\n' "$RESUME"
elif [[ "$RESUME" == "latest" ]]; then
  latest="$(ls -1 "$OUTPUT"/scorer_step_*.pt 2>/dev/null | sort | tail -n 1 || true)"
  if [[ -n "$latest" ]]; then
    extra+=(--resume "$latest")
    printf 'resume latest checkpoint: %s\n' "$latest"
  else
    printf 'no scorer checkpoint under %s; training from scratch.\n' "$OUTPUT"
  fi
else
  [[ -f "$RESUME" ]] || { echo "找不到 RESUME checkpoint: $RESUME" >&2; exit 1; }
  extra+=(--resume "$RESUME")
  printf 'resume checkpoint: %s\n' "$RESUME"
fi
export GPU_IDS
launch_ddp "$HERE/train_scorer.py" "${extra[@]}"

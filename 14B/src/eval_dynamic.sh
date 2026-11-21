#!/usr/bin/env bash
# 100-prompt dynamic_degree VBench: self-contained final v9 draft + target commit.
set -euo pipefail

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$PACKAGE_DIR/../.." && pwd)"
CONFIG="${CONFIG:-$ROOT/14B/configs/draft.yaml}"
# CHECKPOINT="${CHECKPOINT:-$ROOT/my/logs/self_forcing_v9_draft-final_30_lora_final32/exported_final/draft_step_0022500_final.pt}"
CHECKPOINT="${CHECKPOINT:-$ROOT/my/logs/self_forcing_v9_draft-final_30_lora_final32/draft_step_0022500.pt}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
DRAFT_CHUNKS_AFTER_TARGET="${DRAFT_CHUNKS_AFTER_TARGET:-all}"
TARGET_DRAFT_STEPS="${TARGET_DRAFT_STEPS:-0}"
SCORER_CHECKPOINT="${SCORER_CHECKPOINT:-}"
SCORER_THRESHOLD="${SCORER_THRESHOLD-0.25}"
SCORER_BRANCHES="${SCORER_BRANCHES:-all}"
SCORER_RMSE_BUDGET="${SCORER_RMSE_BUDGET:-1.6}"
SCORER_RMSE_BUDGET_MODE="${SCORER_RMSE_BUDGET_MODE:-next_target}"
POLICY_TAG="k${DRAFT_CHUNKS_AFTER_TARGET}"
if [[ -n "$SCORER_CHECKPOINT" ]]; then
  POLICY_TAG="scorer_$(basename "$SCORER_CHECKPOINT" .pt)_k${DRAFT_CHUNKS_AFTER_TARGET}_th${SCORER_THRESHOLD:-saved}"
  [[ "$SCORER_BRANCHES" == all ]] || POLICY_TAG="${POLICY_TAG}_b${SCORER_BRANCHES//,/-}"
fi
if [[ "${SCORER_RMSE_BUDGET:-0}" != 0 && "${SCORER_RMSE_BUDGET}" != 0.0 ]]; then
  POLICY_TAG="${POLICY_TAG}_rmse${SCORER_RMSE_BUDGET}_${SCORER_RMSE_BUDGET_MODE}"
fi
MODEL_NAME="${MODEL_NAME:-self_forcing_v9_final_v4-final-lora_pruned30_${POLICY_TAG}_m${TARGET_DRAFT_STEPS}_dynamic_degree_100bench}"
# Optional suffix so a batch runner can keep each checkpoint's videos separate.
# Unset leaves the directory name unchanged.
if [[ -n "${MODEL_NAME_TAG:-}" ]]; then
  MODEL_NAME="${MODEL_NAME}_${MODEL_NAME_TAG}"
fi

EVAL_KIND=dynamic
source "$PACKAGE_DIR/_run_vbench_eval.sh"

# Report the actual directory to the batch runner, without duplicating defaults.
if [[ -n "${EVAL_VIDEO_DIR_FILE:-}" ]]; then
  printf '%s\n' "$VIDEO_DIR" > "$EVAL_VIDEO_DIR_FILE"
fi

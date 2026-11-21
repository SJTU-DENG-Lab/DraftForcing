#!/usr/bin/env bash
# Complete standard VBench: self-contained final v9 draft + online 14B target commit.
set -euo pipefail

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$PACKAGE_DIR/../.." && pwd)"
CONFIG="${CONFIG:-$ROOT/14B/configs/draft.yaml}"
CHECKPOINT="${CHECKPOINT:-$ROOT/my/checkpoints/self-forcing-v9-final/self_forcing_v9_30_final.pt}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
# Positive integer: periodically insert a full-target chunk after K drafts.
# Special value "all": only the first chunk is fully target-generated; all
# later chunks use draft (TARGET_DRAFT_STEPS hybridization remains active).
DRAFT_CHUNKS_AFTER_TARGET="${DRAFT_CHUNKS_AFTER_TARGET:-3}"
# M>0 uses target at the first M draft-schedule calls; M<0 uses target at the
# final abs(M) calls.  Keep M in the default directory name: different hybrid
# trajectories must never reuse one another's already-generated videos.
TARGET_DRAFT_STEPS="${TARGET_DRAFT_STEPS:-0}"
SCORER_CHECKPOINT="${SCORER_CHECKPOINT:-}"
SCORER_THRESHOLD="${SCORER_THRESHOLD:-}"  # Empty uses the head checkpoint's saved threshold.
SCORER_BRANCHES="${SCORER_BRANCHES:-all}"  # Default: unchanged four-head mean.
# 误差累计终止：已接受块的预测相对 RMSE 加总达到预算后，下一块强制 Target。0 关闭。
SCORER_RMSE_BUDGET="${SCORER_RMSE_BUDGET:-1.6}"
SCORER_RMSE_BUDGET_MODE="${SCORER_RMSE_BUDGET_MODE:-next_target}"
POLICY_TAG="k${DRAFT_CHUNKS_AFTER_TARGET}"
if [[ -n "$SCORER_CHECKPOINT" ]]; then
  POLICY_TAG="scorer_$(basename "$SCORER_CHECKPOINT" .pt)_k${DRAFT_CHUNKS_AFTER_TARGET}_th${SCORER_THRESHOLD:-saved}"
  [[ "$SCORER_BRANCHES" == all ]] || POLICY_TAG="${POLICY_TAG}_b${SCORER_BRANCHES//,/-}"
  if [[ "$SCORER_RMSE_BUDGET" != 0 && "$SCORER_RMSE_BUDGET" != 0.0 ]]; then
    POLICY_TAG="${POLICY_TAG}_rmse${SCORER_RMSE_BUDGET}_${SCORER_RMSE_BUDGET_MODE}"
  fi
fi
MODEL_NAME="${MODEL_NAME:-self_forcing_v9_final_${POLICY_TAG}_m${TARGET_DRAFT_STEPS}_standard}"

EVAL_KIND=standard
source "$PACKAGE_DIR/_run_vbench_eval.sh"

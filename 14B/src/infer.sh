#!/usr/bin/env bash
# Single-prompt inference from a self-contained final v9 draft checkpoint.
set -euo pipefail

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$PACKAGE_DIR/../.." && pwd)"
CONFIG="${CONFIG:-$ROOT/14B/configs/draft.yaml}"
FINAL_CHECKPOINT="${FINAL_CHECKPOINT:-$ROOT/my/checkpoints/self-forcing-v9-final/self_forcing_v9_30_final.pt}"
PROMPT_INDEX="${PROMPT_INDEX:-0}"
SEED="${SEED:-${BASE_SEED:-0}}"
# Positive integer: one full-target chunk followed by this many draft chunks.
# Special value "all": only the first chunk is fully target-generated; all
# later chunks use draft (while TARGET_DRAFT_STEPS can still make them hybrid).
DRAFT_CHUNKS_AFTER_TARGET="${DRAFT_CHUNKS_AFTER_TARGET:-1}"
# M>0 replaces the first M draft-schedule forwards in every draft proposal
# with target; M<0 replaces the final abs(M); 0 is the original pure draft.
TARGET_DRAFT_STEPS="${TARGET_DRAFT_STEPS:-0}"
# Empty: original fixed-K acceptance. Set a trained v9 discrepancy-head path
# to accept each candidate by the worst score among its three latent frames.
SCORER_CHECKPOINT="${SCORER_CHECKPOINT:-}"
SCORER_THRESHOLD="${SCORER_THRESHOLD:-}"  # Empty uses the threshold stored in the head checkpoint.
# Which of the four CDF-normalized heads decide acceptance? all keeps the
# original 4-head mean; rmse is an alias for reconstruction, not raw RMSE.
SCORER_BRANCHES="${SCORER_BRANCHES:-all}"
# 误差累计终止：已接受块的预测相对 RMSE 加总达到预算后，下一块强制 Target。0 关闭。
SCORER_RMSE_BUDGET="${SCORER_RMSE_BUDGET:-1.6}"
SCORER_RMSE_BUDGET_MODE="${SCORER_RMSE_BUDGET_MODE:-next_target}"
# 早停：第 2、3 块都拒绝且 s3 < s2 时，后面的块直接 Target。0 关闭。
EARLY_STOP="${EARLY_STOP:-0}"
[[ "$EARLY_STOP" == 0 || "$EARLY_STOP" == 1 ]] || { echo "EARLY_STOP 必须为 0 或 1" >&2; exit 1; }
POLICY_TAG="k${DRAFT_CHUNKS_AFTER_TARGET}"
if [[ -n "$SCORER_CHECKPOINT" ]]; then
  POLICY_TAG="scorer_$(basename "$SCORER_CHECKPOINT" .pt)_k${DRAFT_CHUNKS_AFTER_TARGET}_th${SCORER_THRESHOLD:-saved}"
  [[ "$SCORER_BRANCHES" == all ]] || POLICY_TAG="${POLICY_TAG}_b${SCORER_BRANCHES//,/-}"
  if [[ "$SCORER_RMSE_BUDGET" != 0 && "$SCORER_RMSE_BUDGET" != 0.0 ]]; then
    POLICY_TAG="${POLICY_TAG}_rmse${SCORER_RMSE_BUDGET}_${SCORER_RMSE_BUDGET_MODE}"
  fi
  [[ "$EARLY_STOP" == 1 ]] && POLICY_TAG="${POLICY_TAG}_es"
fi
OUTPUT="${OUTPUT:-$ROOT/my/output/stage1_eval_simple/custom/noise_aligned/final_prompt_${PROMPT_INDEX}_${POLICY_TAG}_m${TARGET_DRAFT_STEPS}.mp4}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"

export HF_HOME="${HF_HOME:-$ROOT/my/cache/huggingface}"
export PYTHONPATH="$ROOT/vendor/krea:$ROOT:${PYTHONPATH:-}"

[[ -f "$CONFIG" ]] || { echo "缺少 config: $CONFIG" >&2; exit 1; }
[[ -f "$FINAL_CHECKPOINT" ]] || { echo "缺少最终 checkpoint: $FINAL_CHECKPOINT" >&2; exit 1; }
scorer_args=()
if [[ -n "$SCORER_CHECKPOINT" ]]; then
  [[ -f "$SCORER_CHECKPOINT" ]] || { echo "缺少打分头 checkpoint: $SCORER_CHECKPOINT" >&2; exit 1; }
  scorer_args=(--scorer-checkpoint "$SCORER_CHECKPOINT")
  [[ -n "$SCORER_THRESHOLD" ]] && scorer_args+=(--scorer-threshold "$SCORER_THRESHOLD")
  scorer_args+=(--scorer-branches "$SCORER_BRANCHES" \
    --scorer-rmse-budget "$SCORER_RMSE_BUDGET" \
    --scorer-rmse-budget-mode "$SCORER_RMSE_BUDGET_MODE" \
    --early-stop "$EARLY_STOP")
fi
python "$PACKAGE_DIR/infer.py" \
  --config "$CONFIG" --checkpoint "$FINAL_CHECKPOINT" \
  --prompt "${PROMPT:-}" --prompt-index "$PROMPT_INDEX" --seed "$SEED" \
  --draft-chunks-after-target "$DRAFT_CHUNKS_AFTER_TARGET" \
  --target-draft-steps "$TARGET_DRAFT_STEPS" "${scorer_args[@]}" --output "$OUTPUT"

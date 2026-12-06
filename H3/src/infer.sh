#!/usr/bin/env bash
# Independent samples of one prompt, one model per GPU by default.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"
CONFIG="${CONFIG:-$ROOT/H3/configs/draft.yaml}"
CHECKPOINT="${CHECKPOINT:-latest}"
if [[ "$CHECKPOINT" == latest ]]; then
  TRAINING_DIR="${TRAINING_DIR:-$ROOT/my/logs/h3_wan_speculative/draft_sol_fusion_final32_ddp}"
  CHECKPOINT="$(ls -1 "$TRAINING_DIR"/draft_step_*.pt 2>/dev/null | sort | tail -n 1 || true)"
  CHECKPOINT="${CHECKPOINT:-$ROOT/my/checkpoints/h3-wan-speculative/h3_wan_draft_sol_fusion_final.pt}"
fi
MAPPER="${MAPPER:-}"
default_prompts="$ROOT/my/dataset/h3_wan_speculative/prompts.txt"
if [[ ! -f "$default_prompts" ]]; then
  default_prompts="$ROOT/evaluation/causvid_competition/prompts/moviegen_short_prompt_list_128.txt"
fi
PROMPTS_FILE="${PROMPTS_FILE:-$default_prompts}"
PROMPT_INDEX="${PROMPT_INDEX:-0}"
SEED="${SEED:-${BASE_SEED:-0}}"
TARGET_ONLY="${TARGET_ONLY:-0}"
PAIRED_TARGET="${PAIRED_TARGET:-0}"
source "$HERE/_inference_policy.sh"
OUTPUT="${OUTPUT:-$ROOT/my/output/h3_wan_speculative/prompt_${PROMPT_INDEX}_${POLICY_TAG}.mp4}"
configure_h3_workers
NUM_SAMPLES="${NUM_SAMPLES:-$(h3_worker_count)}"
SAMPLE_START="${SAMPLE_START:-0}"

[[ -f "$CONFIG" ]] || { echo "缺少 config: $CONFIG" >&2; exit 1; }
if [[ "$TARGET_ONLY" == 1 && "$PAIRED_TARGET" == 1 ]]; then
  echo "TARGET_ONLY 和 PAIRED_TARGET 只能开一个" >&2
  exit 1
fi
args=(--config "$CONFIG" --prompt "${PROMPT:-}" --prompts-file "$PROMPTS_FILE" --prompt-index "$PROMPT_INDEX" \
  --seed "$SEED" --num-samples "$NUM_SAMPLES" --sample-start "$SAMPLE_START" --output "$OUTPUT")
args+=(--sampling-seed-policy auto)  # Causal models always use chunk_rng_replay_v1.
if [[ "$TARGET_ONLY" == 1 ]]; then
  args+=(--target-only)
elif [[ "$PAIRED_TARGET" == 1 ]]; then
  args+=(--paired-target)
else
  [[ -f "$CHECKPOINT" ]] || { echo "缺少 draft checkpoint: $CHECKPOINT" >&2; exit 1; }
  args+=(--checkpoint "$CHECKPOINT" --max-blocks "$DRAFT_BLOCKS")
  args+=(--scorer-rmse-budget "$SCORER_RMSE_BUDGET" --scorer-rmse-budget-mode "$SCORER_RMSE_BUDGET_MODE")
  # A separate mapper must exactly match the checkpoint's embedded weights.
  [[ -n "$MAPPER" ]] && args+=(--mapper "$MAPPER")
  [[ -n "$SCORER_CHECKPOINT" ]] && args+=(--scorer-checkpoint "$SCORER_CHECKPOINT")
  [[ -n "$SCORER_THRESHOLD" ]] && args+=(--scorer-threshold "$SCORER_THRESHOLD")
fi
launch_h3_workers "$HERE/inference.py" "${OUTPUT%.*}_runtime_logs" "${args[@]}"

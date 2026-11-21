#!/usr/bin/env bash
# Same independent per-GPU samples as 04, using the merged final draft.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"
CONFIG="${CONFIG:-$ROOT/H3/configs/draft.yaml}"
export CHECKPOINT="${FINAL_CHECKPOINT:-$ROOT/my/checkpoints/h3-wan-speculative/h3_wan_draft_sol_fusion_final.pt}"
source "$HERE/_inference_policy.sh"
export DRAFT_BLOCKS SCORER_CHECKPOINT SCORER_THRESHOLD SCORER_RMSE_BUDGET SCORER_RMSE_BUDGET_MODE
export OUTPUT="${OUTPUT:-$ROOT/my/output/h3_wan_speculative/final_prompt_${PROMPT_INDEX:-0}_${POLICY_TAG}.mp4}"
exec bash "$HERE/infer.sh"

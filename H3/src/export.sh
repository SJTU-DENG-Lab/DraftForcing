#!/usr/bin/env bash
# Fold LoRA into one self-contained draft. The sidecar yaml is the inference config.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"
TRAINING_DIR="${TRAINING_DIR:-$ROOT/my/logs/h3_wan_speculative/draft_sol_fusion_final32_ddp}"
if [[ -z "${TRAINING_CHECKPOINT:-}" ]]; then
  TRAINING_CHECKPOINT="$(ls -1 "$TRAINING_DIR"/draft_step_*.pt 2>/dev/null | sort | tail -n 1 || true)"
fi
FINAL_CHECKPOINT="${FINAL_CHECKPOINT:-$ROOT/my/checkpoints/h3-wan-speculative/h3_wan_draft_sol_fusion_final.pt}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
[[ -f "$TRAINING_CHECKPOINT" ]] || { echo "缺少训练 checkpoint: $TRAINING_CHECKPOINT" >&2; exit 1; }
"$PYTHON" "$HERE/export_final_checkpoint.py" --checkpoint "$TRAINING_CHECKPOINT" --output "$FINAL_CHECKPOINT"

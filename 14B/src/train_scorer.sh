#!/usr/bin/env bash
# Train the Anchor Gap scorer on the frozen final Draft.
set -euo pipefail

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$PACKAGE_DIR/../.." && pwd)"
SCRIPT_DIR="$PACKAGE_DIR"
CONFIG="${CONFIG:-$ROOT/14B/configs/scorer.yaml}"
MODEL_CONFIG="${MODEL_CONFIG:-$ROOT/14B/configs/draft.yaml}"
FINAL_CHECKPOINT="${FINAL_CHECKPOINT:-$ROOT/my/checkpoints/self-forcing-v9-final/self_forcing_v9_30_final.pt}"
OUTPUT="${OUTPUT:-$ROOT/my/logs/self_forcing_v9_draft-final/anchor_gap}"
TRAINER="$SCRIPT_DIR/train_v9_discrepancy_head_anchor_gap.py"
RESUME="${RESUME:-}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29562}"

export HF_HOME="${HF_HOME:-$ROOT/my/cache/huggingface}"
export PYTHONPATH="$ROOT/vendor/krea:$ROOT:${PYTHONPATH:-}"
cd "$ROOT"
mkdir -p "$OUTPUT/runtime_logs"
GPU_IDS="${GPU_IDS//,/ }"; read -r -a GPU_LIST <<< "$GPU_IDS"
WORLD_SIZE=${#GPU_LIST[@]}
extra=(); [[ -n "$RESUME" ]] && extra=(--resume "$RESUME")
echo "v4 config: $CONFIG; final Draft: $FINAL_CHECKPOINT; logs: $OUTPUT/runtime_logs"

pids=()
cleanup() {
  local status=$?
  if [[ $status -ne 0 ]]; then
    for pid in "${pids[@]:-}"; do kill "$pid" 2>/dev/null || true; done
  fi
  wait 2>/dev/null || true
  exit "$status"
}
trap cleanup EXIT INT TERM
for rank in "${!GPU_LIST[@]}"; do
  CUDA_VISIBLE_DEVICES="${GPU_LIST[$rank]}" RANK="$rank" WORLD_SIZE="$WORLD_SIZE" LOCAL_RANK=0 \
    MASTER_ADDR="$MASTER_ADDR" MASTER_PORT="$MASTER_PORT" \
    python -u "$TRAINER" \
      --config "$CONFIG" --model-config "$MODEL_CONFIG" --checkpoint "$FINAL_CHECKPOINT" \
      --output "$OUTPUT" "${extra[@]}" \
      > >(tee "$OUTPUT/runtime_logs/rank_${rank}.log") 2>&1 &
  pids+=("$!")
done
status=0; for pid in "${pids[@]}"; do wait "$pid" || status=1; done
trap - EXIT INT TERM
exit "$status"

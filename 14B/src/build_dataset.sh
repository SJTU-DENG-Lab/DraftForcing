#!/usr/bin/env bash
set -euo pipefail

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$PACKAGE_DIR/../.." && pwd)"
CONFIG="${CONFIG:-$ROOT/14B/configs/draft.yaml}"
OUTPUT="${OUTPUT:-$ROOT/my/dataset/self_forcing_v9_draft-final_live_10k}"
RAW_PROMPT_FILE="${RAW_PROMPT_FILE:-$ROOT/my/prompts/vidprom_filtered_extended.txt}"
NUM_PROMPTS="${NUM_PROMPTS:-10000}"
FILTER_TOTAL_PROMPTS="${FILTER_TOTAL_PROMPTS:-$NUM_PROMPTS}"
FILTER_SEED="${FILTER_SEED:-20250812}"
# This is only needed once when migrating a dataset created by the old script
# that has no $OUTPUT/prompts.txt yet.  The new script then stores the list in
# the dataset directory permanently.  Override it if the old list was custom.
LEGACY_PROMPTS="${LEGACY_PROMPTS:-$ROOT/my/prompts/vidprom_motion_balanced_${FILTER_TOTAL_PROMPTS}.txt}"
PROMPTS="$OUTPUT/prompts.txt"
GPU_IDS="${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-}}"
if [[ -n "$GPU_IDS" ]]; then
  read -r -a GPU_LIST <<< "${GPU_IDS//,/ }"
  NPROC_PER_NODE="${NPROC_PER_NODE:-${#GPU_LIST[@]}}"
  [[ "$NPROC_PER_NODE" -le "${#GPU_LIST[@]}" ]] || {
    echo "NPROC_PER_NODE cannot exceed the number of selected GPUs." >&2
    exit 2
  }
else
  NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
  GPU_LIST=()
  for ((rank=0; rank<NPROC_PER_NODE; rank++)); do GPU_LIST+=("$rank"); done
fi
[[ "$NPROC_PER_NODE" -gt 0 ]] || { echo "Select at least one GPU." >&2; exit 2; }

export HF_HOME="${HF_HOME:-$ROOT/my/cache/huggingface}"
export PYTHONPATH="$ROOT/vendor/krea:$ROOT:${PYTHONPATH:-}"

[[ "$FILTER_TOTAL_PROMPTS" -gt 0 ]] || { echo "FILTER_TOTAL_PROMPTS must be positive" >&2; exit 2; }
[[ "$FILTER_TOTAL_PROMPTS" -eq "$NUM_PROMPTS" ]] || {
  echo "FILTER_TOTAL_PROMPTS must equal NUM_PROMPTS; the dataset list has one fixed target size" >&2; exit 2;
}
[[ -f "$RAW_PROMPT_FILE" ]] || { echo "Missing raw prompt file: $RAW_PROMPT_FILE" >&2; exit 2; }
python "$PACKAGE_DIR/prepare_dataset_prompts.py" \
  --dataset-output "$OUTPUT" --raw-prompts "$RAW_PROMPT_FILE" \
  --total "$NUM_PROMPTS" --seed "$FILTER_SEED" \
  --filter-script "$ROOT/shared/filter_motion_prompts.py" \
  --legacy-prompts "$LEGACY_PROMPTS"
ACTUAL_PROMPTS="$(awk 'END {print NR}' "$PROMPTS")"
[[ "$ACTUAL_PROMPTS" -eq "$NUM_PROMPTS" ]] || {
  echo "Prompt preparation produced $ACTUAL_PROMPTS prompts, expected $NUM_PROMPTS" >&2; exit 2;
}
echo "[v9-draft] immutable dataset prompts: $PROMPTS ($ACTUAL_PROMPTS); seed=$FILTER_SEED"

pids=()
for ((rank=0; rank<NPROC_PER_NODE; rank++)); do
  CUDA_VISIBLE_DEVICES="${GPU_LIST[$rank]}" python "$PACKAGE_DIR/build_dataset.py" \
    --config "$CONFIG" --output "$OUTPUT" --prompts-file "$PROMPTS" \
    --num-prompts "$ACTUAL_PROMPTS" --rank "$rank" --world-size "$NPROC_PER_NODE" &
  pids+=("$!")
done
for pid in "${pids[@]}"; do
  wait "$pid"
done

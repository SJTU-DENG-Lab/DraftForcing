#!/usr/bin/env bash
# Export any completed v9 full or LoRA training checkpoint once. The exporter
# reads the checkpoint's own config to recover its exact raw/pruned topology;
# it is not tied to a particular retained-layer count. The final checkpoint
# and its same-stem .yaml inference config are self-contained.
set -euo pipefail

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$PACKAGE_DIR/../.." && pwd)"
: "${TRAINING_CHECKPOINT:?Set TRAINING_CHECKPOINT to the draft training checkpoint}"
FINAL_CHECKPOINT="${FINAL_CHECKPOINT:-$ROOT/my/checkpoints/self-forcing-v9-final/self_forcing_v9_30_final.pt}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

export HF_HOME="${HF_HOME:-$ROOT/my/cache/huggingface}"
export PYTHONPATH="$ROOT/vendor/krea:$ROOT:${PYTHONPATH:-}"

[[ -f "$TRAINING_CHECKPOINT" ]] || { echo "找不到最终训练 checkpoint: $TRAINING_CHECKPOINT" >&2; exit 1; }
python "$PACKAGE_DIR/export_final_checkpoint.py" \
  --checkpoint "$TRAINING_CHECKPOINT" \
  --output "$FINAL_CHECKPOINT"

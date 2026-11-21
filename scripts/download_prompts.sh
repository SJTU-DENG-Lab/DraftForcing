#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MY_DIR="$ROOT/my"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export HF_HOME="$MY_DIR/cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$MY_DIR/cache/huggingface/hub"

mkdir -p "$MY_DIR/prompts" "$HF_HOME"

if ! command -v hf >/dev/null 2>&1 && ! command -v huggingface-cli >/dev/null 2>&1; then
  echo "Hugging Face CLI is required. Install requirements.txt in the active environment." >&2
  exit 1
fi

if command -v hf >/dev/null 2>&1; then
  hf download gdhe17/Self-Forcing vidprom_filtered_extended.txt --local-dir "$MY_DIR/prompts"
else
  huggingface-cli download gdhe17/Self-Forcing vidprom_filtered_extended.txt --local-dir "$MY_DIR/prompts"
fi

echo "VidProm prompts saved to my/prompts/vidprom_filtered_extended.txt"

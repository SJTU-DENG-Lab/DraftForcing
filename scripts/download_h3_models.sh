#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Download all models required by the three modes
#
# Sources:
#   1. MiniMax-H3:
#      ModelScope: MiniMax/MiniMax-H3
#
#      Download only:
#        FL2VA       (transformer, text encoder, tokenizer and video VAE weights)
#        audio_vae   (root-level audio VAE used by the audio modes)
#
#   2. RAVEN Streaming LoRA:
#      Hugging Face:
#      mvp-lab/MiniMax-H3-RAVEN-Streaming-LoRA
#      Approximately 5.06 GB
#
# Features:
#   - ModelScope for MiniMax-H3
#   - HF mirror for RAVEN LoRA
#   - Reuses existing downloaded files
#   - Preserves original directory layout
#   - Validates downloaded model shards
#
# Usage:
#   bash scripts/00_download_models.sh
#
# Optional:
#   HF_ENDPOINT=https://huggingface.co \
#     bash scripts/00_download_models.sh
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="${MODELS_DIR:-$SCRIPT_DIR/../my/models/h3}"
PYTHON="${PYTHON:-$(command -v python3)}"

# ======================== Configuration ========================

MS_MODEL="MiniMax/MiniMax-H3"
HF_LORA_MODEL="mvp-lab/MiniMax-H3-RAVEN-Streaming-LoRA"

H3_DIR="$MODELS_DIR/MiniMax-H3"
LORA_DIR="$MODELS_DIR/mvp-lab/MiniMax-H3-RAVEN-Streaming-LoRA"

export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"

mkdir -p "$H3_DIR" "$LORA_DIR"

# ======================== Dependencies ========================

echo "== Checking download tools =="

# ModelScope CLI
if ! command -v modelscope >/dev/null 2>&1; then
    echo "ModelScope CLI is required. Install requirements.txt in the active environment." >&2
    exit 1
fi

# Hugging Face CLI
if command -v hf >/dev/null 2>&1; then
    HF=(hf download)
elif command -v huggingface-cli >/dev/null 2>&1; then
    HF=(huggingface-cli download)
else
    echo "Hugging Face CLI is required. Install requirements.txt in the active environment." >&2
    exit 1
fi

# ======================== MiniMax-H3 ========================

echo ""
echo "============================================================"
echo "Downloading MiniMax-H3 from ModelScope"
echo "Repository: $MS_MODEL"
echo "Destination: $H3_DIR"
echo "============================================================"

modelscope download \
    --model "$MS_MODEL" \
    --include "FL2VA/transformer/model-*.safetensors" "FL2VA/transformer/model.safetensors.index.json" \
      "FL2VA/text_encoder/config.json" "FL2VA/text_encoder/model-*.safetensors" \
      "FL2VA/text_encoder/model.safetensors.index.json" \
      "FL2VA/tokenizer/tokenizer.json" "FL2VA/tokenizer/tokenizer_config.json" \
      "FL2VA/tokenizer/merges.txt" "FL2VA/tokenizer/vocab.json" \
      "FL2VA/video_vae/source/model.safetensors" "audio_vae/diffusion_pytorch_model.safetensors" \
    --local_dir "$H3_DIR"

echo "MiniMax-H3 download completed."

# ======================== RAVEN LoRA ========================

echo ""
echo "============================================================"
echo "Downloading RAVEN Streaming LoRA from Hugging Face"
echo "Repository: $HF_LORA_MODEL"
echo "Endpoint: $HF_ENDPOINT"
echo "Destination: $LORA_DIR"
echo "============================================================"

"${HF[@]}" "$HF_LORA_MODEL" minimax_h3_raven_streaming_lora_4nfe_preview.safetensors \
    --local-dir "$LORA_DIR"

echo "RAVEN Streaming LoRA download completed."

# ======================== Verification ========================

echo ""
echo "============================================================"
echo "Verifying downloaded models"
echo "============================================================"

# Verify both sharded models from their official indexes.
"$PYTHON" - "$H3_DIR" <<'EOF'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
for name in ("transformer", "text_encoder"):
    folder = root / "FL2VA" / name
    index_path = folder / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    shards = sorted(set(index["weight_map"].values()))
    incomplete = [shard for shard in shards
                  if not (folder / shard).is_file() or not (folder / shard).stat().st_size]
    if not shards or incomplete:
        raise SystemExit(f"ERROR: invalid or incomplete {name} shards: {incomplete}")
    print(f"{name}: {len(shards)} shards present")

for name in ("FL2VA/text_encoder/config.json", "FL2VA/tokenizer/tokenizer_config.json",
             "FL2VA/tokenizer/tokenizer.json", "FL2VA/tokenizer/merges.txt", "FL2VA/tokenizer/vocab.json",
             "FL2VA/video_vae/source/model.safetensors",
             "audio_vae/diffusion_pytorch_model.safetensors"):
    path = root / name
    if not path.is_file() or not path.stat().st_size:
        raise SystemExit(f"ERROR: missing or empty model asset: {path}")
EOF

# Verify RAVEN LoRA
"$PYTHON" - "$LORA_DIR" <<'EOF'
import sys
from pathlib import Path

root = Path(sys.argv[1])

lora_path = (
    root /
    "minimax_h3_raven_streaming_lora_4nfe_preview.safetensors"
)

if not lora_path.is_file():
    raise SystemExit(
        f"ERROR: RAVEN LoRA missing: {lora_path}"
    )

if lora_path.stat().st_size == 0:
    raise SystemExit(
        f"ERROR: RAVEN LoRA is empty: {lora_path}"
    )

size_gb = lora_path.stat().st_size / (1024 ** 3)

print(f"RAVEN LoRA present: {size_gb:.2f} GiB")
EOF

echo ""
echo "============================================================"
echo "All models downloaded and verified."
echo "Model directory: $MODELS_DIR"
echo "============================================================"

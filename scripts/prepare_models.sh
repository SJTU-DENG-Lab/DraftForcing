#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pipeline="$1"
models="$ROOT/my/models"
checkpoints="$ROOT/my/checkpoints"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export HF_HOME="${HF_HOME:-$ROOT/my/cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export TORCH_HOME="${TORCH_HOME:-$models/lpips}"

bash "$ROOT/scripts/check_krea_runtime.sh"
mkdir -p "$models" "$checkpoints" "$HF_HOME" "$TORCH_HOME"

if ! command -v hf >/dev/null 2>&1 && ! command -v huggingface-cli >/dev/null 2>&1; then
  echo "Hugging Face CLI is required. Install requirements.txt in the active environment." >&2
  exit 1
fi
if command -v hf >/dev/null 2>&1; then
  hf_download=(hf download)
else
  hf_download=(huggingface-cli download)
fi

download() {
  local attempt
  for ((attempt=1; attempt<=${MAX_RETRIES:-20}; attempt++)); do
    "${hf_download[@]}" "$@" && return 0
    if (( attempt < ${MAX_RETRIES:-20} )); then
      sleep "${RETRY_INTERVAL:-10}"
    fi
  done
  echo "Download failed: $1" >&2
  return 1
}

wan_draft="$models/Wan2.1-T2V-1.3B"
download Wan-AI/Wan2.1-T2V-1.3B --local-dir "$wan_draft" --include \
  config.json 'diffusion_pytorch_model*.safetensors*' Wan2.1_VAE.pth \
  'models_t5_umt5-xxl-enc-bf16.*' 'google/umt5-xxl/*'
draft="$checkpoints/self-forcing/checkpoints/self_forcing_dmd.pt"
if [[ ! -s "$draft" ]]; then
  download gdhe17/Self-Forcing checkpoints/self_forcing_dmd.pt \
    --local-dir "$checkpoints/self-forcing"
fi
required=("$wan_draft/config.json" "$wan_draft/Wan2.1_VAE.pth"
  "$wan_draft/google/umt5-xxl/tokenizer_config.json" "$wan_draft/google/umt5-xxl/spiece.model" "$draft")
if [[ "$pipeline" == 14B ]]; then
  wan_target="$models/Wan2.1-T2V-14B"
  # The Krea wrapper initializes the backbone from Wan, then applies the Krea checkpoint.
  download Wan-AI/Wan2.1-T2V-14B --local-dir "$wan_target" --include \
    config.json 'diffusion_pytorch_model*.safetensors*'
  target="$checkpoints/krea-realtime-video/krea-realtime-video-14b.safetensors"
  if [[ ! -s "$target" ]]; then
    download krea/krea-realtime-video krea-realtime-video-14b.safetensors \
      --local-dir "$(dirname "$target")"
  fi
  required+=("$wan_target/config.json" "$target")
else
  MODELS_DIR="${H3_MODELS_DIR:-$models/h3}" bash "$ROOT/scripts/download_h3_models.sh"
fi
for path in "${required[@]}"; do
  [[ -s "$path" ]] || { echo "Missing model file: $path" >&2; exit 1; }
done
if [[ ! -s "$wan_draft/models_t5_umt5-xxl-enc-bf16.pth" &&
      ! -s "$wan_draft/models_t5_umt5-xxl-enc-bf16.safetensors" ]]; then
  echo "Missing UMT5 encoder: $wan_draft" >&2
  exit 1
fi

if [[ "${2:-}" == --skip-lpips ]]; then
  exit 0
fi
vgg="$TORCH_HOME/hub/checkpoints/vgg16-397923af.pth"
if [[ ! -s "$vgg" ]]; then
  python -c 'import lpips; lpips.LPIPS(net="vgg").eval()'
fi
[[ -s "$vgg" ]] || { echo "Missing LPIPS VGG-16 weights: $vgg" >&2; exit 1; }

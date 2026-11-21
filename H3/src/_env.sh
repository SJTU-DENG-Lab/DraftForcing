# Shared paths for every H3 + Wan launch. Source this file; do not execute it.
# Prefer the active conda/venv interpreter. An inherited PYTHON is ignored: it
# often still points at base after a broken activate that only changed the prompt.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

_h3_python_ok() {
  local candidate="$1"
  [[ -x "$candidate" ]] || return 1
  # Probe light deps only. Do not import torch/lpips here: both can hang for
  # minutes during shell setup on this host (CUDA allocator / hub locks).
  "$candidate" -c 'import wandb, dotenv' 2>/dev/null
}

_h3_pick_python() {
  local candidate
  for candidate in \
      "${CONDA_PREFIX:+$CONDA_PREFIX/bin/python}" \
      "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}" \
      "$(command -v python 2>/dev/null || true)" \
      "$(command -v python3 2>/dev/null || true)"; do
    [[ -n "$candidate" ]] || continue
    if _h3_python_ok "$candidate"; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
}

# Last-resort interpreter when the prompt says video-spec but CONDA_PREFIX is still base.
VIDEO_SPEC_PYTHON="${VIDEO_SPEC_PYTHON:-}"
if ! PYTHON="$(_h3_pick_python)"; then
  if _h3_python_ok "$VIDEO_SPEC_PYTHON"; then
    echo "警告: 当前 activate 不可用 (CONDA_DEFAULT_ENV=${CONDA_DEFAULT_ENV-<unset>}, CONDA_PREFIX=${CONDA_PREFIX-<unset>}); 回退到 VIDEO_SPEC_PYTHON。" >&2
    PYTHON="$VIDEO_SPEC_PYTHON"
  else
    echo "当前 shell 没有可用的训练解释器（需要能 import torch/wandb，且 CUDA 可用）。" >&2
    echo "CONDA_DEFAULT_ENV=${CONDA_DEFAULT_ENV-<unset>}  CONDA_PREFIX=${CONDA_PREFIX-<unset>}" >&2
    echo "which python: $(command -v python 2>/dev/null || echo '<none>')" >&2
    echo "请先 conda activate video-spec，或设置 VIDEO_SPEC_PYTHON=/path/to/python" >&2
    exit 1
  fi
fi
export PYTHON
# Force workers onto this interpreter even when the parent activate is broken.
export CONDA_PREFIX="$(cd "$(dirname "$PYTHON")/.." && pwd)"
export CONDA_DEFAULT_ENV="$(basename "$CONDA_PREFIX")"
export PATH="$(dirname "$PYTHON"):$PATH"
printf 'conda env: %s\n' "$CONDA_DEFAULT_ENV"
printf 'PYTHON=%s\n' "$PYTHON"
"$PYTHON" -c 'import sys, wandb, dotenv; print(f"python {sys.version.split()[0]}; wandb/dotenv ok")'

export HF_HOME="${HF_HOME:-$ROOT/my/cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_DISABLE_XET=1
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export TORCH_HOME="${TORCH_HOME:-$ROOT/my/models/lpips}"
export PYTHONPATH="$HERE:$ROOT/14B/src:$ROOT/vendor/krea:$ROOT:${PYTHONPATH:-}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export NCCL_ALGO="${NCCL_ALGO:-^NVLS}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PAD_HQ="${PAD_HQ:-1}"
export PAD_DURATION="${PAD_DURATION:-1}"
export OFFLOAD_T5_CACHE="${OFFLOAD_T5_CACHE:-true}"
export OFFLOAD_VAE_CACHE="${OFFLOAD_VAE_CACHE:-true}"
export PIP_MIRROR="${PIP_MIRROR:-https://pypi.org/simple}"

if [[ -e "$ROOT/wan_models" && ! -L "$ROOT/wan_models" ]]; then
  echo "$ROOT/wan_models 是真实目录，拒绝替换成 my/models 的符号链接。" >&2
  exit 1
fi
ln -sfn "$ROOT/my/models" "$ROOT/wan_models"

# This image resolves localhost to 224.0.0.1 and refuses TCP to 127.0.0.1.
# c10d only completes on the NIC address (bond1 / NCCL_SOCKET_IFNAME).
# Libuv's TCPStore also binds IPv6, which those clients never reach.
export USE_LIBUV="${USE_LIBUV:-0}"
export TORCH_DISABLE_SHARE_RDZV_TCP_STORE="${TORCH_DISABLE_SHARE_RDZV_TCP_STORE:-1}"
# Dual-backend process groups still open a Gloo mesh. Leave it on the same
# NIC as c10d; otherwise it accepts TCP on every address and those pairs reset.
_h3_gloo_iface="${NCCL_SOCKET_IFNAME:-bond1}"
_h3_gloo_iface="${_h3_gloo_iface%%,*}"
if [[ -z "${GLOO_SOCKET_IFNAME:-}" && "$_h3_gloo_iface" != ^* ]] && ip -4 -o addr show "$_h3_gloo_iface" >/dev/null 2>&1; then
  export GLOO_SOCKET_IFNAME="$_h3_gloo_iface"
fi
unset _h3_gloo_iface

resolve_master_addr() {
  local given="${MASTER_ADDR:-}"
  case "$given" in
    ""|localhost|localhost.localdomain|127.0.0.1) ;;
    *) echo "$given"; return ;;
  esac
  local iface="${NCCL_SOCKET_IFNAME:-bond1}"
  iface="${iface%%,*}"
  if [[ "$iface" != ^* ]]; then
    local addr
    addr="$(ip -4 -o addr show "$iface" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -1)"
    if [[ -n "$addr" ]]; then
      echo "$addr"
      return
    fi
  fi
  hostname -I | awk '{print $1}'
}

launch_ddp() {
  local script="$1"
  shift
  local config="${CONFIG:?CONFIG is required}"
  local output="${OUTPUT:?OUTPUT is required}"
  "$PYTHON" "$HERE/launch_workers.py" --mode ddp \
    --gpu-ids "${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}" \
    --master-addr "$(resolve_master_addr)" --log-dir "$output/runtime_logs" \
    "$script" --config "$config" --output "$output" "$@"
}

# Each worker is a separate official Raven/FSDP/Ulysses world. Data indices
# are split between workers, never between ranks that share one H3 cache.
configure_h3_workers() {
  GPU_IDS="${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
  H3_GPUS_PER_WORKER="${H3_GPUS_PER_WORKER:-1}"
  export H3_UP_SIZE="${H3_UP_SIZE:-1}"
  export H3_SHARD_SIZE="${H3_SHARD_SIZE:-$H3_GPUS_PER_WORKER}"
  export H3_MEMORY_CHECK="${H3_MEMORY_CHECK:-1}"
}

h3_worker_count() {
  configure_h3_workers
  "$PYTHON" -c 'import sys; from launch_workers import gpu_groups; print(len(gpu_groups(sys.argv[1], int(sys.argv[2]))))' \
    "$GPU_IDS" "$H3_GPUS_PER_WORKER"
}

launch_h3_workers() {
  local script="$1" logs="$2"
  shift 2
  configure_h3_workers
  "$PYTHON" "$HERE/launch_workers.py" --mode h3 \
    --gpu-ids "${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}" \
    --gpus-per-worker "$H3_GPUS_PER_WORKER" \
    --master-addr "$(resolve_master_addr)" --log-dir "$logs" "$script" "$@"
}

launch_wan_workers() {
  local script="$1" logs="$2"
  shift 2
  "$PYTHON" "$HERE/launch_workers.py" --mode wan \
    --gpu-ids "${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}" \
    --log-dir "$logs" "$script" "$@"
}

launch_torchrun() {
  local script="$1"
  shift
  local nproc="${NPROC_PER_NODE:-1}"
  [[ "$nproc" =~ ^[1-9][0-9]*$ ]] || { echo "NPROC_PER_NODE 必须为正整数" >&2; return 1; }
  local visible="${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-}}"
  if [[ -n "$visible" ]]; then
    local -a selected_gpus
    read -r -a selected_gpus <<< "${visible//,/ }"
    "$PYTHON" -c 'import sys; from launch_workers import gpu_groups; gpu_groups(sys.argv[1], 1)' "$visible"
    [[ "$nproc" -le "${#selected_gpus[@]}" ]] || { echo "NPROC_PER_NODE=$nproc 超过可见 GPU 数 ${#selected_gpus[@]}" >&2; return 1; }
    visible="$(IFS=,; echo "${selected_gpus[*]}")"
  fi
  local master_addr
  master_addr="$(resolve_master_addr)"
  local rdzv_file
  rdzv_file="$(mktemp /tmp/h3_wan_rdzv.XXXXXX)"
  rm -f "$rdzv_file"
  local status=0
  local -a command=("$PYTHON" -m torch.distributed.run)
  [[ -n "$visible" ]] && command=(env "CUDA_VISIBLE_DEVICES=$visible" "${command[@]}")
  "${command[@]}" \
    --nnodes=1 --nproc_per_node="$nproc" --local-addr="$master_addr" \
    --rdzv-backend=c10d --rdzv-endpoint="$rdzv_file" \
    --rdzv-conf=store_type=file \
    "$script" "$@" || status=$?
  rm -f "$rdzv_file"
  return "$status"
}

#!/usr/bin/env bash
set -euo pipefail

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$PACKAGE_DIR/../.." && pwd)"

CONFIG="${CONFIG:-$ROOT/14B/configs/draft.yaml}"

OUTPUT="${OUTPUT:-$ROOT/my/logs/self_forcing_v9_draft-final_30_lora_final32}"

LOG_DIR="${LOG_DIR:-$OUTPUT/runtime_logs}"

GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
GPU_IDS="${GPU_IDS//,/ }"
read -r -a GPU_LIST <<< "$GPU_IDS"

WORLD_SIZE=${#GPU_LIST[@]}

MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29542}"

# ``${RESUME-...}`` deliberately distinguishes an unset variable (retain this
# historical default) from ``RESUME=''`` (start fresh).  The pruned-20 launch
# script uses the latter so it never accidentally resumes a 30-layer adapter.
RESUME="${RESUME:-}"

export HF_HOME="${HF_HOME:-$ROOT/my/cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$ROOT/my/models/lpips}"
export PYTHONPATH="$ROOT/vendor/krea:$ROOT:${PYTHONPATH:-}"

python -m py_compile "$PACKAGE_DIR/train.py"

mkdir -p "$LOG_DIR"

# 自动处理 resume：
# 1. RESUME 为空：从头训练，不传 --resume
# 2. RESUME 非空且文件存在：恢复训练
# 3. RESUME 非空但文件不存在：报错退出
extra=()

if [[ -n "$RESUME" ]]; then
  if [[ ! -f "$RESUME" ]]; then
    echo "找不到 RESUME checkpoint: $RESUME" >&2
    exit 1
  fi

  extra=(--resume "$RESUME")
  printf 'resume checkpoint: %s\n' "$RESUME"
else
  printf 'RESUME is empty, training from scratch.\n'
fi

pids=()

cleanup() {
  local status=$?

  if [[ $status -ne 0 ]]; then
    for pid in "${pids[@]:-}"; do
      kill "$pid" 2>/dev/null || true
    done
  fi

  wait 2>/dev/null || true
  exit "$status"
}

trap cleanup EXIT INT TERM

for rank in "${!GPU_LIST[@]}"; do
  rank_log="$LOG_DIR/rank_${rank}.log"

  printf 'rank %s (GPU %s) log: %s\n' \
    "$rank" "${GPU_LIST[$rank]}" "$rank_log"

  CUDA_VISIBLE_DEVICES="${GPU_LIST[$rank]}" \
    RANK="$rank" \
    WORLD_SIZE="$WORLD_SIZE" \
    LOCAL_RANK=0 \
    MASTER_ADDR="$MASTER_ADDR" \
    MASTER_PORT="$MASTER_PORT" \
    python -u "$PACKAGE_DIR/train.py" \
      --config "$CONFIG" \
      --output "$OUTPUT" \
      "${extra[@]}" \
      > >(tee "$rank_log") 2>&1 &

  pids+=("$!")
done

status=0

for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done

trap - EXIT INT TERM

if [[ "$status" -ne 0 ]]; then
  printf 'Training failed. Last 120 lines from each rank log follow.\n' >&2

  for rank in "${!GPU_LIST[@]}"; do
    rank_log="$LOG_DIR/rank_${rank}.log"

    printf '\n===== rank %s: %s =====\n' \
      "$rank" "$rank_log" >&2

    tail -n 120 "$rank_log" >&2 || true
  done

  exit "$status"
fi


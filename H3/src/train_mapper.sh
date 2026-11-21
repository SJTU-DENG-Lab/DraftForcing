#!/usr/bin/env bash
# Released Sol structure/objectives, native DDP with one mapper per GPU.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"
CONFIG="${CONFIG:-$ROOT/H3/configs/mapper.yaml}"
OUTPUT="${OUTPUT:-$ROOT/my/logs/h3_wan_speculative/mapper_sol_v2}"
GPU_IDS="${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
RESUME="${RESUME:-latest}"
STAGE="${STAGE:-both}"
mkdir -p "$OUTPUT"
args=(--stage "$STAGE" --max-updates "${MAX_UPDATES:-0}")
[[ -z "${ACCUMULATION:-}" ]] || args+=(--accumulation "$ACCUMULATION")
if [[ -n "${INITIALIZE_FROM:-}" ]]; then
  [[ "$RESUME" == latest || "$RESUME" == scratch || "$RESUME" == none ]] || { echo "INITIALIZE_FROM 与 RESUME 不能同时使用" >&2; exit 1; }
  args+=(--initialize-from "$INITIALIZE_FROM")
elif [[ "$RESUME" == latest ]]; then
  latest="$(ls -1 "$OUTPUT"/mapper_step_*.pt 2>/dev/null | sort | tail -n 1 || true)"
  [[ -z "$latest" ]] || args+=(--resume "$latest")
elif [[ "$RESUME" != scratch && "$RESUME" != none ]]; then
  [[ -f "$RESUME" ]] || { echo "找不到 RESUME=$RESUME" >&2; exit 1; }
  args+=(--resume "$RESUME")
fi
printf 'Sol mapper: stage=%s GPUs=%s OUTPUT=%s\n' "$STAGE" "$GPU_IDS" "$OUTPUT"
export GPU_IDS
if [[ "${PREPARE_MODES:-1}" == 1 ]]; then
  if "$PYTHON" "$HERE/prepare_mapper_modes.py" --config "$CONFIG" --check-ready; then
    echo "Posterior-mode labels and native decoder gradient check are ready."
  else
    launch_wan_workers "$HERE/prepare_mapper_modes.py" "$OUTPUT/mode_cache_logs" --config "$CONFIG"
  fi
fi
launch_ddp "$HERE/train_mapper_sol.py" "${args[@]}"

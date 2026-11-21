#!/usr/bin/env bash
# Paired trajectories. Each saved sample contains the re-encoded H3 latent and the
# Wan encoding. Re-running first finishes H3 files that do not yet have Wan, then
# continues with new prompts. To repair an older full-clip dataset, use 01_repair_dataset.sh.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"

# ===== 多卡生成：直接在这里修改 =====
GPU_IDS="${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"  # 使用哪些 GPU。
H3_GPUS_PER_WORKER="${H3_GPUS_PER_WORKER:-1}"  # 默认每卡一份独立模型；协作组需要显式指定。
export H3_UP_SIZE="${H3_UP_SIZE:-1}"  # 默认单卡不做序列并行。
export H3_SHARD_SIZE="${H3_SHARD_SIZE:-$H3_GPUS_PER_WORKER}"  # 权重分片卡数，默认跟随组内卡数，通常不用改。
export H3_MEMORY_CHECK="${H3_MEMORY_CHECK:-1}"  # 启动前估算主机/作业内存，明显放不下就立即停止；0=跳过。
# 独立生成组数 = GPU 总数 / H3_GPUS_PER_WORKER；更多组需要更多 CPU offload 内存。

CONFIG="${CONFIG:-$ROOT/H3/configs/model.yaml}"
OUTPUT="${OUTPUT:-$ROOT/my/dataset/h3_wan_speculative}"
RAW_PROMPT_FILE="${RAW_PROMPT_FILE:-$ROOT/my/prompts/vidprom_filtered_extended.txt}"
NUM_PROMPTS="${NUM_PROMPTS:-5000}"
FILTER_TOTAL_PROMPTS="${FILTER_TOTAL_PROMPTS:-$NUM_PROMPTS}"
FILTER_SEED="${FILTER_SEED:-20250812}"
LEGACY_PROMPTS="${LEGACY_PROMPTS:-$ROOT/my/prompts/vidprom_motion_balanced_${FILTER_TOTAL_PROMPTS}.txt}"
PROMPTS="$OUTPUT/prompts.txt"
BASE_SEED="${BASE_SEED:-0}"
OVERWRITE="${OVERWRITE:-0}"
extra=()
[[ "$OVERWRITE" == 1 ]] && extra+=(--overwrite)
[[ -n "${SAVE_VIDEO_EVERY:-}" ]] && extra+=(--save-video-every "$SAVE_VIDEO_EVERY")

[[ -f "$RAW_PROMPT_FILE" ]] || { echo "缺少提示词: $RAW_PROMPT_FILE。先运行 scripts/download_prompts.sh" >&2; exit 1; }
"$PYTHON" "$ROOT/14B/src/prepare_dataset_prompts.py" \
  --dataset-output "$OUTPUT" --raw-prompts "$RAW_PROMPT_FILE" \
  --total "$NUM_PROMPTS" --seed "$FILTER_SEED" \
  --filter-script "$ROOT/shared/filter_motion_prompts.py" \
  --legacy-prompts "$LEGACY_PROMPTS"
ACTUAL="$(awk 'END {print NR}' "$PROMPTS")"
[[ "$ACTUAL" == "$NUM_PROMPTS" ]] || { echo "提示词数量是 $ACTUAL，期望 $NUM_PROMPTS" >&2; exit 1; }

echo "[pair] GPU_IDS=$GPU_IDS, GPUs per worker=$H3_GPUS_PER_WORKER"
echo "[pair] incomplete H3 samples are finished before new prompts; each new save includes Wan"
launch_h3_workers "$HERE/build_dataset.py" "$OUTPUT/runtime_logs/pair" \
  --config "$CONFIG" --output "$OUTPUT" --prompts-file "$PROMPTS" \
  --num-prompts "$ACTUAL" --base-seed "$BASE_SEED" --stage pair "${extra[@]}"

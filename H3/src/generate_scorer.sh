#!/usr/bin/env bash
# Generate the MovieGen candidates with the trained Anchor Gap scorer.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
CONFIG="${CONFIG:-$ROOT/H3/configs/draft.yaml}"
# 必须和打分头训练时的 Draft 是同一个检查点，推理会校验身份。
CHECKPOINT="${CHECKPOINT:-$ROOT/my/logs/h3_wan_speculative/draft_sol_fusion_final32_ddp/draft_step_0008499.pt}"
# Use the exact frozen weights embedded in Draft, not a later 02 checkpoint.
MAPPER="${MAPPER:-}"
GPU_IDS="${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
VBENCH_GPU_IDS="${VBENCH_GPU_IDS:-${GPU_ID:-$GPU_IDS}}"
BASE_SEED="${BASE_SEED:-0}"
NUM_SAMPLES="${NUM_SAMPLES:-1}"
SAVE_OPENING_TARGET="${SAVE_OPENING_TARGET:-1}"
if [[ "${SMOKE:-0}" == 1 ]]; then NUM_PROMPTS="${NUM_PROMPTS:-1}"; fi

# 打分头目录。SCORER_CHECKPOINT=latest 时取该目录里 step 最大的 scorer_step_*.pt。
SCORER_DIR="${SCORER_DIR:-$ROOT/my/logs/h3_wan_speculative/scorer_sol_fusion_anchor_gap_budget16_batch8}"
SCORER_CHECKPOINT="${SCORER_CHECKPOINT:-latest}"
if [[ "$SCORER_CHECKPOINT" == latest ]]; then
  SCORER_CHECKPOINT="$(ls -1 "$SCORER_DIR"/scorer_step_*.pt 2>/dev/null | sort | tail -n 1 || true)"
fi
# 接受阈值。设成空字符串则用检查点里保存的阈值。
SCORER_THRESHOLD="${SCORER_THRESHOLD-0.25}"
# 连续 Draft 块上限。all 表示不设固定 K，由阈值和预算决定。
DRAFT_BLOCKS="${DRAFT_BLOCKS:-all}"
# 误差累计终止：已接受块的预测相对 RMSE 加总达到预算后，下一块强制 Target。0 关闭。
SCORER_RMSE_BUDGET="${SCORER_RMSE_BUDGET:-3.0}"
SCORER_RMSE_BUDGET_MODE="${SCORER_RMSE_BUDGET_MODE:-next_target}"
USE_SCORER=1
TARGET_ONLY=0
PAIRED_TARGET=0
AV_MODE=video_only

[[ -f "$CONFIG" ]] || { echo "缺少 config: $CONFIG" >&2; exit 1; }
[[ -f "$CHECKPOINT" ]] || { echo "缺少 checkpoint: $CHECKPOINT" >&2; exit 1; }
[[ -z "$MAPPER" || -f "$MAPPER" ]] || { echo "缺少 mapper: $MAPPER" >&2; exit 1; }
[[ -n "$SCORER_CHECKPOINT" && -f "$SCORER_CHECKPOINT" ]] || {
  echo "缺少打分头：目录 $SCORER_DIR 下还没有 scorer_step_*.pt，或 SCORER_CHECKPOINT 路径不对。" >&2
  exit 1
}
# 训练可能把训练目录里的 scorer_step_*.pt 归档挪走；模型加载很长，启动时解析的路径
# 到真正 torch.load 时可能已不存在。评测前复制到稳定快照，worker 只读这份。
SCORER_SNAPSHOT_DIR="${SCORER_SNAPSHOT_DIR:-$ROOT/my/logs/h3_wan_speculative/eval_scorer_snapshots}"
mkdir -p "$SCORER_SNAPSHOT_DIR"
SCORER_SNAPSHOT="$SCORER_SNAPSHOT_DIR/$(basename "$SCORER_CHECKPOINT")"
if [[ "$(readlink -f "$SCORER_CHECKPOINT")" != "$(readlink -f "$SCORER_SNAPSHOT" 2>/dev/null || true)" ]]; then
  cp -f "$SCORER_CHECKPOINT" "$SCORER_SNAPSHOT"
fi
SCORER_CHECKPOINT="$SCORER_SNAPSHOT"
[[ -f "$SCORER_CHECKPOINT" ]] || { echo "打分头快照失败: $SCORER_CHECKPOINT" >&2; exit 1; }

POLICY_TAG="scorer_$(basename "$SCORER_CHECKPOINT" .pt)_k${DRAFT_BLOCKS}_th${SCORER_THRESHOLD:-saved}_rmse${SCORER_RMSE_BUDGET}_${SCORER_RMSE_BUDGET_MODE}"
MODEL_NAME="${MODEL_NAME:-h3_wan_sol_fusion_final32_$(basename "$CHECKPOINT" .pt)_${POLICY_TAG}_native_clean_v1_dynamic_degree_100bench_chunk_rng_replay_v1}"
if [[ -n "${MODEL_NAME_TAG:-}" ]]; then MODEL_NAME="${MODEL_NAME}_${MODEL_NAME_TAG}"; fi

printf 'Draft: %s\nMapper: %s\nScorer dir: %s\nScorer: %s\nThreshold: %s\nK: %s\nRMSE budget: %s %s\nVBench GPUs: %s\n' \
  "$CHECKPOINT" "${MAPPER:-embedded}" "$SCORER_DIR" "$SCORER_CHECKPOINT" \
  "${SCORER_THRESHOLD:-saved}" "$DRAFT_BLOCKS" "$SCORER_RMSE_BUDGET" "$SCORER_RMSE_BUDGET_MODE" \
  "$VBENCH_GPU_IDS"
source "$HERE/generate_videos.sh"
if [[ -n "${EVAL_VIDEO_DIR_FILE:-}" ]]; then
  printf '%s\n' "$VIDEO_DIR" > "$EVAL_VIDEO_DIR_FILE"
fi

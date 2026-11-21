#!/usr/bin/env bash
# 完整 VBench 评测公共逻辑；请运行对应的 NN_vbench_*_full.sh，不要直接运行本文件。
set -euo pipefail

: "${REPO_ROOT:?}"
: "${GPU_ID:?}"
: "${MODEL_NAME:?}"
SKIP_COMPLETED="${SKIP_COMPLETED:-1}"
SCENE_DEVICE="${SCENE_DEVICE:-cuda}"

# GPU_IDS="0,1,2,3" 时，每张卡一个 VBench worker，维度在 worker 内串行处理。
# 未设置时沿用原来的单卡 GPU_ID。
GPU_IDS="${GPU_IDS:-$GPU_ID}"
GPU_IDS="${GPU_IDS//,/ }"
read -r -a GPU_LIST <<< "$GPU_IDS"
[[ ${#GPU_LIST[@]} -gt 0 ]] || { echo "GPU_IDS 不能为空"; exit 1; }

VIDEO_DIR="${VIDEO_DIR:-$REPO_ROOT/my/output/stage1_eval_simple/standard/$MODEL_NAME}"
FULL_INFO="$REPO_ROOT/evaluation/vbench_prompts/VBench_full_info.json"
RESULT_DIR="${RESULT_DIR:-$REPO_ROOT/my/output/stage1_eval_simple_vbench/standard/$MODEL_NAME}"
LOG_DIR="${LOG_DIR:-$REPO_ROOT/my/output/stage1_eval_simple_vbench/logs/standard/$MODEL_NAME}"
VBENCH_HOME="$REPO_ROOT/my/cache/vbench_home"
VBENCH_CACHE="$VBENCH_HOME/.cache/vbench"
PYTHON_FILE="$REPO_ROOT/evaluation/evaluate_vbench.py"

export HOME="$VBENCH_HOME"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export HF_HOME="$REPO_ROOT/my/cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_DISABLE_XET=1

[[ -f "$PYTHON_FILE" ]] || { echo "缺少: $PYTHON_FILE"; exit 1; }
[[ -d "$VIDEO_DIR" ]] || { echo "视频目录不存在: $VIDEO_DIR"; exit 1; }
[[ -f "$FULL_INFO" ]] || { echo "缺少 VBench 元数据: $FULL_INFO"; exit 1; }
mkdir -p "$RESULT_DIR" "$LOG_DIR"
cd "$REPO_ROOT"

DIMENSIONS=(
  subject_consistency background_consistency temporal_flickering motion_smoothness
  dynamic_degree aesthetic_quality imaging_quality object_class multiple_objects
  human_action color spatial_relationship scene temporal_style appearance_style
  overall_consistency
)
COMMON=(
  --mode standard --model-name "$MODEL_NAME" --videos-dir "$VIDEO_DIR"
  --prompt-json "" --full-info "$FULL_INFO" --result-dir "$RESULT_DIR"
  --vbench-cache "$VBENCH_CACHE" --scene-device "$SCENE_DEVICE"
)
[[ "$SKIP_COMPLETED" == "1" ]] && COMMON+=(--skip-completed)

run_worker() {
  local gpu_id="$1" log_file="$2"
  shift 2
  echo "[$MODEL_NAME] GPU $gpu_id 评测维度: $*"
  CUDA_VISIBLE_DEVICES="$gpu_id" python "$PYTHON_FILE" "${COMMON[@]}" \
    --dimensions "$@" --no-summary >"$log_file" 2>&1
}

# 严格每卡一个 worker。temporal_flickering 只会分给一个 worker，因而其
# _temporal_filtered 临时目录不会产生跨进程读写冲突。
pids=()
for rank in "${!GPU_LIST[@]}"; do
  assigned=()
  for index in "${!DIMENSIONS[@]}"; do
    if (( index % ${#GPU_LIST[@]} == rank )); then
      assigned+=("${DIMENSIONS[$index]}")
    fi
  done
  [[ ${#assigned[@]} -gt 0 ]] || continue
  gpu_id="${GPU_LIST[$rank]}"
  run_worker "$gpu_id" "$LOG_DIR/eval_rank${rank}.log" "${assigned[@]}" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
[[ $status -eq 0 ]] || { echo "有评测 worker 失败；请查看 $LOG_DIR/eval_rank*.log" >&2; exit 1; }

python "$PYTHON_FILE" "${COMMON[@]}" --summarize-only

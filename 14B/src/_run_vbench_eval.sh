#!/usr/bin/env bash
# Shared implementation for v9-draft VBench evaluation scripts.
set -euo pipefail

: "${EVAL_KIND:?}"; : "${CONFIG:?}"; : "${CHECKPOINT:?}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
GENERATOR="$SCRIPT_DIR/batch_inference.py"
EVALUATOR="$REPO_ROOT/evaluation/evaluate_vbench.py"
FULL_INFO="$REPO_ROOT/evaluation/vbench_prompts/VBench_full_info.json"

GPU_IDS="${GPU_IDS:-${CUDA_DEVICE:-0}}"; GPU_IDS="${GPU_IDS//,/ }"
read -r -a GPU_LIST <<< "$GPU_IDS"; WORLD_SIZE=${#GPU_LIST[@]}
[[ $WORLD_SIZE -gt 0 ]] || { echo "GPU_IDS 不能为空" >&2; exit 1; }
DRAFT_CHUNKS_AFTER_TARGET="${DRAFT_CHUNKS_AFTER_TARGET:-1}"
TARGET_DRAFT_STEPS="${TARGET_DRAFT_STEPS:-0}"
SCORER_RMSE_BUDGET="${SCORER_RMSE_BUDGET:-0}"
SCORER_RMSE_BUDGET_MODE="${SCORER_RMSE_BUDGET_MODE:-next_target}"
SCORER_CHECKPOINT="${SCORER_CHECKPOINT:-}"
SCORER_THRESHOLD="${SCORER_THRESHOLD:-}"
SCORER_BRANCHES="${SCORER_BRANCHES:-all}"
EARLY_STOP="${EARLY_STOP:-0}"
[[ "$EARLY_STOP" == 0 || "$EARLY_STOP" == 1 ]] || { echo "EARLY_STOP 必须为 0 或 1" >&2; exit 1; }
MEASURE_SAMPLING_TIME="${MEASURE_SAMPLING_TIME:-0}"
[[ "$MEASURE_SAMPLING_TIME" == 0 || "$MEASURE_SAMPLING_TIME" == 1 ]] || { echo "MEASURE_SAMPLING_TIME 必须为 0 或 1" >&2; exit 1; }
BASE_SEED="${BASE_SEED:-0}"; FPS="${FPS:-16}"; OVERWRITE="${OVERWRITE:-0}"
[[ "$DRAFT_CHUNKS_AFTER_TARGET" == "all" || "$DRAFT_CHUNKS_AFTER_TARGET" =~ ^[1-9][0-9]*$ ]] || {
  echo "DRAFT_CHUNKS_AFTER_TARGET 必须为正整数或 all" >&2
  exit 1
}
[[ "$TARGET_DRAFT_STEPS" =~ ^-?[0-9]+$ ]] || { echo "TARGET_DRAFT_STEPS 必须为整数（正数=前几步 target，负数=后几步 target）" >&2; exit 1; }
[[ "$OVERWRITE" == 0 || "$OVERWRITE" == 1 ]] || { echo "OVERWRITE 必须为 0 或 1" >&2; exit 1; }
VBENCH_HOME="$REPO_ROOT/my/cache/vbench_home"; VBENCH_CACHE="$VBENCH_HOME/.cache/vbench"
export HOME="$VBENCH_HOME" HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
HF_HOME="${HF_HOME:-$REPO_ROOT/my/cache/huggingface}"
export HF_HOME HUGGINGFACE_HUB_CACHE="$HF_HOME/hub" HF_HUB_DISABLE_XET=1
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$REPO_ROOT/my/cache/torchinductor}"
export TORCH_HOME="${TORCH_HOME:-$REPO_ROOT/my/models/lpips}"
export PYTHONPATH="$REPO_ROOT/vendor/krea:$REPO_ROOT:${PYTHONPATH:-}"

[[ -f "$CONFIG" ]] || { echo "缺少 config: $CONFIG" >&2; exit 1; }
[[ -f "$CHECKPOINT" ]] || { echo "缺少 checkpoint: $CHECKPOINT" >&2; exit 1; }
if [[ -n "$SCORER_CHECKPOINT" ]]; then
  [[ -f "$SCORER_CHECKPOINT" ]] || { echo "缺少打分头 checkpoint: $SCORER_CHECKPOINT" >&2; exit 1; }
fi
for path in "$GENERATOR" "$EVALUATOR" "$FULL_INFO"; do [[ -f "$path" ]] || { echo "缺少: $path" >&2; exit 1; }; done
[[ -d "$REPO_ROOT/my/models/Wan2.1-T2V-1.3B" && -d "$REPO_ROOT/my/models/Wan2.1-T2V-14B" ]] || { echo "缺少 Wan 基础模型" >&2; exit 1; }
if [[ -n "${MODEL_NAME:-}" && -n "$SCORER_CHECKPOINT" && "$EARLY_STOP" == 1 && "$MODEL_NAME" != *_es ]]; then
  MODEL_NAME="${MODEL_NAME}_es"
fi

if [[ "$EVAL_KIND" == standard ]]; then
  : "${MODEL_NAME:?evaluation requires MODEL_NAME}"
  PROMPT_ROOT="$REPO_ROOT/evaluation/vbench_prompts"
  PROMPTS_FILE="$PROMPT_ROOT/all_prompts.txt"; EXTENDED_PROMPTS_FILE="$PROMPT_ROOT/all_prompts_extended.txt"
  TEMPORAL_PROMPTS="$PROMPT_ROOT/per_dimension/temporal_flickering.txt"; TEMPORAL_EXTENDED="$PROMPT_ROOT/per_dimension_extended/temporal_flickering.txt"
  VIDEO_DIR="$REPO_ROOT/my/output/stage1_eval_simple/standard/noise_aligned/$MODEL_NAME"
  RESULT_DIR="$REPO_ROOT/my/output/stage1_eval_simple_vbench/standard/noise_aligned/$MODEL_NAME"
  LOG_DIR="$REPO_ROOT/my/output/stage1_eval_simple/logs/standard/noise_aligned/$MODEL_NAME"
else
  : "${MODEL_NAME:?evaluation requires MODEL_NAME}"
  PROMPTS_FILE="${PROMPTS_FILE:-$REPO_ROOT/evaluation/causal-forcing-prompts/100bench.txt}"
  EXTENDED_PROMPTS_FILE="${EXTENDED_PROMPTS_FILE:-}"
  EXPECTED_PROMPT_COUNT="${EXPECTED_PROMPT_COUNT:-100}"; START_PROMPT="${START_PROMPT:-0}"; NUM_PROMPTS="${NUM_PROMPTS:-0}"
  SAMPLE_START="${SAMPLE_START:-0}"; NUM_SAMPLES="${NUM_SAMPLES:-1}"
  VIDEO_DIR="$REPO_ROOT/my/output/stage1_eval_simple/custom/noise_aligned/$MODEL_NAME"
  RESULT_DIR="$REPO_ROOT/my/output/stage1_eval_simple_vbench/custom/noise_aligned/$MODEL_NAME"
  LOG_DIR="$REPO_ROOT/my/output/stage1_eval_simple/logs/custom/noise_aligned/$MODEL_NAME"
fi
for path in "$PROMPTS_FILE" ${EXTENDED_PROMPTS_FILE:+"$EXTENDED_PROMPTS_FILE"}; do [[ -f "$path" ]] || { echo "缺少: $path" >&2; exit 1; }; done
mkdir -p "$VIDEO_DIR" "$RESULT_DIR" "$LOG_DIR" "$HF_HOME" "$TORCHINDUCTOR_CACHE_DIR"
exec > >(tee "$LOG_DIR/run.log") 2>&1
cd "$REPO_ROOT"
echo "config: $CONFIG"
echo "checkpoint: $CHECKPOINT"
echo "model name: $MODEL_NAME"
echo "target draft steps: $TARGET_DRAFT_STEPS (positive=prefix, negative=suffix, 0=pure draft)"
if [[ -n "$SCORER_CHECKPOINT" ]]; then
  echo "acceptance: scorer $SCORER_CHECKPOINT threshold=${SCORER_THRESHOLD:-saved} branches=$SCORER_BRANCHES max_draft=$DRAFT_CHUNKS_AFTER_TARGET early_stop=$EARLY_STOP"
else
  echo "acceptance: fixed K=$DRAFT_CHUNKS_AFTER_TARGET, per-chunk seed"
fi
if [[ "$SCORER_RMSE_BUDGET" != 0 && "$SCORER_RMSE_BUDGET" != 0.0 ]]; then
  echo "rmse budget: mode=$SCORER_RMSE_BUDGET_MODE threshold=$SCORER_RMSE_BUDGET (next_target forces the next chunk to Target after the accepted error sum reaches the budget; fixed K still applies)"
fi
echo "videos: $VIDEO_DIR"
echo "results: $RESULT_DIR"
echo "logs: $LOG_DIR"

ACTIVE_PIDS=()
stop_workers() { trap - INT TERM; for pid in "${ACTIVE_PIDS[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done; for pid in "${ACTIVE_PIDS[@]}"; do wait "$pid" 2>/dev/null || true; done; exit 130; }
trap stop_workers INT TERM

generate_sharded() {
  local prompts="$1" extended="$2" sample_start="$3" samples="$4" label="$5"
  local pids=() rank status=0 pid
  for rank in "${!GPU_LIST[@]}"; do
    local extra=() overwrite=() scorer_args=()
    [[ "$MEASURE_SAMPLING_TIME" == 1 ]] && extra+=(--measure-sampling-time)
    [[ -n "$extended" ]] && extra+=(--extended-prompts-file "$extended")
    [[ "$OVERWRITE" == 1 ]] && overwrite=(--overwrite)
    if [[ -n "$SCORER_CHECKPOINT" ]]; then
      scorer_args=(--scorer-checkpoint "$SCORER_CHECKPOINT" --scorer-branches "$SCORER_BRANCHES")
      [[ -n "$SCORER_THRESHOLD" ]] && scorer_args+=(--scorer-threshold "$SCORER_THRESHOLD")
    fi
    CUDA_VISIBLE_DEVICES="${GPU_LIST[$rank]}" python "$GENERATOR" \
      --config "$CONFIG" --checkpoint "$CHECKPOINT" \
      --prompts-file "$prompts" "${extra[@]}" \
      --start-prompt "${START_PROMPT:-0}" --num-prompts "${NUM_PROMPTS:-0}" \
      --prompt-rank "$rank" --prompt-world-size "$WORLD_SIZE" \
      --sample-start "$sample_start" --num-samples "$samples" --base-seed "$BASE_SEED" \
      --draft-chunks-after-target "$DRAFT_CHUNKS_AFTER_TARGET" \
      --target-draft-steps "$TARGET_DRAFT_STEPS" \
      --scorer-rmse-budget "$SCORER_RMSE_BUDGET" \
      --scorer-rmse-budget-mode "$SCORER_RMSE_BUDGET_MODE" \
      --early-stop "$EARLY_STOP" \
      "${scorer_args[@]}" --fps "$FPS" \
      --output-dir "$VIDEO_DIR" --naming-mode "$NAMING_MODE" "${overwrite[@]}" \
      >"$LOG_DIR/generate_${label}_rank${rank}.log" 2>&1 &
    pids+=("$!"); ACTIVE_PIDS+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  ACTIVE_PIDS=()
  [[ $status -eq 0 ]] || { echo "生成失败，查看 $LOG_DIR/generate_${label}_rank*.log" >&2; exit 1; }
}

aggregate_generation_stats() {
  # This also backfills videos generated by older scorer code, so a resumed
  # evaluation never needs to regenerate their MP4s just to get concise logs.
  python "$SCRIPT_DIR/acceptance_log.py" --video-dir "$VIDEO_DIR"
  python - "$VIDEO_DIR" <<'PY'
import json, os, sys
from pathlib import Path

root = Path(sys.argv[1]); stats_root = root / "generation_stats"
videos = sorted(root.glob("*.mp4"))
if not videos: raise RuntimeError(f"没有可汇总的视频: {root}")
records, missing = [], []
for video in videos:
    path = stats_root / f"{video.name}.json"
    if not path.is_file(): missing.append(video.name); continue
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("video") != video.name: raise RuntimeError(f"统计文件与视频不匹配: {path}")
    records.append(record)
if missing: raise RuntimeError("缺少生成统计: " + ", ".join(missing[:10]))
target = sum(int(r["selected_target_chunks"]) for r in records)
draft = sum(int(r["selected_draft_chunks"]) for r in records)
hybrid = sum(int(r.get("selected_hybrid_chunks", 0)) for r in records)
total = target + draft
target_frames = sum(int(r.get("selected_target_frames", int(r["selected_target_chunks"]) * 3)) for r in records)
draft_frames = sum(int(r.get("selected_draft_frames", int(r["selected_draft_chunks"]) * 3)) for r in records)
total_frames = target_frames + draft_frames
target_commit = sum(int(r["target_commit_calls"]) for r in records)
target_forwards = sum(int(r.get("target_denoising_forwards", 0)) for r in records)
draft_forwards = sum(int(r.get("draft_denoising_forwards", 0)) for r in records)
summary = {
    "format": "self_forcing_v9_draft-final_generation_stats_summary_v2",
    "video_count": len(records),
    "selected_output_chunks": {"target": target, "draft": draft, "total": total,
                               "target_ratio": target / total if total else 0.0,
                               "draft_ratio": draft / total if total else 0.0},
    "selected_output_frames": {"target": target_frames, "draft": draft_frames, "total": total_frames,
                               "target_ratio": target_frames / total_frames if total_frames else 0.0,
                               "draft_ratio": draft_frames / total_frames if total_frames else 0.0},
    "selected_hybrid_chunks": hybrid,
    "target_generation_calls": sum(int(r["target_generation_calls"]) for r in records),
    "oracle_online_target_generation_calls": sum(int(r.get("oracle_online_target_generation_calls", 0)) for r in records),
    "target_commit_calls": target_commit,
    "draft_generation_calls": sum(int(r["draft_generation_calls"]) for r in records),
    "denoising_forwards": {"target": target_forwards, "draft": draft_forwards,
                            "total": target_forwards + draft_forwards},
    "per_video": records,
}
destination = stats_root / "summary.json"; stats_root.mkdir(parents=True, exist_ok=True)
temporary = destination.with_suffix(".json.tmp")
temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
os.replace(temporary, destination)
print(f"selected chunks: target={target}, draft={draft}, target_ratio={summary['selected_output_chunks']['target_ratio']:.6f}, draft_ratio={summary['selected_output_chunks']['draft_ratio']:.6f}")
print(f"selected frames: target={target_frames}, draft={draft_frames}, target_ratio={summary['selected_output_frames']['target_ratio']:.6f}, draft_ratio={summary['selected_output_frames']['draft_ratio']:.6f}")
print(f"hybrid draft chunks: {hybrid}; denoising forwards: target={target_forwards}, draft={draft_forwards}")
print(f"target commit calls (one per final chunk): {target_commit}")
print(f"per-video and aggregate stats: {destination}")
PY
}

if [[ "$EVAL_KIND" == standard ]]; then
  NAMING_MODE=vbench; START_PROMPT=0; NUM_PROMPTS=0
  generate_sharded "$PROMPTS_FILE" "$EXTENDED_PROMPTS_FILE" 0 5 all
  generate_sharded "$TEMPORAL_PROMPTS" "$TEMPORAL_EXTENDED" 5 45 temporal
  aggregate_generation_stats
  GPU_ID="$GPU_IDS"
  source "$REPO_ROOT/evaluation/run_standard_vbench.sh"
else
  NAMING_MODE=indexed
  count="$(awk 'NF {n++} END {print n+0}' "$PROMPTS_FILE")"; blanks="$(awk 'NF==0 {n++} END {print n+0}' "$PROMPTS_FILE")"
  [[ "$count" == "$EXPECTED_PROMPT_COUNT" && "$blanks" == 0 ]] || { echo "100bench prompt 文件不符合约定: count=$count blanks=$blanks" >&2; exit 1; }
  generate_sharded "$PROMPTS_FILE" "$EXTENDED_PROMPTS_FILE" "$SAMPLE_START" "$NUM_SAMPLES" dynamic
  aggregate_generation_stats
  python - "$PROMPTS_FILE" "$VIDEO_DIR" "$START_PROMPT" "$NUM_PROMPTS" "$SAMPLE_START" "$NUM_SAMPLES" <<'PY'
import json, os, sys
from pathlib import Path
prompt_file, output, start, requested, sample_start, num_samples = sys.argv[1:]
prompts = [line.strip() for line in Path(prompt_file).read_text(encoding="utf-8").splitlines()]
start, requested, sample_start, num_samples = map(int, (start, requested, sample_start, num_samples))
end = len(prompts) if requested == 0 else min(len(prompts), start + requested)
root = Path(output).resolve(); mapping_path = root / "prompts.json"
mapping = json.loads(mapping_path.read_text(encoding="utf-8")) if mapping_path.exists() else {}
missing = []
for index in range(start, end):
    for sample in range(sample_start, sample_start + num_samples):
        found = list(root.glob(f"p{index:05d}_s{sample:02d}__*.mp4"))
        if len(found) != 1: missing.append(f"p{index:05d}_s{sample:02d} ({len(found)})")
        else: mapping[str(found[0].resolve())] = prompts[index]
if missing: raise RuntimeError("缺少视频: " + ", ".join(missing[:20]))
temporary = mapping_path.with_suffix(".tmp"); temporary.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8"); os.replace(temporary, mapping_path)
PY
  common=(--mode custom --model-name "$MODEL_NAME" --videos-dir "$VIDEO_DIR" --prompt-json "$VIDEO_DIR/prompts.json" --full-info "$FULL_INFO" --result-dir "$RESULT_DIR" --vbench-cache "$VBENCH_CACHE" --dimensions dynamic_degree)
  [[ "$OVERWRITE" == 0 ]] && common+=(--skip-completed)
  if [[ $WORLD_SIZE -eq 1 ]]; then
    CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" python "$EVALUATOR" "${common[@]}" >"$LOG_DIR/eval_rank0.log" 2>&1
  else
    csv="${GPU_LIST[*]}"; csv="${csv// /,}"
    CUDA_VISIBLE_DEVICES="$csv" torchrun --standalone --nproc-per-node="$WORLD_SIZE" --log-dir "$LOG_DIR/eval_workers" --redirects 3 --tee 0 "$EVALUATOR" "${common[@]}" --distributed >"$LOG_DIR/eval_launcher.log" 2>&1
  fi
fi
echo "完成。视频: $VIDEO_DIR；评分: $RESULT_DIR"

# Shared MovieGen generation. Independent H3 worlds shard (prompt, sample) jobs.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"
: "${MODEL_NAME:?}"
CONFIG="${CONFIG:-$ROOT/H3/configs/draft.yaml}"
CHECKPOINT="${CHECKPOINT:-$ROOT/my/checkpoints/h3-wan-speculative/h3_wan_draft_sol_fusion_final.pt}"
MAPPER="${MAPPER:-}"
TARGET_ONLY="${TARGET_ONLY:-0}"
PAIRED_TARGET="${PAIRED_TARGET:-0}"
AV_MODE="${AV_MODE:-video_only}"
VIDEO_PROVIDER="${VIDEO_PROVIDER:-${PROVIDER:-target}}"
V2A_STEPS="${V2A_STEPS:-4}"
case "$AV_MODE" in video_only|joint|av_complete) ;; *) echo "AV_MODE 需为 video_only/joint/av_complete" >&2; exit 1 ;; esac
[[ "$AV_MODE" == video_only || "$TARGET_ONLY" == 1 ]] || { echo "joint/av_complete 仅支持原生 TARGET_ONLY=1" >&2; exit 1; }
[[ "$TARGET_ONLY:$PAIRED_TARGET" != 1:1 ]] || { echo "TARGET_ONLY 和 PAIRED_TARGET 只能开一个" >&2; exit 1; }
source "$HERE/_inference_policy.sh"
BASE_SEED="${BASE_SEED:-0}"
OVERWRITE="${OVERWRITE:-0}"
H3_GPUS_PER_WORKER="${H3_GPUS_PER_WORKER:-1}"
GPU_IDS="${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
PROMPTS_FILE="${PROMPTS_FILE:?Missing MovieGen prompts}"
EXTENDED_PROMPTS_FILE="${EXTENDED_PROMPTS_FILE:-}"
VIDEO_DIR="$ROOT/my/output/stage1_eval_simple/custom/$MODEL_NAME"
LOG_DIR="$ROOT/my/output/stage1_eval_simple/logs/custom/$MODEL_NAME"
NAMING_MODE=indexed
mkdir -p "$VIDEO_DIR" "$LOG_DIR"
if [[ "$AV_MODE" == av_complete && "$VIDEO_PROVIDER" == file ]]; then
  [[ -n "${VIDEO_LATENTS_DIR:-}" && -d "$VIDEO_LATENTS_DIR" ]] || {
    echo "AV_MODE=av_complete PROVIDER=file 需要 VIDEO_LATENTS_DIR（先用 joint 生成对应 latent）" >&2; exit 1
  }
fi
for path in "$PROMPTS_FILE" ${EXTENDED_PROMPTS_FILE:+"$EXTENDED_PROMPTS_FILE"}; do
  [[ -f "$path" ]] || { echo "缺少 prompt: $path" >&2; exit 1; }
done
if [[ "$TARGET_ONLY" != 1 && "$PAIRED_TARGET" != 1 ]]; then
  [[ -f "$CHECKPOINT" ]] || { echo "缺少 checkpoint: $CHECKPOINT" >&2; exit 1; }
  [[ -z "$MAPPER" || -f "$MAPPER" ]] || { echo "缺少 mapper: $MAPPER" >&2; exit 1; }
fi

generate_range() {
  local prompts="$1" extended="$2" start="$3" count="$4" sample_start="$5" samples="$6"
  local -a args=(
    --config "$CONFIG" --prompts-file "$prompts"
    --start-prompt "$start" --num-prompts "$count"
    --sample-start "$sample_start" --num-samples "$samples"
    --base-seed "$BASE_SEED" --naming-mode "$NAMING_MODE" --output-dir "$VIDEO_DIR"
    --max-blocks "$DRAFT_BLOCKS"
  )
  [[ -n "$extended" ]] && args+=(--extended-prompts-file "$extended")
  args+=(--sampling-seed-policy auto)  # Causal models always use chunk_rng_replay_v1.
  [[ "$OVERWRITE" == 1 ]] && args+=(--overwrite)
  [[ "${SAVE_OPENING_TARGET:-0}" == 1 ]] && args+=(--save-opening-target)
  if [[ "$TARGET_ONLY" == 1 ]]; then
    args+=(--target-only --av-mode "$AV_MODE" --video-provider "$VIDEO_PROVIDER" --v2a-steps "$V2A_STEPS")
    [[ -z "${VIDEO_LATENTS_DIR:-}" ]] || args+=(--video-latents-dir "$VIDEO_LATENTS_DIR")
    [[ "${DUMP_LATENTS:-0}" != 1 ]] || args+=(--latent-dump-dir "${LATENT_DUMP_DIR:-$VIDEO_DIR/latents}")
  elif [[ "$PAIRED_TARGET" == 1 ]]; then
    args+=(--paired-target)
  else
    args+=(--checkpoint "$CHECKPOINT")
    args+=(--scorer-rmse-budget "$SCORER_RMSE_BUDGET" --scorer-rmse-budget-mode "$SCORER_RMSE_BUDGET_MODE")
    [[ -n "$MAPPER" ]] && args+=(--mapper "$MAPPER")
    [[ -n "$SCORER_CHECKPOINT" ]] && args+=(--scorer-checkpoint "$SCORER_CHECKPOINT")
    [[ -n "$SCORER_THRESHOLD" ]] && args+=(--scorer-threshold "$SCORER_THRESHOLD")
  fi
  launch_h3_workers "$HERE/batch_inference.py" "$LOG_DIR/generate_${sample_start}" "${args[@]}"
}

EXPECTED="${EXPECTED_PROMPT_COUNT:-128}"
count="$(awk 'NF {n++} END {print n+0}' "$PROMPTS_FILE")"
blanks="$(awk 'NF==0 {n++} END {print n+0}' "$PROMPTS_FILE")"
[[ "$count" == "$EXPECTED" && "$blanks" == 0 ]] || {
  echo "MovieGen 提示词文件不符合约定: count=$count expected=$EXPECTED blanks=$blanks" >&2; exit 1
}
generate_range "$PROMPTS_FILE" "$EXTENDED_PROMPTS_FILE" "${START_PROMPT:-0}" "${NUM_PROMPTS:-0}" \
  "${SAMPLE_START:-0}" "${NUM_SAMPLES:-1}"
"$PYTHON" - "$PROMPTS_FILE" "$VIDEO_DIR" "${START_PROMPT:-0}" "${NUM_PROMPTS:-0}" "${SAMPLE_START:-0}" "${NUM_SAMPLES:-1}" <<'PY'
import json, os, sys
from pathlib import Path
prompt_file, output, start, requested, sample_start, num_samples = sys.argv[1:]
prompts = [line.strip() for line in Path(prompt_file).read_text(encoding="utf-8").splitlines()]
start, requested, sample_start, num_samples = map(int, (start, requested, sample_start, num_samples))
end = len(prompts) if requested == 0 else min(len(prompts), start + requested)
root = Path(output)
mapping, missing = {}, []
for index in range(start, end):
    for sample in range(sample_start, sample_start + num_samples):
        found = list(root.glob(f"p{index:05d}_s{sample:02d}__*.mp4"))
        if len(found) != 1:
            missing.append(f"p{index:05d}_s{sample:02d}")
        else:
            mapping[str(found[0].resolve())] = prompts[index]
if missing:
    raise SystemExit("缺少视频: " + ", ".join(missing[:20]))
path = root / "prompts.json"
temporary = path.with_suffix(".json.tmp")
temporary.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
os.replace(temporary, path)
PY

"$PYTHON" "$HERE/summarize_generation.py" --stats-dir "$VIDEO_DIR/generation_stats"
if [[ -n "${EVAL_VIDEO_DIR_FILE:-}" ]]; then printf '%s\n' "$VIDEO_DIR" > "$EVAL_VIDEO_DIR_FILE"; fi
echo "MovieGen videos: $VIDEO_DIR"

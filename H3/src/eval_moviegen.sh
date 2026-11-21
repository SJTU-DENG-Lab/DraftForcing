#!/usr/bin/env bash
# CausVid main-table small eval: native target-only vs draft8499+scorer539.
# Prompts: MovieGen Video Bench first 128 (original text).
# Scores: competitions short-path temporal/frame/text + SSIM/PSNR/LPIPS.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$HERE/_env.sh"

export TORCH_HOME="${TORCH_HOME:-$ROOT/my/models/lpips}"
export VBENCH_CACHE_DIR="${VBENCH_CACHE_DIR:-$ROOT/my/cache/vbench_home/.cache/vbench}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
GPU_IDS="${GPU_IDS:-${CUDA_VISIBLE_DEVICES}}"
VBENCH_GPU_IDS="${VBENCH_GPU_IDS:-0}"

PROMPT_FILE="${PROMPT_FILE:-$ROOT/evaluation/causvid_competition/prompts/moviegen_short_prompt_list_128.txt}"
EXPECTED_PROMPT_COUNT="${EXPECTED_PROMPT_COUNT:-128}"
EVALUATOR="$ROOT/evaluation/causvid_competition/evaluate_causvid_competition.py"
SSIM_PY="$ROOT/evaluation/metrics/compare_videos.py"

DRAFT_CKPT="${CHECKPOINT:-$ROOT/my/logs/h3_wan_speculative/draft_sol_fusion_final32_ddp/draft_step_0008499.pt}"
SCORER_CKPT="${SCORER_CHECKPOINT:-$ROOT/my/logs/h3_wan_speculative/scorer_sol_fusion_anchor_gap_budget16_batch8/scorer_step_0000539.pt}"

OUT="$ROOT/my/output/stage1_eval_simple/custom"
SCORE_ROOT="$ROOT/my/output/stage1_eval_simple_vbench/causvid128"
LOG_DIR="${LOG_DIR:-$ROOT/my/logs/h3_wan_speculative}"
mkdir -p "$LOG_DIR" "$SCORE_ROOT"
SUMMARY="${SUMMARY:-$LOG_DIR/causvid128_target_vs_scorer539.tsv}"
RUN_LOG="${RUN_LOG:-$LOG_DIR/moviegen.log}"

TARGET_MODEL="${TARGET_MODEL:-h3_video_only_target_only_final32_raven_native_v2_native_clean_v1_causvid128_moviegen_chunk_rng_replay_v1}"
threshold="${SCORER_THRESHOLD-0.25}"
policy="k${DRAFT_BLOCKS:-all}_th${threshold:-saved}_rmse${SCORER_RMSE_BUDGET:-3.0}_${SCORER_RMSE_BUDGET_MODE:-next_target}"
SCORER_MODEL="${SCORER_MODEL:-h3_wan_sol_fusion_final32_$(basename "$DRAFT_CKPT" .pt)_scorer_$(basename "$SCORER_CKPT" .pt)_${policy}_native_clean_v1_causvid128_moviegen_chunk_rng_replay_v1}"

[[ -f "$PROMPT_FILE" ]] || { echo "missing prompts: $PROMPT_FILE" >&2; exit 1; }
[[ -f "$DRAFT_CKPT" ]] || { echo "missing draft: $DRAFT_CKPT" >&2; exit 1; }
[[ -f "$SCORER_CKPT" ]] || { echo "missing scorer: $SCORER_CKPT" >&2; exit 1; }
[[ -f "$EVALUATOR" ]] || { echo "missing evaluator: $EVALUATOR" >&2; exit 1; }
count="$(awk 'NF {n++} END {print n+0}' "$PROMPT_FILE")"
[[ "$count" == "$EXPECTED_PROMPT_COUNT" ]] || {
  echo "prompt count=$count expected=$EXPECTED_PROMPT_COUNT" >&2
  exit 1
}
case "$PROMPT_FILE" in
  *short_prompt_list*) ;;
  *) echo "prompt path must contain short_prompt_list: $PROMPT_FILE" >&2; exit 1 ;;
esac

exec > >(tee -a "$RUN_LOG") 2>&1
echo "=== CAUSVID128 EVAL START $(date '+%F %T') ==="
echo "conda=$CONDA_DEFAULT_ENV python=$PYTHON"
echo "prompts=$PROMPT_FILE ($count)"
echo "draft=$DRAFT_CKPT"
echo "scorer=$SCORER_CKPT"
echo "target_model=$TARGET_MODEL"
echo "scorer_model=$SCORER_MODEL"
echo "gpus=$GPU_IDS score_gpu=$VBENCH_GPU_IDS"

generate_ok() {
  local directory="$1"
  local expected="$2"
  local n
  n="$(find "$directory" -maxdepth 1 -name 'p*.mp4' | wc -l | tr -d ' ')"
  [[ "$n" -eq "$expected" ]] || { echo "FAIL videos=$n expected=$expected dir=$directory" >&2; return 1; }
  local pol
  pol="$("$PYTHON" -c 'import json, sys; from pathlib import Path; print(json.loads(next((Path(sys.argv[1]) / "generation_stats").glob("p00000*.json")).read_text())["sampling_seed_policy"])' "$directory")"
  echo "seed_policy=$pol videos=$n dir=$directory"
  [[ "$pol" == chunk_rng_replay_v1 ]] || { echo "FAIL bad seed policy: $pol" >&2; return 1; }
}

TARGET_DIR="$OUT/$TARGET_MODEL"
SCORER_DIR="$OUT/$SCORER_MODEL"
if [[ "${SKIP_GENERATE:-0}" == 1 ]]; then
  echo "=== skip generation, reuse existing videos $(date '+%F %T') ==="
  generate_ok "$TARGET_DIR" "$EXPECTED_PROMPT_COUNT"
  generate_ok "$SCORER_DIR" "$EXPECTED_PROMPT_COUNT"
else
  echo "=== 1) target-only generate $(date '+%F %T') ==="
  PROMPTS_FILE="$PROMPT_FILE" EXPECTED_PROMPT_COUNT="$EXPECTED_PROMPT_COUNT" \
    MODEL_NAME="$TARGET_MODEL" GPU_IDS="$GPU_IDS" \
    bash "$HERE/generate_target.sh"
  generate_ok "$TARGET_DIR" "$EXPECTED_PROMPT_COUNT"

  echo "=== 2) draft+scorer generate $(date '+%F %T') ==="
  PROMPTS_FILE="$PROMPT_FILE" EXPECTED_PROMPT_COUNT="$EXPECTED_PROMPT_COUNT" \
    MODEL_NAME="$SCORER_MODEL" CHECKPOINT="$DRAFT_CKPT" SCORER_CHECKPOINT="$SCORER_CKPT" \
    GPU_IDS="$GPU_IDS" \
    bash "$HERE/generate_scorer.sh"
  generate_ok "$SCORER_DIR" "$EXPECTED_PROMPT_COUNT"
fi

score_one() {
  local label="$1"
  local videos="$2"
  local result_dir="$SCORE_ROOT/$label"
  mkdir -p "$result_dir"
  echo "=== CausVid score $label $(date '+%F %T') ==="
  if [[ -f "$result_dir/summary.json" && "${OVERWRITE:-0}" != 1 ]]; then
    echo "reuse $result_dir/summary.json"
    return 0
  fi
  CUDA_VISIBLE_DEVICES="${VBENCH_GPU_IDS%%,*}" HOME="${HOME:-$ROOT/my/cache/vbench_home}" \
    "$PYTHON" "$EVALUATOR" \
      --videos-dir "$videos" \
      --prompt-file "$PROMPT_FILE" \
      --output-dir "$result_dir" \
      --name "$label" \
      --dimension temporal_quality frame_wise_quality text_alignment \
      --device cuda
  [[ -f "$result_dir/summary.json" ]] || { echo "FAIL no CausVid summary for $label" >&2; exit 8; }
}

# DINO hubconf always calls torch.hub.load_state_dict_from_url. Seed that
# cache from the local VBench weight so scoring does not touch the network.
mkdir -p "$TORCH_HOME/hub/checkpoints"
ln -sfn "$(readlink -f "$VBENCH_CACHE_DIR/dino_model/dino_vitbase16_pretrain.pth")" \
  "$TORCH_HOME/hub/checkpoints/dino_vitbase16_pretrain.pth"

echo "=== 3) CausVid competition scores $(date '+%F %T') ==="
score_one "$TARGET_MODEL" "$TARGET_DIR"
score_one "$SCORER_MODEL" "$SCORER_DIR"

echo "=== 4) SSIM/PSNR/LPIPS scorer vs target $(date '+%F %T') ==="
SSIM_OUT="$SCORER_DIR/ssim_against_h3_target_causvid128"
if [[ -f "$SSIM_OUT/summary.json" && "${OVERWRITE:-0}" != 1 ]]; then
  echo "reuse $SSIM_OUT/summary.json"
else
  CUDA_VISIBLE_DEVICES="${VBENCH_GPU_IDS%%,*}" TORCH_HOME="$TORCH_HOME" \
    "$PYTHON" "$SSIM_PY" \
      --reference-dir "$TARGET_DIR" \
      --candidate-dir "$SCORER_DIR" \
      --output-dir "$SSIM_OUT" \
      --device cuda --batch-size 8 --lpips-batch-size 4
fi
[[ -f "$SSIM_OUT/summary.json" ]] || { echo "FAIL no ssim summary" >&2; exit 9; }

echo "=== 5) collect metrics $(date '+%F %T') ==="
"$PYTHON" - "$TARGET_DIR" "$SCORER_DIR" "$SSIM_OUT" "$SUMMARY" "$SCORE_ROOT" "$TARGET_MODEL" "$SCORER_MODEL" "$DRAFT_CKPT" "$SCORER_CKPT" "$PROMPT_FILE" "$count" <<'PY'
import json, csv, sys
from pathlib import Path

target_dir, scorer_dir, ssim_out, summary_path, score_root = map(Path, sys.argv[1:6])
target_name, scorer_name = sys.argv[6:8]
draft_ckpt, scorer_ckpt, prompt_file = map(Path, sys.argv[8:11])
prompt_count = int(sys.argv[11])

def load_causvid(name: str):
    path = score_root / name / "summary.json"
    data = json.load(open(path))
    dims = data["dimensions"]
    row = {}
    for key in ("temporal_quality", "frame_wise_quality", "text_alignment"):
        row[key] = dims[key]["score"]
        for sub, value in dims[key]["subdimensions"].items():
            row[sub] = value
    return row

def gen_summary(directory: Path):
    return json.load(open(directory / "generation_stats" / "summary.json"))

def commit_tag(directory: Path):
    path = next((directory / "generation_stats").glob("p00000*.json"))
    payload = json.load(open(path))
    run = (payload.get("generation_identity") or {}).get("run") or {}
    return run.get("target_commit"), payload.get("sampling_seed_policy")

ssim = json.load(open(ssim_out / "summary.json"))
target_gen, scorer_gen = gen_summary(target_dir), gen_summary(scorer_dir)
target_commit, target_seed = commit_tag(target_dir)
scorer_commit, scorer_seed = commit_tag(scorer_dir)
draft_blocks = scorer_gen["selected_draft_blocks"]
target_blocks = scorer_gen["selected_target_blocks"]
target_scores = load_causvid(target_name)
scorer_scores = load_causvid(scorer_name)

def base_row(method, draft, scorer, seed, commit, gen, scores, ssim_pack=None):
    row = {
        "method": method,
        "draft": draft,
        "scorer": scorer,
        "sampling_seed_policy": seed,
        "target_commit": commit,
        "prompt_suite": prompt_file.stem,
        "prompt_count": prompt_count,
        "temporal_quality": scores["temporal_quality"],
        "frame_wise_quality": scores["frame_wise_quality"],
        "text_alignment": scores["text_alignment"],
        "subject_consistency": scores["subject_consistency"],
        "background_consistency": scores["background_consistency"],
        "motion_smoothness": scores["motion_smoothness"],
        "dynamic_degree": scores["dynamic_degree"],
        "aesthetic_quality": scores["aesthetic_quality"],
        "imaging_quality": scores["imaging_quality"],
        "overall_consistency": scores["overall_consistency"],
        "clip_score": scores["clip_score"],
        "ssim": "" if ssim_pack is None else ssim_pack["mean_of_video_ssim"],
        "psnr": "" if ssim_pack is None else ssim_pack["mean_of_video_psnr"],
        "lpips": "" if ssim_pack is None else ssim_pack["mean_of_video_lpips"],
        "draft_ratio": 0.0 if method == "target_only" else draft_blocks / (draft_blocks + target_blocks),
        "accept_excl_opening": gen.get("acceptance_rate_excluding_opening"),
        "draft_blocks": gen.get("selected_draft_blocks"),
        "target_blocks": gen.get("selected_target_blocks"),
        "video_dir": str(target_dir if method == "target_only" else scorer_dir),
    }
    return row

rows = [
    base_row("target_only", "-", "-", target_seed, target_commit, target_gen, target_scores),
    base_row(
        "draft+scorer",
        draft_ckpt.stem,
        scorer_ckpt.stem,
        scorer_seed,
        scorer_commit,
        scorer_gen,
        scorer_scores,
        ssim,
    ),
]
fields = list(rows[0].keys())
with open(summary_path, "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
print("SUMMARY", summary_path)
for row in rows:
    print(json.dumps(row, ensure_ascii=False, indent=2))
PY

echo "=== CAUSVID128 EVAL DONE $(date '+%F %T') ==="
echo "summary=$SUMMARY"
echo "log=$RUN_LOG"

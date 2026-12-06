#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
pipeline="$1"
shift
stage="${1:-all}"

usage() {
  local stages='inference|models|release|prompts|eval|all'
  [[ "$pipeline" != 14B ]] || stages+='|eval-full'
  echo "Usage: $pipeline/setup.sh [$stages]"
  echo "  inference  Prepare upstream models and the released Draft and verifier."
  echo "  models     Download model weights and cache LPIPS."
  echo "  release    Download the Draft and verifier from Hugging Face or reuse a local pair."
  echo "  prompts    Download VidProm training prompts."
  echo "  eval       Prepare the default benchmark for this pipeline."
  echo "  all        Prepare models, prompts, and evaluation assets."
  if [[ "$pipeline" == 14B ]]; then
    echo "  eval-full  Prepare full 16-dimension VBench, weights and prompt metadata."
  fi
}

setup_eval() {
  VBENCH_PROFILE="$1" bash evaluation/prepare_vbench.sh
}

profile=full
[[ "$pipeline" != H3 ]] || profile=competition
[[ $# -le 1 ]] || { usage >&2; exit 2; }
if [[ "$stage" != -h && "$stage" != --help ]]; then
  source "$ROOT/scripts/load_run_config.sh"
  load_run_config "$ROOT/$pipeline/configs/run.yaml" setup
fi
if [[ "$stage" == inference ]]; then
  bash scripts/prepare_models.sh "$pipeline" --skip-lpips
  stage=release
fi
case "$stage" in
  -h|--help) usage ;;
  models) exec bash scripts/prepare_models.sh "$pipeline" ;;
  prompts) exec bash scripts/download_prompts.sh ;;
  eval) setup_eval "$profile" ;;
  eval-full)
    [[ "$pipeline" == 14B ]] || { usage >&2; exit 2; }
    setup_eval full
    ;;
  release)
    source "$ROOT/scripts/release_weights.sh"
    select_release_checkpoints "$pipeline"
    if [[ -s "$release_draft" && -s "$release_scorer" &&
          ( -z "${MODELSCOPE_REPO:-}" || "$release_draft" == */"$release_draft_name" ) ]]; then
      printf '%s checkpoints:\n  %s\n  %s\n' "$pipeline" "$release_draft" "$release_scorer"
      exit 0
    fi
    if [[ -z "${MODELSCOPE_REPO:-}" ]]; then
      if command -v hf >/dev/null 2>&1; then
        hf_download=(hf download)
      elif command -v huggingface-cli >/dev/null 2>&1; then
        hf_download=(huggingface-cli download)
      else
        echo "Install requirements.txt to use the Hugging Face CLI." >&2
        exit 1
      fi
      "${hf_download[@]}" "$release_repo" "$release_draft_name" "$release_scorer_name" \
        --local-dir "$release_directory"
      for file in "$release_draft_name" "$release_scorer_name"; do
        [[ -s "$release_directory/$file" ]] || { echo "Missing checkpoint: $release_directory/$file" >&2; exit 1; }
      done
      printf '%s checkpoints:\n  %s\n  %s\n' "$pipeline" "$release_draft" "$release_scorer"
      exit 0
    fi
    release_dir="${FINAL_14B_DIR:-my/checkpoints/final-14B}"
    checkpoint_dir="$release_dir"
    files=(draft_step_0022500.pt draft_step_0022500_final.pt)
    include=("${files[@]}" "$LEGACY_14B_SCORER_GLOB")
    if [[ "$pipeline" == H3 ]]; then
      bundle="$H3_LEGACY_BUNDLE"
      checkpoint_dir="${H3_RELEASE_DIR:-$release_dir/$bundle}"
      files=(draft_step_0008499.pt scorer_step_0000539.pt)
      include=("$bundle/${files[0]}" "$bundle/${files[1]}")
    fi
    missing=()
    for file in "${files[@]}"; do
      [[ -s "$checkpoint_dir/$file" ]] || missing+=("$checkpoint_dir/$file")
    done
    if [[ "$pipeline" == 14B ]] && ! find_legacy_14b_scorer "$checkpoint_dir" >/dev/null; then
      missing+=("$checkpoint_dir/$LEGACY_14B_SCORER_GLOB")
    fi
    if (( ${#missing[@]} > 0 )); then
      if [[ "$pipeline" == H3 && -n "${H3_RELEASE_DIR:-}" ]]; then
        printf 'Expected H3 checkpoint pair at %s and %s\n' "$release_draft" "$release_scorer" >&2
        exit 1
      fi
      command -v modelscope >/dev/null 2>&1 || {
        echo "Install the ModelScope CLI to download the release checkpoints." >&2
        exit 1
      }
      if ! modelscope download --model "$MODELSCOPE_REPO" --include "${include[@]}" \
        --local_dir "$release_dir"; then
        if [[ "$pipeline" == H3 ]]; then
          echo "Set H3_RELEASE_DIR to a local directory containing the matching H3 Draft and scorer." >&2
        fi
        exit 1
      fi
    fi
    for file in "${files[@]}"; do
      if [[ ! -s "$checkpoint_dir/$file" ]]; then
        echo "Missing checkpoint after ModelScope download: $checkpoint_dir/$file" >&2
        if [[ "$pipeline" == H3 ]]; then
          echo "Set H3_RELEASE_DIR to a local directory containing the matching H3 Draft and scorer." >&2
        fi
        exit 1
      fi
    done
    if [[ "$pipeline" == 14B ]] && ! find_legacy_14b_scorer "$checkpoint_dir" >/dev/null; then
      echo "Expected one 14B verifier matching $checkpoint_dir/$LEGACY_14B_SCORER_GLOB" >&2
      exit 1
    fi
    echo "$pipeline checkpoints are available in $checkpoint_dir"
    ;;
  all)
    bash scripts/prepare_models.sh "$pipeline"
    bash scripts/download_prompts.sh
    setup_eval "$profile"
    ;;
  *) usage >&2; exit 2 ;;
esac

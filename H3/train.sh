#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
implementation="$ROOT/H3/src"
stage="${1:---help}"
usage() {
  echo 'Usage: H3/train.sh {dataset|mapper|draft|scorer|export}'
  echo 'Configure the workflow in H3/configs/. Export is optional.'
}
[[ $# -le 1 ]] || { usage >&2; exit 2; }
case "$stage" in
  -h|--help) usage; exit 0 ;;
  dataset|mapper|draft|scorer|export) ;;
  *) usage >&2; exit 2 ;;
esac
source "$ROOT/scripts/load_run_config.sh"
load_run_config "$ROOT/H3/configs/run.yaml" "$stage"
case "$stage" in
  dataset) exec bash "$implementation/build_dataset.sh" ;;
  mapper) exec bash "$implementation/train_mapper.sh" ;;
  draft) WATCH="${WATCH:-0}" exec bash "$implementation/train_draft.sh" ;;
  export|scorer)
    source "$ROOT/scripts/checkpoints.sh"
    training_dir="${TRAINING_DIR:-$ROOT/my/logs/h3_wan_speculative/draft_sol_fusion_final32_ddp}"
    if [[ "$stage" == export ]]; then
      checkpoint_or_latest TRAINING_CHECKPOINT "$training_dir" draft
      exec bash "$implementation/export.sh"
    fi
    checkpoint_or_latest CHECKPOINT "$training_dir" draft
    exec bash "$implementation/train_scorer.sh"
    ;;
esac

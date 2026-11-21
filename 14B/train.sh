#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
implementation="$ROOT/14B/src"
stage="${1:---help}"
usage() {
  echo 'Usage: 14B/train.sh {dataset|draft|export|scorer}'
  echo 'Configure the workflow in 14B/configs/run.yaml, draft.yaml and scorer.yaml.'
}
[[ $# -le 1 ]] || { usage >&2; exit 2; }
case "$stage" in
  -h|--help) usage; exit 0 ;;
  dataset|draft|export|scorer) ;;
  *) usage >&2; exit 2 ;;
esac
source "$ROOT/scripts/load_run_config.sh"
load_run_config "$ROOT/14B/configs/run.yaml" "$stage"
case "$stage" in
  dataset) exec bash "$implementation/build_dataset.sh" ;;
  draft) exec bash "$implementation/train_draft.sh" ;;
  export)
    source "$ROOT/scripts/checkpoints.sh"
    checkpoint_or_latest TRAINING_CHECKPOINT \
      "${TRAINING_DIR:-$ROOT/my/logs/self_forcing_v9_draft-final_30_lora_final32}" draft
    exec bash "$implementation/export.sh"
    ;;
  scorer) exec bash "$implementation/train_scorer.sh" ;;
esac

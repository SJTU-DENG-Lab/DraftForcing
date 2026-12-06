#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
usage() {
  echo 'Usage: 14B/infer.sh [--gpu ID] [--prompt TEXT | --prompt-index N] [--seed N] [--output FILE]'
  echo 'Set FINAL_CHECKPOINT and SCORER_CHECKPOINT to use a custom checkpoint pair.'
}
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
esac
source "$ROOT/scripts/infer_options.sh"
parse_infer_options CUDA_VISIBLE_DEVICES "$@"
source "$ROOT/scripts/load_run_config.sh"
load_run_config "$ROOT/14B/configs/run.yaml" infer
if [[ "${SCORER_CHECKPOINT:-}" == latest ]]; then
  source "$ROOT/scripts/checkpoints.sh"
  checkpoint_or_latest SCORER_CHECKPOINT \
    "${SCORER_DIR:-$ROOT/my/logs/self_forcing_v9_draft-final/anchor_gap}" discrepancy_head
fi
source "$ROOT/scripts/release_weights.sh"
use_14b_release_weights
exec bash "$ROOT/14B/src/infer.sh"

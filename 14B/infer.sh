#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
usage() {
  echo 'Usage: 14B/infer.sh [--help]'
  echo 'Set PROMPT_INDEX, SEED, FINAL_CHECKPOINT, SCORER_CHECKPOINT, or OUTPUT via the environment.'
}
[[ $# -le 1 ]] || { usage >&2; exit 2; }
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  '') ;;
  *) usage >&2; exit 2 ;;
esac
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

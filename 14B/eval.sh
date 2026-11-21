#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mode="${1:-vbench}"
usage() {
  echo 'Usage: 14B/eval.sh [vbench|dynamic]'
  echo 'vbench: standard 16 dimensions. dynamic: 100bench dynamic_degree.'
}
[[ $# -le 1 ]] || { usage >&2; exit 2; }
case "$mode" in
  -h|--help) usage; exit 0 ;;
  vbench|dynamic) ;;
  *) usage >&2; exit 2 ;;
esac
source "$ROOT/scripts/load_run_config.sh"
load_run_config "$ROOT/14B/configs/run.yaml" "$mode"
if [[ "${SCORER_CHECKPOINT:-}" == latest ]]; then
  source "$ROOT/scripts/checkpoints.sh"
  checkpoint_or_latest SCORER_CHECKPOINT \
    "${SCORER_DIR:-$ROOT/my/logs/self_forcing_v9_draft-final/anchor_gap}" discrepancy_head
fi
source "$ROOT/scripts/release_weights.sh"
FINAL_CHECKPOINT="${CHECKPOINT:-${FINAL_CHECKPOINT:-}}"
use_14b_release_weights draft_step_0022500.pt
CHECKPOINT="$FINAL_CHECKPOINT" exec bash "$ROOT/14B/src/eval_${mode}.sh"

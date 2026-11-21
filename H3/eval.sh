#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
usage() {
  echo 'Usage: H3/eval.sh [moviegen128]'
  echo 'Compare the native Target and Draft + scorer on MovieGen using H3/configs/run.yaml.'
}
[[ $# -le 1 ]] || { usage >&2; exit 2; }
case "${1:-moviegen128}" in
  -h|--help) usage; exit 0 ;;
  moviegen128) ;;
  *) usage >&2; exit 2 ;;
esac
source "$ROOT/scripts/load_run_config.sh"
load_run_config "$ROOT/H3/configs/run.yaml" moviegen128
source "$ROOT/scripts/checkpoints.sh"
source "$ROOT/scripts/release_weights.sh"
use_h3_release_weights
checkpoint_or_latest CHECKPOINT \
  "${TRAINING_DIR:-$ROOT/my/logs/h3_wan_speculative/draft_sol_fusion_final32_ddp}" draft
checkpoint_or_latest SCORER_CHECKPOINT \
  "${SCORER_DIR:-$ROOT/my/logs/h3_wan_speculative/scorer_sol_fusion_anchor_gap_budget16_batch8}" scorer
exec bash "$ROOT/H3/src/eval_moviegen.sh"

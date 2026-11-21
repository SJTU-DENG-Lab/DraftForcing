#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mode="${1:-draft}"
usage() {
  echo 'Usage: H3/infer.sh [draft|exported]'
  echo 'Configure the prompt, checkpoints and runtime options in H3/configs/run.yaml.'
}
[[ $# -le 1 ]] || { usage >&2; exit 2; }
case "$mode" in
  -h|--help) usage; exit 0 ;;
  draft|exported) ;;
  *) usage >&2; exit 2 ;;
esac
source "$ROOT/scripts/load_run_config.sh"
load_run_config "$ROOT/H3/configs/run.yaml" infer
if [[ "$mode" == exported ]]; then
  exec bash "$ROOT/H3/src/infer_exported.sh"
fi
source "$ROOT/scripts/release_weights.sh"
use_h3_release_weights
exec bash "$ROOT/H3/src/infer.sh"

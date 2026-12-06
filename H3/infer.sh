#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mode=draft
usage() {
  echo 'Usage: H3/infer.sh [draft|exported] [--gpu ID] [--prompt TEXT | --prompt-index N] [--seed N] [--output FILE]'
  echo 'For multiple GPUs and custom checkpoints, set options in H3/configs/run.yaml.'
}
case "${1:-}" in
  draft|exported) mode="$1"; shift ;;
esac
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
esac
source "$ROOT/scripts/infer_options.sh"
parse_infer_options GPU_IDS "$@"
source "$ROOT/scripts/load_run_config.sh"
load_run_config "$ROOT/H3/configs/run.yaml" infer
if [[ "$mode" == exported ]]; then
  exec bash "$ROOT/H3/src/infer_exported.sh"
fi
source "$ROOT/scripts/release_weights.sh"
use_h3_release_weights
exec bash "$ROOT/H3/src/infer.sh"

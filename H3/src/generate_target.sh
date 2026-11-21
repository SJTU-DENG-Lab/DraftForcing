#!/usr/bin/env bash
# The native video-only H3 reference for MovieGen.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
CONFIG="${CONFIG:-$ROOT/H3/configs/draft.yaml}"
TARGET_ONLY=1
USE_SCORER=0
PAIRED_TARGET=0
AV_MODE=video_only
SAVE_OPENING_TARGET="${SAVE_OPENING_TARGET:-1}"
source "$HERE/generate_videos.sh"

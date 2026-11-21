#!/usr/bin/env bash
# Prepare VBench weights and prompt metadata in the repository cache.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

HF_ENDPOINT_URL="${HF_ENDPOINT:-https://huggingface.co}"

VBENCH_WEIGHT_REPO="dc-ai/vbench_pretrained_models"

VBENCH_HOME="$REPO_ROOT/my/cache/vbench_home"
VBENCH_CACHE="$VBENCH_HOME/.cache/vbench"

HF_HOME_DIR="$REPO_ROOT/my/cache/huggingface"
HF_HUB_CACHE_DIR="$HF_HOME_DIR/hub"

PROMPT_OUTPUT_DIR="$REPO_ROOT/evaluation/vbench_prompts"
PYTHON_FILE="$REPO_ROOT/evaluation/prepare_vbench.py"
SELF_FORCING_COMMIT="33593df3e81fa3ec10239271dd2c100facac6de1"
SELF_FORCING_RAW="https://raw.githubusercontent.com/guandeh17/Self-Forcing/$SELF_FORCING_COMMIT/prompts/vbench"
SELF_FORCING_ORIGINAL="$PROMPT_OUTPUT_DIR/all_dimension.txt"
SELF_FORCING_EXTENDED="$PROMPT_OUTPUT_DIR/all_dimension_extended.txt"

DOWNLOAD_WEIGHTS="${DOWNLOAD_WEIGHTS:-1}"
VBENCH_PROFILE="${VBENCH_PROFILE:-full}"
MODEL_DIRS=(ViCLIP aesthetic_model amt_model clip_model dino_model pyiqa_model raft_model)
case "$VBENCH_PROFILE" in
    full) MODEL_DIRS+=(caption_model grit_model umt_model) ;;
    competition) ;;
    *) echo "Unknown VBENCH_PROFILE: $VBENCH_PROFILE" >&2; exit 2 ;;
esac

PYTHON_BIN="$(command -v python)"

export PYTHONNOUSERSITE=1

export HOME="$VBENCH_HOME"

export HF_ENDPOINT="$HF_ENDPOINT_URL"
export HF_HOME="$HF_HOME_DIR"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE_DIR"

export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=120
export HF_HUB_ETAG_TIMEOUT=120

mkdir -p \
    "$VBENCH_CACHE" \
    "$HF_HOME_DIR" \
    "$HF_HUB_CACHE_DIR" \
    "$PROMPT_OUTPUT_DIR"


"$PYTHON_BIN" -c 'from importlib.metadata import version; assert version("vbench") == "0.1.5"' || {
    echo "Install VBench first: python -m pip install --no-deps vbench==0.1.5" >&2
    exit 1
}

if [[ "$DOWNLOAD_WEIGHTS" == "1" ]]; then

    echo "Downloading $VBENCH_PROFILE VBench weights"
    SNAPSHOT_PATH_FILE="$(mktemp)"

    "$PYTHON_BIN" - "$SNAPSHOT_PATH_FILE" "$VBENCH_WEIGHT_REPO" "${MODEL_DIRS[@]}" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

output_file = Path(sys.argv[1])

snapshot = snapshot_download(
    repo_id=sys.argv[2],
    allow_patterns=[f"{directory}/**" for directory in sys.argv[3:]],
    max_workers=4,
)

output_file.write_text(snapshot)

print()
print("Download finished.")
print("Snapshot:", snapshot)
PY

    SNAPSHOT_DIR="$(cat "$SNAPSHOT_PATH_FILE")"
    rm -f "$SNAPSHOT_PATH_FILE"

    if [[ ! -d "$SNAPSHOT_DIR" ]]; then
        echo "[ERROR] HF snapshot 不存在："
        echo "$SNAPSHOT_DIR"
        exit 1
    fi

    echo
    echo "Snapshot directory:"
    echo "$SNAPSHOT_DIR"


    # ======================== 链接给 VBench ========================

    echo
    echo "Link weights -> $VBENCH_CACHE"

    for DIR_NAME in "${MODEL_DIRS[@]}"; do

        SRC="$SNAPSHOT_DIR/$DIR_NAME"
        DST="$VBENCH_CACHE/$DIR_NAME"

        if [[ ! -e "$SRC" ]]; then
            echo "Missing required directory in VBench snapshot: $DIR_NAME" >&2
            exit 1
        elif [[ -e "$DST" && ! -L "$DST" ]]; then
            echo "[KEEP] Existing VBench cache: $DST"
        else
            ln -sfnT "$SRC" "$DST"
            echo "[OK] $DIR_NAME"
        fi

    done

fi


# ======================== 导出 prompts ========================

if [[ "$VBENCH_PROFILE" == full ]]; then
    echo "Downloading the official Self-Forcing VBench prompt pairs at $SELF_FORCING_COMMIT"
    curl -fL --retry 3 --connect-timeout 20 \
        "$SELF_FORCING_RAW/all_dimension.txt" \
        -o "$SELF_FORCING_ORIGINAL"
    curl -fL --retry 3 --connect-timeout 20 \
        "$SELF_FORCING_RAW/all_dimension_extended.txt" \
        -o "$SELF_FORCING_EXTENDED"

    "$PYTHON_BIN" "$PYTHON_FILE" \
        --output-dir "$PROMPT_OUTPUT_DIR" \
        --self-forcing-original "$SELF_FORCING_ORIGINAL" \
        --self-forcing-extended "$SELF_FORCING_EXTENDED"
fi


# ======================== 最终检查 ========================

echo
echo "============================================================"
echo "检查 VBench 权重目录"
echo "============================================================"

find "$VBENCH_CACHE" \
    -maxdepth 1 \
    -mindepth 1 \
    -printf '%f -> %l\n' \
    2>/dev/null || true


echo
echo "============================================================"
echo "VBench 准备完成"
echo "============================================================"
echo "Python:"
echo "  $PYTHON_BIN"
echo
echo "VBench:"
echo "  $VBENCH_CACHE"
echo
echo "HuggingFace cache:"
echo "  $HF_HUB_CACHE_DIR"
echo
if [[ "$VBENCH_PROFILE" == full ]]; then
    echo "Prompts:"
    echo "  $PROMPT_OUTPUT_DIR"
fi
echo "============================================================"

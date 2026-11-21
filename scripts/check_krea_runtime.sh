#!/usr/bin/env bash
# Verify the vendored Krea runtime used by Self-Forcing.
#
# Do not clone, fetch, or checkout here. The required runtime source is tracked
# directly in this repository because v9 and frame-prefix evaluation depend on
# committed compatibility fixes around it. Replacing it with an upstream clone
# can silently remove those fixes while leaving the Python import paths valid.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="$SCRIPT_DIR/../vendor/krea"

required=(
  pipeline/causal_inference.py
  utils/wan_wrapper.py
  wan/modules/attention.py
  wan/modules/causal_model.py
  wan/modules/model.py
  wan/modules/vae.py
)
for path in "${required[@]}"; do
  [[ -f "$RUNTIME_DIR/$path" ]] || {
    echo "缺少受版本控制的 Krea runtime 文件: $RUNTIME_DIR/$path" >&2
    echo "请先恢复当前仓库的已提交文件；本脚本不会从远端覆盖代码。" >&2
    exit 1
  }
done

echo "Vendored Krea runtime verified: $RUNTIME_DIR"

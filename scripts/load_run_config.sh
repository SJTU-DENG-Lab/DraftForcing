# Load launcher options after cd to the repo root. Explicit environment values win.
load_run_config() {
  local path="$1" stage="$2" assignments name value
  assignments="$(python "$ROOT/scripts/run_config.py" "${RUN_CONFIG:-$path}" "$stage")" || return
  while IFS=$'\t' read -r name value; do
    if [[ -n "$name" && ! -v "$name" ]]; then
      export "$name=$value"
    fi
  done <<< "$assignments"
}

# Set the requested environment variable from a checkpoint directory if absent.
checkpoint_or_latest() {
  local variable="$1" directory="$2" prefix="$3"
  local path basename latest='' latest_step=-1 step
  [[ -z "${!variable:-}" || "${!variable}" == latest ]] || return 0
  for path in "$directory"/"${prefix}"_step_*.pt; do
    [[ -f "$path" ]] || continue
    basename="${path##*/}"
    step="${basename#"${prefix}_step_"}"
    step="${step%.pt}"
    [[ "$step" =~ ^[0-9]+$ ]] || continue
    if (( 10#$step > latest_step )); then
      latest_step=$((10#$step))
      latest="$path"
    fi
  done
  if [[ -z "$latest" ]]; then
    printf 'No %s checkpoints in %s. Train this stage or set %s.\n' "$prefix" "$directory" "$variable" >&2
    return 1
  fi
  export "$variable=$latest"
}

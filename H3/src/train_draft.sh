#!/usr/bin/env bash
# History adapter + Wan LoRA, with the pretrained Sol mapper always frozen.
# Original final32 Flow/Delta/LPIPS plus Draft error through the fixed mapper.
# One Draft DDP replica and frozen mapper per GPU. Offline history reads saved h3_hidden;
# live_target_commit instead loads one independent H3 replica per GPU.
# MAPPER_INIT is the decoder_1 final checkpoint. Later decoder_2 files in the
# same directory are third-stage weights and must not replace this mapper.
#
# Resume:
#   RESUME=<path>   use that training checkpoint
#   RESUME=latest   (default) newest draft_step_*.pt under OUTPUT, else scratch
#   RESUME=scratch  force a fresh run
#
# Watch:
#   WATCH=1         (default) if the training process exits, start it again
#                   from the newest draft_step_*.pt under OUTPUT
#   WATCH=0         run once
#   WATCH_DELAY=30  seconds to wait before a restart
# A stop signal to this script (stop_train.sh included) does not restart.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"
CONFIG="${CONFIG:-$ROOT/H3/configs/draft.yaml}"
OUTPUT="${OUTPUT:-$ROOT/my/logs/h3_wan_speculative/draft_sol_fusion_final32_ddp}"
RESUME="${RESUME:-latest}"
WARM_START="${WARM_START:-}"
GPU_IDS="${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
WATCH="${WATCH:-1}"
WATCH_DELAY="${WATCH_DELAY:-30}"
[[ "$WATCH" == 0 || "$WATCH" == 1 ]] || { echo "WATCH 必须为 0 或 1" >&2; exit 1; }
[[ "$WATCH_DELAY" =~ ^[0-9]+$ ]] || { echo "WATCH_DELAY 必须为非负整数秒" >&2; exit 1; }
mkdir -p "$OUTPUT"
INITIAL_RESUME="$RESUME"
stop_requested=0
child_pid=""

on_stop() {
  stop_requested=1
  printf 'watch: stop requested, training will not restart.\n' >&2
  if [[ -n "$child_pid" ]]; then
    kill -TERM "$child_pid" 2>/dev/null || true
  fi
}
trap on_stop INT TERM

prepare_launch_args() {
  local resume_source="$1"
  extra=()
  if [[ "$resume_source" == "scratch" || "$resume_source" == "none" ]]; then
    printf 'RESUME=%s, training from scratch.\n' "$resume_source"
  elif [[ "$resume_source" == "latest" ]]; then
    local latest
    latest="$(ls -1 "$OUTPUT"/draft_step_*.pt 2>/dev/null | sort | tail -n 1 || true)"
    if [[ -n "$latest" ]]; then
      extra=(--resume "$latest")
      printf 'resume latest checkpoint: %s\n' "$latest"
    else
      printf 'no draft checkpoint under %s; training from scratch.\n' "$OUTPUT"
    fi
  else
    [[ -f "$resume_source" ]] || { echo "找不到 RESUME checkpoint: $resume_source" >&2; return 1; }
    extra=(--resume "$resume_source")
    printf 'resume checkpoint: %s\n' "$resume_source"
  fi
  if [[ -n "$WARM_START" ]]; then
    [[ ${#extra[@]} -eq 0 ]] || { echo "WARM_START 需要 RESUME=scratch" >&2; return 1; }
    [[ -f "$WARM_START" ]] || { echo "缺少 WARM_START checkpoint" >&2; return 1; }
    extra+=(--warm-start "$WARM_START")
  fi
  if [[ -n "$WARM_START" || ${#extra[@]} -eq 0 ]]; then
    MAPPER_INIT="${MAPPER_INIT:-$ROOT/my/logs/h3_wan_speculative/mapper_sol_v2/mapper_step_0022499.pt}"
    [[ -f "$MAPPER_INIT" ]] || { echo "缺少 mapper 检查点: $MAPPER_INIT" >&2; return 1; }
    extra+=(--mapper "$MAPPER_INIT")
    printf 'frozen Sol mapper: %s\n' "$MAPPER_INIT"
  else
    printf 'frozen Sol mapper restored from the draft checkpoint.\n'
    if [[ -n "${MAPPER_INIT:-}" ]]; then
      [[ -f "$MAPPER_INIT" ]] || { echo "缺少 mapper 检查点: $MAPPER_INIT" >&2; return 1; }
      extra+=(--mapper "$MAPPER_INIT")
    fi
  fi
}

run_training() {
  export GPU_IDS CONFIG OUTPUT HERE ROOT PYTHON
  if [[ "$WATCH" == 1 ]] && command -v setsid >/dev/null 2>&1; then
    # The training session is separate, so a signal delivered to its workers
    # leaves this loop alive to resume from the newest checkpoint.
    export -f launch_ddp resolve_master_addr
    setsid bash -c 'launch_ddp "$0" "$@"' "$HERE/train_draft.py" "${extra[@]}" &
    child_pid=$!
    set +e
    wait "$child_pid"
    local status=$?
    child_pid=""
    return "$status"
  fi
  set +e
  launch_ddp "$HERE/train_draft.py" "${extra[@]}"
  local status=$?
  return "$status"
}

attempt=0
status=0
while true; do
  attempt=$((attempt + 1))
  if [[ "$attempt" -eq 1 ]]; then
    prepare_launch_args "$INITIAL_RESUME"
  else
    printf 'watch: training process stopped (status=%s). resume the newest checkpoint.\n' "$status"
    prepare_launch_args latest
  fi
  printf 'watch: start attempt %s\n' "$attempt"
  set +e
  run_training
  status=$?
  set -e
  if [[ "$stop_requested" == 1 || "$WATCH" != 1 || "$status" == 0 ]]; then
    exit "$status"
  fi
  printf 'watch: next attempt in %ss\n' "$WATCH_DELAY"
  sleep "$WATCH_DELAY" &
  set +e
  wait $!
  set -e
  if [[ "$stop_requested" == 1 ]]; then
    exit "$status"
  fi
done

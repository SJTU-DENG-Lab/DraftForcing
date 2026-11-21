DRAFT_FORCING_DIR="${DRAFT_FORCING_DIR:-../checkpoint/Draft_Forcing}"
H3_LEGACY_BUNDLE=h3_wan_sol_fusion_final32_draft8499_scorer539
LEGACY_14B_SCORER_GLOB='discrepancy_head_step_0000699_*.pt'

find_legacy_14b_scorer() {
  local candidate
  local -a matches=()
  for candidate in "$1"/$LEGACY_14B_SCORER_GLOB; do
    [[ ! -s "$candidate" ]] || matches+=("$candidate")
  done
  [[ ${#matches[@]} -eq 1 ]] || return 1
  printf '%s\n' "${matches[0]}"
}

# Public launchers enter the repository root before selecting checkpoints.
# Keep the older download layout available for existing ModelScope caches.
select_release_checkpoints() {
  local directory legacy_dir legacy_draft legacy_scorer
  legacy_dir="${FINAL_14B_DIR:-my/checkpoints/final-14B}"
  if [[ "$1" == H3 ]]; then
    directory="${H3_RELEASE_DIR:-$DRAFT_FORCING_DIR}"
    legacy_dir="${H3_RELEASE_DIR:-$legacy_dir/$H3_LEGACY_BUNDLE}"
    release_draft="$directory/RAVEN-H3_Draft.pt"
    release_scorer="$directory/RAVEN-H3_Verifier.pt"
    legacy_draft=draft_step_0008499.pt
    legacy_scorer="$legacy_dir/scorer_step_0000539.pt"
  else
    directory="${FINAL_14B_DIR:-$DRAFT_FORCING_DIR}"
    release_draft="$directory/SelfForcing14B_Draft.pt"
    release_scorer="$directory/SelfForcing14B_Verifier.pt"
    legacy_draft="${2:-draft_step_0022500_final.pt}"
    legacy_scorer="$(find_legacy_14b_scorer "$legacy_dir" || true)"
  fi
  if [[ ! -f "$release_draft" && ! -f "$release_scorer" &&
        -f "$legacy_dir/$legacy_draft" && -f "$legacy_scorer" ]]; then
    release_draft="$legacy_dir/$legacy_draft"
    release_scorer="$legacy_scorer"
  fi
}

use_14b_release_weights() {
  local release_draft release_scorer
  select_release_checkpoints 14B "${1:-}"
  export FINAL_CHECKPOINT="${FINAL_CHECKPOINT:-$release_draft}"
  if [[ "$FINAL_CHECKPOINT" == "$release_draft" || "$FINAL_CHECKPOINT" -ef "$release_draft" ]]; then
    [[ -f "$release_draft" ]] || { echo "Missing release Draft: $release_draft. Run 14B/setup.sh release or set FINAL_CHECKPOINT." >&2; return 1; }
    export SCORER_CHECKPOINT="${SCORER_CHECKPOINT-$release_scorer}"
    if [[ "$SCORER_CHECKPOINT" == "$release_scorer" || "$SCORER_CHECKPOINT" -ef "$release_scorer" ]]; then
      [[ -f "$release_scorer" ]] || { echo "Missing bundle checkpoint: $release_scorer" >&2; return 1; }
      export SCORER_THRESHOLD="${SCORER_THRESHOLD-0.25}"
      export DRAFT_CHUNKS_AFTER_TARGET="${DRAFT_CHUNKS_AFTER_TARGET:-all}"
    fi
  fi
}

use_h3_release_weights() {
  local release_draft release_scorer
  select_release_checkpoints H3
  export CHECKPOINT="${CHECKPOINT:-$release_draft}"
  if [[ "$CHECKPOINT" == "$release_draft" || "$CHECKPOINT" -ef "$release_draft" ]]; then
    [[ -f "$release_draft" ]] || { echo "Missing release Draft: $release_draft. Set DRAFT_FORCING_DIR, H3_RELEASE_DIR, or CHECKPOINT." >&2; return 1; }
    export SCORER_CHECKPOINT="${SCORER_CHECKPOINT:-$release_scorer}"
  fi
}

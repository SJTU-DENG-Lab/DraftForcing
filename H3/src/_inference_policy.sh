# Latest v9-new policy, shared by every H3 speculative inference launcher.
# USE_SCORER=0 explicitly selects fixed-K. SCORER_THRESHOLD='' uses saved value.
if [[ "${TARGET_ONLY:-0}" == 1 || "${PAIRED_TARGET:-0}" == 1 || "${USE_SCORER:-1}" == 0 ]]; then
  SCORER_CHECKPOINT=""
  SCORER_THRESHOLD=""
  DRAFT_BLOCKS="${DRAFT_BLOCKS:-3}"
  SCORER_RMSE_BUDGET=0
  SCORER_RMSE_BUDGET_MODE="${SCORER_RMSE_BUDGET_MODE:-next_target}"
else
  SCORER_CHECKPOINT="${SCORER_CHECKPOINT:-latest}"
  SCORER_THRESHOLD="${SCORER_THRESHOLD-0.25}"
  DRAFT_BLOCKS="${DRAFT_BLOCKS:-all}"
  SCORER_RMSE_BUDGET="${SCORER_RMSE_BUDGET:-3.0}"
  SCORER_RMSE_BUDGET_MODE="${SCORER_RMSE_BUDGET_MODE:-next_target}"
  if [[ "$SCORER_CHECKPOINT" == latest ]]; then
    SCORER_DIR="${SCORER_DIR:-$ROOT/my/logs/h3_wan_speculative/scorer_sol_fusion_anchor_gap_budget16_batch8}"
    SCORER_CHECKPOINT="$(ls -1 "$SCORER_DIR"/scorer_step_*.pt 2>/dev/null | sort | tail -n 1 || true)"
  fi
  [[ -n "$SCORER_CHECKPOINT" && -f "$SCORER_CHECKPOINT" ]] || {
    echo "缺少 on-policy 打分头；先运行 H3/train.sh scorer，或设置 SCORER_CHECKPOINT。固定 K 实验使用 USE_SCORER=0。" >&2
    exit 1
  }
fi
POLICY_TAG="fixed_k${DRAFT_BLOCKS}"
if [[ -n "$SCORER_CHECKPOINT" ]]; then
  POLICY_TAG="scorer_$(basename "$SCORER_CHECKPOINT" .pt)_k${DRAFT_BLOCKS}_th${SCORER_THRESHOLD:-saved}_rmse${SCORER_RMSE_BUDGET}_${SCORER_RMSE_BUDGET_MODE}"
fi

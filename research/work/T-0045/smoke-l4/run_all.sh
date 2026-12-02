#!/usr/bin/env bash
# L4 smoke and timing of shampoo_refresh on Dense42M (T-0045): one process per schedule mode.
# Every mode is registered as a trial attempt just before it starts, recorded running / ended, and
# its manifest is imported; every rl exit code is checked.
#
#   research/work/T-0045/smoke-l4/run_all.sh                  # all eight modes, 20 untimed + 200 timed steps
#   MODES="F_K8 every" TIMED_every=20 research/work/T-0045/smoke-l4/run_all.sh
#
# Outputs: $OUT/<mode>/{result.json,steps.jsonl,reports.jsonl,manifest.json}, $OUT/<mode>.log
set -u -o pipefail
cd "$(git rev-parse --show-toplevel)" || exit 1
RL=/home/yu/.claude/plugins/cache/smooth-research/smooth-research/0.8.0/bin/rl
OUT=${OUT:-/home/yu/workspace/llm-opt-runs/T-0045/smoke-l4}
export TMPDIR=/home/yu/workspace/llm-opt-runs/tmp/T-0045
export TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor
export PYTHONUNBUFFERED=1
STAMP=${STAMP:-$(date +%Y%m%d%H%M%S)}
MODES=${MODES:-"F_K8 F_K64 P_K16 J_K16 S_K16 qr_full_K16 qr_basis_K16 every"}
UNTIMED=${UNTIMED:-20}
DEFAULT_TIMED=${DEFAULT_TIMED:-200}
MINUTES=${MINUTES:-6}
mkdir -p "$OUT" "$TMPDIR"
SMOKE="uv run --frozen python -m physopt.methods.h02_refresh.smoke"
fail=0
for MODE in $MODES; do
  timed_var="TIMED_${MODE}"
  TIMED=${!timed_var:-$DEFAULT_TIMED}
  ARGS="--mode $MODE --untimed $UNTIMED --timed $TIMED"
  REQ="T-0045-smoke-l4-$MODE-$STAMP"
  CFG=$($SMOKE $ARGS --print-config) || { echo "print-config failed: $MODE"; fail=1; break; }
  # registered just before the arm starts
  REG=$("$RL" run register --task T-0045 --trial --request-id "$REQ" --arm "$MODE" --seed 0 \
        --minutes "$MINUTES" --config "$CFG") || { echo "register failed: $MODE: $REG"; fail=1; break; }
  echo "$REG"
  ATT=$(printf '%s\n' "$REG" | grep -o 'ATT-[A-Za-z0-9-]*' | head -1)
  [ -n "$ATT" ] || { echo "no attempt id in the register output of $MODE"; fail=1; break; }
  "$RL" run record --attempt "$ATT" --state running --source local-shell --exec-kind local_process \
        --exec-namespace "$(hostname)" --exec-id "$$" || { echo "record running failed: $MODE"; fail=1; break; }
  $SMOKE $ARGS --out "$OUT" > "$OUT/$MODE.log" 2>&1
  rc=$?
  outcome=success; [ $rc -eq 0 ] || outcome=failed
  "$RL" run record --attempt "$ATT" --state ended --outcome "$outcome" --source local-shell \
        || { echo "record ended failed: $MODE"; fail=1; break; }
  if [ $rc -ne 0 ]; then
    echo "mode $MODE failed (exit $rc), see $OUT/$MODE.log"; fail=1; continue
  fi
  "$RL" run import-result --attempt "$ATT" --request-id "$REQ" --manifest "@$OUT/$MODE/manifest.json" \
        || { echo "import failed: $MODE"; fail=1; }
  echo "$MODE: attempt $ATT"
done
exit $fail

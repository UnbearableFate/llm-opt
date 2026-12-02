#!/usr/bin/env bash
# R1 wrapper (T-0043, ATT-0369-1): runs the manifest's r1 command and records the job's end.
set -u
RL=/home/yu/.claude/plugins/cache/smooth-research/smooth-research/0.8.0/bin/rl
ATT=ATT-0369-1
WT=/home/yu/workspace/llm-opt-worktrees/T-0043
export RUNS=/home/yu/workspace/llm-opt-runs/p1-shared/R1
export TMPDIR=/home/yu/workspace/llm-opt-runs/tmp/T-0039-r1
export TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor
export PHYSOPT_DATA_ROOT=/home/yu/workspace/llm-opt-data
export SMOOTH_RESEARCH_SESSION=researcher-T-0043
mkdir -p "$RUNS" "$TMPDIR"
cd "$WT" || exit 99

record() {  # rl run record with retries (error[LOCKED] is not retried by rl itself)
  local i
  for i in 1 2 3 4 5 6; do
    "$RL" run record --attempt "$ATT" --source local-shell "$@" && return 0
    sleep 5
  done
  echo "rl run record failed after retries: $*" >&2
  return 1
}

date -u +%FT%TZ > "$RUNS/driver.start"
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 \
  uv run --frozen physopt run --config src/physopt/configs/p1_prefix/r1.yaml \
  --set protocol.log_every=1 --set runtime.track_update_norm=true \
  --runs-root "$RUNS" --ledger "$RUNS/ledger.jsonl" > "$RUNS/driver.log" 2>&1 &
PID=$!
echo "$PID" > "$RUNS/driver.pid"
record --state running --exec-kind local_process --exec-namespace local --exec-id "$PID" \
  --note "R1 launched (pid $PID, exclusive L4, log $RUNS/driver.log)"
wait "$PID"
RC=$?
echo "$RC" > "$RUNS/driver.rc"
date -u +%FT%TZ > "$RUNS/driver.end"
if [ "$RC" -eq 0 ]; then
  record --state ended --outcome success --note "driver exit 0"
else
  record --state ended --outcome failed --note "driver exit $RC; see $RUNS/driver.log"
fi
exit "$RC"

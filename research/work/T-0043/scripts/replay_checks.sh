#!/usr/bin/env bash
# RV-0044 F1 replay-bitwise checks for R1 (T-0043): each early checkpoint replayed to its fork on the same L4.
# Usage: replay_checks.sh <R1 run dir>
set -u
RUN=$1
WT=/home/yu/workspace/llm-opt-worktrees/T-0043
export REPLAY=/home/yu/workspace/llm-opt-runs/p1-shared/R1-replay-check
export TMPDIR=/home/yu/workspace/llm-opt-runs/tmp/T-0039-r1
export TORCHINDUCTOR_CACHE_DIR=$TMPDIR/inductor
export PHYSOPT_DATA_ROOT=/home/yu/workspace/llm-opt-data
mkdir -p "$REPLAY"
cd "$WT" || exit 99
overall=0
for pair in "2731 3052" "5783 6104" "8834 9155"; do
  set -- $pair; early=$1; fork=$2
  n0=$(ls -d "$REPLAY"/2026* 2>/dev/null | wc -l)
  CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 \
    uv run --frozen physopt run --config src/physopt/configs/p1_prefix/r1.yaml \
    --set protocol.log_every=1 --set runtime.track_update_norm=true \
    --runs-root "$REPLAY" --ledger "$REPLAY/ledger.jsonl" \
    --resume "$RUN/checkpoints/step-$(printf %06d "$early")" --stop-after-steps "$fork" \
    > "$REPLAY/replay-$fork.log" 2>&1
  rc=$?
  echo "replay $early->$fork exit $rc"
  [ "$rc" -eq 0 ] || { overall=1; continue; }
  # the new run directory is the newest one under $REPLAY
  rr=$(ls -dt "$REPLAY"/2026*/ | head -1); rr=${rr%/}
  echo "$fork $rr" >> "$REPLAY/replay-dirs.txt"
  uv run --frozen physopt compare-states --require-equal --out "$REPLAY/compare-$fork.json" \
    "$RUN/checkpoints/step-$(printf %06d "$fork")" "$rr/checkpoints/step-$(printf %06d "$fork")" \
    > "$REPLAY/compare-$fork.txt" 2>&1
  crc=$?
  echo "compare-states $fork exit $crc"
  [ "$crc" -eq 0 ] || overall=1
  python3 -I - "$RUN/metrics.jsonl" "$rr/metrics.jsonl" "$early" "$fork" "$REPLAY/metrics-compare-$fork.json" <<'PY' || overall=1
import json, sys
a_path, b_path, early, fork, out = sys.argv[1:]
early, fork = int(early), int(fork)
def load(p):
    d = {}
    for line in open(p):
        r = json.loads(line)
        d[r["step"]] = r
    return d
A, B = load(a_path), load(b_path)
keys = ["loss", "lr", "grad_norm", "update_norm", "clip_coef"]
steps = sorted(s for s in B if early < s <= fork)
missing = [s for s in range(early + 1, fork + 1) if s not in B or s not in A]
diff = [(s, k) for s in steps if s in A for k in keys if A[s].get(k) != B[s].get(k)]
res = {"early": early, "fork": fork, "steps_compared": len(steps), "missing": missing[:10], "n_missing": len(missing),
       "n_diff": len(diff), "first_diffs": diff[:10], "keys": keys, "equal": not diff and not missing and len(steps) > 0}
json.dump(res, open(out, "w"), indent=1)
print("metrics", res)
sys.exit(0 if res["equal"] else 1)
PY
  mrc=$?
  echo "metrics-compare $fork exit $mrc"
done
echo "overall $overall"
exit $overall

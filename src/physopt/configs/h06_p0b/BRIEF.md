# H06-P0b run brief (E-0013, for the researcher who runs it)

This is pure CPU numpy and touches no GPU. Run it from the repository root of this worktree, at the sealed commit,
with a clean tree. OUT is a fresh directory per attempt, outside the repository. `run` refuses to overwrite a set's
result, and `set -e` stops the sequence at the first failure, so nothing from a failed attempt is summarized or
copied.

```bash
set -euo pipefail
test -z "$(git status --porcelain)"    # clean tree, else stop
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SHA=$(git rev-parse --short HEAD)
mkdir -p /home/yu/workspace/llm-opt-runs
OUT=$(mktemp -d /home/yu/workspace/llm-opt-runs/h06-p0b-$SHA-XXXXXX)
for s in main d128; do
  uv run --frozen python -m physopt.p0.h06.run_kry run --set "$s" --out "$OUT" --workers 3
done
uv run --frozen python -m physopt.p0.h06.run_kry summarize --out "$OUT"
mkdir -p research/work/T-0032/e13
cp "$OUT"/summary.json "$OUT"/summary.md "$OUT"/per_cell.csv.gz research/work/T-0032/e13/
for s in main d128; do cp "$OUT/$s/runs.csv.gz" "research/work/T-0032/e13/runs_$s.csv.gz"; done
echo "$OUT" > research/work/T-0032/e13/OUT.txt
```

- Use at most 3 cores (`--workers 3`, one thread each), because the machine is shared. Expect about 1 minute of wall
  time in total.
- Do not change code, constants, criteria, seeds or tolerances. One retry is allowed for an infrastructure crash
  only, in a new OUT with both sets again. Any other failure is a result.
- Register one run per set: main (seeds 5–9) and d128 (seeds 5–9), split none. Commit research/work/T-0032/e13/.
- In the delivery, report these as they come out, pass or fail:
  - the printed STATUS line and the G1/G2/G3 counts;
  - from summary.md, the gate-cell table, the G3 table and the secondary counts table;
  - the lr8 replication line, the slow-mode split table and the d = 128 lines;
  - the low-rank diagnostics (effective rank, calls_used, align).

Interpretation limits (state them in the report): exact is an uncosted oracle and serves only as the branch (a)
reference. lr8, kry4, kry1, the Lanczos-count and all-calls matched arms, and the slow-mode split are secondary
and never set the status. Only the GD base is run; Adam is a later step.

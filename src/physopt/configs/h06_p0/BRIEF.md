# H06-P0 run brief (E-0010, for the researcher who runs it)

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
OUT=$(mktemp -d /home/yu/workspace/llm-opt-runs/h06-p0-$SHA-XXXXXX)
for s in main d128 d2; do
  uv run --frozen python -m physopt.p0.h06.run run --set "$s" --out "$OUT" --workers 3
done
uv run --frozen python -m physopt.p0.h06.run summarize --out "$OUT"
mkdir -p research/work/T-0028/e10
cp "$OUT"/summary.json "$OUT"/summary.md "$OUT"/per_cell.csv.gz research/work/T-0028/e10/
for s in main d128 d2; do cp "$OUT/$s/runs.csv.gz" "research/work/T-0028/e10/runs_$s.csv.gz"; done
echo "$OUT" > research/work/T-0028/e10/OUT.txt
```

- Use at most 3 cores (`--workers 3`, one thread each), because the machine is shared with H00 and other P0 work.
  Expect about 1 minute of wall time in total.
- Do not change code, constants, criteria, seeds or tolerances. One retry is allowed for an infrastructure crash
  only, in a new OUT with all three sets again. Any other failure is a result.
- Register one run per set: main (seeds 0–4), d128 (seeds 0–4) and d2 (seed 0), split none. Commit
  research/work/T-0028/e10/ but not the trajectory npz files.
- In the delivery, report: the printed STATUS line and the G1/G2/G3 counts; the gate-cell table, the G3 table and
  the secondary table from summary.md; the d = 128 lines; and the low-rank diagnostics (effective rank,
  calls_used, align). Report them as they come out, pass or fail.

Interpretation limits (state them in the report): the exact and diag arms are oracles (true matrices, not costed).
The caps, c_μ = 1, kry8, rnd8 and xall8 are secondary and never set the status. The primary arms run without the
§ 2 cap (DESIGN.md § 5). Only the GD base is run; Adam is a later step.

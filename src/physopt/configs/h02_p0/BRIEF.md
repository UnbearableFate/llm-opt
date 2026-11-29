# H02-P0 oscillator brief (for the researcher who runs it)

Pure CPU numpy; nothing touches the GPU. Run from the repository root of this worktree at the sealed commit with
a clean tree. OUT is a fresh directory per attempt, outside the repository while the arms run (provenance
`dirty: false`); `run` refuses to overwrite an existing arm result. The sequence stops at the first failure, so
nothing is summarized or copied from a failed attempt.

```bash
set -euo pipefail
test -z "$(git status --porcelain)"    # clean tree, else stop
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
SHA=$(git rev-parse --short HEAD)
OUT=/home/yu/workspace/llm-opt-runs/h02-p0-$SHA-$(date -u +%Y%m%dT%H%M%SZ)
test ! -e "$OUT" && mkdir -p "$OUT"
for arm in F P J; do
  uv run --frozen python -m physopt.experiments.h02_p0 run --arm "$arm" --out "$OUT"
done
uv run --frozen python -m physopt.experiments.h02_p0 summarize --out "$OUT"
mkdir -p research/work/T-0013/h02_p0
cp "$OUT"/summary.json "$OUT"/summary.md "$OUT"/configs_*.csv research/work/T-0013/h02_p0/
echo "$OUT" > research/work/T-0013/h02_p0/OUT.txt
```

- The three arms are independent; you may run them as three parallel processes into the same fresh OUT (each
  single-threaded, ~1, ~1 and ~11 min), then summarize once all three succeeded. Do not use more than 3 cores:
  the machine is shared with H00 work.
- Do not change code, constants, criteria, seeds or tolerances. One retry for an infrastructure crash only, in a
  new OUT (all three arms again); any other failure is a result.
- Register one run per arm (F, P, J; seeds 0-19 each, split none). Commit research/work/T-0013/h02_p0/ (not the
  result.json files). Report status_by_rule with G1-G3 and their details as they come out, pass or fail, plus
  S1 (amplified count at beta = 0), S2, S3 (F, sigma 0.01 and 0.1: divergence fraction, slope error, floor) and
  S6 in one line each.

Interpretation limit (state it in the report): G3 shows whether two schedules with the same gap multiset and
pooled age histogram differ. It does not by itself attribute the difference to periodicity: P always gives A the
short gaps (A dwells 384 of 1024 steps at K = 32), while J mixes them (A dwell varies by window and seed). S6
(balanced-dwell periodic control Pbal, A and B 512/512 per window) is the descriptive check of that confound.

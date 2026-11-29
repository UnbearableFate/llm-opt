# E-0008 · H07-P0b brief (for the researcher who runs it)

Pure CPU numpy (FP64); nothing touches the GPU. Run from the root of this worktree at the sealed commit with a
clean tree. OUT is a fresh directory per attempt, outside the repository; `run_b` refuses an OUT that already has
results. The sequence stops at the first failure, so nothing is copied from a failed attempt.

```bash
set -euo pipefail
test -z "$(git status --porcelain)"    # clean tree, else stop
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SHA=$(git rev-parse --short HEAD)
mkdir -p /home/yu/workspace/llm-opt-runs
OUT=$(mktemp -d /home/yu/workspace/llm-opt-runs/h07-p0b-$SHA-XXXXXX)
uv run --frozen pytest -q tests/h07_p0b
uv run --frozen python -m physopt.p0.h07.run_b --out "$OUT" --workers 8
mkdir -p research/work/T-0022/e8
cp "$OUT"/runs.csv.gz "$OUT"/result.json "$OUT"/summary.md "$OUT"/provenance.json research/work/T-0022/e8/
echo "$OUT" > research/work/T-0022/e8/OUT.txt
```

- At most 8 worker processes (single-threaded each): the machine's 32 cores are shared. Expected wall time about
  a minute (1,780 jobs).
- Do not change code, constants, criteria, seeds or thresholds. One retry for an infrastructure crash only, in a
  new OUT; any other failure (including verdict `check_code`) is a result to report, not to fix.
- Register one run per arm (main, sysrep, data, crit, hidden, procnoise, ema, sweep; seeds 100–119, split
  synthetic) against the one command above (it runs all arms in one process). Commit research/work/T-0022/e8/.
- Report, one line each, as they come out of summary.md / result.json: the verdict with challenge_reasons; G1,
  G2, G3 (both PRED ratios with bounds), G3_excluded, C, contrast_unresolved, response_fail, accuracy_loss, no_contrast; the U control
  gate lines; the noise-only control ratio; then per secondary section (S1 data, S2 crit, S3 hidden, S4
  procnoise, S5 ema) the x_first and y_delayed mem4 (ema) / nomem ratios at k10_g1 (both sigma); S6 gate lines per
  system; S7 x_first R5 per ny for mem4 and nomem; and the number of numerical failures. Do not interpret beyond
  that.

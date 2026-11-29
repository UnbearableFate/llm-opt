# E-0006 · H07-P0 brief (for the researcher who runs it)

Pure CPU numpy (FP64); nothing touches the GPU. Run from the root of this worktree at the sealed commit with a
clean tree. OUT is a fresh directory per attempt, outside the repository; `run` refuses an OUT that already has
results. The sequence stops at the first failure, so nothing is copied from a failed attempt.

```bash
set -euo pipefail
test -z "$(git status --porcelain)"    # clean tree, else stop
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SHA=$(git rev-parse --short HEAD)
mkdir -p /home/yu/workspace/llm-opt-runs
OUT=$(mktemp -d /home/yu/workspace/llm-opt-runs/h07-p0-$SHA-XXXXXX)
uv run --frozen pytest -q tests/h07_p0
uv run --frozen python -m physopt.p0.h07.run --out "$OUT" --workers 8
mkdir -p research/work/T-0019/e6
cp "$OUT"/runs.csv.gz "$OUT"/result.json "$OUT"/summary.md "$OUT"/provenance.json research/work/T-0019/e6/
echo "$OUT" > research/work/T-0019/e6/OUT.txt
```

- At most 8 worker processes (single-threaded each): the machine's 32 cores are shared with H00/H03 work.
  Expected wall time a few minutes (1,860 jobs, 0.1–0.8 s each).
- Do not change code, constants, criteria, seeds or thresholds. One retry for an infrastructure crash only, in a
  new OUT; any other failure (including verdict `check_code`) is a result to report, not to fix.
- Register one run per arm (main, literal, sysrep, sweep, procnoise; seeds 0–9 each, split synthetic) against
  the one command above (it runs all arms in one process). Commit research/work/T-0019/e6/.
- Report, one line each, as they come out of summary.md / result.json: the verdict with challenge_reasons; G1,
  G2, G3 (both PRED set ratios with bounds and the binding comparator), G3_excluded, replay_gap, response_fail;
  G4 per sigma (h_min per system and size, status, balloon count); then S1 (absolute and gain h_min at kappa 1
  and 10, 192 and 768 transitions), S2 and S3 gate lines, S4 (x_first and y_delayed mem4 vs Markov set), and the
  number of numerical failures. Do not interpret beyond that.

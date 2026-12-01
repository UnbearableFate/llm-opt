# H04-P0 quadratic grid brief (for the researcher who runs it)

Pure CPU numpy; nothing touches the GPU. Run from the repository root of this worktree at the sealed commit with a
clean tree. OUT is a fresh directory per attempt, outside the repository; `run` refuses to overwrite existing cell
results. The sequence stops at the first failure, so nothing is summarized or copied from a failed attempt.

```bash
set -euo pipefail
test -z "$(git status --porcelain)"    # clean tree, else stop
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SHA=$(git rev-parse --short HEAD)
OUT=/home/yu/workspace/llm-opt-runs/h04-p0-$SHA-$(date -u +%Y%m%dT%H%M%SZ)
test ! -e "$OUT" && mkdir -p "$OUT"
uv run --frozen python -m physopt.experiments.h04_p0 run --part det --out "$OUT" --workers 4
uv run --frozen python -m physopt.experiments.h04_p0 run --part noise --out "$OUT" --workers 4
uv run --frozen python -m physopt.experiments.h04_p0 summarize --out "$OUT"
mkdir -p research/work/T-0018/e5
cp "$OUT"/summary.json "$OUT"/summary.md "$OUT"/runs.csv.gz "$OUT"/provenance_det.json \
   "$OUT"/provenance_noise.json research/work/T-0018/e5/
echo "$OUT" > research/work/T-0018/e5/OUT.txt
```

- Use at most 4 worker processes (single-threaded each): the machine is shared with H00 and other P0 work.
  Expected: det ~45 cpu-min, noise ~15 cpu-min (about 15-20 min wall with 4 workers).
- Do not change code, constants, criteria, instances or tolerances. One retry for an infrastructure crash only, in
  a new OUT (both parts again); any other failure is a result.
- Register one run per arm of the manifest (seeds = instances 0-19, split none). Commit research/work/T-0018/e5/
  (not the per-cell files under OUT).
- Report status_by_rule with G1 and G2 as they come out (kappas, dims, pass-cell counts), pass or fail, and one line
  each for D1 (exact pass kappas at sigma 0 and 1e-3), D2, D3, D4, D5 and D6 (acceptance rate and main rejection
  reason of est in the noise cells; median rotation/base norm ratio).

Interpretation limits (state them in the report): P = I only; probe noise is independent per evaluation (the
pessimistic case; D5 is the shared-draw case); the controller constants (horizon W, c_max, no relative cap) were
calibrated on dev instances 1000-1019 because the section-2 first-version values never accept a controller (D4).

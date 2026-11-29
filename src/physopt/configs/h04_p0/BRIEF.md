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
  Expected: det ~70 cpu-min, noise ~20 cpu-min (about 25 min wall with 4 workers).
- Do not change code, constants, criteria, instances or tolerances. One retry for an infrastructure crash only, in
  a new OUT (both parts again); any other failure is a result.
- Register one run per arm of the manifest (seeds = instances 0-19, split none). Commit research/work/T-0018/e5/
  (not the per-cell files under OUT).
- Report status_by_rule and its reason with G1, G2, mechanism (a) and (b) as they come out (kappas, dims, cell
  counts; for (b) also the enlarged kappas and the kappas where est beats rms and where it beats the base), pass or
  fail, and one line each for D1 (exact pass kappas by sigma), D2, D3, D4, D5 (the stress arm
  est_indep: its pass kappas against exact's, acceptance and rejection reasons), D6 (acceptance and main rejection
  reason of est in the noise cells; median rotation/base norm ratio; evaluation hit ratio and progress at a common
  budget against mom*), D7 and D8 (est against the ratio-matched rms_ratio next to est against rms).

Interpretation limits (state them in the report): P = I only; probes follow section 2.2's fixed probe batch, so
the two evaluations of a pair share their noise draw and additive noise cancels; est can then differ from exact only
through ridge bias and finite directions, and this P0 does not reproduce an LLM probe batch's Hessian error (D5,
independent draws, is a stress result that does not set the status); the controller constants (horizon W, c_max, no
relative cap) were calibrated on dev instances 1000-1019 because the section-2 first-version values never accept a
controller (D4).

# H02-P0 oscillator brief (for the researcher who runs it)

Pure CPU numpy; nothing touches the GPU. Run from the repository root of this worktree at the sealed commit with
a clean tree. OUT stays outside the repository while the arms run (provenance `dirty: false`).

```bash
git status --porcelain                 # must print nothing
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
SHA=$(git rev-parse --short HEAD)
OUT=/home/yu/workspace/llm-opt-runs/h02-p0-$SHA
for arm in F P J; do
  uv run --frozen python -m physopt.experiments.h02_p0 run --arm "$arm" --out "$OUT" || break
done
uv run --frozen python -m physopt.experiments.h02_p0 summarize --out "$OUT"
mkdir -p research/work/T-0013/h02_p0
cp "$OUT"/summary.json "$OUT"/summary.md "$OUT"/configs_*.csv research/work/T-0013/h02_p0/
```

- The three arms are independent; you may run them as three parallel processes (each single-threaded, ~1, ~1 and
  ~11 min). Do not use more than 3 cores: the machine is shared with H00 work.
- Do not change code, constants, criteria, seeds or tolerances. One retry for an infrastructure crash only; any
  other failure is a result.
- Register one run per arm (F, P, J; seeds 0-19 each, split none). Commit research/work/T-0013/h02_p0/ (not the
  result.json files). Report status_by_rule with G1-G3 and their details as they come out, pass or fail, plus
  S1 (amplified count at beta = 0), S2 and S3 in one line each.

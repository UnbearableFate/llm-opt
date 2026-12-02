# E-1 brief (for the researcher who runs it)

Run from the repository root of this worktree, at the sealed commit, with a clean tree and nothing
else on the L4. The output directory is outside the repository while the arms run (so every run's
provenance stays `dirty: false`); copy it into the worktree only after `summarize`.

```bash
git submodule update --init            # the run manifests must record muon-moe-routing @ 7c5c66a
git status --porcelain                 # must print nothing
export OMP_NUM_THREADS=2
SHA=$(git rev-parse --short HEAD)
OUT=/home/yu/workspace/llm-opt-runs/e1-out-$SHA
for arm in cpu_contracts cpu_resume_w1 cpu_resume_w2 l4_repeat l4_resume l4_repeat_det l4_resume_det; do
  uv run --frozen python -m physopt.experiments.e1_m1 run-arm --arm "$arm" --out "$OUT" || break
done
uv run --frozen python -m physopt.experiments.e1_m1 summarize --out "$OUT"
uv run --frozen physopt doctor --out "$OUT/doctor.json"
mkdir -p research/work/T-0007 && cp -r "$OUT" research/work/T-0007/e1
```

- Do not change code, configs, `e1_m1.criteria`, tolerances or seeds. If an arm crashes before
  any comparison (infrastructure), retry it once and say so; any other failure is a result.
- Expected cost: CPU arms ~3 min; each L4 run ~40 s (8 runs) -> ~0.1 L4·h in total.
- Register the runs; commit `research/work/T-0007/e1/` (results, summary, doctor; not the runs
  directory). Report the summary as evidence, pass or fail, with the per-criterion numbers
  (resume vs repeat max_abs per part, whether repeats were bitwise, L4 tokens/s and peak memory).

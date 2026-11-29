# E-2 brief (for the researcher who runs it)

Run from the repository root of this worktree, at the sealed commit, with a clean tree. The output
directory is outside the repository while the arms run (so every run's provenance stays `dirty: false`);
copy it into the worktree only after `summarize`. Before the L4 arms, check `nvidia-smi`: nothing else
should be on the L4 (the L4 arms sample `nvidia-smi` every 2 s while they run; contention does not fail the
criteria but must be reported, and a failed query makes it "unknown", not "free").

```bash
git submodule update --init            # the run manifests must record muon-moe-routing @ 7c5c66a
git status --porcelain                 # must print nothing
export OMP_NUM_THREADS=2
SHA=$(git rev-parse --short HEAD)
OUT=/home/yu/workspace/llm-opt-runs/e2-out-$SHA
for arm in cpu_contracts stock_adapter_cpu grouping recipes owner_w2 owner_resume_w2 routing_counts \
           clipping stock_adapter_l4 l4_resume_dense_soap_det l4_resume_m67_hash_muon_det l4_runs; do
  uv run --frozen python -m physopt.experiments.e2_m2 run-arm --arm "$arm" --out "$OUT" || break
done
uv run --frozen python -m physopt.experiments.e2_m2 summarize --out "$OUT"
uv run --frozen physopt doctor --out "$OUT/doctor.json"
mkdir -p research/work/T-0023 && cp -r "$OUT" research/work/T-0023/e2
```

- Do not change code, configs, `e2_m2.criteria`, tolerances, cases or seeds. If an arm crashes before
  any comparison (infrastructure), retry it once and say so; any other failure is a result. A `run-arm`
  that exits non-zero stops the loop: report which arm and why before doing anything else. A retry of an
  L4 resume arm writes into a new `attempt-*` directory under the runs root (nothing to clean up).
- Expected cost: `cpu_contracts` ~20 min (includes the GPU smoke of tests/driver); other CPU arms
  ~25 min together; `stock_adapter_l4` ~5 min; the two L4 resume arms ~25 min (each: 4 deterministic + 2 default-kernel processes of 100 or 50 steps, a cold reload without a step, and a 150-step in-process resume at step 50); `l4_runs` 14 x 200 steps
  ~35 min. About 1.2 L4·h and 1.5 CPU·h in total.
- Register the runs; commit `research/work/T-0023/e2/` (results, summaries, doctor; not the runs
  directory). Report the summary as evidence, pass or fail, with per-criterion numbers: for C2 whether
  every step was bitwise (CPU and L4); for C5 the largest rel-L2 per case; for C9 each exact-restore item
  (split state = continuous step-50 state, cold reload, first resumed loss, in-process resume at step 50) and,
  as numbers, the cross-process drift at step 100 (compare_states by part, owner-private max_abs) beside the
  default-kernel repeat difference; for C10 the SOAP refresh counters; and the L4 timing table (tokens/s, median
  s/step over steps 21-200, process-lifetime peak allocated / reserved, contention with the number of GPU
  samples and failed queries).

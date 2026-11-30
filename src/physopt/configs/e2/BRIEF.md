# E-2 brief (for the researcher who runs it) — E-0009 revision 2

Revision 2 reruns all of E-2 at one commit after E-0009@1 (T-0023, EV-0009) failed only on design defects:
- **C1:** `e2_m2.py` imported Emerging-Optimizers directly, which breaks the T-0005 rule that only `optim/eo_adapter.py` may import it. Separately, the ddp-2 driver test helper read rank 0's `cost.json` on every rank without waiting.
- **C10:** with learned top-2 routing, an expert that gets no token on a step is skipped by SOAP on that step.

The new CPU arm `expert_refresh_cpu` (C11) checks that rule exactly, per expert and per step.

Run from the repository root of this worktree, at the sealed commit, with a clean tree.
- **Output location.** Keep the output directory outside the repository while the arms run, so every run's provenance stays `dirty: false`. Copy it into the worktree only after `summarize`.
- **Disk.** `/` (with `/tmp`) is a disk shared with other sessions. Check `df -h /` first: it needs at least 50 GB free. Point `TMPDIR` at the runs root on NFS as below; this changes no measured quantity, and timing excludes steps 1-20.
- **The L4.** Before the L4 arms, check `nvidia-smi`: nothing else should be on the L4. The L4 arms sample `nvidia-smi` every 2 s while they run. Contention does not fail the criteria but must be reported, and a failed query counts as "unknown", not "free".

```bash
git submodule update --init            # the run manifests must record muon-moe-routing @ 7c5c66a
git status --porcelain                 # must print nothing
df -h /                                # >= 50 GB free
export OMP_NUM_THREADS=2
export TMPDIR=/home/yu/workspace/llm-opt-runs/tmp-$(basename "$PWD") && mkdir -p "$TMPDIR"
SHA=$(git rev-parse --short HEAD)
OUT=/home/yu/workspace/llm-opt-runs/e2-out-$SHA
for arm in cpu_contracts stock_adapter_cpu grouping recipes owner_w2 owner_resume_w2 routing_counts \
           clipping expert_refresh_cpu stock_adapter_l4 l4_resume_dense_soap_det l4_resume_m67_hash_muon_det \
           l4_runs; do
  uv run --frozen python -m physopt.experiments.e2_m2 run-arm --arm "$arm" --out "$OUT" || break
done
uv run --frozen python -m physopt.experiments.e2_m2 summarize --out "$OUT"
uv run --frozen physopt doctor --out "$OUT/doctor.json"
mkdir -p research/work/T-0024 && cp -r "$OUT" research/work/T-0024/e2
```

**Rules.**
- Do not change code, configs, `e2_m2.criteria`, tolerances, cases or seeds.
- If an arm crashes before any comparison (infrastructure, e.g. ENOSPC), retry it once and say so. Any other failure is a result.
- A `run-arm` that exits non-zero stops the loop. Report which arm and why before doing anything else.
- A retry of an L4 resume arm writes into a new `attempt-*` directory under the runs root, so there is nothing to clean up.

**Expected cost.** About 1.2 L4·h and 1.6 CPU·h in total:

| Arm(s) | Time |
| --- | --- |
| `cpu_contracts` (includes the GPU smoke of tests/driver) | ~30 min |
| other CPU arms together | ~25 min |
| `expert_refresh_cpu` (20 steps, 1 process and 2 ranks, a checkpoint every step) | ~2 min |
| `stock_adapter_l4` | ~5 min |
| the two L4 resume arms | ~25 min |
| `l4_runs` (14 x 200 steps) | ~35 min |

Each L4 resume arm runs 4 deterministic and 2 default-kernel processes of 100 or 50 steps, a cold reload without a step, and a 150-step in-process resume at step 50.

**Delivering.** Register the runs. Commit `research/work/T-0024/e2/` (results, summaries, doctor), not the runs directory. Report the summary as evidence, pass or fail, with these per-criterion numbers:

| Criterion | What to report |
| --- | --- |
| C1 | Test counts: collected and run (both must be 608), the two required tests, and the dropped `PYTEST_*` variables |
| C2 | Whether every step was bitwise (CPU and L4), and the stock class recorded per case |
| C5 | The largest rel-L2 per case |
| C9 | Each exact-restore item: split state = continuous step-50 state, cold reload, first resumed loss, in-process resume at step 50. Also, as numbers, the cross-process drift at step 100 (compare_states by part, owner-private max_abs) beside the default-kernel repeat difference. |
| C10 | The SOAP refresh counters (min / max per run), and for the M67 runs the idle (step, expert) pairs per routed layer with the last step that had one. State the scope: on the L4 this is per-layer agreement (counter shortfall = idle pairs) plus the per-matrix minimum of 2 refresh events. It does not identify which expert was idle on which step. |
| C11 | Idle / active (step, expert) pairs, mismatches and counter problems per variant, with each variant's recorded topology. The exact per-expert, per-step rule holds only for these CPU configurations. |

Also report the L4 timing table: tokens/s, median s/step over steps 21-200, process-lifetime peak allocated / reserved, and contention with the number of GPU samples and failed queries.

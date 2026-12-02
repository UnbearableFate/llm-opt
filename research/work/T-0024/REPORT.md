# E-0009 revision 2: E-2 rerun (T-0024)

**Result: summary `pass = true`. C0 to C11 all pass at the sealed commit `37ed04e11283fa2ea08d313bda927c35053d1b4d`.**

- All 13 arms ran once, exit code 0, no retry. No infrastructure crash occurred.
- Tree clean (`git status --porcelain` empty) at the start and at each of my spot checks during the loop (about 03:41, 03:53, 04:03, 04:11, 04:17 and 04:35 UTC during the loop, and 06:31 UTC after it; not after every arm); all 13 arm results record `commit.dirty = false` at `37ed04e`.
- Submodule `vendor/muon-moe-routing` at `7c5c66a` (`doctor.json`: `vendor_head 7c5c66a7...`). Emerging-Optimizers pinned at `78d0548` (0.5.0).
- Output `OUT=/home/yu/workspace/llm-opt-runs/e2-out-37ed04e` and `TMPDIR=/home/yu/workspace/llm-opt-runs/tmp-T-0024` were on NFS. `/` had 71 GB free (>= 50 GB). The L4 was idle before the L4 arms (0 MiB, 0 %, no compute apps).
- Delivered under `research/work/T-0024/e2/`: `summary.json`, `summary.md`, `doctor.json`, and one folder per arm (`result.json`, `commands.log`, plus `junit.xml` and the reload / in-process state files where an arm writes them).
- Commands were the BRIEF loop verbatim. A wrapper script (outside the repo) ran the same `run-arm` commands and recorded each attempt's state with `rl run record`; it changed nothing measured.

Wall times (UTC, 2026-11-30): loop 03:40:30 to 05:44:05 (2 h 04 min). `cpu_contracts` took 2621 s (44 min, against ~30 min expected: the host load average was ~23 on 32 cores while other sessions ran). The other CPU arms took 16 min together (04:24:44 to 04:40:27); the L4 arms 64 min (04:40:33 to 05:44:05, about 1.06 L4·h).

## Per-criterion numbers (BRIEF table)

### C1 contract tests
| item | value |
| --- | --- |
| collected | 608 |
| run | 608 (0 failures, 0 errors, 0 skipped, return code 0) |
| `tests/optim/test_optim_integration.py::test_driver_runs_saves_and_resumes_with_owner_state[ddp-2]` | present, passed |
| `tests/optim/test_optim_registry.py::test_only_eo_adapter_imports_emerging_optimizers` | present, passed |
| dropped `PYTEST_*` variables | none (`pytest_env_dropped = []`) |

### C2 stock = adapter
Bitwise at every step: CPU (tiny32k, 20 steps, 6 cases) and L4 (dense_42m, 20 steps, 6 cases), 12 / 12 cases, `params_and_state_compared`, initial weights equal. Stock class recorded per case (identical on CPU and L4):

| case | stock class |
| --- | --- |
| `adamw_torch` | none (torch `AdamW`, not an EO class; recorded as upstream) |
| `muon_eo_stock` | `emerging_optimizers.orthogonalized_optimizers.muon.Muon` |
| `soap_eo_stock` | `emerging_optimizers.legacy_soap.soap.SOAP` |
| `shampoo_eo_stock` | `emerging_optimizers.shampoo.shampoo.Shampoo` |
| `kl_shampoo_eo_stock` | `emerging_optimizers.shampoo.shampoo.KlShampoo` |
| `kl_soap_v3_eo_stock` | `emerging_optimizers.shampoo.soap_v3.KlSoapV3` |

### C3 / C4 / C6 / C7 / C8
C3 unique grouping: 21 / 21 cases. C4 recipes apart: common loads no vendor code, reference loads tfg from the vendor at the pin, identities differ, probes ran. C6 owner resume (W=2, split 5 of 10 steps): 4 / 4 cases. C7 routing counts: `hash` and `top2_fp64`, all variants. C8 clipping rules: 5 / 5 cases.

### C5 W=2 = W=1 (largest rel-L2 per case, 10 steps)
| case | model rel-L2 max | loss rel diff max |
| --- | --- | --- |
| dense_adamw_torch_fp64 | 7.48e-17 | 1.74e-16 |
| dense_soap_eo_stock_fp64 | 4.16e-17 | 1.74e-16 |
| dense_shampoo_eo_stock_fp64 | 4.23e-17 | 1.72e-16 |
| dense_kl_shampoo_eo_stock_fp64 | 4.40e-17 | 1.72e-16 |
| dense_kl_soap_v3_eo_stock_fp64 | 4.16e-17 | 1.74e-16 |
| dense_muon_eo_stock_fp32_highest | 1.79e-07 | 4.64e-08 |
| moe_hash_adamw_torch_fp64 | 1.24e-16 | 1.74e-16 |
| moe_hash_muon_eo_stock_fp32_highest | 2.55e-07 | 2.32e-08 |
| moe_top2_soap_eo_stock_fp64 | 6.46e-17 | 1.75e-16 |

The two fp32 Muon cases sit near 1e-7 (fp32 precision); the six fp64 cases are at rounding level.

### C9 L4 resume (100 steps, split at 50)
Exact-restore items (every part: model, opt, buffer / module, clock, sched compared with max_abs; all 0.0 and `identical: true`):

| item | `l4_resume_dense_soap_det` (dense_42m, SOAP) | `l4_resume_m67_hash_muon_det` (M67 hash, Muon) |
| --- | --- | --- |
| split state = continuous step-50 state | identical (142 tensors) | identical (230 tensors) |
| cold reload (no step) = step-50 state | identical | identical |
| first resumed loss (continuous / resumed) | 7.182168245315552 / 7.182168245315552 | 6.684584617614746 / 6.684584617614746 |
| in-process resume at step 50, state at 100 | identical | identical |
| deterministic cross-process pair at step 100 | max_abs 0.0 | max_abs 0.0 |
| owner-private state (resumed vs continuous) | max_abs 0.0 | max_abs 0.0 |
| owner-private state (deterministic pair) | equal | equal |

Cross-process drift at step 100, next to the default-kernel repeat difference (compare_states by part, max_abs):

| | deterministic pair | default-kernel repeat |
| --- | --- | --- |
| dense SOAP model | 0.0 | 1.198 (74 tensors differ) |
| dense SOAP opt | 0.0 | 1.015e-2 (36 differ) |
| M67 Muon model | 0.0 | 1.374e-2 (158 differ) |
| M67 Muon opt | 0.0 | 1.268e-4 (36 differ) |
| owner-private | equal, max_abs 0.0 | `optimizer_private_equal = false` |

Limitation: for the default-kernel repeats `e2_m2` records only `optimizer_private_equal = false`, not an owner-private max_abs number. The `opt` part value above is the recorded difference. The BRIEF forbids code changes, so I did not add it.

### C10 L4 runs (200 steps each, 14 runs)
SOAP refresh counters (per run, min / max over matrices; expected 200 on a step where an expert was active):

| run | matrices | min | max | counter problems |
| --- | --- | --- | --- | --- |
| dense42m_soap_eo_stock | 56 | 200 | 200 | 0 |
| dense110m_soap_eo_stock | 84 | 200 | 200 | 0 |
| m67_hash_soap_eo_stock | 140 | 200 | 200 | 0 |
| m67_top2_soap_eo_stock | 140 | 184 | 200 | 0 |

Idle (step, expert) pairs per routed layer (layers 1, 3, 5, 7) and the last step that had one:

| run | L1 | L3 | L5 | L7 | last step with an idle expert |
| --- | --- | --- | --- | --- | --- |
| m67_hash_adamw_torch / muon_eo_stock / soap_eo_stock | 0 | 0 | 0 | 0 | none |
| m67_top2_adamw_torch | 153 | 163 | 175 | 204 | 84 |
| m67_top2_muon_eo_stock | 0 | 0 | 2 | 1 | 21 |
| m67_top2_soap_eo_stock | 36 | 68 | 57 | 61 | 39 |

Scope: on the L4 this is per-layer agreement plus the per-matrix minimum of 2 refresh events. For `m67_top2_soap_eo_stock` the per-layer counter shortfall (summed over experts, divided by the 3 projections) is 36 / 68 / 57 / 61, equal to the idle pairs; every matrix had at least 2 refresh events (`soap_refresh_events` true for all four SOAP runs). It does not identify which expert was idle on which step; that exact rule is C11's.

Every L4 run: loss finite and decreased, final checkpoint finite, evidence pack complete, run is the planned one, routing telemetry and count check at every step (MoE runs), bias updated every successful step and clip metrics every step (reference runs).

### C11 expert refresh rule (CPU, learned top-2, SOAP, 20 steps, checkpoint every step)
The exact per-expert, per-step rule (counter +1 exactly when the expert received a token, +0 when it received none) holds only for these CPU configurations.

| variant | recorded topology | idle pairs | active pairs | mismatches | counter problems |
| --- | --- | --- | --- | --- | --- |
| `w1_mb2` | run world 1, checkpoint world 1 (1 rank state), microbatch 2 | 13 | 307 | 0 | 0 |
| `w2_mb2` | run world 2 (gloo), checkpoint world 2 (2 rank states), microbatch 2 | 15 | 305 | 0 | 0 |

Each variant covers 20 steps x 2 routed layers (1, 3) x 8 experts = 320 pairs (13 + 307 and 15 + 305). Both idle and active pairs occur in both variants; table shape OK; routing rows complete (steps 1 to 20).

## L4 timing (steps 21 to 200; memory is the process-lifetime high-water mark including warm-up)

| run | tok/s | median s/step | peak allocated GiB | peak reserved GiB | GPU samples | failed queries | contended |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dense42m_adamw_torch | 51386 | 0.319 | 5.92 | 6.69 | 40 | 0 | no |
| dense42m_muon_eo_stock | 49275 | 0.333 | 5.83 | 6.65 | 45 | 0 | no |
| dense42m_soap_eo_stock | 21949 | 0.746 | 6.46 | 6.86 | 94 | 0 | no |
| dense110m_adamw_torch | 25647 | 0.639 | 5.60 | 5.84 | 76 | 0 | no |
| dense110m_muon_eo_stock | 24448 | 0.669 | 5.28 | 5.84 | 78 | 0 | no |
| dense110m_soap_eo_stock | 8776 | 1.866 | 7.35 | 7.97 | 213 | 0 | no |
| m67_hash_adamw_torch | 48496 | 0.338 | 3.89 | 4.23 | 44 | 0 | no |
| m67_hash_muon_eo_stock | 45399 | 0.360 | 3.70 | 4.20 | 45 | 0 | no |
| m67_hash_soap_eo_stock | 14084 | 1.163 | 4.76 | 5.06 | 133 | 0 | no |
| m67_top2_adamw_torch | 47826 | 0.345 | 3.98 | 4.34 | 44 | 0 | no |
| m67_top2_muon_eo_stock | 44222 | 0.369 | 3.79 | 4.31 | 46 | 0 | no |
| m67_top2_soap_eo_stock | 14095 | 1.165 | 4.86 | 5.18 | 131 | 0 | no |
| ref_kaggle_t4_adamw | 44445 | 0.184 | 2.16 | 2.91 | 29 | 0 | no |
| ref_kaggle_t4_muon_eo_stock | 32219 | 0.253 | 1.95 | 2.64 | 34 | 0 | no |

GPU contention: none in any run (nvidia-smi sampled every 2 s over the whole run; no failed query, so no "unknown"). The two resume arms were also uncontended (392 and 236 samples, 0 failed, no foreign processes). Caveat: the GPU was uncontended, but host CPU load was not controlled (load average ~23 on 32 cores at 04:09 UTC from other sessions; later load was not recorded), so the CPU-side parts of these step times carry that caveat. The SOAP runs spend most of the step in the optimizer (dense110m: 1.29 s of 1.87 s).

Answer to the experiment's second question: Dense 42M, Dense 110M and M67 run on the L4 at the throughput and memory above, all within the 24 GB card (largest reserved 7.97 GiB, dense110m SOAP).

## Notes

- No code, config, `e2_m2.criteria`, tolerance, case or seed was changed. No arm was retried.
- Run record: the wrapper's `rl run record --state ended` for ATT-0321-1 (`l4_resume_m67_hash_muon_det`) failed with `error[LOCKED]` (store busy) and was not retried. The arm itself ended at 05:07:25 UTC with exit 0 (progress log); I recorded the end by hand afterwards with `--observed-at 2026-11-30T05:07:25Z`. All 13 attempts are ended / success with imported results (RES-0315 to RES-0327).
- Plugin problems seen while running (queued attempts flagged overdue and not cleared by `rl run handled`; the lock failure above): recorded as `012-queued-attempts-overdue-and-handled-not-clearing.md` in the shared `docs/bug-report/` of the main checkout (that directory is untracked, so it is not in this branch).

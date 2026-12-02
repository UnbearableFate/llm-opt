# T-0023 / E-0009 (E-2 M2 acceptance): run report

Sealed commit `014bb3e5a3cd`, clean tree on every arm (`dirty: false`), `muon-moe-routing` at 7c5c66a.
Overall `summary.json`: **pass = false** (C1 and C10 fail; C0 and C2-C9 pass). `e2/summary.md`,
`e2/summary.json`, `e2/doctor.json` are the program's own outputs. Nothing in code, configs, criteria,
tolerances, cases or seeds was changed.

## How the runs went (deviations, flagged)

* **Attempt 1 (22:58-23:20Z) hit an infrastructure fault.** `/` was 100% full (1.1M free; ~70 GB of
  scientist-H1's design-time scratch). `cpu_contracts` finished with 32/550 failed (22 `torch.save`
  "unexpected pos" short writes, 10 other); `stock_adapter_cpu` crashed with ENOSPC before any comparison.
  scientist-H1 confirmed "infrastructure, not a result" and asked to wait for >= 50 GB free. Attempt-1
  outputs are kept in `attempt1-cpu_contracts-ENOSPC/`; its result RES-0103 is rejected (superseded).
* **Attempt 2** (loop start 23:34Z, 50 GB free; 70 GB at the end) is the evidence. `cpu_contracts` and
  `stock_adapter_cpu` are the one infrastructure retry of RUN-0101 / RUN-0102; the other ten arms ran once.
* **Deviation: `TMPDIR=/home/yu/workspace/llm-opt-runs/tmp-T-0023` (NFS) for the whole loop**, offered by
  scientist-H1 so other sessions refilling `/` could not hit the run. The brief does not mention it.
  The runs root and OUT were on NFS in any case. It is the likely cause of one `cpu_contracts` failure (below).
* L4 was free before the L4 arms (`nvidia-smi` showed no process).
* The wrapper `run_e2_retry.sh` (+ log) only adds `rl run register / record`, the free-space wait and
  `TMPDIR` around the brief's loop; `summarize` and `doctor` were run as in the brief.

## Criteria

| | result | numbers |
|---|---|---|
| C0 one clean commit | pass | all 12 arms at 014bb3e, `dirty: false` |
| **C1 contract tests** | **FAIL** | 550 tests, 548 passed, 2 failed, 0 skipped, 0 errors (1888 s) |
| C2 stock = adapter | pass | CPU: 6 optimizers x 20 steps = 120/120 steps bitwise (adapter vs stock, stock vs floor), max_abs 0.0, all accepted. L4 (Dense 42M): 6 x 20 steps, 120/120 bitwise, max_abs 0.0 vs stock and vs floor, all accepted |
| C3 unique grouping | pass | 21 cases |
| C4 recipes apart | pass | common configs load no tfg / vendor code; reference loads tfg from the pinned vendor; identities differ |
| C5 owner W=2 = W=1 | pass | largest model rel-L2 / max loss rel diff per case: dense AdamW fp64 7.5e-17 / 1.7e-16; dense SOAP fp64 4.2e-17 / 1.7e-16; dense Shampoo fp64 4.2e-17 / 1.7e-16; dense KL-Shampoo fp64 4.4e-17 / 1.7e-16; dense KL-SOAP-v3 fp64 4.2e-17 / 1.7e-16; dense Muon fp32-highest 1.8e-07 / 4.6e-08; MoE hash AdamW fp64 1.2e-16 / 1.7e-16; MoE hash Muon fp32-highest 2.5e-07 / 2.3e-08; MoE top-2 SOAP fp64 6.5e-17 / 1.8e-16 |
| C6 owner resume W=2 | pass | 10 continuous vs 5 + resume 5: identical, max_abs 0.0 for dense Muon (52 tensors), dense SOAP (52), MoE hash Muon (126), MoE top-2 SOAP (132) |
| C7 routing counts | pass | hash, top-2 fp64: all variants identical at all 10 steps |
| C8 clipping rules | pass | 5 cases |
| C9 L4 resume | pass | see below |
| **C10 L4 runs** | **FAIL** | 13/14 runs pass every check; `m67_top2_soap_eo_stock` fails `soap_refresh_events` (below) |

### C1: the two failing tests

1. `tests/optim/test_optim_registry.py::test_only_eo_adapter_imports_emerging_optimizers`: expected
   `['optim/eo_adapter.py']`, got `['experiments/e2_m2.py', 'optim/eo_adapter.py']`. `e2_m2.py` (protected)
   also imports `emerging_optimizers`. It failed identically in attempt 1, so it is not caused by the disk.
2. `tests/optim/test_optim_integration.py::test_driver_runs_saves_and_resumes_with_owner_state[ddp-2]`:
   rank 1 raised `FileNotFoundError` reading `<run_dir>/cost.json` (`tests/optim/opt_helpers.py:680`, in
   `job_driver`, which every rank executes after `run_training`). It passed in attempt 1 (tmpdir on local
   `/tmp`) and failed in attempt 2 (tmpdir on NFS). Likely cause (not verified): rank 1 reads the file before
   rank 0's write is visible on NFS. Not re-run (the one retry of `cpu_contracts` is spent).

### C9: exact restore and drift (L4, deterministic algorithms, split at 50, horizon 100)

| item | Dense 42M + EO SOAP | M67 hash + EO Muon |
|---|---|---|
| deterministic repeats bitwise (compare_states, rank-private module state) | yes (142 tensors, max_abs 0.0) | yes (230 tensors, max_abs 0.0) |
| split state = continuous step-50 state | identical, max_abs 0.0; module state equal | identical, max_abs 0.0; module state equal |
| cold reload (no step) | `verification_ok`; identical to step-50 state, max_abs 0.0 | same |
| first resumed loss (step 51) | 7.182168245315552 both, bitwise | 6.684584617614746 both, bitwise |
| in-process resume at step 50 (losses 51-100, compare_states, module state) | identical, losses equal | identical, losses equal |
| cross-process after the split, step 100 (continuous vs resumed) | identical: 0/142 tensors differ, max_abs 0.0; by part model / opt / buffer / clock / sched all 0.0; owner-private state equal | identical: 0/230 differ, max_abs 0.0; model / module / opt / clock / sched all 0.0; owner-private state equal |
| default-kernel repeat (context) | 110/142 tensors differ, max_abs 0.988 (model 74 tensors, 0.988; opt 36 tensors, 6.7e-03) | 194/230 differ, max_abs 1.39e-02 (model 158 tensors, 1.39e-02; opt 36 tensors, 1.15e-04) |
| SOAP refresh counters (continuous / first half / resumed) | 100 / 50 / 100 for all 56 expected matrices | n/a |

The cross-process drift was zero in both arms here, so the 1-ulp cold-process effect the design note
anticipated did not appear in these two runs; the default-kernel repeats differ by orders of magnitude more.

### C10: SOAP refresh counters (200 steps; expected 200 per expected matrix)

| run | matrices | min | max | matrices != 200 |
|---|---|---|---|---|
| dense42m_soap_eo_stock | 56 | 200 | 200 | 0 |
| dense110m_soap_eo_stock | 84 | 200 | 200 | 0 |
| m67_hash_soap_eo_stock | 140 | 200 | 200 | 0 |
| **m67_top2_soap_eo_stock** | 140 | **172** | 200 | **93** |

For `m67_top2_soap_eo_stock` the 93 short counters are the gate/up/down matrices of 31 of the 32
(MoE layer, expert) pairs (layers 1, 3, 5, 7; only layer 1 expert 0 is at 200); attention and dense-layer
matrices are all 200. Every matrix still had >= 172 refresh events (>= 2 holds). Counts are of the
optimizer's per-matrix step counter. One possible reason, not checked: an expert that gets no token on a
step has no gradient, so its SOAP counter does not advance (hash routing, `m67_hash_soap`, is at 200).
The other checks of that run pass (evidence pack, finite final checkpoint, loss decreased, per-step count check).

### L4 timing (report only; steps 21-200; tokens per step 16 x 1024, reference 16 x 512)

| run | tok/s | median s/step | peak alloc GiB | peak reserved GiB |
|---|---|---|---|---|
| dense42m_adamw_torch | 51431 | 0.319 | 5.92 | 6.69 |
| dense42m_muon_eo_stock | 49656 | 0.330 | 5.83 | 6.65 |
| dense42m_soap_eo_stock | 21985 | 0.745 | 6.46 | 6.86 |
| dense110m_adamw_torch | 25652 | 0.639 | 5.60 | 5.84 |
| dense110m_muon_eo_stock | 24455 | 0.669 | 5.28 | 5.84 |
| dense110m_soap_eo_stock | 8781 | 1.866 | 7.35 | 7.97 |
| m67_hash_adamw_torch | 48463 | 0.338 | 3.89 | 4.23 |
| m67_hash_muon_eo_stock | 45299 | 0.360 | 3.70 | 4.20 |
| m67_hash_soap_eo_stock | 14119 | 1.160 | 4.76 | 5.06 |
| m67_top2_adamw_torch | 47820 | 0.345 | 3.98 | 4.34 |
| m67_top2_muon_eo_stock | 44414 | 0.368 | 3.79 | 4.31 |
| m67_top2_soap_eo_stock | 14350 | 1.166 | 4.86 | 5.18 |
| ref_kaggle_t4_adamw | 44181 | 0.186 | 2.16 | 2.91 |
| ref_kaggle_t4_muon_eo_stock | 32257 | 0.253 | 1.95 | 2.64 |

Memory is the process-lifetime high-water mark (warm-up included, never reset).
Contention: `nvidia-smi` sampled every 2 s. `l4_runs`: 1039 samples over the 14 runs, 0 failed queries,
no foreign process, `contended = false` for every run. `l4_resume_dense_soap_det`: 387 samples, 0 failed;
`l4_resume_m67_hash_muon_det`: 227 samples, 0 failed; both not contended. `stock_adapter_l4` records no
GPU sampling (its result has no `gpu` entry).

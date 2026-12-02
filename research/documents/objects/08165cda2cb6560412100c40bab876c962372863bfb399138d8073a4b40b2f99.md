# Prep brief · H02-P1 refresh-scheduled Shampoo, schedules, diagnostics and fork helpers (local only)

For: the researcher of the prep task under T-0038 (H-0007). Context: research/work/T-0038/plan.md (§ 2 recipe, § 3).
Source of the method: docs/start/H02_preconditioner_resonance.md § 2 and § 5. Everything here runs on this machine
(CPU and the L4). No Miyabi job in this task.

## Where

- Code: `src/physopt/methods/h02_refresh/` (new package). Register the optimizer in `src/physopt/optim/registry.py` as
  `shampoo_refresh` (kind `matrix`, origin "physopt research, math after EO v0.5.0 Shampoo, Apache-2.0"), wired the
  same way the EO names are built (`optim/build.py`, composite optimizer, RunSpec `optimizer.matrix`), with the
  registry's rule: every constructor key explicit, unknown or missing keys rejected.
- Only `optim/eo_adapter.py` may import `emerging_optimizers` (an AST test enforces it). Either re-implement the few
  math pieces (root inverse from eigenpairs, spectral scale factor) with an attribution comment, or re-export them
  through `eo_adapter`. Do not modify EO. Do not change pyproject.toml or uv.lock (if you think you must, block the task
  and say why).
- Tests: `tests/methods/h02_refresh/`. Configs: `src/physopt/configs/h02_p1/`. Delivery notes and smoke output:
  `research/work/<this task>/` (interfaces.md, smoke-l4/summary.json, smoke-l4/REPORT.md).
- Temporary files: `TMPDIR` and `TORCHINDUCTOR_CACHE_DIR` under `/home/yu/workspace/llm-opt-runs/tmp/<this task>/`
  (never /tmp); pytest with `--basetemp` there. Run outputs and checkpoints under
  `/home/yu/workspace/llm-opt-runs/<this task>/`. Remove your tmp directory when done.

## 1. Event schedules (`schedules.py`)

All schedules are lists of event steps relative to the schedule start (step 0 is always an event: every arm builds its
preconditioner at step 0, so the first update is identical across arms). Window W = 1024 steps by default, δ = K/4 by
default, schedule seed independent of the model/data seed (numpy `Generator`).

| arm | gaps inside each W-step window |
|---|---|
| `F` | all gaps K |
| `P` | [K−δ, K+δ] repeated W/(2K) times |
| `J` | an independent random permutation of P's gap multiset in every window (schedule seed) |
| `S` | F's event positions; at each event the new preconditioner is blended in over q = 4 steps (§ 2) |
| `Pbal` | [K−δ, K+δ, K+δ, K−δ] repeated W/(4K) times |
| `every` | K = 1, an event every step |

Validate that W is a multiple of the pattern length. Provide ages a_t = t − (last event ≤ t), and per complete window
the age histogram, mean, max and event count. Tests: P and J have the same gap multiset, the same age histogram, mean
and max in every complete window, and the same event count as F; J is deterministic for a seed and differs across
seeds; S positions equal F; ages reconstructed from events.

## 2. Optimizer `ScheduledShampoo` (`shampoo.py`)

Constructor keys: `lr, momentum, shampoo_beta, eps, weight_decay, p_root_inv, scale_mode, block_size` plus the
schedule (`arm, K, delta, window, q, schedule_seed`) and `repair` ∈ {`none`, `qr_full`, `qr_basis`}. Per step t
(schedule-relative), per parameter, in this order (EO v0.5.0 `Shampoo` math except the marked items):

1. g = grad in FP32; momentum m ← lerp(m, g, 1 − β1) on the whole matrix (EO `exp_avg.lerp_`).
2. Blocks: split rows and columns into chunks of at most `block_size` (1376 → 1024 + 352). Each block has its own L, R.
   L ← lerp(L, g gᵀ, 1 − β̂), R ← lerp(R, gᵀg, 1 − β̂), β̂ bias-corrected as EO; at the very first step add ε·I first
   (EO `init_step`). Factors are updated every step in every arm.
3. **Event at t:** eigh of the current L and R (they already contain the current gradient); store eigenpairs and the
   root inverses P_L = Q f(λ) Qᵀ with EO's Tikhonov formula (clamp λ ≥ 0, f = λ^{1/p} / (λ^{2/p} + ε^{2/p})).
   **No event:** keep the stored root inverses unchanged, unless `repair` is set:
   - `qr_full` (2607.20548 Alg. 2 style): Q ← QR(L Q).Q warm-started from the stored Q, λ ← diag(Qᵀ L Q), rebuild P.
   - `qr_basis`: the same basis update, but λ stays the value from the last event; rebuild P from (new Q, held λ).
   Keep the column pairing of Q and λ consistent (follow EO `soap_utils.get_eigenbasis_qr` where it applies).
4. Direction d = P_L m P_R per block. Arm `S`: during the q steps after an event,
   d = (1 − α) P_L,old m P_R,old + α P_L,new m P_R,new, α = min(1, j/q), j = 1 on the event step (α = 0.25, 0.5, 0.75,
   then 1). Keep the old factors only while blending; count their bytes.
5. Scale d by the EO spectral factor from the **current** L, R traces (per block, the fixed grafting rule), decoupled
   weight decay, p ← p − lr·d.

Events are synchronous over all blocks and layers. FP32 throughout the optimizer, TF32 off (`highest`). An eigh or QR
failure or a non-finite value raises a defined error after the state is saved (the Runner's `fail_run` policy).

## 3. Diagnostics

Per step: event flag, age, update RMS by role group (attention, MLP), optimizer time split into factor update / eigh /
QR repair / apply (CUDA events, no extra synchronisation unless timing is on). At each event: per block
R_t = ‖(P_new − P_old) m‖_F / (‖P_old m‖_F + 1e-12), from the same m, logged per layer and role with global median and
max. Event count and eigh/QR seconds go into the run's cost record. Optional fixed probe batch (dev split, 16 sequences)
evaluated every n steps (n configurable, off by default) for phase-folded loss.

## 4. Forks and configs

- A fork helper on top of `experiments/p1_forks.py`: from a parent checkpoint, an arm sets β1 for every matrix group,
  installs a new schedule (fork step 0 is an event), `repair`, steps, and the schedule seed; the momentum buffer and the
  factors are kept from the parent. The effective arm configuration is written to the fork's evidence/manifest and
  checkpoints, so that a fork checkpoint resumes as the fork, not as the parent.
- A replicate option that gives a fork a different main-batch stream (another data seed or a cursor offset; say which
  the existing code supports) while all arms in a row still share batches.
- Configs `src/physopt/configs/h02_p1/`: Dense42M, data v1 text, seq 1024, 16 sequences per update, FP32 params + BF16
  autocast, deterministic, AdamW (0.9, 0.95) for non-matrix parameters, wd 0.1, clip 1.0, warmup 2 % of a 100M-token
  horizon (6,104 steps) then constant (`min_lr_ratio: 1.0`), `shampoo_refresh` with F, K = 10, β1 0.9, block 1024,
  `p_root_inv` 4, spectral, shampoo_beta 0.95, ε 1e-8. Placeholders, marked as such: matrix lr 0.01, AdamW lr 1e-3
  (they are screened later). An L4 shape (microbatch 8 × 2) and a GH200 shape (microbatch 16 × 1).

## 5. Tests (all local)

- Equivalence: `block_size` ≥ every dimension, arm `every`, `repair: none` equals `shampoo_eo_stock` over 20 steps
  (parameters, momentum, factors): bitwise on CPU FP32 and FP64 and on the L4 in FP32 (as T-0005 did); if not bitwise,
  report the maximum difference and why.
- Blocks partition every matrix exactly; a single block when `block_size` ≥ dims.
- Between events the stored preconditioner is unchanged (bitwise) with `repair: none`.
- S blend equals a hand computation on a tiny matrix for j = 1..4 and 5.
- QR repair: on a fixed SPD L, repeated `qr_full` steps converge to the eigh preconditioner; `qr_basis` keeps λ fixed.
- R_t formula on a tiny case. Ages and event counts from the optimizer match the schedule module.
- Save/resume in the middle of a window and in the middle of an S blend equals continuous training bitwise (parameters,
  all optimizer state, schedule position, ages, blend state) on CPU and on the L4.
- The fork helper changes β1 and the schedule, keeps m and the factors, and records the arm.
- Registry/config checks (unknown/missing keys rejected) and the existing `tests/optim tests/runtime` still pass.

## 6. L4 smoke and timing (trial runs, register them)

Dense42M from scratch, 20 untimed + 200 timed steps per mode: F K = 8, F K = 64, P K = 16, J K = 16, S K = 16,
`qr_full` K = 16, `qr_basis` K = 16, `every`. Record tokens/s, the optimizer time split, seconds per event, peak CUDA
memory, finite losses, event counts and R_t ranges. Expected total well under 0.5 L4·h. Write
`research/work/<this task>/smoke-l4/summary.json` and `REPORT.md` (commit, command, environment, numbers). In
interfaces.md: the public API, how to run a prefix and a fork grid, the cost counters, and what is not covered.

Done when the done-check passes, the full pytest selection has been run with its counts (ran / skipped / deselected /
failed, reasons for any skip) written into interfaces.md, and the smoke report exists.

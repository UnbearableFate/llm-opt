# T-0045 interfaces: refresh-scheduled Shampoo (`shampoo_refresh`), schedules, diagnostics, fork helpers

Mandate: `research/work/T-0038/prep-brief.md` (DOC-0073@1). Branch `sr/T-0045`. Code: `src/physopt/methods/h02_refresh/`,
configs `src/physopt/configs/h02_p1/`, tests `tests/methods/h02_refresh/`. Nothing here ran on Miyabi.

## 1. What was added, and what was changed outside the package

| path | what |
|---|---|
| `methods/h02_refresh/schedules.py` | `ScheduleSpec`, `EventSchedule`: the event schedules F, P, J, S, Pbal, every (pure functions of the step; no torch) |
| `methods/h02_refresh/shampoo.py` | `ScheduledShampoo` (the optimizer), `config_keys`, `RefreshError`, `block_grid`, counters |
| `methods/h02_refresh/diagnostics.py` | `attach_diagnostics`, `find_optimizer`, `ProbeBatch`, `install_probe` |
| `methods/h02_refresh/forks.py` | `ArmSettings`, `ForkSetup`, `fork_arm`, `grid_arms`, `run_h02_forks`, `checkpoint_arm` (on top of `experiments/p1_forks.run_fork_grid`, which is unchanged) |
| `methods/h02_refresh/smoke.py` | the L4 smoke/timing harness (`python -m physopt.methods.h02_refresh.smoke --mode F_K8 ...`) |
| `optim/registry.py` | entry `shampoo_refresh` (kind `matrix`, origin "physopt research, math after EO v0.5.0 Shampoo, Apache-2.0"); `check_config` / `normalise_config` / `construct` dispatch lazily to the package |
| `optim/eo_adapter.py` | the only file that imports `emerging_optimizers`: it now also exposes `shampoo_scale_factor(L, R, p_root_inv, mode, eps=)` (EO's `get_shampoo_scale_factor`, not KL-corrected) and re-exports `orthogonal_iteration` |
| `optim/build.py` | after construction, an optimizer that has `attach_names` gets `{id(param): (name, role)}` (used for per-role summaries) |
| `optim/composite.py` | `CompositeOptimizer.pop_reports()` and `.cost_counters()` (sub-optimizers that have them) |
| `runtime/runner.py` | after `optimizer.step()`, an optimizer with `pop_reports` has its report emitted as the event `optimizer_report` (`successful_steps`, `reports={name: report}`); not in shadow steps. This is the only change to the Runner. |

`pyproject.toml`, `uv.lock`, Emerging-Optimizers and `experiments/p1_forks.py` are untouched.

## 2. The optimizer

Registered name `shampoo_refresh`, `RunSpec` `optimizer.name: shampoo_refresh`, `optimizer.matrix: {...}`.
**Every constructor key is explicit; a missing, unknown or invalid key is refused** (`registry.check_config`, `OptimizerConfigError`,
`RunSpecError` at load). Keys, in order: `lr, momentum, shampoo_beta, eps, weight_decay, p_root_inv, scale_mode, block_size, arm, K,
delta, window, q, schedule_seed, repair`. The recipe values are in `configs/h02_p1/optim_shampoo_refresh.yaml`
(momentum 0.9, shampoo_beta 0.95, eps 1e-8, weight_decay 0.1, p_root_inv 4, scale_mode spectral, block_size 1024, `lr: 0.01` is a placeholder).

* Math = EO v0.5.0 `Shampoo`: EMA momentum `m`, factors `L`, `R` updated at every step with the bias-corrected `shampoo_beta`
  (`eps I` once at step 0), Tikhonov root inverse from eigenpairs `P = Q f(lam) Q^T`, EO's spectral scale factor (from the *current* factors),
  decoupled weight decay, `p <- p - lr d`. FP32 everywhere, matmul precision `highest` (TF32 off, restored afterwards).
* **Blocks**: each matrix is split into chunks of at most `block_size` along both dimensions (1376 -> 1024 + 352); every block has its own
  `L, R, P`. Dense42M has 56 matrix parameters and 80 blocks (`test_h02_registry.py`). Events are synchronous over all blocks and layers.
* **Events (`arm`, `K`)**: `P` is replaced only at the schedule's events, by eigh of the current `L`, `R`; between events the stored `P` is used.
  `every` = event at every step (K must be 1) = stock Shampoo. Step 0 of a run (or of a fork) is always an event.
  Gaps inside each window of `window` (W = 1024) steps, `d = delta` (`None` means `K/4`, which must be an integer for P, J, Pbal):
  `F` all gaps K (events at multiples of K; W plays no role); `P` the pattern `[K-d, K+d]` repeated `W/(2K)` times; `J` an independent random permutation of
  P's gap multiset in every window, a pure function of `(schedule_seed, window index)` (`default_rng(SeedSequence([seed, w]))`); `Pbal` the pattern
  `[K-d, K+d, K+d, K-d]` repeated `W/(4K)` times; `S` F's event positions plus the blend `d = (1-a) P_old m + a P_new m`, `a = min(1, j/q)`, `j = 1` on the event step.
  For P, J, Pbal the pattern length (2K, 2K, 4K) must divide W. Arms that do not read `delta`, `window`, `q` ignore them. Details: `schedules.py` docstring.
* **Repair (`repair`)**: `none`, `qr_full` (one warm-started `Q <- QR(L Q).Q` step per non-event step, `lam <- diag(Q^T L Q)`, `P` rebuilt from the new
  `Q, lam`), `qr_basis` (same basis update, but `lam` stays that of the last event). `S` does not combine with a repair (refused).
* **Failure**: a failed eigh/QR or a non-finite value raises `RefreshError(message, step=, stage=, param=)` *before any parameter of the step is
  written*. The eigh fallback to FP64 (EO behaviour) is counted (`eigh_fallbacks`).
* **State** (checkpointed, owner-private like the other matrix state): per parameter `step, sched_step, last_event, n_events, blend_j,
  exp_avg` and lists per block `L, R, QL, QR, lamL, lamR, PL, PR` (+ `PL_old, PR_old` while blending). The configuration `momentum, arm, K,
  delta, window, q, schedule_seed, repair, lr, ...` is in the **param groups**, which a checkpoint stores and `load_state_dict` restores: a
  checkpoint resumes with the schedule and `momentum` it was saved with.
* Class attributes: `batched_linalg = True` (same-shaped blocks with n >= 33 go through one batched eigh/QR on CUDA; smaller ones and CPU are per matrix,
  because cusolver's batched Jacobi for n <= 32 differs from the single solver), `compile_momentum = True` (see section 6).

### Equivalence with EO's stock `Shampoo`

`arm=every, repair=none`, one block (`block_size >= both dimensions`) equals `emerging_optimizers.shampoo.Shampoo` **bit for bit** (parameters, `exp_avg`, `L`, `R`)
over 20 steps: CPU FP32, CPU FP64 parameters with FP32 optimizer arithmetic, CUDA FP32 (`tests/methods/h02_refresh/test_h02_equivalence.py`); and through the
composite optimizer on a micro Dense model (`test_h02_registry.py`). Per block, the optimizer equals independent stock optimizers holding each block.
The first version was off by one ulp in `exp_avg` on CPU: EO's `_scalar_update` is `torch.compile`d and the compiled `lerp_` differs from the eager one on CPU by 1 ulp
(on the L4 compiled and eager agree). The momentum update is therefore a module-level compiled function with the same expression
(`shampoo.ema_update`); a test shows eager and compiled differ by < 1e-6 and that the comparison is not vacuous (K=2 and a different beta1 are detected).

## 3. Run a prefix

The prefix is an ordinary driver run of the h02_p1 recipe:

```
uv run physopt run --config src/physopt/configs/h02_p1/l4_dense42m_shampoo_refresh.yaml \
    --set optimizer.matrix.lr=<value> --set protocol.steps=<n> [--set protocol.checkpoint_every=<k>] [--stop-after-steps <m>] \
    --runs-root <dir> --ledger <dir>/ledger.jsonl
```
(`gh200_dense42m_shampoo_refresh.yaml` is the GH200 shape, microbatch 16; `cpu_tiny_shampoo_refresh.yaml` is the CPU test model.) The recipe: Dense42M, fixed-token
text train v1, sequence 1024, 16 sequences/update, FP32 parameters + bf16 autocast, deterministic, AdamW (0.9, 0.95) wd 0.1 for non-matrix parameters, global clip 1.0,
warmup 2 % of 100M tokens then **constant** LR (`min_lr_ratio: 1.0`, so the LR does not move across forks). The placeholders are marked in the YAML:
`optimizer.matrix.lr`, the AdamW `lr`, `resources.*`.

## 4. Run a fork grid

```python
from physopt.methods.h02_refresh.forks import grid_arms, run_h02_forks, ArmSettings, fork_arm
from physopt.methods.h02_refresh.diagnostics import ProbeBatch

arms = grid_arms(betas=[0.9, 0.99], ks=[4, 16, 64], steps=1000, arm="F", timing=False, update_rms=True)  # ref_b0.9, F_b0.9_K4, ...
report = run_h02_forks([ckpt_a, ckpt_a], arms, root="runs/forks", fork_seeds=[None, 7])    # second row = replicate row
```
* `grid_arms(betas, ks, steps, arm="F", schedule_seed=0, repair="none", reference=True, **setup_options)`: for every `beta1` the `every` reference
  (`ref_b<beta1>`, K = 1, first) and one arm per K (`<arm>_b<beta1>_K<K>`). `setup_options` -> `ForkSetup`: `timing, update_rms, r_t, report_every,
  probe, probe_every, cursor_offsets`. A single arm: `fork_arm(name, ArmSettings(arm, K, schedule_seed=0, delta=None, window=1024, q=4, repair="none", beta1=None), steps, match=None, **setup_options)`.
* `run_h02_forks(checkpoints, arms, root=, fork_seeds=None, ledger=, env=)` = `run_fork_grid` with one `ForkPair` per checkpoint (>= 2 arms).
  On a GPU pass `env=init_dist("cuda")` (`physopt.runtime.dist`); the default `DistEnv()` is a CPU environment, and `run_fork_grid` refuses a checkpoint whose RunSpec
  device differs from `env`.
* What the setup does (`ForkSetup.__call__`, `ForkArm(setup=...)`): sets `beta1` and installs the schedule at the fork's step 0, **keeps `m`, the factors and the
  stored preconditioners** (events at step 0 then rebuild `P` from the current factors), switches the diagnostics on, registers `track_work("h02_refresh", counters)` and
  `track_work("h02_arm", ...)`, writes `h02_arm.json` + the `h02_arm_installed` event (effective config, the parent's config, cursor offset, fork seed).
  The same record is in the fork's `cost.json` / manifest under `work.extra.h02_arm`, and `checkpoint_arm(final_checkpoint)` reads the arm a checkpoint carries.
* A fork's checkpoint **resumes as the fork** (no setup needed) and can be forked again (`test_h02_forks.py`).
* **Replicate rows**: what the existing code supports is a cursor offset: `cursor_offsets={fork_seed: n}` advances the data cursor by `n` global batches after loading,
  identically for every arm of that row (a replicate row = same checkpoint again with another `fork_seed`). A different data seed is *not* possible for a resumed run
  (the source fingerprint contains the seed). `ForkPair.seed` reseeds only the RNGs; the data order does not depend on them.
* The loss probe (`ProbeBatch.from_spec(spec, vocab)`: first 16 sequences of the dev split; `ForkSetup(..., probe=pb, probe_every=k)`) emits `h02_probe` events
  (`t_next`, `age_prev`, `loss`) after the backward pass every `k` steps; for forks and custom loops, not for `run_training`.

## 5. Cost counters and diagnostics

* `optimizer.cost_counters()` (cumulative; also `CompositeOptimizer.cost_counters()` -> `{name: counters}`): `steps, event_steps, repair_steps, eigh_matrices, qr_matrices,
  eigh_fallbacks, factor_seconds, eigh_seconds` (events: eigh + root-inverse rebuild), `qr_seconds` (repair steps: QR, eigenvalue estimate, rebuild), `apply_seconds`
  (the seconds need `timing=True`: CUDA events, one synchronisation per step), `old_p_bytes`, `old_p_bytes_peak` (preconditioners held for the S blend), and `state_bytes()`.
* `attach_diagnostics(runner_or_optimizer, timing=False, update_rms=False, r_t=True, report_every=1)`. Per step a report `{step, sched_step, event, age, n_events, arm,
  repair, alpha, old_p_bytes, times?, update_rms?, r_t?}` is emitted as the Runner event `optimizer_report` (events always; other steps every `report_every`).
  `update_rms`: RMS of the applied update per role group (attention / mlp / other). `r_t` (at events, when an old preconditioner exists): per block
  `R_t = ||(P_new - P_old) m|| / ||P_old m||` of the direction, summarised as median / max over blocks, per parameter and per role group.
* The schedule objects answer "what was the age": `EventSchedule(ScheduleSpec(...)).is_event(t) / last_event(t) / age(t) / events(n) / ages(n) / window_stats(w)`.

## 6. Things to know

* The first event of a run/fork never blends (no old preconditioner); `S` with `q = 1` is `F`.
* `S` holds the old preconditioners only while it blends (`old_p_bytes`, `old_p_bytes_peak`); every event stores the eigenbasis `Q` and eigenvalues `lam` per block next to `P` (the `qr_*` repairs start from them).
* **Cost records**: the optimizer's counters reach a cost record only for forks (`ForkSetup` registers `track_work("h02_refresh", ...)`); the driver prefix run does not
  record them. `eigh_seconds`, `qr_seconds`, `factor_seconds` and `apply_seconds` stay 0 unless `timing=True` (`ForkSetup(timing=False)` by default): turn timing on for every
  fork grid whose cost is compared. Without timing the optimizer still does a few host syncs (finite checks of the eigenpairs / QR results at events and repair steps, the
  `R_t` read-back at events); they add to the per-step cost of `qr_full` / `qr_basis` in a timing comparison, and are present in every arm.
* **`RefreshError` leaves a mid-step state**: it is raised before any parameter is written, but `m`, `L` and `R` of that step were already updated in place, and only the
  eigenpairs are checked for non-finite values. A state saved after the failure (for example by the driver's failed-run save) is therefore mid-step: parameters untouched,
  `m`, `L`, `R` advanced by one step, `step` / `sched_step` not advanced. Treat a failed run as failed; do not resume from that state.
* TF32 is off for the optimizer's matmuls; the model keeps its own precision policy.
* Heavy checkpoint-producing runs belong under `/home/yu/workspace/llm-opt-runs`; the tests use `tmp_path`.

## 7. Not covered

* **Multi-rank**: only single-rank runs are tested (the fork grid is single-rank by construction). The matrix optimizer state is owner-private in the existing composite
  design, and `shampoo_refresh` goes through the same owner machinery as the EO names, but no test runs it with `world_size > 1`.
* **GH200 / Miyabi**: nothing ran there. `gh200_dense42m_shampoo_refresh.yaml` loads and is checked against the recipe, it has not been run.
* **Learning behaviour**: the smoke runs show finite losses and timings, nothing about convergence or about which schedule is better. `optimizer.matrix.lr` (0.01) and the
  AdamW `lr` are placeholders; no LR calibration was done.
* **Precision / shapes**: FP32 optimizer arithmetic only; FP64 parameters are tested on CPU, not on CUDA; bf16 parameters, non-2D parameters (refused by the matrix
  group) and parameter sharding are not covered.
* **QR repair** is "Alg. 2 style" of arXiv 2607.20548 as described in the brief (warm-started orthogonal iteration step, `lam` from `diag(Q^T L Q)`); it was tested
  against eigh on constructed SPD factors, not against numbers of the paper.
* **Replicate rows** are cursor offsets of the same data stream, not new data seeds (see section 4).
* **Loss probes** are emitted by a Runner hook installed by `ForkSetup`; `run_training` (the prefix) does not install them.
* **Timing**: the L4 is shared with other sessions; numbers in `smoke-l4/` are those of a loaded card and host (utilisation and load recorded per mode). The
  optimizer step is not `torch.compile`d (only the momentum update is, as in EO).
* The bitwise EO equivalence holds for the tested shapes and devices (section 2); a batched solver call on CUDA (`batched_linalg=True`, same-shaped blocks with n >= 33)
  is only close to, not bitwise equal to, per-matrix calls (`test_h02_equivalence.py`, `test_h02_blend_repair.py`: rtol 1e-4); `every` with `batched_linalg=False` is bitwise.

## 8. Tests

The machine has an L4, so the CUDA cases ran (a skip below is a skip by design, with its reason). All runs use `TMPDIR` and `--basetemp` on NFS under `/home/yu/workspace/llm-opt-runs/tmp/T-0045`.

| selection | commit | collected | ran (passed) | skipped | deselected | failed | time |
|---|---|---|---|---|---|---|---|
| done check: `tests/methods/h02_refresh tests/optim` (`rl task test T-0045`, outcome **pass**), after merging `main` | 735ad9c | 267 | 266 | 1 | 0 | 0 | 12 min 59 s |
| the same selection before the merge | 36e99b3 | 267 | 266 | 1 | 0 | 0 | 12 min 34 s |
| of which `tests/methods/h02_refresh` | 36e99b3 | 154 | 153 | 1 | 0 | 0 | |
| of which `tests/optim` (pre-existing) | 36e99b3 | 113 | 113 | 0 | 0 | 0 | |
| regression of the shared code the package touches: `tests/runtime tests/driver tests/p1_forks tests/p1_prefix tests/p1_probes` (before the merge) | b091323 (runtime/ and optim/ sources unchanged until the merge) | 256 | 256 | 0 | 0 | 0 | 17 min |
| extra check of the merge, CPU only (`CUDA_VISIBLE_DEVICES=` empty): `tests/methods/h02_refresh tests/optim tests/p1_h08 tests/p1_forks` | 735ad9c | 430 | 392 | 38 | 0 | 0 | 13 min 42 s |

* The 38 skips of the CPU-only row are all CUDA cases ("no CUDA device" / "CUDA not available") of `h02_refresh`, `optim` and `p1_h08`, hidden on purpose; the CUDA cases of the first two ran in the done check above.
* The one skip of the done check: `tests/methods/h02_refresh/test_h02_equivalence.py:52` "FP64 parameters are covered on CPU (the L4 case is FP32, as in T-0005)" (the FP64-parameter equivalence case on CUDA).
* The first `rl task test` at b48d1dd **failed at collection** (3 errors): `from conftest import DEVICES` resolved to `tests/optim/conftest.py` when both directories run in one session. Fixed in 36e99b3 (`DEVICES` is in `h02_helpers.py`); the counts above are from the run after the fix.
* Per file (`tests/methods/h02_refresh`): `test_h02_schedules.py` (schedule shapes, ages, windows, J seeds, validation), `test_h02_equivalence.py` (bitwise stock equivalence, blocks = independent stock optimizers, negative controls),
  `test_h02_blocks_events.py` (blocks, events, counters, report cadence, batching, failure semantics), `test_h02_blend_repair.py` (S hand computation, QR convergence on a fixed SPD factor, `qr_basis` holds `lam`),
  `test_h02_registry.py` (registry, explicit keys, composite path equals the stock class over 20 steps, AST import rule, configs = the recipe), `test_h02_resume.py` (save/resume mid-window, mid-blend and during repair equals the
  continuous run bitwise, CPU and CUDA, with a negative control), `test_h02_forks.py` (fork changes beta1 and schedule, keeps m and factors, step 0 is an event, arm recorded, fork checkpoint resumes as the fork, replicate cursor offsets, `grid_arms`).
* Lint: `ruff check` and `ruff format --check` pass on `src/physopt/methods/h02_refresh`, `src/physopt/optim`, `tests/methods/h02_refresh` (other files of the repository have pre-existing findings that are not touched here).

## 9. L4 smoke and timing

`research/work/T-0045/smoke-l4/summary.json`, `REPORT.md` (commit, command, environment, numbers). Run: `research/work/T-0045/smoke-l4/run_all.sh` (one process per mode through
`python -m physopt.methods.h02_refresh.smoke --mode <F_K8|F_K64|P_K16|J_K16|S_K16|qr_full_K16|qr_basis_K16|every> --untimed 20 --timed 200`; each mode is registered as a trial attempt just
before it starts); `make_report.py` writes the summary from `<out>/<mode>/result.json`. The eight trial attempts are ATT-0358-1 ... ATT-0367-1 (RUN-0358 ... RUN-0367), 220 steps each, all steps accepted, all losses
finite, about 18 min of an exclusive L4 (about 0.3 L4·h). Key numbers (Dense42M, microbatch 8, 16 x 1024 tokens/update): an event (batched eigh of 160 block factors + rebuild) costs 0.36-0.42 s; tokens/s 41-46k for F K=8/64, P, J, S
(optimizer 8-18 % of the step), 21.6-22.1k for `every` and for `qr_full` / `qr_basis` K=16 (a QR repair step, 0.41 s, costs as much as an event); peak allocated 6.7 GB (S: +0.22 GB while blending); optimizer state 0.76 GB.

# Prep 1 (H07-P1 gate 1 engine): causal basis replay, oracle-projection branches, per-sequence dev evaluation

Why: H-0039's first gate (research/work/T-0041/plan.md § 2, read it whole) asks whether projecting AdamW's
de-decayed displacement onto a causal rank-8/16 basis keeps ≥ 90 % of the dev-loss improvement of full updates
over 128 real steps, at R1's three forks. This task builds and tests the engine; the sealed run is a later execute
task (R1 itself is produced by scientist-H1.8.1; you do not run R1).

Where: new package `src/physopt/experiments/h07_p1/`, tests `tests/h07_p1/`. Use the shared tools read-only:
T-0034 (R1 config/replay, research/work/T-0034/BRIEF.md), T-0036 fork grid (`physopt.experiments.p1_forks`),
T-0035 probes (`physopt.services`). Do not change their interfaces or the Runner; if you find you must, stop and
block the task (`rl task block`) with what and why — shared-code changes go through the coordinator.

## What to build

1. **De-decayed displacement.** For each real step, d_n = θ_{n+1} − (1 − η_n·wd_g)·θ_n over all trainable
   parameters (wd_g of the parameter's group; 0 for no-decay groups), FP32, flattened in a fixed documented
   parameter order (D = 41,689,600 for Dense42M). It must equal AdamW's −η_n·m̂/(√v̂+ε) for that step.
2. **Causal basis.** H07 § 2 incremental weighted thin SVD: S ← [√ρ·S, √(1−ρ)·d_n/η_n], compress to the top 2r
   columns after each append, ρ = exp(−1/256), FP32 column storage, FP64 for the small Gram/SVD; U_r = top-r left
   singular vectors, orthonormal. One sketch per r ∈ {8, 16}. Also keep, for the 64-step basis window only, the
   exact top-r subspace of the same weighted columns (diagnostic: principal angles sketch vs exact). Columns may
   live on CPU (64 × D FP32 ≈ 10.7 GB); U on the GPU for projection (D × 16 FP32 ≈ 2.7 GB).
3. **Replay driver.** From R1's early checkpoint (2731 / 5783 / 8834), run the 64 basis-window steps feeding the
   sketches, fix U_8, U_16 (save to disk with a digest), continue the 256-step window and the last step to the
   fork (3052 / 6104 / 9155). Keep feeding a second pair of sketches through the 256-step window to give
   U_r^fresh at the fork (save too). During the 256-step window record per step: ‖U_rᵀd_n‖/‖d_n‖, x_n =
   U_rᵀ(θ_n − θ_ref) (θ_ref = state at the end of the basis window; store U_rᵀθ_ref only), u_n = U_rᵀd_n/η_n, s_n =
   log-RMS of the last real gradient (after clipping, and before, both), exp_avg, exp_avg_sq, and log η_n. Compare
   the replayed fork state with R1's saved fork checkpoint (existing compare-states logic): bitwise or the maximum
   differences, recorded.
4. **Branch arms** (via `run_fork_grid` from R1's saved fork checkpoint; R1's data order and LR schedule): `full`;
   `proj{r}`: after the real optimizer step set θ_{n+1} = (1 − η_n·wd_g)·θ_n + U_rU_rᵀ d_n; `comp8`: (I − U_8U_8ᵀ)
   d_n instead; `fresh{r}`: projection on U_r^fresh. Real gradients, clipping, m, v, bias-correction step, clocks,
   cursor and decay exactly as in `full`; only the de-decayed displacement is replaced. Count the projection's
   extra work (matvecs, seconds, U bytes) in the fork grid's work/state counters. Horizon configurable (128;
   extension to 512 for full/proj8/proj16).
5. **Per-sequence dev evaluation.** Text dev split of data v1, every sequence, per-sequence NLL sum and valid
   token count (npz), bitwise deterministic; at the fork (twice) and at configurable branch steps (32, 64, 128;
   and 256, 512 when extended). Totals must equal `Runner.evaluate` over the same ids.
6. **Analysis.** Exactly plan § 2: V = token-weighted mean; Δ_base and its paired bootstrap over sequences
   (10,000 resamples, seed 0) → identifiable iff 2.5 % quantile > 0; extension rule; R_r,c with paired-bootstrap
   95 % interval; G1_8, G1_16, gate 1 (pass / fail / undetermined) and descriptive rows (comp8, fresh8, fresh16,
   captured fractions, sketch-vs-exact angles, replay comparison). Output summary.json + summary.md.
7. A run config (yaml) for the three forks, parameterised by the R1 run directory, and a CLI entry that runs one
   fork end to end (replay → arms → evaluation), writes everything under a given output root and appends to the
   ledger; plus the analysis entry over the outputs.

## Tests (tests/h07_p1, CPU, fast)

- d_n equals the AdamW update term on a tiny model with decay and no-decay groups, with and without clipping.
- Sketch: exact when columns ≤ 2r; weighting equals an explicit weighted SVD; U orthonormal; FP32/FP64 as stated.
- Projection arm vs full arm from the same state and batch: same gradient, m, v, step, decay, clocks, cursor,
  token and backward counts; displacement in span(U) (relative residual ≤ 1e-5); proj + comp displacements sum to
  the full displacement on one step from an identical state.
- Causality: changing data after the basis window does not change U_r; U^fresh depends only on pre-fork steps.
- Tiny replay: early checkpoint → replay → fork state bitwise equal to the saved fork (CPU).
- Per-sequence evaluation sums equal `Runner.evaluate`.
- Analysis on synthetic per-sequence arrays: known R and gate outcomes, the 512-step extension path, and the
  "< 2 identifiable → undetermined" path.
- A tiny CPU end-to-end (tiny prefix with its own scheduled early/fork checkpoints) through summary.json.

## Smoke and budget

One short L4 smoke of Dense42M with a short R1-like prefix of your own (r1.yaml with few steps and early checkpoint
positions; outputs under /home/yu/workspace/llm-opt-runs/T-xxxx/, never /tmp): report seconds per step for full
and proj16 arms, replay + sketch overhead, evaluation seconds, peak CUDA and CPU memory, so the execute task can
size its run. Envelope: ≤ 1 L4, ≤ 0.3 L4·h, ≤ 4 short trials, ≤ 10M main tokens; 0 GH200·h. Temporary files
under /home/yu/workspace/llm-opt-runs/tmp/ (TMPDIR, TORCHINDUCTOR_CACHE_DIR, pytest --basetemp); delete yours at
the end. Deliver a short note research/work/<task>/BRIEF.md: entry points, outputs layout, measured costs.

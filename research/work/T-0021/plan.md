# T-0021 plan: H-0034 (H07-P0b) identifiable memory closure

Hypothesis (H-0034): in the E-0006 solvable systems (κ 10/100), a memory closure made identifiable off the slow
manifold — fitted on excited data (kicked or process-noise trajectories) or with a structured MZ kernel — predicts
the immediate x-kick and hidden-kick responses (R5 ≤ 0.2) and beats Markov DMD by ≥ 20 %, while a closure fitted
only on unperturbed trajectories does not. Purpose: was H-0026's failure (D-0011) non-identifiability from smooth
trajectories, or a short fitted memory that cannot carry the transient? It decides how H07-P1 fits its closure.

Source: docs/start/H07_mori_zwanzig_training.md § 4 P0 (with § 2, § 5); parent plan research/work/T-0017/plan.md
(system, test set, metrics and statistics are reused unchanged). Envelope: this machine's CPU only, < 1 CPU·h,
no GPU, no Miyabi. Parent flag: H-0026 is challenged; this child asks why, it does not reopen H-0026.

## 1. Pilot (trials, seeds 0–9, not evidence) — research/work/T-0021/trials/

Test data = the parent's exact main-grid test set (run.make_data); only the training data or the kernel changes.
All on the 8 SEP cells (κ 10/100 × g 0.5/1 × σ 0/0.01). gm over 10 seeds; R5 / D5 as in the parent.

- excite.out: hidden-state kicks or full-state process noise in the training data ruin every x-only fit, DMD
  included (test D5 ≈ 0.5 for K = mixed x/y kicks, 0.09–0.6 for process noise ν 0.05 at 8–128 trajectories; CV
  picks λ_rel = 1). A hidden kick is an innovation the x history cannot explain; with 8 trajectories a few such
  events dominate the regression. Process noise has the same problem on every step (drift/noise ≈ 0.2 per step);
  at 3,072 transitions mem4 is still 2× worse than DMD on x_first. A structured kernel on smooth data (EMA
  features, decays e^-1, e^-3, 8 lags) fails like mem4 (x_first R5 ≈ 3.0): on slow-manifold data any linear
  functional of the history that vanishes on the manifold is unidentified, whatever its parametrization.
- excite2.out: x-only kicks (Kx: two kicks per training trajectory at t 20, 30, ε 1, random directions; the
  transition into a kick is dropped as exogenous) make mem4 identifiable. κ 10, g 1: x_first R5 6.5e-4 (σ 0) vs
  2.97 for the parent's fit; ratio to DMD on the same data 0.012 (σ 0), 0.74–0.79 (σ 0.01, 8 trajectories),
  0.55–0.63 (32 trajectories). y_delayed, x_delayed, test D5 all ≤ 0.06 in every SEP cell. y-only (Ky) and mixed
  (Kxy) kicks fail as above.
- excite3.out: noise-only control (κ 10, g 0.1: hidden effect g² = 0.01) at σ 0.01: Kx mem4 / DMD on x_first is
  1.38 [1.23, 1.56] (8 trajectories), 1.09 (32). History does not average the observation noise to a gain here,
  so a σ 0.01 gain at g 1 is attributable to the memory term.

Consequence for the design: the gated route is Kx; the other routes are run and reported (they answer the purpose:
which excitation identifies the closure) but cannot carry the verdict. The confirmatory run uses fresh seeds.

## 2. Experiment (one execute task; code under src/physopt/p0/h07/, parent modules unchanged)

- System, test set, kicks, launches, metrics: exactly E-0006 (research/work/T-0017/plan.md § 1–3), system seed 2026,
  **seeds 100–119** (20, fresh; the pilot used 0–9). 27 cells κ × g × σ.
- Training data routes (8 trajectories, 48 steps, fit window n ∈ [16, 40), observation noise as the parent):
  - **U** (control): the parent's unperturbed trajectories (192 transitions).
  - **Kx** (tested): same initial states, x-kicks at t 20 and 30 (ε 1 of ‖x_t‖, random direction, own RNG stream);
    the transitions 19→20 and 29→30 are dropped from the targets (exogenous jump) → 176 transitions.
- Fitting (identical for U and Kx; the routes differ only in data): ridge as the parent (standardized inputs,
  intercept unpenalized), λ_rel ∈ {1e-6, 1e-4, 1e-2, 1} by leave-one-training-trajectory-out CV on the 5-step free
  roll vs the held-out observations at launches 20, 24, 30, 34 (no kick inside any horizon). Also the parent's exact
  fit on U ("U-parent", replication, reported).
- Models: nomem (DMD), linext, rf, mem1, mem2, mem4, mem8 per route; analytic mori0, mori4, plain4, plainfull.
- Statistics: per-seed median over launches; cell = gm over 20 seeds; paired gm ratio with a Student-t 95 %
  interval on the mean log-ratio (df 19).

## 3. Decision rule (pre-registered; tested model = Kx mem4; ε 1; revised after design review RV-0021)

SEP = κ ∈ {10, 100} × g ∈ {0.5, 1} × σ ∈ {0, 0.01}. PRED = x_first at κ 10, g 1, σ ∈ {0, 0.01} (the parent's G3
cells, where the analytics put the memory transient: Mori-Markov R5 0.046 / 0.050 vs plain-4 ≈ 0 / 0.023).

- G1 accuracy kept: Kx mem4 test D5 ≤ 0.1 in all 8 SEP cells.
- G2 responses: Kx mem4 R5 ≤ 0.2 for x_first, x_delayed, y_delayed in all 8 SEP cells (the parent's G2 set).
  Scope (RV-0021 F2): hidden kicks are gated only after h = 4 post-kick observations (y_delayed); y_first is
  reported, not gated. At κ 10 no x-only closure can predict a hidden kick one step after it (E-0006: the analytic
  closures with the true dynamics give R5 0.92–1.03), so a supported verdict covers the immediate x-kick and the
  delayed hidden-kick responses only, not the immediate hidden-kick response the H-0034 wording could suggest.
- G3 gain over Markov DMD: Kx mem4 / Kx nomem (same data) on PRED ≤ 0.8 with upper bound < 1 in both cells.
  G3_excluded: lower bound > 0.8 in both. (The Markov set {nomem, linext, rf} ratio with the parent's Bonferroni
  bound, and the ratio to the parent's U DMD, are reported.)
- C contrast (affirmative, RV-0021 F1): the U mem4 closure (same fitting as Kx) fails G2 in ≥ 4 SEP cells, or its
  gain over U nomem is excluded (lower bound > 0.8 in both PRED cells). no_contrast = U mem4 passes G2 in all 8 SEP
  cells and G3. Neither = contrast_unresolved: cannot support.
- Verdict: check_code if any gated series (SEP cells, U and Kx, nomem and mem4, test and the G2/PRED evals) has a
  non-finite value. supported = G1 ∧ G2 ∧ G3 ∧ C. challenged = response_fail (Kx: ≥ 4 SEP cells pass G1 and fail
  G2) ∨ accuracy_loss (Kx fails G1 in ≥ 4 SEP cells) ∨ G3_excluded ∨ no_contrast (each named). Otherwise
  inconclusive (including contrast_unresolved).

## 4. Secondary (reported, not gated)

- S1 data: Kx with 16 and 32 trajectories (first 8 shared).
- S2 λ criterion: Kx with one-step leave-one-trajectory-out MSE.
- S3 hidden excitation: Ky (y-kicks at 20, 30) and Kxy (alternating) with 8 and 32 trajectories.
- S4 process noise: full-state OU forcing ν 0.05 (as E-0006 S4) on 8, 32, 128, 512 training trajectories,
  one-step CV (the 5-step criterion against noise-dominated observations collapses to λ 1).
- S5 structured kernel: EMA kernel (decays e^-1, e^-3, 8 lags; same input size class) on U and on Kx data.
- S6 system replicate: system seeds 2027, 2028 (U and Kx, SEP cells), G1–G3 recomputed.
- S7 hidden size: Kx 8 trajectories, κ 10, g 1, σ 0/0.01, ny ∈ {32, 64, 128}, mem_h h ∈ {0, 1, 2, 4, 8}.
- All 27 cells (κ 1, g 0.1 = the noise-only control, σ 0.1), ε 0.1, k 1/10, y_first, U-parent, analytic closures.

## 5. Steps

1. E-x + execute task (I write code, manifest, semantic tests; test; design review; dispatch to a researcher to
   run and summarize; ~0.1 CPU·h).
2. Accept → verdict draft from § 3 → conclusion review → final → deliver.
3. If supported, the P1 consequence to record: the closure must be fitted on transitions that excite the
   off-manifold directions through the observed coordinates (perturbation branches), not on the smooth main
   trajectory and not on noise-dominated data; if Kx needs more data at σ 0.01, S1 gives the budget.

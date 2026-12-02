# H-0034 (H07-P0b) verdict rationale: supported

Revision 2, after conclusion review RV-0023 (F1 the contrast shows a predictive rescue by this fit, not recovery of
the memory coefficients — readings and negative routes qualified; F2 the one-observation hidden-kick statement
limited to the closures evaluated; F3 the g = 0.1 control narrowed).

Evidence: EV-0007, E-0008 run once at the sealed design 619fd76 (T-0022, merged 2a2c347): 1,780 jobs, 0 numerical
failures, seeds 100–119 (fresh; the pilot that fixed the design used 0–9). Outputs: research/work/T-0022/e8/
(summary.md, result.json, runs.csv.gz). Decision rule: research/work/T-0021/plan.md § 3, pre-registered and revised
after design review RV-0021 (F1 affirmative contrast, F2 hidden-kick scope) before the run.

## What the rule returns

verdict **supported**: G1, G2, G3 and C true; response_fail, accuracy_loss, G3_excluded, no_contrast and
contrast_unresolved false.

## Results (SEP cells κ 10/100 × g 0.5/1 × σ 0/0.01; gm over 20 seeds; ε 1)

Tested = the parent's 4-lag ridge closure (mem4) fitted on 8 training trajectories with two observed-coordinate
kicks each (Kx; 176 fit transitions, the kick jumps dropped from the targets). Control = the same fit on the parent's
unperturbed trajectories (U; 192 transitions). DMD = the Markov ridge fitted on the same data.

| evaluation | Kx mem4 (σ 0) | Kx mem4 (σ 0.01) | U mem4 (σ 0) | U mem4 (σ 0.01) |
|---|---|---|---|---|
| new initial states, D5 (G1 ≤ 0.1) | 3.3e-6–4.6e-4 | 0.038 | 2.0e-5–3.0e-5 | 0.039–0.047 |
| x-kick, immediate, R5 | 4.3e-6–6.5e-4 | 0.044–0.047 | 2.97–2.99 | 0.93–1.00 |
| x-kick, after 4 observations, R5 | 3.1e-6–6.3e-4 | 0.041–0.042 | 8.6e-4–0.046 | 0.048–0.062 |
| hidden kick, after 4 observations, R5 | 3.6e-6–0.020 | 0.048–0.053 | 0.87–1.14 | 0.22–0.29 |

- G1 and G2 hold for Kx in all 8 SEP cells; U fails G2 in all 8 (its immediate x-kick and delayed hidden-kick
  errors are the parent's).
- G3 (PRED = immediate x-kick at κ 10, g 1), Kx mem4 / Kx DMD: σ 0 0.013 [0.012, 0.015], σ 0.01 0.742
  [0.671, 0.820]; both ≤ 0.8 with upper bound < 1.
- C: U mem4 / U DMD on PRED is 48.7 [45.8, 51.7] and 4.6 [3.4, 6.2] (gain excluded) and U fails G2 in 8/8.

## How firm the gain is

- The σ 0.01 gain at the parent's data budget is narrow: 0.742 against the 0.8 threshold. On the replicate systems
  (S6) Kx passes G1 and G2 in all 8 cells on both, and G3 passes on system 2027 (σ 0.01: 0.771 [0.699, 0.850]) but
  not on 2028 (0.806 [0.740, 0.879]: point just above 0.8, not excluded). U fails G2 in 8/8 with its gain excluded
  on both replicates. The σ 0 gain is about 0.013 on all three systems.
- More kicked data makes it clear (S1, σ 0.01): 16 trajectories 0.579 [0.535, 0.627], 32 trajectories 0.520
  [0.481, 0.562].
- λ criterion (S2): with one-step CV instead of the 5-step free roll, σ 0.01 is 0.798 [0.715, 0.891]: at the
  threshold.
- Noise-only control (κ 10, g 0.1, σ 0.01; hidden effect g² = 0.01): Kx mem4 / Kx DMD 1.355 [1.242, 1.477]. Where
  memory is negligible, the lags give no net gain under this noise. Changing g also changes the dynamics, so this
  comparison does not isolate how much noise averaging contributes to the σ 0.01 gain at g 1 (RV-0023 F3).
- Where the analytics place no material transient (κ 100, or g 0.5, at σ 0.01), Kx mem4 is worse than Kx DMD on
  the immediate x-kick (1.27–1.35) although its R5 (≤ 0.047) passes G2. The ≥ 20 % gain holds at κ 10, g 1
  (where it was predicted) and at σ 0 everywhere; it is not a property of every separated cell.
- Hidden size (S7, κ 10, g 1, descriptive): the Kx mem4 gain on the immediate x-kick holds at ny 64 and 128
  (σ 0: 0.011, 0.011; σ 0.01: 0.603, 0.532); the history needed for it did not grow from 32 to 128.

## Which training data give a predictive closure (the hypothesis's purpose)

D5 and R5 measure prediction, not whether the fitted memory coefficients are unique or equal the true kernel. The
statements below say which training data let this ridge fit predict the evaluated responses; they do not show that
the memory term was recovered or, for the failing routes, why it was not (RV-0023 F1).

- Kicks to the observed coordinates (Kx): a predictive closure, as above.
- Kicks to the hidden state (Ky; Kxy alternating) with 8 or 32 trajectories: no predictive closure. Even the Markov fit degrades
  (test D5 0.19–0.66 in the g 1 cells), and at κ 10, g 1 mem4 does not beat DMD on the same data on the immediate
  x-kick (Ky 1.49–1.56; Kxy 0.98–1.55). At κ 100 with 32 trajectories mem4 does beat the same-data DMD there
  (0.57–0.71), but neither fit is accurate (mem4 test D5 0.24–0.34, immediate x-kick R5 0.10–0.19).
- Full-state process noise (P, ν 0.05) with 8 to 512 trajectories (up to 12,288 transitions): no predictive
  closure. mem4 / DMD on
  the immediate x-kick is 1.39–2.65 in every SEP cell and size; at 512 trajectories DMD reaches test D5
  0.044–0.047 (κ 10, g 1) and mem4 remains worse.
- Structured kernel without excitation (S5, exponential-sum EMA kernel on U): no predictive closure; immediate
  x-kick R5 3.04 at σ 0 (49.8× U DMD), the parent's failure. On Kx data the same kernel predicts (0.023× and 0.73×
  Kx DMD at σ 0 / 0.01). For this kernel the training data, not the structure, decided the outcome.
- The parent's exact fit (U-parent, replication) reproduces E-0006's failure on the fresh seeds (immediate x-kick
  R5 2.96–2.98 at σ 0, 0.93–0.99 at σ 0.01, in the g 1 and κ 10 g 0.5 cells shown in result.json).

## Readings (hypotheses, not shown by this experiment)

- The contrast shows that, at the same budget and with the same closure class, changing only the training data from
  smooth trajectories to trajectories with observed-coordinate kicks rescues the prediction: the immediate x-kick
  error falls from about 3 (worse than staying put) to below 1e-3 at σ 0. This is consistent with the parent's
  failure (D-0011) being poor excitation — smooth slow-manifold data not determining the off-manifold part of the
  memory term — rather than a short fitted memory being unable to carry the transient. It is an explanation, not a
  measurement: no coefficient-recovery or uniqueness check was run.
- Why hidden kicks and process noise did not give a predictive closure: for an x-only closure they are unobserved
  innovations, so they may enter the regression as large target noise (a hidden kick moves x by its full footprint
  over the next steps; process noise does so on every step). Not isolated here: no intervention varied the
  innovation size at fixed excitation.

## Scope and limits

- Hidden kicks are covered only after 4 post-kick observations (RV-0021 F2). One observation after a hidden kick
  at κ 10, none of the closures evaluated predicts the response: Kx mem4 R5 1.04 (σ 0); the analytic plain closure
  1.04 (it drops the hidden forcing term, so it is no bound for every x-based predictor); the best evaluated, mem4
  fitted on hidden-kicked data (Ky, 32 trajectories), 0.56 at σ 0 and σ 0.01, still above 0.2 (RV-0023 F2). At
  κ 100 the Kx closure predicts it (R5 0.007 / 0.051 at σ 0 / 0.01).
- Tested conditions only: linear gradient flows, 8 observed / 32 hidden coordinates (128 in S7), Δt 0.1, two
  kicks of relative size 1 per training trajectory at known times whose jump transitions are dropped from the
  targets, 8 training trajectories (16, 32 in S1), λ by grouped CV on training data only.
- EV-0007 is recorded at the evidence level "exploratory" (as imported by the researcher); the design review RV-0021
  passed with no open findings.

## Consequence for H07 P1

The P1 screen fits its closure on 192 real updates of the main trajectory, the analogue of the U route that failed
here. This P0 points (as a design suggestion, not a demonstrated transfer) to fitting the closure on transitions
that contain perturbations of the retained coordinates
at known times (perturbation branches, with the perturbation transition itself excluded), not on the smooth
trajectory alone. Two cautions carry over as hypotheses: SGD-like noise on every step was not a substitute for
deliberate perturbations at the data sizes tried, and perturbations that reach directions outside the retained
subspace degraded the fit. Which LLM perturbation resembles which P0 kick is open.

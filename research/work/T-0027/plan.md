# T-0027 plan: test H-0030 (H08-P0)

Source: docs/start/H08_information_budget_transition.md § 3 (P0), with § 2.1–2.2 (algorithm, features, label) and
§ 6 (falsifiers). CPU only (envelope: local 32 cores shared with H00; no GPU, no Miyabi). The parent H-0001 (H00
framework) is untested; this P0 does not use the framework (user release 2026-11-30), so the flag does not block it.

## 1. Decision rule (as stated in H-0030, operationalised in § 4)

- Supported (engineering layer, "B" of source § 1): on unfitted drift speeds / dimensions the boundary indicator
  still predicts failure.
- Phase-transition layer ("A" of source § 1) additionally needs a pre-chosen finite-size-scaling (FSS) form to beat
  smooth logistic / spline models in held-out prediction error; otherwise only the engineering layer is kept.
- Challenged: the boundary moves arbitrarily with the window, or cannot be extrapolated.

Naming: the source uses A/B twice. Here *setting A* = intermittent gradient sketch, *setting B* = full gradient,
history-only compression; *layer A* = sharp (FSS-supported) transition, *layer B* = engineering boundary.

## 2. Pilot findings (trials, seeds 0–9, not evidence; research/work/T-0027/trials/)

1. Setting B at fixed eta = 0.2: no-history (V = (1-beta) G) is 20–40x worse in loss than full momentum because the
   out-of-subspace step is attenuated by (1-beta). This is the amplitude effect the source warns about (§ 2.1). With
   eta chosen per method (pilot_B2), all methods tie in noisy regimes; only the noise-free drift case keeps a large
   gap (momentum allows a larger stable eta). Loss is therefore reported (fixed eta and best of {0.05, 0.2, 0.5}),
   not used as the failure label.
2. Setting B state tracking (pilot_B3): results at d = 64 and d = 128 agree to ~0.01 at the same rank ratio rho
   (strong self-averaging; per-column normalisation works). Window labels are near-deterministic per cell. With
   gradient noise (sigma 0.01) the update cosine stays < 0.8 for every rho <= 1/2 (isotropic noise: cos ~
   sqrt(1 - beta^2 (1 - rho))), so the boundary lies between 1/2 and 3/4: rho = 3/4 is added (dynamics only; r >= d/2
   saves no memory in this implementation, as the source allows for P0). The refresh interval K matters as much as
   rho, also at omega = 0 (the gradient subspace changes as fast modes converge).
3. The update-direction cosine label (source § 2.2) is non-monotone in rho when gradients are persistent
   (noise-free drift): with almost no history V ~ (1-beta) G points along Vref ~ G. Kept as the primary label
   (it is the P1 label); relative update error is reported as a magnitude-aware variant.
4. Setting A: with the unbiased scaling d/(p r) a sharp divergence boundary appears (mean-square instability of
   the momentum loop under multiplicative sketch noise), between q = p r/d ~ 0.01 and 0.08 depending on r/d; it
   barely depends on omega (pilot_A1). p = 0 does not diverge (no learning): a separate negative control.

## 3. Stages

- S0 (done): pilots above; setting-A p-grid centring (pilot_A2).
- S1: one experiment E-0011 (execute task T-0029), designed and reviewed before dispatch. All parts are CPU and
  fit one run (~8 cpu·h, 8 workers). Parts: U Kalman unit; A sketch; B screen; B anchors and eta check; B fine-rho
  (FSS); then, on the fitted indicator and the screen brackets, B extension (20 seeds x 20,000 steps, doubled
  window) and the allocation arm (reported).
- After S1: verdict draft on E-0011's pre-registered rule. If the engineering layer is supported, H08-P1 (H-0031)
  inherits the feature form and the label lessons (pilot finding 3). No further P0 stage is planned unless E-0011
  is inconclusive for a reason a cheap rerun can fix.

## 4. Design of E-0011 (details in the manifest src/physopt/configs/h08_p0/arms.yaml on sr/T-0029)

Indicator (source § 2.2 features, 5 coefficients + unpenalised intercept): e_now (projection residual at the last
step before the decision point), e_4 (mean of e_now over the last 4 decision points), sketch direction change
(16-dim CountSketch, mean over the previous 128 steps), log2 K (decision points coincide with refreshes, so basis
age at the decision is always 0; the interval carries the age information), log2 rho. Label: mean update cosine
vs the same-gradient full-momentum reference over the next 128 steps < 0.8. Fit on d in {64, 128, 256}, omega in
{0, 1e-3}; held out: omega in {1e-4, 3e-3} (d 64, 128) and d in {512, 1024}.

Gates (B): G1 held-out prediction per group (AUC, drop vs in-sample CV AUC, cell-level failure-fraction MAE);
G2 boundary stability under 4x longer runs, 2x seeds and a doubled label window. Layer A: FSS vs smooth logistic
and spline, held-out deviance, in setting A (divergence by T) and setting B (window failure), reported per
setting. U is a code-correctness gate.

## 5. Outcome (E-0011 / T-0029, accepted 2026-11-30; draft verdict in verdict.md)

One run at d429087 (EV-0012): U pass; G1 pass on all four named holdouts; G2 pass (8/8); layer A not met in
either setting (B: steep, poorly resolved crossing, no width scaling shown; A: no FSS win, no size
narrowing detected, boundary moves and sharpens with T; RV-0037). Verdict drafted as supported, engineering layer only; the H08
phase-transition claim stops at P0.

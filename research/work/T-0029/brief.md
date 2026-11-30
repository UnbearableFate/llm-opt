# E-0011 brief: H08-P0 failure boundaries (H-0030)

Source: docs/start/H08_information_budget_transition.md § 3 (P0) with § 2.1–2.2 (algorithm, controller
features, label) and § 6 (falsifiers). Plan and pilots: research/work/T-0027/plan.md and research/work/T-0027/trials/
on sr/T-0027 (seeds 0–9; the evidence uses fresh seeds 100+ and 200+). Manifest: src/physopt/configs/h08_p0/arms.yaml.

## What is tested

H-0030's rule: supported (engineering layer) if the boundary indicator still predicts failure on unfitted drift
speeds / dimensions; the phase-transition layer additionally needs a pre-chosen finite-size-scaling (FSS) form to
beat smooth logistic / spline models in held-out prediction error; challenged if the boundary moves arbitrarily
with the window or cannot be extrapolated. Naming: *setting A* = intermittent gradient sketch, *setting B* = full
gradient with history-only compression; *layer A* = sharp FSS-supported transition, *engineering layer* = the
predictable boundary.

- G1 (extrapolation): a 5-feature ridge logistic (source § 2.2 features) fitted on setting-B windows at
  d ≤ 256 and omega ∈ {0, 1e-3}, frozen, predicts window failures on four named holdouts (omega 1e-4, omega
  3e-3, d 512, d 1024), each on instances disjoint from calibration; every holdout must pass, and a failed one
  challenges extrapolation (RV-0031 F3, F4).
- G2 (window): inside the boundary extension (source § 3: 20 seeds, 20,000 steps, doubled window), the crossing
  located among the screen bracket and one grid neighbour on each side lies in the same rho interval when the
  label window doubles from 128 to 256 on common decision times (RV-0031 F5). A curve whose crossing is
  located at neither window counts toward neither pass nor fail, and G2 needs ≥ 3 bracketed curves (RV-0031
  F10); whether the screen bracket reproduces on new seeds and longer runs is reported separately.
- Layer A: FSS vs smooth models on held-out d (and the time window T in setting A), per setting. A sharp claim
  also needs a narrowing transition (width exponent ≥ 0.1 in d and an observed per-d width drop) and ≥ 8
  independent held-out clusters (RV-0031 F2, F6); a held-out win on a widening boundary does not count.
- U: the scalar Kalman unit (source § 3 step 1) is a code-correctness gate, not a finding.

## Design choices and why

1. Failure label = the source § 2.2 label (window-mean update-direction cosine vs a same-gradient full-momentum
   reference < 0.8), so P0 hands P1 a tested feature form for the same label. Loss is not the label: at fixed
   eta the no-history update is attenuated by (1 - beta) outside the subspace, an amplitude effect the source says
   not to count as information (§ 2.1); with eta chosen per method the noisy regimes tie (pilot_B2). Loss ratios
   at eta 0.2 and best-of-three eta are reported. A magnitude-aware label (relative update error > 0.632, the
   equal-norm equivalent of cos 0.8) is reported as a variant, because the cosine label is non-monotone in rho
   when gradients are persistent (pilot_B3: almost no history gives V ~ (1-beta) G, parallel to Vref ~ G).
2. Grid extensions beyond the source's first grid, from pilots: rho = 3/4 (with sigma 0.01 the boundary lies
   between 1/2 and 3/4; dynamics only, r ≥ d/2 saves no memory here, which the source allows for P0); held-out
   omega 3e-3 added to the source's 1e-4 so that one held-out drift is an extrapolation; the setting-A p grid is
   1/8-octave around the pilot boundaries (the source's p grid is factor 2, coarser than the transition).
3. Decision points every 128 steps coincide with refreshes for K ∈ {8, 32, 128}, so the basis age at a decision
   is always 0; log2 K replaces it as the age feature.
4. Setting A is computed event-driven (only arrivals and periodic loss checks), exactly the per-step recursion
   (semantic test against a per-step reference). The unbiased scaling d/(p r) is used as the source requires;
   it makes the boundary a mean-square instability of the momentum loop under multiplicative sketch noise.
   p = 0 is a negative control (no learning, no divergence).
5. Cost-driven reductions at large d (per seed-step 7–16 ms at d 512, 35–104 ms at d 1024 in setting B): d 512
   held-out at K 32 only, 8 seeds, T 2560 (8 seeds for the layer-A bootstrap; the setting-B layer-A rows use
   decision points up to step 2560 at every d so d is not confounded with time); d 1024 at omega 1e-3, K 32,
   four rho, 2 seeds, T 2560; setting-A d 1024 at r/d = 1 only.
6. Source § 3 asks for normalised tracking error: the target distance ||W - W*_t||_F / ||W*_t||_F is recorded
   and reported next to the loss (RV-0031 F9). The Kalman unit propagates the estimation error directly, since
   x and xhat both grow like 1.02^t and their FP64 difference loses the O(1) error (RV-0031 F1). Gated
   phase-1 traces are checked for finiteness before the indicator is fitted, so invalid input ends in a
   check_code result that names the failing cells, not in a crash (RV-0031 F7).
7. Thresholds: G1 AUC ≥ 0.80, drop ≤ 0.05 vs in-sample CV, cell MAE ≤ 0.15 (fail: AUC < 0.70 or MAE > 0.25);
   G2 ≥ 80 % brackets kept (fail < 50 %); FSS must cut held-out deviance by ≥ 10 % with a bootstrap CI below 0.
   These are conventional discrimination / calibration bars chosen before any evidence run; the band between
   pass and fail is inconclusive rather than forced.

## Expected readings (from pilots, not evidence)

Setting B is self-averaging (d-invariant at fixed rho), so G1 at held-out d is likely easy and the B transition
width is unlikely to shrink with d (layer A in setting B probably fails). Setting A shows a sharp, d-independent
divergence boundary; whether it sharpens with d or T is open. If so, P0 separates an observability-type threshold
(setting A) from ordinary compression failure (setting B), the purpose the source gives P0.

## Not in scope

No GPU, no Miyabi; no LLM claim. The allocation arm is reported only (P1 owns the allocation gate).

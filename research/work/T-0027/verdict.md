# Verdict on H-0030 (H08-P0): draft rationale

Evidence: EV-0012, from E-0011 (T-0029), one run at the sealed design d429087 with no retries. Outputs are in
research/work/T-0029/e11/ (result.json, summary.md, b_windows.csv.gz, a_runs.csv.gz).

## Rule (pre-registered: H-0030, criteria in E-0011's manifest)

- Engineering layer supported: G1 passes (the frozen indicator predicts failure on every named unfitted drift
  and dimension holdout) and G2 passes (the boundary does not move with the label window).
- Phase-transition layer: additionally, the pre-chosen finite-size-scaling (FSS) form must beat smooth
  logistic and spline models on held-out data, on a resolved and narrowing transition ("sharp"). Otherwise
  only the engineering layer is kept.
- Challenged: G1 or G2 fails.

## Gates

- **Code checks.** The U gate (scalar Kalman unit) passes U1–U3. No check_code reason fired: every trace is
  finite and the setting-A reference never diverges.
- **G1: pass on each named holdout.** The indicator was fitted on d ≤ 256 with omega ∈ {0, 1e-3}
  (CV AUC 0.939).

  | Holdout | AUC | Cell MAE | Note |
  |---|---|---|---|
  | omega 1e-4 | 0.990 | 0.082 | |
  | omega 3e-3 | 0.953 | 0.137 | 3× the largest fitted drift |
  | d 512 | 0.969 | 0.119 | |
  | d 1024 | 1.000 | 0.117 | |

  Pass bars: AUC ≥ 0.80, no more than 0.05 below the CV AUC, and cell MAE ≤ 0.15.
- **G2: pass.** In the extension (20 new seeds, T 20000), all 8 of 8 bracketed d-64 curves keep their crossing
  in the same rho interval when the label window doubles from 128 to 256. None is inconsistent or
  uninformative. Inside the screen, |Δ log2 rho_50| between windows 128 and 256 is at most 0.036 across 63
  curves.
- **Layer A: not met.** 0 of 3 families are sharp in setting A, and 0 of 2 in setting B.

## Decision

**Supported, at the engineering layer only.** The phase-transition layer is not supported, so by the rule only
the engineering layer is kept.

## Why layer A is not met

**Setting B.** The failure fraction is a step on the fine rho grid (adjacent points 2^(1/4) apart) at every d
from 64 to 1024:
- At sigma 0, every d fails at rho ≤ 0.36 and passes at rho ≥ 0.5. At rho ≈ 0.42 the failure fraction is 0.02,
  0.81, 0.98 and 1.0 at d 64, 128, 256 and 512, a small shift of the crossing within one grid step.
- At sigma 0.01, every d fails at rho ≤ 0.5 and passes at rho ≥ 0.59.

So the transition is narrower than the grid already at d 64, and a width law in d cannot be identified:
- At sigma 0, all three models are near-perfect on the held-out data (deviance ≤ 8e-5, below the resolved bar
  of 0.05), so the comparison is unresolved.
- At sigma 0.01, the FSS fit leaves the d exponent unconstrained (fitted b = −9.25). It extrapolates badly:
  held-out deviance 4.3, against ≤ 1e-5 for the smooth models.

This is a resolution limit. It shows neither a smooth crossover nor a finite-size transition.

**Setting A.** The divergence boundary does not depend on d. At r/d = 1 and T 10000, p_50 is 0.0707, 0.0708
and 0.0703 at d 256, 512 and 1024. The per-d widths are flat: 0.087–0.095 in log2 p, with fitted b between
−0.08 and −0.03.

The boundary moves and sharpens with observation time instead:
- At r/d = 1, p_50 rises from 0.064 to 0.070 as T goes from 1250 to 10000.
- The fitted time exponent a is 0.30–0.44.

This fits a mean-square stability threshold of the momentum loop under 1/p-scaled intermittent gradients:
- It is a threshold of a single system, sharpened by observation time, not by system size.
- It is not a finite-size transition.

## Limits on the claim

1. **Scope.** The test covers one synthetic family (rotating quadratic, P = I, beta 0.9, eta 0.2) on CPU only. It
   makes no claim about LLM training.
2. **Near-deterministic label.** The setting-B label is close to a deterministic function of the cell (rho, K,
   omega, sigma): 92 % of the gated cells fail in exactly 0 % or 100 % of their windows. The boundary in rho
   also barely moves with d. Consequences:
   - G1 at held-out d tests transfer into a regime where the boundary stays put.
   - The omega 3e-3 holdout is the real extrapolation, and it passes closest to the bars (MAE 0.137 vs 0.15).
   - Prediction within a cell, over time, is hardly tested.
3. **G2 resolution.** G2 locates the boundary only to within a screen-grid interval (a factor of 1.5–2 in rho).
   A window effect smaller than that is not excluded.
4. **d 1024 sample.** The d 1024 holdout has 256 windows from 2 seeds.
5. **Strict label.** The base failure rate is 0.68: the cos < 0.8 label fires in most windows at rho ≤ 1/2.
6. **Comparators (reported, not gated).** Residual-only and e_4-only models reach AUC 0.90–0.96 on the holdouts
   but cell MAE 0.16–0.19. The 5-feature model's gain is mainly calibration. At eta 0.5 (calibration instances)
   the indicator's AUC drops to 0.881.
7. **Allocation arm.** It is uninformative. The indicator and residual policies each made 140 requests per
   sigma, all rejected: every block is high-risk, so none is down-eligible. Both policies therefore behave
   exactly like uniform allocation, and the controller is not tested here (P1 owns it).
8. **Cost.** The run used 10.0 CPU-h against an estimate of 8.2.

## Meaning

- **Engineering layer.** In this controlled loop, the failure boundary of compressed history is predictable from
  projection-residual features. It extrapolates across unfitted drift speeds and dimensions and does not move
  with the label window. Its location in rho does not depend on d.
- **Phase-transition layer.** P0 supports no phase-transition claim for history compression. Following plan.md
  § 6 and docs/constraints.md, the H08 phase-transition claim stops at P0, and the engineering conclusion is
  kept.
- **Setting A.** It shows a sharp threshold for intermittent observation. Its sharpness comes from observation
  time, not system size.
- **For P1, if the user opens it:**
  - Keep the label and the 5-feature form.
  - Compare against the residual-only model, which already discriminates well.
  - Give the allocation arm a budget that leaves spare rank, so the controller can act.

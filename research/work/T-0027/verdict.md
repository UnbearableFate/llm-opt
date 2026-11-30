# Verdict on H-0030 (H08-P0): draft rationale

Evidence: EV-0012, from E-0011 (T-0029), one run at the sealed design d429087 with no retries. Outputs are in
research/work/T-0029/e11/ (result.json, summary.md, b_windows.csv.gz, a_runs.csv.gz).

## Rule (pre-registered: H-0030, criteria in E-0011's manifest)

- Engineering layer supported: G1 passes (the frozen indicator predicts failure on every named unfitted drift
  and dimension holdout) and G2 passes (the crossing stays in the same sampled rho interval when the label
  window doubles).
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
- **G2: pass.** The test ran in the extension (20 new seeds, T 20000) on the 8 bracketed d-64 curves: omega
  ∈ {0, 1e-3} × sigma ∈ {0, 0.01} × K ∈ {8, 32, 128}, without omega 0 with sigma 0 and one unbracketed curve.
  In all 8, the crossing lies in the same screen-grid interval at windows 128 and 256: (1/4, 1/2) for 3
  curves, (1/2, 3/4) for 5. None is inconsistent or uninformative. The interval is a factor of 1.5–2 in rho,
  so shifts smaller than that are compatible with this result. Inside the screen, the interpolated
  |Δ log2 rho_50| between the two windows is at most 0.036 across 63 curves, but most screen fractions are 0
  or 1, so that interpolation adds little resolution.
- **Layer A: not met.** 0 of 3 families are sharp in setting A, and 0 of 2 in setting B.

## Decision

**Supported, at the engineering layer only.** The phase-transition layer is not supported, so by the rule only
the engineering layer is kept.

## Why layer A is not met

**Setting B.** The crossing is steep and poorly resolved. The figures below are failure fractions on the
registered common horizon (t0 + 128 ≤ 2560), omega 1e-3, K 32. The fine rho grid (spacing 2^(1/4)) covers
d 64–512 only; d 1024 has rho ∈ {1/16, 1/4, 1/2, 3/4}.
- **sigma 0.** Every d fails at rho ≤ 0.36 and passes at rho ≥ 0.5. At rho 0.42 the failure fraction is 0.019,
  0.588, 0.963 and 1.000 at d 64, 128, 256 and 512, so the 50 % crossing lies on opposite sides of that rho
  at d 64 and 128. At d 128 the adjacent samples read 1, 0.588, 0, so a width below one grid spacing is not
  shown there. At d 1024 the crossing is only bracketed in (1/4, 1/2).
- **sigma 0.01.** The crossing lies in (0.5, 0.59) at d 64–512, and only in (1/2, 3/4) at d 1024.

No width scaling with d is shown:
- At sigma 0, FSS wins the held-out comparison, but every model is near-perfect (best smooth deviance below
  the resolved bar of 0.05), so the family is unresolved.
- At sigma 0.01, the FSS fit leaves the d exponent unconstrained (fitted b = −9.25) and extrapolates badly:
  held-out deviance 4.31, against ≤ 1e-5 for the smooth models.

The data show neither a smooth crossover nor a finite-size width law.

**Setting A.** No FSS family won the held-out comparison. Two things were observed:
- **No size narrowing was detected.** The late-time per-d widths are flat (0.087–0.095 in log2 p), and the
  fitted d exponents b lie between −0.08 and −0.03.
- **There is a time trend.** The fitted time exponents a are 0.30–0.44. At r/d = 1, omega 0, p_50 rises from
  0.064–0.066 at T 1250 to 0.070–0.072 at T 10000 (d 64–1024).

Small size effects are present at short horizons. At r/d = 1/16, omega 0, T 1250, p_50 is 0.330 at d 64 and
0.306 at d 512. At T 10000 the p_50 values agree to within the 1/8-octave p grid.

The boundary is a first passage above 10^4 × the initial loss within a finite horizon. It does not identify
an asymptotic threshold and does not exclude size effects. A possible interpretation, not established here:
a mean-square stability threshold of the momentum loop under 1/p-scaled intermittent gradients, approached
with observation time.

## Limits on the claim

1. **Scope.** The test covers one synthetic family (rotating quadratic, P = I, beta 0.9, eta 0.2) on CPU only. It
   makes no claim about LLM training.
2. **Near-deterministic label.** The setting-B label is close to a deterministic function of the cell (rho, K,
   omega, sigma): 92 % of the gated cells fail in exactly 0 % or 100 % of their windows. Between d 64 and 512
   the crossing moves by less than one fine-grid step (at sigma 0 it crosses rho 0.42; none is detected at
   sigma 0.01). Consequences:
   - G1 is mainly between-cell prediction, and at held-out d it tests transfer into a regime where the
     crossing moves little.
   - The omega 3e-3 holdout is the real extrapolation, and it passes closest to the bars (MAE 0.137 vs 0.15).
   - Prediction within a cell, over time, is hardly tested.
3. **G2 resolution.** G2 locates the boundary only to within a screen-grid interval (a factor of 1.5–2 in rho),
   for the 8 bracketed d-64 curves only. A window effect smaller than one interval, or at other d, is not
   excluded.
4. **d 1024 sample.** The d 1024 holdout has 256 windows from 2 seeds.
5. **Strict label.** The base failure rate is 0.68: the cos < 0.8 label fires in most windows at rho ≤ 1/2.
6. **Comparators (reported, not gated).** Residual-only and e_4-only models reach AUC 0.90–0.96 on the holdouts
   but cell MAE 0.16–0.19. The 5-feature model's gain is mainly calibration. At eta 0.5 (calibration instances)
   the indicator's AUC drops to 0.881.
7. **Allocation arm.** It is uninformative. The indicator and residual policies made 140 requests per seed on
   average, for each policy and noise level, and all were rejected: every block is high-risk, so none is
   down-eligible. Both policies therefore behave
   exactly like uniform allocation, and the controller is not tested here (P1 owns it).
8. **Cost.** The run used 10.0 CPU-h against an estimate of 8.2.

## Meaning

- **Engineering layer.** In this controlled loop, the failure boundary of compressed history is predictable from
  projection-residual features. It extrapolates across unfitted drift speeds and dimensions. At the tested
  resolution (one screen interval, 8 d-64 curves), the crossing stays put when the label window doubles.
  Across d 64–512 it shifts by less than one fine-grid step.
- **Phase-transition layer.** P0 supports no phase-transition claim for history compression. Following plan.md
  § 6 and docs/constraints.md, the H08 phase-transition claim stops at P0, and the engineering conclusion is
  kept.
- **Setting A.** The intermittent-observation boundary sharpens and moves with the observation horizon. No size
  narrowing was detected. A stability threshold is a possible interpretation, not a finding.
- **For P1, if the user opens it:**
  - Keep the label and the 5-feature form.
  - Compare against the residual-only model, which already discriminates well.
  - Give the allocation arm a budget that leaves spare rank, so the controller can act.

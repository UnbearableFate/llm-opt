# H-0026 (H07-P0) verdict rationale: challenged

Revision 2, after conclusion review RV-0017 (F1 launch split and P1 left open; F2 causal readings labelled as
hypotheses; F3 κ = 1 accuracy corrected; F4 "near or above one" restricted to where it holds).

Evidence: EV-0005, E-0006 run once at the sealed design 3788ef9 (T-0019, merged 856a52f): 1,860 jobs, 0 numerical
failures, outputs in research/work/T-0019/e6/ (summary.md, result.json, runs.csv.gz). Decision rule:
research/work/T-0017/plan.md § 5 (pre-registered, revised after RV-0013, passed RV-0015 before the run).

## What the rule returns

verdict **challenged**, reasons response_fail and G3_excluded; G1 true, G2 false, G3 false (excluded),
replay_gap false, G4 not evaluable (inconclusive) at both σ. The same gate pattern holds for the literal
normalization (S2) and for both replicate systems (S3).

## Results by evaluation (mem4 = 4-lag ridge memory; geometric means over 10 seeds; 8 SEP cells)

R is the response error relative to the response's own motion over 5 steps (1 = "stay put"). Ratios are mem4 vs
the Markov set {nomem (DMD), linext, rf} with Bonferroni-simultaneous Student-t 95 % bounds; the binding
comparator was DMD in every SEP cell below.

| evaluation | mem4 R5 (σ = 0) | mem4 R5 (σ = 0.01) | vs Markov set |
|---|---|---|---|
| unperturbed new initial states (D5) | 0.0009–0.004 | 0.030–0.032 | better in all SEP cells (0.15–0.34 at κ=10/100, g=1) |
| x-kick, immediate launch (history spans the kick) | 2.97–2.98 | 0.94–1.00 | worse in 8/8: 47–204× (σ 0), 5.3–6.7× (σ 0.01) |
| x-kick, launch after h = 4 post-kick observations | 0.003–0.043 | 0.036–0.038 | better in 5/8 (bound < 1): all four σ = 0.01 cells 0.24–0.26 and κ=100 g=0.5 σ=0 0.27; worse at κ=10 σ=0 (3.6×, 11.6×); κ=100 g=1 σ=0 unresolved (0.48 [0.11, 2.1]) |
| y-kick, launch after 4 observations | 0.87–1.14 | 0.20–0.26 | worse in 8/8: 56–145× (σ 0), 1.5–2.1× (σ 0.01) |

- G1 holds in all 8 SEP cells; replay D5 is 1e-4–9e-3, so there is no replay-to-held-out gap on unperturbed
  trajectories.
- G2 fails in all 8 SEP cells: the immediate x-kick (R5 0.94–2.98) and the delayed y-kick (0.20–1.14) exceed
  0.2 everywhere. The errors are near or above the response's own motion only for the immediate x-kick at both
  σ and the delayed y-kick at σ = 0 (0.87–1.14); the delayed y-kick at σ = 0.01 is 0.20–0.26, just above the
  0.2 threshold. The delayed x-kick passes in all 8 cells.
- G3 is excluded: in both PRED cells (immediate x-kick, κ = 10, g = 1) mem4 is 47× (bound [41, 54]) and 5.3×
  ([3.4, 8.4]) worse than the Markov set. The analytic plain-projection kernel, which uses the known dynamics,
  predicts x-kick responses exactly at σ = 0 and reaches the noise floor at σ = 0.01 (R5 0.023); the fitted
  closure does not come close.
- G4 is not evaluable: no h ≤ 16 gives a gain on the immediate x-kick response at κ = 10 in any system or hidden
  size, so nothing can be said about how the needed history scales with hidden size under separation.

## Readings (hypotheses, not shown by this experiment)

- Timing pattern (observed): mem4 fails when its lag window contains the kick or the hidden kick's first
  footprint on x (immediate x launch; delayed y launch, whose window t = 16–20 contains the jump between 16 and 17)
  and passes when the window starts at the kicked state (delayed x launch). This is consistent with the lag
  coefficients, fitted with the smallest ridge (λ_rel 1e-4, chosen by on-trajectory CV) on near-collinear
  slow-manifold inputs, amplifying a history jump never seen in training. It is a hypothesis: moving the launch
  also changes the physical transient being predicted, and no intervention here (e.g. fixed larger λ, or
  training on kicked data) isolates lag amplification.
- The gains on unperturbed trajectories and on delayed x-kicks at σ = 0.01 coincide with DMD being far from the
  analytic Markov closure (test D5 0.127 vs 0.023 at κ = 10, g = 1), which is consistent with the history
  averaging out the observation noise that biases the DMD fit rather than with a memory effect of the hidden
  dynamics. Also a hypothesis: no noise-matched control was run.

## Limits

- Tested conditions only: linear gradient flows with 8 observed / 32 hidden coordinates (sweep to 128), Δt 0.1,
  one closure class (ridge on lags in the doc's parametrization, λ ∈ {1e-4, 1e-2, 1} chosen by on-trajectory
  CV), 192 fit transitions from unperturbed trajectories, kicks at t = 16 with ε = 1.
- S4 (process noise) cannot answer whether excitation makes the transient learnable: CV chose λ_rel = 1 for
  nearly every fitted model there, so all fitted models (DMD included, x-kick R5 ≈ 0.56) are heavily shrunk.
- κ = 1 (no separation, reported only): at σ = 0 mem4 is accurate on new initial states (test D5 0.014, 0.034,
  0.042 for g = 0.1, 0.5, 1) but not at σ ≥ 0.01 (0.13–0.40); its kick responses fail (immediate x-kick
  0.61–2.88, delayed y-kick 1.06–3.43), and its delayed x-kick is 0.014–0.56.
- EV-0005 is marked exploratory by the researcher because RV-0013#F5 stayed open on the closed round; the fix
  (G4 needs ≥ 2 flat draws) is in the sealed commit and was the subject of RV-0015, which passed. F5 concerns
  G4 only, which did not decide this verdict.

## Consequence for H07 (P1 left open)

The H07 P1 screen predicts the 5 steps after h true post-perturbation observations, on perturbations of the
retained subspace or of orthogonal directions. Its analogues here split: the delayed x-kick passes and, at
σ = 0.01, beats DMD (0.24–0.26); the delayed hidden kick fails against DMD in every SEP cell. This P0 therefore
does not predict the P1 outcome; which analogue an LLM perturbation resembles is open. What P0 does show is that
the claimed memory gain did not appear where the analytics placed it (immediate response to an observed kick)
and that the fitted closure did not predict hidden-state kicks.

# H-0026 (H07-P0) verdict rationale: challenged

Evidence: EV-0005, E-0006 run once at the sealed design 3788ef9 (T-0019, merged 856a52f): 1,860 jobs, 0 numerical
failures, outputs in research/work/T-0019/e6/ (summary.md, result.json, runs.csv.gz). Decision rule:
research/work/T-0017/plan.md § 5 (pre-registered, revised after RV-0013, passed RV-0015 before the run).

## What the rule returns

verdict **challenged**, reasons response_fail and G3_excluded; G1 true, G2 false, G3 false (excluded),
replay_gap false, G4 not evaluable (inconclusive) at both σ. The same gate pattern holds for the literal
normalization (S2) and for both replicate systems (S3).

## The numbers behind it (mem4 = 4-lag ridge memory; values are geometric means over 10 seeds)

| κ=10, g=1 | σ | nomem (DMD) | mem4 | mori0 (analytic Markov) | plainfull (analytic memory) |
|---|---|---|---|---|---|
| test D5 (new initial states) | 0 | 0.0029 | 0.0010 | 0.016 | 7.7e-9 |
| test D5 | 0.01 | 0.127 | 0.030 | 0.023 | 0.015 |
| x-kick, first launch R5 | 0 | 0.063 | 2.97 | 0.045 | 8.7e-16 |
| x-kick, first launch R5 | 0.01 | 0.176 | 0.94 | 0.050 | 0.023 |
| x-kick, delayed R5 | 0 | 0.0037 | 0.043 | 0.015 | 9.6e-16 |
| y-kick, delayed R5 | 0 | 0.016 | 1.14 | 0.033 | 0.021 |

- G1 holds in all 8 SEP cells (mem4 test D5 0.0009–0.032), and replay D5 is 1e-4–9e-3. There is no
  replay-to-held-out gap on unperturbed trajectories.
- G2 fails in all 8 SEP cells: mem4 R5 is 0.94–2.98 on the first-launch x-kick and 0.20–1.14 on the delayed
  y-kick, i.e. errors as large as or larger than the response's own motion (R = 1 is "stay put").
  The delayed x-kick passes (0.003–0.04).
- G3 is excluded: in both PRED cells mem4 is 47× (σ = 0, simultaneous 95 % bound [41, 54]) and 5.3× ([3.4, 8.4])
  worse than the best Markov comparator (nomem). The analytic expectation of a memory gain there was right
  for the analytic memory kernel (exact for x-kick responses), not for the fitted one.
- G4 is not evaluable: no h ≤ 16 gives a gain on the x-kick response at κ = 10 in any system or hidden size,
  so nothing can be said about how the needed history scales with hidden size under separation.

## Reading

- The failure has one visible mechanism. It appears exactly when the predictor's lag window contains a jump
  the training data never showed: first-launch x-kick (window spans the kick), first and delayed y-kicks (the
  footprint jump between t = 16 and 17 is inside the window at t = 17 and t = 20). It disappears for the delayed
  x-kick, whose window starts at the kicked state. Under separation the training trajectories lie on the slow
  manifold, where the lag inputs are nearly collinear; CV picks the smallest ridge (λ_rel 1e-4) because that is
  best on-manifold, and the resulting lag coefficients amplify an off-manifold history.
- The memory information exists: the plain-projection analytic kernel predicts x-kick responses exactly. A
  ridge closure fitted on unperturbed trajectories does not recover it. This is the "only valid on the original
  trajectory (manifold)" failure the hypothesis names, seen through perturbations rather than through new
  initial states.
- On unperturbed trajectories memory does beat Markov (mem4 / Markov set 0.15–0.34 in SEP cells; at σ = 0.01
  DMD's 0.127 fails the accuracy threshold that mem4 meets). This is not the pre-registered gain test, and at
  σ = 0.01 the analytic Markov closure is already at the noise floor, so this gain is largely the history
  averaging out observation noise that biases the DMD fit, not a memory effect of the hidden dynamics.

## Limits

- S4 (process noise) cannot answer whether excitation makes the transient learnable: CV chose λ_rel = 1 for
  nearly every fitted model there, so all fitted models (DMD included, x-kick R5 ≈ 0.56) are heavily shrunk.
- One model family (linear gradient flows, 8 observed / 32 hidden, Δt 0.1), one closure class (ridge on lags in
  the doc's parametrization, λ ∈ {1e-4, 1e-2, 1} chosen by on-trajectory CV), 192 fit transitions. Training on
  perturbed data, constraining the kernel's form, or selecting λ for off-manifold robustness were not tested.
- κ = 1 (no separation): no fitted model is accurate (test D5 ≥ 0.04); reported only.
- EV-0005 is marked exploratory by the researcher because RV-0013#F5 stayed open on the closed round; the fix
  (G4 needs ≥ 2 flat draws) is in the sealed commit and was the subject of RV-0015, which passed. F5 concerns
  G4 only, which did not decide this verdict.

## Consequence for H07

The P1 gate (doc § 4) asks a memory model to beat a same-cost memoryless model on independent perturbation
branches. In the solvable system, a memory model fitted on unperturbed trajectories does the opposite. Without
a change of closure (fit on excited data, or a structured kernel), the P1 screening test is expected to fail for
the same reason.

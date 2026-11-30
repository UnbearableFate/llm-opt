# H-0022 (H06-P0) verdict rationale

**Status: challenged.** This is the pre-registered branch (a): of exact, diag, lr4 and lr8, only exact meets G1.

## Record

- Experiment E-0010, sealed at 59b98ef. It ran once per set (main, d128, d2) on evidence instances 0–4, with no
  retry and a clean tree. Evidence EV-0010; outputs in research/work/T-0028/e10/ (merged d8f8104).
- Design review: RV-0030 (2 reviews; F1, F2, F4, F5 fixed, F3 wording left open), then RV-0032, which passed at
  the sealed commit 59b98ef. EV-0010's note "code unreviewed at this head" was written before RV-0032 answered.
- Rule: src/physopt/configs/h06_p0/DESIGN.md § 4. Gate cells are σ = 0.01 with w ∈ {8, 32} (12 cells).
  "Better" means a paired median ratio ≤ 0.9 with ≥ 4 of 5 wins.

## Numbers (summary.md)

| condition | result | needed |
|---|---|---|
| G1, lr8 better than base | 5/12 (κ 10: all 4 cells; κ 100, π/4, w8) | 8/12, ≥ 2 κ |
| G1, lr4 | 6/12 (κ 10, 100) | |
| G1, diag (oracle diagonal) | 4/12 (κ 10) | |
| G1, exact (oracle H⁻¹) | 12/12 (all κ) | |
| G2, lr8 better than both call-matched placements | 1/12 (κ 10) | 8/12 |
| G3, absolute benefit falls with switch width | holds in 3/3 qualifying pairs (κ 10 ×2, κ 100 π/4) | |

- At κ = 1000, lr8 *raises* the tracking error, with median ratio 1.17–1.21 in all four gate cells. At κ = 100,
  φ = 0 it has no effect (0.99 and 1.01).
- Where lr8 helps (κ = 10), the best-placed extra-update arm xramp8 beats lr8 in one cell (lr8/xramp8 = 1.15). In
  two more cells lr8 fails the paired criterion against it (0.87 with 3 of 5 wins, and 0.93). Only one cell clears
  the criterion against both placements.
- The other noise levels give the same picture. At σ = 0, lr8 is better than base in 7/12 cells (κ 10, 100) and
  better than both placements in 4/12. At σ = 0.1 those counts are 5/12 and 0/12.
- d = 128 (reported only): lr8 7/12 (κ 10, 100), exact 12/12, lr8 against the matched arms 1/12.

## Why (secondary arms, which never set the status)

- The doc's basis is built from past gradient differences. Before the switch h is constant, so without noise the
  basis has rank 1. With σ = 0.01 it fills with noise directions, and these behave like a random subspace: rnd8 is
  better than base in only 2/12 gate cells (κ 10), with median ratios of 0.88–1.13 at κ ≥ 100. The Galerkin step in such a subspace
  pushes the slow modes, which are exactly the ones that lag, in uninformative directions.
- An Arnoldi (Krylov) basis span[h, Hh, …] at the same rank (kry8, which costs 2r − 1 products per refresh) is
  better than base in 12/12 gate cells, better than both of its matched placements in 8/12 (κ 10, 100), and its
  absolute benefit falls with width in all six pairs. This was not pre-registered as primary, so it is a candidate
  for a new test and is not evidence for H-0022.
- The doc § 2 cap (0.3 × EMA of the base step) leaves lr8 better than base in only 2/12 cells and exact in 9/12. The
  cap supplied about 4–17 % of the needed displacement in the dev run.

## Meaning

The counterdiabatic displacement itself (exact H⁻¹ response) cancels the switching lag at medium noise for every
κ and φ. The doc's first-version low-rank control, with its basis from gradient-difference history, does not: it
helps only in the best-conditioned case, it is harmful at κ = 1000, and where it helps the call-matched extra
updates do about as well. That is the doc's No-Go "只有精确全逆矩阵有效", applied to the doc's low-rank method; it
is no claim about low-rank control in general. P1 should not start with the § 2 basis rule as written. The Krylov
result motivates a child candidate that tests a curvature-informed basis on fresh instances under the same rule.

## Limits

GD base (Adam was not run); isotropic relative gradient noise; quadratics, where GGN equals the Hessian; exact and
diag are uncosted oracles. Evidence-instance exposure before sealing is disclosed in DESIGN.md § 5. It covered one
gate cell at κ = 1000, where lr8 is 1.18 on the evidence and the rule's outcome does not hinge on it.

# H-0022 (H06-P0) verdict rationale (revised after RV-0033)

**Status: challenged.** This is the pre-registered branch (a): of exact, diag, lr4 and lr8, only exact meets G1.
Branch (b), that call-matched updates remove the advantage, was not established.

## Record and provenance

- Experiment E-0010, sealed at 59b98ef. It ran once per set (main, d128, d2) on evidence instances 0–4, with no
  retry and a clean tree. Evidence EV-0010; outputs in research/work/T-0028/e10/ (merged d8f8104).
- Design review: RV-0030 (2 reviews) left F3, which was wording, open on 5f7e324. The sealed commit 59b98ef fixed
  it. T-0028 was dispatched at 59b98ef carrying an [unreviewed] flag, because no review had passed at that head.
  RV-0032 then passed at the same head at 03:14:14 UTC. EV-0010 was created at 03:16:12 UTC, and its note "code
  unreviewed at this head" repeats the dispatch-time flag. The review had in fact already passed at that head.
- Evidence-instance exposure before sealing (DESIGN.md § 5):
  - Printed values in one primary gate cell (κ = 1000, φ = π/4, w = 8, σ = 0.01): all arms on instance 0, and
    exact against base on instances 0–4.
  - Pre-seal semantic tests on evidence instances in four further gate cells, all at κ = 100: (π/4, w32), (0, w32),
    (0, w8), including an alignment comparison of lr8 against lr8_cmu1, and (π/4, w8). Also in two σ = 0 cells.
  - No test compared lr8 with base or with a matched arm.
- Rule: src/physopt/configs/h06_p0/DESIGN.md § 4. Gate cells are σ = 0.01 with w ∈ {8, 32} (12 cells). "Better"
  means a paired median ratio ≤ 0.9 with ≥ 4 of 5 wins. "At least as good" means a paired median ≤ 1 with ≥ 3 of
  5 wins.

## Numbers (summary.md)

| condition | result | needed |
|---|---|---|
| G1, exact (oracle H⁻¹) better than base | 12/12 (κ 10, 100, 1000) | 8/12, ≥ 2 κ |
| G1, diag (oracle diagonal) | 4/12 (κ 10) | |
| G1, lr4 | 6/12 (κ 10, 100) | |
| G1, lr8 (primary) | 5/12: κ 10 in all 4 cells, and κ 100, π/4, w8 | |
| G2, lr8 better than both call-matched placements | 1/12 (κ 10, π/4, w32) | 8/12 |
| G3, absolute benefit falls with switch width | holds in 3/3 qualifying pairs (κ 10 ×2, κ 100 π/4) | |

- Exact reduces the integrated tracking error in all 12 gate cells, but by different amounts. Its median error is
  0.3–1.3 % of base at κ ≤ 100 and 5–25 % of base at κ = 1000 (24.7 % at φ = 0, w = 8). It reduces the lag; it
  does not remove it completely.
- lr8 reduces the error at κ = 10 (median 0.36–0.50 of base) and at κ = 100, φ = π/4, w = 8 (0.80, 5 of 5
  instances). It has no effect at κ = 100, φ = 0 (0.99 and 1.01). It raises the error at κ = 1000, with medians
  1.17–1.21 in all four gate cells.
- In the five cells where lr8 beats base, the comparison with the call-matched arms splits three ways:
  - A matched placement is at least as good as lr8 in two: (κ 10, φ 0, w 8) and (κ 100, π/4, w 8).
  - lr8 is better than both placements in one: (κ 10, π/4, w 32).
  - Two are unresolved, meeting neither rule: (κ 10, φ 0, w 32) and (κ 10, π/4, w 8).
  So the matched arms neither consistently match lr8 nor fall consistently behind it.
- Other noise levels: at σ = 0, lr8 is better than base in 7/12 cells (κ 10, 100) and better than both placements
  in 4/12. At σ = 0.1 the counts are 5/12 and 0/12. At d = 128 (reported only), lr8 is 7/12 (κ 10, 100), exact
  12/12, and lr8 against both matched placements 1/12.

## Secondary arms (never set the status) and a hypothesis for the mechanism

- An Arnoldi (Krylov) basis span[h, Hh, …] at the same rank (kry8) is better than base in 12/12 gate cells and
  better than both of its matched placements in 8/12 (κ 10, 100). Its absolute benefit falls with width in all six
  pairs. Compared with the history basis's 5/12, this shows that the result is sensitive to how the basis is built
  in this setup.
- The two arms differ in more than the basis. kry8 builds its basis from the current h and r − 1 extra curvature
  products (2r − 1 per refresh, charged to its matched arms). lr8 uses the last 2r stored refresh differences and
  r products.
- A hypothesis, not established here: before the switch h is constant, so the history basis has rank 1 without
  noise. With noise it fills with directions that carry little information about the needed displacement, so the
  projected step does little in the slow eigenmodes, which lag the most. rnd8, a fresh random basis, is better than
  base in 2/12 gate cells (κ 10), with medians 0.88–1.13 at κ ≥ 100, which is consistent with this. But the
  recorded measures (E and the aggregate displacement align/resid) neither identify noise directions nor split the
  error into eigenmode components. A test of that kind belongs to the candidate H-0035 or to P1 diagnostics.
- The doc § 2 cap (0.3 × EMA of the base step) leaves lr8 better than base in 2/12 gate cells and exact in 9/12.

## Meaning

In this setup (GD base, isotropic relative gradient noise, quadratics), the counterdiabatic displacement computed
with the exact Hessian inverse reduces the switching-lag error at medium noise for every κ and φ tested. The doc's
first-version low-rank control was tested in one configuration: basis from the last 2r gradient differences at
refresh steps, K = 32, c_μ = 0.1, α = 1, no cap. It meets the reduction gate only at κ = 10 and in one κ = 100
cell, and it is harmful at κ = 1000. Against call-matched extra updates its advantage is unresolved: the matched
arms are as good in two of its five winning cells, behind in one, and undecided in two. This is the doc's No-Go
"只有精确全逆矩阵有效" for the tested history-based configuration. It says nothing about low-rank control in general.
P1 should not adopt the § 2 basis rule as written. The Krylov result motivates the child candidate H-0035, which
tests a curvature-informed basis on fresh instances under the same rule.

## Limits

GD base (Adam was not run); isotropic relative gradient noise; quadratics, where GGN equals the Hessian; exact and
diag are uncosted oracles; one configuration of the low-rank control (c_μ = 1 and the cap were secondary); the
evidence-instance exposure listed above.

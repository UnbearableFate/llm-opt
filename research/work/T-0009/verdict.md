# H-0006 (H02-P0) verdict rationale: supported, with a stated limit on G3

Evidence: EV-0003 (E-0003, sealed 1072977, one clean attempt per arm; outputs research/work/T-0013/h02_p0/).
Rule: research/work/T-0009/plan.md (criteria G1–G3 fixed before any numbers, D-0003). G1 ∧ G2 ∧ G3 → supported.

## Criteria

| | result | numbers |
|---|---|---|
| G1 amplification in contiguous regions, not only near the step-size bound | true | 346 of 1080 fixed-stable F configs amplified (≥ e-fold over 100 periods). Clusters 264 / 79 / 3. The 264 cluster lies entirely at f ∈ {0.8, 0.95}; the 79 and 3 clusters contain the 82 amplified configs at f = 0.25, so G1 does not rest on "learning rate too large" |
| G2 Floquet prediction = trajectories | true | all 82 qualifying-cluster configs: 20-seed median slope within tolerance and every seed grows; 99.9% of 1002 graded grid configs match. Trajectories run the θ/m recurrence, independent of the augmented matrix |
| G3 orderings of the same gap multiset differ | true | 507 adjacent K ≥ 4 configs differ (70 classification flips); P more unstable than J in 331 of them |

## Mechanism (from the trial, confirmed by the run)

- J(P)/√β is symplectic for every symmetric P (semantic test), so a periodic product is β^K times a symplectic
  matrix: growth means the parametric (Floquet) gain exceeds the momentum damping β^{-K}, as in a damped Mathieu
  oscillator.
- Momentum control: β = 0 gives 0 amplified configs. The count rises with β (0.8: 52, 0.9: 79, 0.95: 99, 0.98: 116).
- The dependence on step size is non-monotone: f = 0.5 gives 0 configs, f = 0.25 gives 82. At f = 0.5 the stiff mode turns 90° per step and
  every grid K is even, so that mode returns to ±I after each gap and adds no drive. Phase decides, not step size alone.
- The K dependence is a band only in part: among 107 (κ, φ, β, f) groups with amplification, 35 peak inside the K
  range, 72 peak at the shortest K = 2, none at K = 64.
- Noise (σ = 0.01, 0.1), reported apart: every seed of every amplified F cell diverges at the Floquet rate (max
  slope error 0.006 per period). Stationary floors match the predicted stationary covariance: 99% of cells fall within ×1.5,
  with median log10 ratio −0.004 / −0.008. Cells whose transient has not decayed are labelled finite-horizon only.

## Limits

1. **G3 is not a periodicity test.** G3 establishes that the ordering matters. The descriptive balanced-dwell control
   S6 (Pbal: periodic, but A and B 512/512 steps per window) sides with J in 55 of the 70 flip cells. The amplified
   counts are P 208, Pbal 212, J 207. In this oscillator, the P/J difference mostly tracks which preconditioner holds the long
   gaps (dwell balance), not periodicity as such. The oscillator does not show that breaking periodicity by itself
   reduces amplification.
2. Detuning matters more than order: F (all gaps K) amplifies 262 configs at K ≥ 4, while P/J (gaps K ± K/4) amplify about 208.
3. Scope: a synthetic 2-D quadratic with two fixed alternating preconditioners. A P0 positive does not imply the LLM
   effect (source § 1); real refreshes produce a sequence of new preconditioners, not an A/B alternation.

## For H-0007 (P1)

- The fingerprint to look for depends on momentum: no amplification without momentum, and the growth margin scales with β^K.
  Local peaks in K are not guaranteed: the shortest period was often the worst.
- P vs J as the "main control of the periodic mechanism" (source § 2) is confounded in P0 by the alternation and dwell
  structure. In an LLM the confound is weaker (no A/B identity), but a balanced periodic arm (gap pattern
  [K−δ, K+δ, K+δ, K−δ]) would separate periodicity from gap assignment at little cost.

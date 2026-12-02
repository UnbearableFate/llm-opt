# H-0006 (H02-P0) verdict rationale: supported, with a stated limit on G3

(Revision 2, after conclusion review RV-0010: the S6, f = 0.5 and β^K statements are qualified; error aggregation and
the detuning comparison are made explicit; paired counts added from the recorded outputs of EV-0003.)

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
  matrix. Growth means that the symplectic (Floquet) gain exceeds β^{-K}, as in a damped Mathieu oscillator. That
  gain itself depends on β, so this structure gives no scaling law for the net growth margin.
- Momentum control: β = 0 gives 0 amplified configs. The count rises with β (0.8: 52, 0.9: 79, 0.95: 99, 0.98: 116).
- Observation: the dependence on step size is non-monotone. f = 0.5 gives 0 amplified F configs, f = 0.25 gives 82.
  Proposed explanation, not tested: at f = 0.5 and β > 0 the stiff-mode block has trace 0 and determinant β, so its
  K-step map for even K is (−β)^{K/2} I, which is ±I only after removing the damping. P_A and P_B have different stiff
  eigenspaces, so this alone does not show that the stiff mode adds no parametric drive.
- The K dependence is a band only in part: among 107 (κ, φ, β, f) groups with amplification, 35 peak inside the K
  range, 72 peak at the shortest K = 2, none at K = 64.
- Noise (σ = 0.01, 0.1), reported apart: every seed of every amplified F cell grew. Slope error against log ρ: the
  largest cell-median error is 0.0063 per period; the largest single-seed error is 0.0092 at both noise levels and
  in the noise-free runs. Stationary floors match the predicted stationary covariance: 99% of cells fall within ×1.5,
  with median log10 ratio −0.004 / −0.008. Cells whose transient has not decayed are labelled finite-horizon only.

## Limits

1. **G3 is not a periodicity test.** G3 establishes that the ordering of the same gaps changes growth. Whether periodicity
   itself contributes is not established. The descriptive control S6 (Pbal: periodic, A and B 512/512 steps per window)
   compares growth-rate proximity only in the 70 flip cells, out of 507 differing cells. Pbal also changes the repeat
   period (4K instead of 2K) and the gap order. Its result, closer to J in 55 of 70, is consistent with a dwell
   (gap-assignment) contribution. It does not show that dwell explains most of the P/J difference, and it does not
   isolate periodicity. The flips go both ways (P amplified only: 36; J amplified only: 34), which the near-equal net
   counts (P 208, Pbal 212, J 207) hide.
2. **No ranking of detuning against order.** Net amplified counts at K ≥ 4 are F 262 and P 208. Paired, 114 configs
   are amplified only under F and 60 only under P, and P's growth rate per period is below F's in 371 of 900 configs.
   Spreading the gaps changes which cells amplify in both directions; the net count alone does not rank it against
   gap order.
3. Scope: a synthetic 2-D quadratic with two fixed alternating preconditioners. A P0 positive does not imply the LLM
   effect (source § 1); real refreshes produce a sequence of new preconditioners, not an A/B alternation.

## For H-0007 (P1)

- The fingerprint depends on momentum: in this grid there was no amplification without momentum. Local peaks in K are
  not guaranteed: the shortest period was often the worst.
- P vs J alone, the "main control of the periodic mechanism" (source § 2), does not isolate periodicity in P0: gap
  assignment (dwell) differs too. In an LLM there is no A/B identity, so this exact confound may be weaker. A
  balanced-dwell periodic arm (gap pattern [K−δ, K+δ, K+δ, K−δ]) would check the gap-assignment contribution, but it
  also changes the repeat period, so it would not isolate periodicity on its own either.

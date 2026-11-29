# E-0005 (H04-P0) delivery, T-0018

Run: commit f9471ddf51f9385c13cb4636aece9a1ef898f7be, clean tree, OUT `/home/yu/workspace/llm-opt-runs/h04-p0-f9471dd-20261129T172046Z`
(also in `OUT.txt`), det then noise then summarize, `--workers 4`, single attempt, no retry, no code change, 0 errors in the log.
Semantic tests before the run: `OMP_NUM_THREADS=2 uv run --frozen pytest -q tests/h04_p0` 39 passed.
256 cells (192 det + 64 noise) x 20 instances x 17 arm variants (mom_b{beta} has 7 betas) = 87,040 rows in `runs.csv.gz`.
Per-cell files stay under OUT (not committed). Everything below is read from `summary.json` / `summary.md`.

## status_by_rule: challenged

Reason (from the summary): (b) update norm only. The rotation lengthened est's updates by >= 1.10x before its endpoint,
and the matched-RMS control was at least as fast within the close margin, in kappas [1000, 10000].

| item | result |
|---|---|
| G1 (sigma 0, d >= 16, eta >= 0.2) | **fail**: 0 / 108 cells pass; pass kappas [], dims [] |
| G2 (sigma 1e-3) | **fail**: 0 / 32 cells pass; pass kappas []; exact also passes in kappas [] |
| mechanism (a) estimation error | **not shown**: kappas [], 0 cells |
| mechanism (b) update norm only | **shown**: kappas [1000, 10000], 70 cells; enlarged kappas [1000, 10000]; est better than rms in kappas []; est better than the base (mom_b0.9) in kappas [100, 1000, 10000] |

Median paired speedup S over 20 instances, median over the 27 G1 cells of each kappa (S > 1: the first arm is faster):

| kappa | est:exact | est:rand | est:mom* | est:rms | est:rms_ratio |
|---|---|---|---|---|---|
| 10 | 1.00 | 1.00 | 0.59 | 1.00 | 1.00 |
| 100 | 1.00 | 1.00 | 0.93 | 1.00 | 1.00 |
| 1000 | 1.00 | 1.13 | 1.42 | 0.71 | 1.12 |
| 10000 | 1.00 | 1.20 | 1.53 | 0.80 | 1.18 |

So est matches exact (S = 1.00) and beats rand and mom* at kappa >= 1e3, but the rms control (same absolute update norm along
its own momentum direction) is 20-30 % faster than est there. The ratio-matched rms_ratio is 12-18 % slower than est. No cell passes
for est or exact (0 of 256 each) or for est_indep (0 of the 64 noise cells).

## Secondary (one line each)

- D1 exact pass kappas by sigma: sigma 0 [], 1e-3 [], 1e-2 []. est vs exact median S = 1.00 at all three sigmas.
- D2 (sigma 1e-2): pass kappas [].
- D3 est_bstar better than mom* in 45 of 108 G1 cells.
- D4 est_doc (section-2 first-version constants) better than the base in 0 of 256 cells; median accept rate 0.0.
- D5 stress arm est_indep (independent probe noise, never sets the status): pass kappas [] at both sigmas (exact's: []).
  Median accept rate 0.0; all 2560 cycles per sigma are rejected with reason code 1 (R fit unusable: held-out error >= 25 %,
  cond >= 1e4 or non-finite R; code 1 is applied last in the simulator, so a scale-check failure (code 6) is not separated from it).
  est_indep:exact median S 0.77 (sigma 1e-3), 0.82 (1e-2); est_indep:mom* 0.97 at both.
- D6 est in the noise cells: acceptance 4261 of 5120 cycles (83 %; median per-cell accept rate by sigma 0.95 / 1.0 / 1.0 for
  sigma 0 / 1e-3 / 1e-2). Rejections: 853 predicted gain < 5 % (main), 4 unusable R model, 2 transient amplification, 0 negative
  curvature, 0 scale-check. Median rotation/base norm ratio in G1 cells 2.38. Evaluation hit ratio = mom* steps to target /
  est evaluations to target (executed + scheduled drift checks), median over instances where both hit, then median over the G1
  cells that have such instances: 0.93 (est spends about 7 % more evaluations to reach the target). Progress at a common budget
  (est's log10 L/L0 when its executed + scheduled evaluations reach 5000 vs mom*'s at step 5000) median S = 1.00 over G1 cells.
- D7 (d = 2): est vs rand median S = 1.00.
- D8 est vs rms_ratio: better in 36 of 108 G1 cells (kappas 1000, 10000), median S 1.008 over G1 cells; est vs rms (the primary
  control) median S 0.934, never better in a kappa. The two matched controls bracket est: the same absolute norm (rms) beats it,
  the same norm factor (rms_ratio) does not.

## Interpretation limits

P = I only. Probes follow section 2.2's fixed probe batch, so the two evaluations of a pair share their noise draw and additive
noise cancels; est can then differ from exact only through ridge bias and finite directions, and this P0 does not reproduce an
LLM probe batch's Hessian error (D5, independent draws, is a stress result that does not set the status). The controller
constants (horizon W, c_max 5, no relative cap) were calibrated on dev instances 1000-1019 because the section-2 first-version
values never accept a controller (D4).
## Record notes

- One evidence run per manifest arm (RUN-0082 mom_b{beta}, RUN-0083 est, RUN-0084 exact, RUN-0085 rand, RUN-0086 rms,
  RUN-0087 rand_x, RUN-0088 rms_x, RUN-0089 est_bstar, RUN-0090 est_doc, RUN-0091 est_indep, RUN-0092 rms_ratio), all from the
  same single process, all registered with seed 0 (a member of every arm's seeds): each covers instances 0-19 of all cells.
  The mom_b{beta} run covers the seven betas together.
- RUN-0081 (est, seed None) is a stray registration made before I found that a seed is required: it is flagged as deviating,
  was never started and is not evidence.

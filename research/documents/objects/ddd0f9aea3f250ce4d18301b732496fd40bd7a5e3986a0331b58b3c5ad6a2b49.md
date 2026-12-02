# Verdict on H-0014 (H04-P0): challenged (未支持)

Evidence: EV-0008 (E-0005, T-0018 run at f9471dd, clean tree, 256 cells x 20 instances; outputs on main at
research/work/T-0018/e5/: summary.md, summary.json, runs.csv.gz, delivery.md). Decision rule: plan.md section 4
(this branch, 6f85d2a), the same rule as the manifest criteria sealed at f9471dd. Design reviews: RV-0016 (7 findings,
F1 and F3-F7 fixed in round 1, F2 left open when that round ended) and RV-0020 (passed, F2 fixed).

## Rule applied

| item | result |
|---|---|
| G1 (sigma 0, d >= 16, eta lambda_max >= 0.2: pass cells over >= 2 kappa and >= 2 d) | fail: 0 of 108 cells |
| G2 (sigma 1e-3: pass cells over >= 2 kappa) | fail: 0 of 32 cells |
| mechanism (a) estimation error (exact passes, est does not and trails exact) | not shown: 0 cells (exact passes nowhere) |
| mechanism (b) update norm only (len_gain >= 1.10 and S(rms over est) >= 1/1.10, >= 2 kappa) | shown: kappa 1e3 and 1e4, 70 cells |

Status by rule: not G1, (a) not shown, (b) shown -> challenged (b). The 70 cells are every G1 cell at kappa 1e3 and
1e4 (27 + 27) and every sigma 1e-3 cell there (8 + 8).

## What the data say

Median over the 27 G1 cells of each kappa (median paired speedup S over 20 instances; S > 1 = first arm faster):

| kappa | est:exact | est:rand | est:mom* | est:rms | est:rms_ratio | est length gain before target |
|---|---|---|---|---|---|---|
| 10 | 1.00 | 1.00 | 0.59 | 1.00 | 1.00 | 1.00 |
| 100 | 1.00 | 1.00 | 0.93 | 1.00 | 1.00 | 1.00 |
| 1e3 | 1.00 | 1.13 | 1.42 | 0.71 | 1.12 | 1.30 |
| 1e4 | 1.00 | 1.20 | 1.53 | 0.80 | 1.18 | 1.82 |

- The probe-fitted coupling equals the exact-response one in every regime run (est:exact median S 1.00 at sigma 0,
  1e-3 and 1e-2). The "close to the exact version" half of the pass condition holds.
- At kappa 1e3 and 1e4 the learned rotation does accelerate: est beats the uncoupled base, the per-cell tuned
  momentum mom* and a random C of the same norm. That is the part of the hypothesis about direction.
- But the control that moves exactly est's update length along its own momentum direction is faster in every one
  of those cells: est:rms 0.51-0.94 over the 54 G1 cells at kappa >= 1e3, and est wins no instance against it.
  est is better than rms in none of the 256 cells, and exact is better than rms_x in none. With noise the picture
  is the same (sigma 1e-3: est:rms 0.68 / 0.81 at kappa 1e3 / 1e4; sigma 1e-2, kappa >= 1e3: median 0.77).
- At kappa 10 and 100 the target is mostly reached before the first control segment (step 768), so the rotation
  hardly engages (median length gain 1.00 in every cell, at most 1.08) and the coupled arms equal the base.
- D8: against the control that multiplies its own momentum step by est's per-step norm factor (same factor, not
  same length), est is about even (median S 1.008 over G1 cells; better in 36 of 108). The rotation is thus worth
  roughly a step enlargement of the same factor, and less than a momentum step of the same length.
- D3: est on the tuned beta* beats mom* in 45 of 108 G1 cells; D4: the section-2 first-version constants
  (horizon 8, c_max 0.2, cap 0.25) never accept a controller (0 of 256); D6: counting probe and scheduled drift
  evaluations, est needs about 7 % more gradient evaluations to the target than mom* (hit ratio 0.93) and makes the
  same progress at a common evaluation budget (S 1.00).

## What it means

On these quadratics the learned antisymmetric coupling is estimated correctly and does speed up training relative
to momentum and random rotations, but it does so by lengthening the update: giving plain momentum the same update
length is 20-30 % faster. This is the source's stop condition "旋转只增加更新范数而没有净加速": no net acceleration
beyond what the extra update norm buys. H-0014 is challenged.

## Limits (what this verdict does not cover)

- P = I only (fixed preconditioner). The varying-P step was planned only after a pass.
- Probes follow section 2.2's fixed probe batch: additive noise cancels inside a pair, so the estimate can differ from
  the exact response only by ridge bias and finite directions. The estimation half was not stressed by an LLM-like
  probe-batch Hessian error. With independent noise per probe evaluation (stress arm D5) the R fit fails the
  held-out check in every cycle (reason 1, 2560 of 2560 per sigma) and the method falls back to the base.
- The step-size range is the source's eta lambda_max in {0.05, 0.2, 0.5, 1}, all far below the EMA-momentum
  stability limit (2(1+beta)/(1-beta) = 38 at beta 0.9), where a longer step along -m speeds every mode. Whether a
  rotation adds net acceleration where a longer step is no longer available (near the stability edge) was not
  tested; est:rms is closer to 1 at eta 1 (0.70-0.91) than at eta 0.2 (0.51-0.85), an observation only.
- The matched-RMS control is a mechanism control: it reads the per-step update length of the est trajectory and is
  not a deployable optimizer. The absolute-length reading is the primary one by the reviewed rule (RV-0016#F1);
  the same-factor reading (D8) gives parity, not a win.
- Controller constants (horizon W, c_max 5, no relative cap) were calibrated on dev instances 1000-1019 because
  the first-version values never accept; the dev recalibration already showed rms ahead at every c_max in
  {2, 5, 20} (plan.md section 5, RUN-0079).
- The parent H-0001 is untested; this verdict concerns H-0014 only. H-0015 (H04-P1) builds on a net effect of the
  learned rotation at P0, which this test does not establish; a P1 would need a different design (e.g. a step-size
  range at the stability edge or a different control of update length).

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

S is the frozen composite endpoint: per instance the ratio of steps to target if both arms reach it, otherwise the
ratio of capped log-progress P = min(-ln L/L0, ln 1000) at step 5000.

- Closeness to the exact response holds on the frozen criterion (est:exact S >= 1/1.10) in all 140 gate cells and in
  all 208 cells with d >= 16. This is endpoint performance, not equality of the fitted and exact couplings. In 9 of
  the d = 2, kappa = 1e4 cells est trails exact (down to S 0.67) because the ridge biases the 1/kappa eigenvalue of
  R (plan.md section 5).
- At kappa 1e3 and 1e4 the learned rotation beats the uncoupled base, the per-cell tuned momentum mom* and a random C
  of the same norm.
- The control that moves exactly est's update length along its own momentum direction is ahead in every gate cell
  at kappa 1e3 and 1e4: median est:rms S 0.71 (kappa 1e3) and 0.80 (kappa 1e4) over the G1 cells (range 0.51-0.94
  over the 54 cells; est wins no instance), 0.68 and 0.81 at sigma 1e-3. est is better than rms in none of the 256
  cells, and exact is better than rms_x in none.
- The same comparison split by endpoint (G1 cells, 540 instances per kappa):
  - kappa 1e3: both reach the target in 529, only rms in 10, neither in 1; where both reach it, est needs a median
    1.40x the steps of rms (cell medians 1.06-2.01).
  - kappa 1e4: neither reaches the target in 337, only rms in 179, both in 24 (est 1.50x the steps); where neither
    reaches it, rms has 1.26x est's capped log-progress at step 5000 (median).
  - In no gate instance at kappa 1e3 or 1e4 (sigma 0 or 1e-3) does est reach the target while rms does not. At sigma
    1e-3: both in 156 (est 1.45x the steps) and only rms in 4 at kappa 1e3; neither 84, only rms 71, both 5 at 1e4.
- At kappa 10 and 100 the target is mostly reached before the first control segment (step 768), so the rotation
  hardly engages (median length gain 1.00 in every cell, at most 1.08) and the coupled arms equal the base.
- D8, in the same regime: against the control that multiplies its own momentum step by est's per-step norm factor
  (same factor, not same length), est meets the frozen better criterion in 36 of the 54 G1 cells at kappa >= 1e3
  (median S 1.12 at kappa 1e3, 1.18 at 1e4) and in 6 of 16 sigma 1e-3 cells there (median 1.07, 1.14). The
  rotation therefore does more than enlarge the momentum step by the same factor, and less than a momentum step of
  the same length. (Pooled over all 108 G1 cells, including the inactive kappa 10 and 100 cells, the median is 1.008.)
- D3: est on the tuned beta* beats mom* in 45 of 108 G1 cells; D4: the section-2 first-version constants
  (horizon 8, c_max 0.2, cap 0.25) never accept a controller (0 of 256); D6: counting probe and scheduled drift
  evaluations, est needs about 7 % more gradient evaluations to the target than mom* (hit ratio 0.93) and makes the
  same progress at a common evaluation budget (S 1.00).

## What it means

On these quadratics the probe-fitted coupling performs as well as the exact-response one on the gate cells, and the
learned rotation beats tuned momentum, random rotations and a same-factor step enlargement at high condition number.
Its gain does not reach what the same update length buys along the momentum direction: that control is ahead in every
gate cell at kappa 1e3 and 1e4 (median composite S 0.71 / 0.80), and est never reaches the target where it does not.
This is the source's stop condition "旋转只增加更新范数而没有净加速" as the reviewed rule operationalizes it (the
rotation lengthens the update, and a same-length control without rotation is at least as fast). H-0014 is
challenged.

## Limits (what this verdict does not cover)

- P = I only (fixed preconditioner). The varying-P step was planned only after a pass.
- Probes follow section 2.2's fixed probe batch: additive noise cancels inside a pair, so the estimate can differ from
  the exact response only by ridge bias and finite directions. The estimation half was not stressed by an LLM-like
  probe-batch Hessian error. With independent noise per probe evaluation (stress arm D5) the R fit fails the
  held-out check in every cycle (reason 1, 2560 of 2560 per sigma) and the method falls back to the base.
- The step-size range is the source's eta lambda_max in {0.05, 0.2, 0.5, 1}, all far below the EMA-momentum
  stability limit (2(1+beta)/(1-beta) = 38 at beta 0.9). The comparison with the same-length control is empirical
  for this range; whether a rotation adds net acceleration near the stability edge, where a longer step is no
  longer available, was not tested.
- The matched-RMS control is a mechanism control: it reads the per-step update length of the est trajectory and is
  not a deployable optimizer. The absolute-length reading is the primary one by the reviewed rule (RV-0016#F1) and
  decides the status; under the same-factor reading (D8) est is ahead in most high-kappa cells.
- Controller constants (horizon W, c_max 5, no relative cap) were calibrated on dev instances 1000-1019 because
  the first-version values never accept; the dev recalibration already showed rms ahead at every c_max in
  {2, 5, 20} (plan.md section 5, RUN-0079).
- The parent H-0001 is untested; this verdict concerns H-0014 only. H-0015 (H04-P1) builds on a net effect of the
  learned rotation at P0, which this test does not establish; a P1 would need a different design (e.g. a step-size
  range at the stability edge or a different control of update length).
- Revised after RV-0024: closeness scoped to the gate cells (F1); the composite endpoint stated and split into
  paired hits and progress (F2); D8 reported for the high-kappa regime (F3); an incorrect modal claim about longer
  steps removed (F4).

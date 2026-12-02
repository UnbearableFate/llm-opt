# H-0031 (H08-P1) verdict: challenged — no allocation headroom over fixed rank 16

## Claim tested

The statement says H-0031 is supported if (a) the risk model predicts failure on a held-out trajectory better than "current
residual only", and (b) adaptive allocation consistently beats the strongest of fixed rank, AdaRankGrad-style threshold,
AdaPM-style static and uniform allocation. It is challenged if the model only predicts layer size or gradient norm, or if a
simple rule achieves the same.

## What was done

- **Screen** (trial, not evidence; RUN-0364/0365, D-0044, `research/work/T-0039/screen/REPORT.md`): two 0.05B runs on data v1
  picked the R5 peak LR (1e-3). The screen showed the τ = 0.8 label fails in every window at ranks 8–64, and that the
  allocation oracle gains about 1e-4 cosine. Given that, the sealed design put a headroom gate before any fork.
- **E-0018** (T-0050, sealed at f964cda; runs at 1b8b8a8 after RV-0057; EV-0018 from RES-0354 and RES-0356):
  - setup: two independent R5 prefixes on Miyabi GH200, data v2 (RQ-0004 A), seeds 1 (calibration) and 2 (hold-out);
  - training: 6,103 updates = 99,991,552 tokens each, `h08_rowcol` with full momentum on layers.{1,4,7}.mlp.down_proj
    (layers 2/5/8);
  - observer: shadow ranks 8/16/32/64, compared every step with the full reference;
  - checks: both arms reached steps_reached with observer rows 0–6,102; the analysis ran
    `physopt.experiments.h08_p1a`, with every constant sealed in it;
  - reproduction: I re-ran the analysis on the fetched observer arrays and got an identical `result.json`.
- The headroom gate takes three matrices at a budget of rank 16 each. The feasible allocations are (16,16,16) and the
  permutations of (8,8,32). For each of the 43 decision points (every 128 updates from 512), the oracle picks the
  allocation with the best window cosine, in hindsight. Any allocation policy over this set is bounded by it: adaptive risk,
  AdaRankGrad-style threshold and AdaPM-style static alike. The gate needed G_cos ≥ 0.01 or G_fail ≥ 0.05 on either seed.

## Result (EV-0018)

| seed | fixed-16 mean cos | oracle G_cos | oracle G_fail | oracle chose fixed 16 | best static |
|---|---:|---:|---:|---:|---|
| cal (1) | 0.5387 | 0.00011 | 0 | 40/43 windows | (16,16,16) |
| hold (2) | 0.5413 | 0.00008 | 0 | 41/43 windows | (16,16,16) |

Both seeds miss the gate by about two orders of magnitude, so the sealed outcome is "challenged: no allocation headroom",
and experiment B (the forks) does not run.

**Why.** Window cosine against the full momentum rises roughly log-linearly with rank and by about the same amount in each
layer. From cal / hold, layer 2 / 5 / 8:

| rank | layer 2 | layer 5 | layer 8 |
|---:|---|---|---|
| 8 | 0.478 / 0.473 | 0.474 / 0.482 | 0.568 / 0.571 |
| 16 | 0.510 / 0.504 | 0.503 / 0.514 | 0.603 / 0.606 |
| 32 | 0.562 / 0.555 | 0.551 / 0.565 | 0.649 / 0.655 |
| 64 | 0.641 / 0.633 | 0.626 / 0.642 | 0.712 / 0.720 |

- Moving 8 ranks out of each of two layers costs about 0.03 cosine in each of them.
- Giving those 16 ranks to the third layer gains only about 0.05 there.
- So uniform allocation is the best, or tied for best, in almost every window.
- No layer or phase was found where extra rank pays off out of proportion.

**Prediction leg (a).**
- At the sealed τ = 0.8, every window fails at every controller rank on both seeds (cos < 0.8 everywhere), so the label is
  degenerate. The risk model was not fitted, and the sealed hold-out comparison could not be evaluated.
- Descriptive only, at the calibration median τ ≈ 0.511, on the hold-out seed:

  | model | PR-AUC |
  |---|---:|
  | risk | 0.997 |
  | residual-only | 0.994 |
  | size / gradient norm | 0.963 |

- Paired block-bootstrap 95 % CIs:
  - risk − residual: [−0.0009, 0.0094], which includes 0;
  - risk − size: [0.0038, 0.0906].
- So leg (a) is not shown even descriptively: risk does not beat residual-only.

## Verdict

**Challenged.** In the measured scope, a simple rule matches any allocation policy within the fixed-byte budget: uniform,
i.e. fixed rank 16. This is the statement's challenged branch. Neither support condition is met:
- (b) has no headroom to win;
- (a) is unevaluable at the sealed label, and only descriptively tied with residual-only.

## Scope and limits

- **Proxy, not NLL** (RV-0055 note 1).
  - The gain is measured as the offline direction cosine between compressed and full momentum, on the full-momentum
    trajectory. It is not held-out NLL from training forks.
  - The oracle uses fixed-rank shadows, so it ignores the history a real switch loses. It approximates an upper bound:
    carry-over after a switch decays at β1 = 0.9, far inside a 128-update window.
  - A closed-loop switched run could differ only by such second-order effects. NLL was not measured because the sealed gate
    stops the forks.
- **Setup.** 42M dense, three FFN down-projections (512×1376), 0.1B-token prefixes, LR 1e-3, data v2, GH200, two seeds.
- **Budget.** Rank 16 per matrix, controller ranks {8,16,32}. Finer budget grids (e.g. 0/24/40) and other byte points were
  not tested. MLorc-style compression and the online baselines were not run, because nothing within the budget could be
  gained over uniform.
- **Not tested.** Larger models, other matrices (attention, up/gate), longer training, or a lower failure threshold matched
  to the observed 0.5–0.7 cosine range.

## What it means

- Source § 4 says to stop upgrading the boundary-driven controller when there is no gap. That is the outcome here.
- At this scale and budget, fixed rank 16 is as good as any allocation of the same bytes. That removes the P1 motivation
  for budget reallocation driven by a risk model.
- The candidate child H-0032 (H08-P2) assumes such a gain exists. It would need a different reason, such as a budget
  regime or matrix family where per-layer rank curves differ, before it is worth its cost.

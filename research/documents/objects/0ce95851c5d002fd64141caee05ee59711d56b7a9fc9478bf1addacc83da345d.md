# T-0067 · N3 development timing and replication

The single registered `shape_timing` attempt, ATT-0422-1, completed all four cells at the sealed commit `710aea7656677909eff88568f3ad72a32da3eeaf`. It used development seed 67001 and one numerical thread on an AMD EPYC 9354P with Python 3.13.14 and NumPy 2.5.5. End-to-end elapsed time was **3.08 s** and measured CPU use was **3.02 s** (2.73 s user plus 0.29 s system, or **0.000839 CPU core-hours**). The four cells accounted for 2.934 s of process CPU. The attempt finished within the 300 s limit with zero GPUs and zero training tokens.

## Paired Monte Carlo precision

The gain is the mean of same-batch random minus blue excess loss across 32 paired outcome draws. Gain and Monte Carlo standard error (MC SE) are in synthetic excess-loss units. The last two columns express the MC SE in percentage points of the observed same-batch random mean, treated as fixed for this normalization.

| Optimizer | Dimension | Cell CPU (s) | Wall (s) | Paired gain | MC SE | MC SE at 32 (pp) | Projected MC SE at 128 (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Momentum | 16 | 0.227 | 0.231 | 0.005942 | 0.001770 | 6.60 | 3.30 |
| Adam | 16 | 0.854 | 0.857 | 0.003230 | 0.001062 | 7.83 | 3.91 |
| Momentum | 128 | 0.507 | 0.510 | 0.051468 | 0.006561 | 2.96 | 1.48 |
| Adam | 128 | 1.347 | 1.350 | 0.018363 | 0.003412 | 3.19 | 1.60 |

At 32 draws, both dimension-16 MC SEs exceed the 5-percentage-point loss gate on a single instance. The 128-draw column assumes the same within-instance draw dispersion and scales the MC SE by `sqrt(32/128)`. All four cells share a development seed, so these figures describe Monte Carlo noise conditional on each cell's instance. Held-out seed variability and precision near the null remain unmeasured.

The table gives the relative disagreement between the first and second 16-draw sample variances of the slow coordinate, computed as their absolute difference divided by their average. The summary preserves both variances for each comparison.

| Optimizer | Dimension | Blue | Same-batch random | Red | Shuffled-feature blue | Stratified | Ordinary random |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Momentum | 16 | 70.2% | 0.8% | 4.4% | 35.5% | 12.7% | 18.7% |
| Adam | 16 | 37.8% | 14.9% | 7.7% | 76.6% | 6.8% | 36.8% |
| Momentum | 128 | 24.4% | 11.6% | 70.9% | 29.8% | 22.6% | 28.7% |
| Adam | 128 | 29.1% | 63.2% | 48.8% | 46.9% | 45.6% | 37.1% |

These split-half comparisons measure the sampling dispersion of the within-order variance estimator. Under shared curvature, momentum has order-independent conditional slow-coordinate variance (RV-0082).

## Held-out compute projection

The candidate grid contains 600 instances per shape and 2,400 cells in total (three condition numbers, five signal settings, two curvature settings, and 20 independent instances per setting). The projection scales the outcome phase and Adam's independent prediction phase with the draw count. Exact momentum prediction and the rest of the measured cell overhead are fixed. Prices include the 25% planning margin.

| Predictor and outcome draws | Projected CPU core-hours |
| ---: | ---: |
| 16 | 0.310 |
| 32 | 0.611 |
| 64 | 1.213 |
| 128 | 2.418 |

The full 128-draw grid fits the 8 CPU core-hour N3 allocation even after reserving the full 0.50 and 0.15 core-hour allowances for T-0065 and T-0067. This leaves approximately 4.93 core-hours against these allowances and the projected grid. The measured spread supports budgeting 128 draws as a candidate for the separate held-out seal. Precision across condition numbers, signal levels and curvature settings is still unknown. The projection uses one timing per optimizer and dimension at the development settings. The held-out evaluation retains its scientific gates.

## Retained artifacts

RES-0385 records the absolute paths and verified BLAKE2b-256 digests of all eight artifacts. The four raw cells contain all six orderings, with momentum's exact conditional predictions and Adam's independent prediction draws. SHA-256 verification for the raw data, summary and process accounting is available at `/home/yu/workspace/llm-opt-runs/T-0067-shape-timing-67001/SHA256SUMS`.

| File | SHA-256 |
| --- | --- |
| `momentum-d16.json` | `5e11e4ea4229cf5f70c02df3149bef6daae2f95bd11dca5cd83fc8d91565823e` |
| `adam-d16.json` | `07b105a63dfa52ddf5a322941bdc74721656558e5e52c8af6b790a2ba87db0a7` |
| `momentum-d128.json` | `072de2b149c65ade69d7f4491c52f5d915f9b50a7cd8eb27d1f6e54bf0ef97b9` |
| `adam-d128.json` | `779d6b46f931abcde024246a40cebfa9db1e444fa737eb27c7d2ea56472e9168` |
| `summary.json` | `7afb3f441a9842ec1b9af9a9a07a11b67cbb6466fa2f7b76bdbca80014822642` |

Readback confirmed the sealed cell settings, development seed, ordering coverage and replicate counts, and reproduced the recorded gain, MC SE, split-half statistics and grid projections from the saved data.

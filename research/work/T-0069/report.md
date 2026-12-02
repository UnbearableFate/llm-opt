# T-0069 held-out ordering results

The sealed CPU screen **missed the pooled band-power gate**. Across 960 positive instances, blue fixed-batch ordering reduced frozen-probe band power by 15.29% [14.82%, 16.22%], with the entire interval below the required 20%. It reduced terminal excess loss by 12.49% [11.74%, 13.27%] and agreed with the predicted direction on 93.02% [91.46%, 94.48%] of instances. Both prediction-error gates passed, both red effects reversed sign, and the shuffled-feature and zero-signal controls cleared the 5% bound.

## Coverage and provenance

All four registered shapes ran once and exited successfully. Each yielded all 600 expected instances, for 2,400 unique seeds in 120 configurations of 20 instances spread across three condition numbers, five signal fractions, two curvature contrasts, and four shapes. The analysis found zero missing or invalid instances. Each instance paired the six orderings on the same outcome residual draws. Momentum used the exact conditional predictor and Adam used an independent stream of 128 predictor draws. The outcome stream used 128 draws per instance for both optimizers.

| Shape | Attempt | Result | Instance seeds | Valid | Wall cap (s) | Wall (s) | User CPU (s) | System CPU (s) | Exit |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| momentum16 | ATT-0427-1 | RES-0390 | 69001000–69001599 | 600 | 1,800 | 513.17 | 509.04 | 0.18 | 0 |
| momentum128 | ATT-0428-1 | RES-0391 | 69002000–69002599 | 600 | 3,600 | 1,098.29 | 947.04 | 147.62 | 0 |
| adam16 | ATT-0429-1 | RES-0393 | 69003000–69003599 | 600 | 4,800 | 2,054.11 | 2,049.93 | 0.27 | 0 |
| adam128 | ATT-0430-1 | RES-0394 | 69004000–69004599 | 600 | 6,000 | 3,136.80 | 2,864.43 | 268.83 | 0 |

External timings from GNU time total 6,787.34 CPU seconds (1.8854 core-hours) for the arms. The sealed analysis exited 0 at 24.47 seconds wall against its 900-second cap. It used 22.73 CPU seconds (0.00631 core-hours). Including 14.35 measured CPU seconds for packaging and verification, these steps total 1.8957 core-hours against the five-core-hour ceiling. Runs used one numerical thread each, zero GPUs, and zero training tokens. The arm exit records used the launch wrappers' child-process statuses and external timing files.

E-0027 revision 1 used design commit `358bef79b2c8e6bea608b67d5b82f7dd6830f0d4` and run commit `8d05365c3a6ec71441987c9abd1860cd911dd92c`. RV-0086 reviewed the sealed design. RV-0088 passed the external timing and descriptive partial-grid handling at the run commit. The manifest SHA-256 is `bc8ba5f50d2585b7d44bbe1ef34435360b476d2016b7cd939fee0c5f5cb72f5e`.

The result records hold the four archives, their per-file SHA-256 inventories, the timing and exit records, and code, manifest and environment identifiers. The archives were compared with the source files and the result importer verified them locally. RES-0394 includes the complete analysis at `/home/yu/workspace/llm-opt-runs/T-0069.NOabUuMy/summary.json`, SHA-256 `7be1793eec63969214691a49a0c527a49e3021d8d4d9b26bbe801a3bec69e193`. The `cells` section has the estimates and intervals for all 120 shape × condition number × R² × curvature configurations, including shuffled controls and all comparator arms.

## Validity checks and estimands

The example-exposure digest checks that all six schedules expose the same example IDs per buffer. Blue, same-batch random, red, and shuffled-feature blue share an immutable batch layout. For those four schedules, the unordered membership digest and each outcome's fixed-probe gradient-multiset digest come from that shared layout and agree by construction. The Parseval check separately evaluates each realized batch order. It requires equal curvature-weighted total nonzero power against the same-batch random reference for every paired outcome replicate, at relative tolerance `1e-11`. All 2,400 instances passed. The measured spectral endpoint uses only the bins for periods 16–128 and can vary with order.

Signed reductions are `1 − arm / same-batch random` within each instance. The primary pool weights the 48 positive configurations equally, with 480 independent instances at each of R² 0.1 and 0.3. Continuous summaries are medians, direction and benefit frequencies are means, and two-sided 95% percentile intervals use 2,000 bootstrap draws of paired instances within configuration. A zero predicted or measured difference counts as disagreement. Shared-curvature momentum can shift the conditional mean while its conditional slow-coordinate variance is invariant to order.

The prediction, blue-effect, and direction gates compare the point estimate to the threshold. A failing point whose interval overlaps the threshold is unresolved and a failing interval wholly on the failing side challenges the gate. Red needs negative point estimates for both endpoints and an interval touching zero would flag sign uncertainty. The specificity controls clear when their upper bound is below 5%, challenge specificity when their lower bound reaches 5%, and are unresolved when the interval overlaps 5%.

## Prespecified gates

| Population | Endpoint | Threshold | Estimate [95% interval] | Status |
|---|---|---|---|---|
| Positive | Blue loss prediction error | ≤20% | 1.48% [1.33%, 1.57%] | Pass |
| Positive | Blue slow-coordinate variance prediction error | ≤20% | 9.85% [9.33%, 10.53%] | Pass |
| Positive | Blue band-power reduction | ≥20% | 15.29% [14.82%, 16.22%] | Challenged |
| Positive | Blue terminal-loss reduction | ≥5% | 12.49% [11.74%, 13.27%] | Pass |
| Positive | Predicted and measured direction agreement | ≥80% | 93.02% [91.46%, 94.48%] | Pass |
| Positive | Red band-power reduction | <0% | -44.82% [-50.53%, -42.31%] | Pass |
| Positive | Red terminal-loss reduction | <0% | -644.74% [-671.33%, -623.00%] | Pass |
| Positive | Shuffled-feature blue terminal-loss benefit | Upper bound <5% | -0.29% [-1.84%, 0.81%] | Cleared |
| Zero shared | True zero-signal blue terminal-loss benefit | Upper bound <5% | 0.30% [-0.06%, 0.59%] | Cleared |
| Zero all | Whole zero-signal blue terminal-loss benefit | Upper bound <5% | 0.42% [0.09%, 0.82%] | Cleared |

## Positive prediction errors and paired effects by order

| Ordering | Band-power reduction | Terminal-loss reduction | Loss prediction error | Slow-coordinate variance prediction error |
|---|---|---|---|---|
| Blue | 15.29% [14.82%, 16.22%] | 12.49% [11.74%, 13.27%] | 1.48% [1.33%, 1.57%] | 9.85% [9.33%, 10.53%] |
| Same-batch random | 0.00% [0.00%, 0.00%] | 0.00% [0.00%, 0.00%] | 1.40% [1.30%, 1.49%] | 10.19% [9.27%, 10.88%] |
| Red | -44.82% [-50.53%, -42.31%] | -644.74% [-671.33%, -623.00%] | 0.55% [0.51%, 0.59%] | 9.52% [8.77%, 10.32%] |
| Shuffled-feature blue | -0.04% [-0.45%, 0.41%] | -0.29% [-1.84%, 0.81%] | 1.29% [1.19%, 1.43%] | 10.57% [9.87%, 11.33%] |
| Independent stratification | 15.00% [14.68%, 15.85%] | 10.32% [9.34%, 11.23%] | 1.37% [1.29%, 1.49%] | 10.39% [9.59%, 11.17%] |
| Ordinary reconstructed random | -0.17% [-0.59%, 0.17%] | -0.53% [-1.65%, 0.50%] | 1.42% [1.35%, 1.53%] | 10.28% [9.52%, 11.18%] |

## Signal response and signed controls

### Band-power reduction

| Population | N | Blue | Red | Shuffled-feature blue | Independent stratification | Ordinary reconstructed random |
|---|---:|---|---|---|---|---|
| R² 0, shared curvature | 240 | 0.10% [-0.01%, 0.17%] | 0.04% [-0.03%, 0.13%] | -0.01% [-0.10%, 0.05%] | 0.03% [-0.06%, 0.13%] | -0.04% [-0.12%, 0.06%] |
| R² 0, all | 480 | 0.07% [-0.02%, 0.14%] | -0.00% [-0.04%, 0.07%] | 0.01% [-0.07%, 0.07%] | 0.07% [0.00%, 0.13%] | -0.02% [-0.09%, 0.04%] |
| R² 0.01 | 480 | 0.96% [0.86%, 1.02%] | -3.07% [-3.13%, -2.96%] | -0.04% [-0.10%, 0.03%] | 0.94% [0.88%, 1.01%] | -0.01% [-0.08%, 0.05%] |
| R² 0.05 | 480 | 4.77% [4.61%, 4.94%] | -15.40% [-15.77%, -15.19%] | -0.07% [-0.24%, 0.07%] | 4.77% [4.61%, 4.93%] | -0.24% [-0.43%, -0.03%] |
| R² 0.1 | 480 | 9.51% [9.31%, 9.88%] | -31.19% [-31.59%, -30.71%] | 0.17% [-0.16%, 0.69%] | 9.63% [9.31%, 9.90%] | 0.11% [-0.26%, 0.38%] |
| R² 0.3 | 480 | 28.36% [27.77%, 29.16%] | -94.37% [-95.93%, -93.17%] | -0.77% [-1.46%, 0.57%] | 27.95% [27.44%, 28.83%] | -1.32% [-2.20%, 0.18%] |
| Primary positive | 960 | 15.29% [14.82%, 16.22%] | -44.82% [-50.53%, -42.31%] | -0.04% [-0.45%, 0.41%] | 15.00% [14.68%, 15.85%] | -0.17% [-0.59%, 0.17%] |

### Terminal-loss reduction

| Population | N | Blue | Red | Shuffled-feature blue | Independent stratification | Ordinary reconstructed random |
|---|---:|---|---|---|---|---|
| R² 0, shared curvature | 240 | 0.30% [-0.06%, 0.59%] | 0.07% [-0.15%, 0.54%] | 0.28% [-0.24%, 0.50%] | 0.10% [-0.16%, 0.28%] | -0.02% [-0.24%, 0.56%] |
| R² 0, all | 480 | 0.42% [0.09%, 0.82%] | 0.08% [-0.33%, 0.66%] | 0.07% [-0.36%, 0.39%] | 0.23% [0.03%, 0.47%] | -0.12% [-0.40%, 0.29%] |
| R² 0.01 | 480 | 0.74% [0.26%, 1.25%] | -41.39% [-44.04%, -38.64%] | -0.81% [-1.18%, -0.42%] | 0.49% [0.21%, 0.76%] | -0.32% [-0.79%, 0.06%] |
| R² 0.05 | 480 | 3.88% [3.48%, 4.51%] | -195.24% [-200.68%, -182.01%] | 0.49% [-0.10%, 0.96%] | 3.68% [3.13%, 4.30%] | 0.40% [-0.26%, 1.18%] |
| R² 0.1 | 480 | 7.29% [6.54%, 8.00%] | -409.93% [-430.81%, -392.24%] | -0.76% [-2.24%, 0.56%] | 5.74% [4.94%, 6.65%] | -0.51% [-1.40%, 0.68%] |
| R² 0.3 | 480 | 22.10% [19.16%, 23.40%] | -1191.50% [-1265.39%, -1122.60%] | 0.63% [-3.03%, 3.07%] | 17.83% [16.17%, 19.39%] | -0.94% [-3.82%, 0.90%] |
| Primary positive | 960 | 12.49% [11.74%, 13.27%] | -644.74% [-671.33%, -623.00%] | -0.29% [-1.84%, 0.81%] | 10.32% [9.34%, 11.23%] | -0.53% [-1.65%, 0.50%] |

### Prediction accuracy and benefit frequency

| Population | N | Blue loss error | Blue slow-coordinate variance error | Direction agreement | Actual blue benefit | Predicted and observed benefit |
|---|---:|---|---|---|---|---|---|
| R² 0, shared curvature | 240 | 1.29% [1.09%, 1.68%] | 10.61% [9.35%, 11.64%] | 27.92% [23.75%, 32.08%] | 54.58% [48.33%, 60.42%] | 16.67% [12.50%, 20.83%] |
| R² 0, all | 480 | 1.31% [1.19%, 1.55%] | 10.05% [9.41%, 11.00%] | 54.58% [51.46%, 57.50%] | 55.42% [51.04%, 60.00%] | 31.25% [27.71%, 34.79%] |
| R² 0.01 | 480 | 1.53% [1.39%, 1.66%] | 10.43% [9.48%, 11.42%] | 66.88% [62.92%, 70.83%] | 57.92% [53.33%, 62.29%] | 47.08% [42.71%, 51.46%] |
| R² 0.05 | 480 | 1.32% [1.22%, 1.50%] | 9.93% [9.13%, 10.70%] | 82.08% [78.75%, 85.00%] | 82.50% [79.17%, 85.62%] | 74.79% [71.04%, 78.33%] |
| R² 0.1 | 480 | 1.41% [1.28%, 1.54%] | 10.00% [9.13%, 10.72%] | 88.54% [85.83%, 91.04%] | 88.33% [85.42%, 91.04%] | 82.92% [79.58%, 86.04%] |
| R² 0.3 | 480 | 1.57% [1.33%, 1.69%] | 9.74% [8.91%, 10.80%] | 97.50% [96.04%, 98.76%] | 96.04% [94.38%, 97.71%] | 94.79% [92.92%, 96.67%] |
| Primary positive | 960 | 1.48% [1.33%, 1.57%] | 9.85% [9.33%, 10.53%] | 93.02% [91.46%, 94.48%] | 92.19% [90.52%, 93.75%] | 88.85% [86.98%, 90.62%] |

## Heterogeneity across all 120 configurations

Each row covers six configurations spanning the three condition numbers and two curvature contrasts. The ranges use the six configuration point estimates. The three counts are descriptive comparisons with the corresponding pooled point thresholds.

| Shape | R² | Blue band reduction range | Blue loss reduction range | Agreement range | Blue band ≥20% | Blue loss ≥5% | Agreement ≥80% |
|---|---:|---|---|---|---:|---:|---:|
| momentum16 | 0 | -1.20% to 0.47% | -4.32% to 2.27% | 0.00% to 90.00% | 0/6 | 0/6 | 3/6 |
| momentum16 | 0.01 | 0.69% to 2.18% | -0.78% to 3.10% | 50.00% to 85.00% | 0/6 | 0/6 | 2/6 |
| momentum16 | 0.05 | 4.29% to 4.89% | 2.69% to 8.14% | 60.00% to 100.00% | 0/6 | 3/6 | 4/6 |
| momentum16 | 0.1 | 8.67% to 10.57% | 6.20% to 14.03% | 80.00% to 95.00% | 0/6 | 6/6 | 6/6 |
| momentum16 | 0.3 | 25.41% to 31.12% | 18.46% to 29.07% | 95.00% to 100.00% | 6/6 | 6/6 | 6/6 |
| momentum128 | 0 | -0.21% to 0.14% | -0.66% to 1.38% | 0.00% to 95.00% | 0/6 | 0/6 | 3/6 |
| momentum128 | 0.01 | 0.83% to 1.06% | 0.23% to 2.30% | 45.00% to 95.00% | 0/6 | 0/6 | 4/6 |
| momentum128 | 0.05 | 4.53% to 5.61% | 4.01% to 6.85% | 90.00% to 100.00% | 0/6 | 3/6 | 6/6 |
| momentum128 | 0.1 | 8.40% to 9.71% | 4.14% to 11.05% | 90.00% to 100.00% | 0/6 | 5/6 | 6/6 |
| momentum128 | 0.3 | 26.21% to 30.41% | 19.45% to 27.21% | 100.00% to 100.00% | 6/6 | 6/6 | 6/6 |
| adam16 | 0 | 0.23% to 1.04% | -0.47% to 3.49% | 55.00% to 70.00% | 0/6 | 0/6 | 0/6 |
| adam16 | 0.01 | 0.12% to 1.56% | -0.16% to 2.57% | 40.00% to 80.00% | 0/6 | 0/6 | 1/6 |
| adam16 | 0.05 | 4.30% to 5.90% | 2.73% to 5.33% | 60.00% to 80.00% | 0/6 | 2/6 | 2/6 |
| adam16 | 0.1 | 8.76% to 9.97% | 5.30% to 8.53% | 65.00% to 90.00% | 0/6 | 6/6 | 2/6 |
| adam16 | 0.3 | 26.62% to 29.29% | 13.76% to 25.32% | 85.00% to 100.00% | 6/6 | 6/6 | 6/6 |
| adam128 | 0 | -0.13% to 0.08% | 0.29% to 3.10% | 40.00% to 95.00% | 0/6 | 0/6 | 2/6 |
| adam128 | 0.01 | 0.77% to 1.03% | -0.68% to 0.78% | 50.00% to 85.00% | 0/6 | 0/6 | 1/6 |
| adam128 | 0.05 | 4.50% to 5.29% | 2.11% to 3.55% | 65.00% to 95.00% | 0/6 | 0/6 | 3/6 |
| adam128 | 0.1 | 8.94% to 10.58% | 5.05% to 9.79% | 85.00% to 100.00% | 0/6 | 6/6 | 6/6 |
| adam128 | 0.3 | 27.81% to 31.05% | 11.09% to 25.90% | 90.00% to 100.00% | 6/6 | 6/6 | 6/6 |

The spectral response differs sharply between the two positive signal levels. Every R² 0.1 configuration had a band-power interval wholly below 20%, and every R² 0.3 configuration had an interval wholly above 20%. At R² 0.1, 23 of 24 configuration loss estimates reached 5%, with eight lower bounds at or above it, and 20 of 24 direction estimates reached 80%. At R² 0.3, all 24 point estimates reached both thresholds, with 23 loss and 21 direction lower bounds at or above their thresholds.

Both red intervals were wholly negative in all 48 positive configurations. The pooled shuffled-feature control cleared while 14 of 48 positive configuration intervals individually excluded a 5% loss benefit. The other 34 overlapped 5% and none had a lower bound at or above 5%. For the whole zero-signal family, every configuration's blue point estimate was below 5%, with 19 of 24 upper bounds below it. A small positive pooled zero-family effect is consistent with clearing the prespecified 5% bound. That family includes curvature contrast 0.4, where the feature can carry curvature information away from the frozen probe. The true zero-signal control uses shared curvature.

Changing only the order of fixed batches reduced pooled loss and band power. Independent stratification also improved both endpoints against the same reference, with slightly smaller pooled point estimates than blue. Ordinary reconstructed random had intervals spanning zero for both pooled endpoints. Recomposition can alter the batch-gradient distribution.

The pooled result governs the sealed gate. Configuration intervals describe variation across conditions and use 20 instances each. These are oracle-known synthetic quadratic dynamics with one finite buffer, two optimizers, two dimensions, and the sealed signal and curvature law. Synthetic loss units have no direct conversion to nat. R1 eligibility, training effects and resource claims require separate evidence.

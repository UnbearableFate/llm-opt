# E-0018 R5 prefix results

Both R5 seeds fell below the sealed allocation-headroom gate. Fixed rank 16 was the best static allocation on both seeds. The gate stops experiment B. At the frozen threshold of 0.8, every window failed at every observed rank on both seeds, so the holdout prediction comparison was unevaluable.

## Runs and verification

| Arm | Seed | Attempt and result | PBS job and node | Allocated wall time | Loss at logged step 6,100 |
|---|---:|---|---|---:|---:|
| Calibration | 1 | ATT-0370-1 / RES-0354 | 4360560.opbs / mg0028 | 8m 48s | 3.73622 |
| Holdout | 2 | ATT-0371-1 / RES-0356 | 4360561.opbs / mg0016 | 9m 12s | 3.62739 |

Each arm used one Miyabi GH200 with the frozen `0c24bf4b58d2-cu130` environment (aarch64, PyTorch 2.12.1+cu130). The jobs had 15-minute wall time limits and used 0.300 GH200-hours in total (U-0029 and U-0031), within the 0.5 GH200-hour budget. Both jobs ran commit `1b8b8a806428e3552f6e949c1698377da2f3c91f` after RV-0057 passed at that commit. Their registration-time review flags precede the review.

Both arms verified the size and SHA-256 of all four input files for data v2 `text.train` (manifest fingerprint `59c327ffc4cf89970eb88f185a3593469d7af4c53103d20d3f1de41c18917c72`). Each exited with `steps_reached` after 6,103 successful updates and 99,991,552 committed main tokens. The fetched observer arrays span updates 0 through 6,102 contiguously. All ten small artifact digests per arm matched the exported manifests. The imported results match the registered arms and specs.

Fetched manifests, logs and observer data are in `/home/yu/workspace/llm-opt/research/artifacts/ATT-0370-1` and `/home/yu/workspace/llm-opt/research/artifacts/ATT-0371-1`. The run directories and checkpoints at updates 1,536, 2,560, 3,584 and 6,103 are retained on Miyabi at the URIs in the result manifests.

## Allocation headroom

| Arm | Decision windows | Fixed-rank-16 mean cosine | Oracle cosine gain | Oracle failure-rate reduction | Windows where cosine oracle chose fixed 16 |
|---|---:|---:|---:|---:|---:|
| Calibration | 43 | 0.53867 | 0.0001114 | 0 | 40 / 43 |
| Holdout | 43 | 0.54133 | 0.0000776 | 0 | 41 / 43 |

The sealed gate requires a mean cosine gain of at least 0.01 or a failure-rate reduction of at least 0.05 on either seed. These measurements are offline direction-cosine proxies on the full-momentum trajectories. The per-window oracle uses fixed-rank shadows and approximates the available gain. Measuring a switched trajectory would also capture momentum carry-over, and measuring training effectiveness would require held-out NLL from training forks.

## Descriptive prediction check

The calibration median at rank 16 gives a descriptive threshold of 0.51057. At this threshold, holdout PR-AUC was 0.99712 for risk, 0.99395 for residual-only and 0.96268 for size and gradient norm. The block-bootstrap 95% intervals for the paired differences were [−0.00088, 0.00939] against residual-only and [0.00382, 0.09063] against size and gradient norm. This threshold is descriptive and leaves the sealed gate unchanged.

The sealed analysis outputs are [summary.md](e18/summary.md) and [result.json](e18/result.json).

# E-0024 · Frozen CPU confirmation

**The CPU measurement gate was challenged.** All six stationary family-by-dimension pooled estimates cleared the point thresholds. Seven inverse-family strata had NRMSE intervals wholly above 0.20, and three other strata missed the point threshold with intervals spanning 0.20. All ten misses were at amplitude 0.0625. The sealed design stops progression to the 11M screen when a stationary stratum fails.

## Stationary prediction

The 280 independent systems span seven families, two dimensions, and 20 instances per family and dimension. Each contributes eight held-out waveforms. [All 126 pooled and waveform-level rows](strata.csv) give the means and 95% intervals for the kernel, FIR, open-loop DMDc, zero, affine, and cubic instantaneous models. They also give the paired reduction against the per-instance best instantaneous model, direction counts and intervals, abstentions, and gate decisions. Empty cells represent undefined or inapplicable quantities.

| Family | Dimension | Group decision | Pooled kernel NRMSE [95% CI] | Pooled FIR NRMSE | Pooled DMDc NRMSE | Pooled relative reduction [95% CI] |
| --- | ---: | --- | --- | ---: | ---: | --- |
| Slow | 16 | Inconclusive | 0.1162 [0.1007, 0.1320] | 0.1231 | 0.1153 | 86.9% [85.1%, 88.6%] |
| Slow | 128 | Inconclusive | 0.1207 [0.1071, 0.1341] | 0.1279 | 0.1207 | 86.5% [85.1%, 88.0%] |
| Multiscale | 16 | Passes points | 0.0417 [0.0348, 0.0485] | 0.0413 | 0.0560 | 93.4% [92.3%, 94.4%] |
| Multiscale | 128 | Passes points | 0.0385 [0.0323, 0.0445] | 0.0380 | 0.0524 | 93.8% [92.9%, 94.6%] |
| Inverse | 16 | Challenged | 0.1863 [0.1718, 0.2010] | 0.1852 | 0.1856 | 80.6% [79.1%, 82.1%] |
| Inverse | 128 | Challenged | 0.1860 [0.1697, 0.2027] | 0.1852 | 0.1854 | 80.8% [79.1%, 82.5%] |

Every stationary comparison passed its reduction and direction point gates. Every one of the 48 stationary waveform strata had correct direction on 20/20 resolvable systems, with zero below-threshold or invalid waveforms. The six pooled direction scores also had 20/20 correct systems and zero abstentions. The 95% direction intervals were [0.839, 1.000]. Direction coverage applies to the tested noise regime, where every positive-family contrast was resolvable.

| Family | Dimension | Waveform at amplitude 0.0625 | Kernel NRMSE [95% CI] | Error gate |
| --- | ---: | --- | --- | --- |
| Slow | 16 | Negative step/recovery | 0.2141 [0.1815, 0.2491] | Inconclusive |
| Slow | 128 | Negative step/recovery | 0.2112 [0.1860, 0.2353] | Inconclusive |
| Inverse | 16 | Negative bipolar | 0.2317 [0.2136, 0.2507] | Challenged |
| Inverse | 16 | Positive bipolar | 0.2413 [0.2216, 0.2615] | Challenged |
| Inverse | 16 | Negative step/recovery | 0.2165 [0.2032, 0.2299] | Challenged |
| Inverse | 16 | Positive step/recovery | 0.3096 [0.2798, 0.3405] | Challenged |
| Inverse | 128 | Negative bipolar | 0.2264 [0.2070, 0.2455] | Challenged |
| Inverse | 128 | Positive bipolar | 0.2379 [0.2183, 0.2577] | Challenged |
| Inverse | 128 | Negative step/recovery | 0.2137 [0.1982, 0.2292] | Inconclusive |
| Inverse | 128 | Positive step/recovery | 0.3188 [0.2828, 0.3568] | Challenged |

All 24 stationary strata at amplitude 0.03125 cleared the point gates. Amplitude 0.0625 is an extrapolation, where quadratic probe curvature can contribute to the error. The intervals describe individual contrasts using 5,000 paired system-instance bootstrap draws, with the direction intervals also covering Wilson intervals. Point passes describe the observed thresholds. Evidence covers synthetic single-input response measurement.

## Exact controls and known switch

| Control | Dimension 16 | Dimension 128 |
| --- | --- | --- |
| Exact null | 160/160 kernel scores were `zero_response`, with zero resolvable directions | 160/160 kernel scores were `zero_response`, with zero resolvable directions |
| True memoryless | Maximum affine NRMSE 1.00 × 10⁻⁸, with zero absolute gain from the kernel | Maximum affine NRMSE 1.00 × 10⁻⁸, with zero absolute gain from the kernel |
| Known no benefit | Baseline won 20/20 matched oracles, all with zero terminal improvement. Minimum per-cell peak response RMS was 1.491 | Baseline won 20/20 matched oracles, all with zero terminal improvement. Minimum per-cell peak response RMS was 1.438 |

All three analytic controls passed in both dimensions. There were zero missing or failed cells, zero observed exact-control violations, and zero nonfinite held-out scores or direction observations. The null accounts for all 320 finite below-threshold waveforms across the two dimensions. Cell reports retain the family, dimension, seed, and waveform identities for score inspection.

The switched Hessian is a known nonstationary boundary for local control. Its identification window straddles the midpoint change. Across held-out waveforms, the mean kernel NRMSE before and after the switch was 0.668 and 11.776 in dimension 16, and 0.682 and 11.246 in dimension 128. These descriptive means normalize within each half. The per-cell JSON contains both segments for every model. This fixture exercises a known violation.

## Matched-action oracle headroom

[Per-instance headroom](headroom.csv) preserves the family, dimension, seed, oracle status, winner, realized terminal fractional improvement, and indicator for improvement below 5%. All 280 oracles had matched budgets and a valid score. The table uses the four fixed actions in the sealed menu and gives the 95% system-bootstrap intervals.

| Family | D16 mean [95% CI] | D16 below 5% | D128 mean [95% CI] | D128 below 5% |
| --- | --- | --- | --- | --- |
| Slow | 30.13% [27.34%, 32.99%] | 0/20 | 30.86% [28.50%, 33.26%] | 0/20 |
| Multiscale | 11.07% [10.36%, 11.73%] | 0/20 | 11.23% [10.41%, 12.05%] | 0/20 |
| Inverse | 3.52% [3.15%, 3.89%] | 19/20 (95%) | 3.59% [3.25%, 3.93%] | 19/20 (95%) |
| Switch | 9.74% [9.02%, 10.42%] | 0/20 | 9.21% [8.39%, 10.06%] | 0/20 |
| Memoryless | 6.20% [5.76%, 6.64%] | 3/20 (15%) | 5.94% [5.54%, 6.36%] | 4/20 (20%) |
| Null | 0% [0%, 0%] | 20/20 (100%) | 0% [0%, 0%] | 20/20 (100%) |
| No benefit | 0% [0%, 0%] | 20/20 (100%) | 0% [0%, 0%] | 20/20 (100%) |

The 5% headroom rule stops control work for the null and no-benefit fixtures. Only two inverse systems reached 5%, at dimension 16 seed 5078100 (5.35%) and dimension 128 seed 5078103 (5.31%). Inference applies to the realized four-action menu. The switch remains inadmissible for local control under the sealed design.

## Execution and provenance

| Arm | Seed | Attempt | Result | Wall s | CPU s |
| --- | ---: | --- | --- | ---: | ---: |
| Dimension 16 | 5078100 | ATT-0424-1 | RES-0387 | 29.86 | 28.33 |
| Dimension 128 | 5078100 | ATT-0425-1 | RES-0388 | 41.29 | 39.34 |
| Analysis | 240050 | ATT-0426-1 | RES-0389 | 0.54 | 0.52 |

The three sequential processes ran once each at sealed commit `51849d207e5086108b0205fedaee251047ab5253` on `sr/T-0066`, using Python 3.13.14, NumPy 2.5.5, one pinned local CPU, and single-threaded OpenBLAS, OpenMP, and MKL. They used 71.69 seconds of process wall time, 68.19 CPU seconds, zero GPUs, and zero training tokens. EV-0026 records the prediction and control results. EV-0027 records the oracle headroom.

The artifact root is `/home/yu/workspace/llm-opt-runs/T-0066/confirmation-ATT-0424-1`. It contains 280 cell JSONs, 280 raw NPZs, and `analysis.json`. The `records` directory contains the three result manifests, SHA-256 inventories, timings, logs, and full Python package environment. Validation checked every archive, read back all 2,240 paired held-out responses and 13,440 model scores, and verified direction counts, point summaries, and oracle winners and budgets against the saved data.

The sealed commit implements and tests the RV-0083#F4 fix for preserving failed cell identities and observed control violations together. The ended review still flags F4 and last reviewed `4cdc908d33d3`. The run records carry those flags.

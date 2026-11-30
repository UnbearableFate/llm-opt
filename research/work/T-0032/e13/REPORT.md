# T-0032 / E-0013 report: Krylov-basis control (kry8), instances 5-9, main + d128

Run at e4962a458597 (clean tree), OUT `/home/yu/workspace/llm-opt-runs/h06-p0b-e4962a4-szFNRT`, BRIEF.md sequence run verbatim once (no retry): main 26.1 s, d128 24.5 s wall, 3 workers, 1 thread each, host fern02. Everything below is copied from summary.md of that OUT (no re-computation).

```
STATUS supported: G1, G2 and G3 hold for kry8
G1 12/12 [10, 100, 1000] | G2 8/12 [10, 100] | G3 6/6 qualifying pairs, all decreasing | exact 12/12 | lr8 8/12 | kry4 8/12 | kry8 vs Lanczos-matched 8/12
```

**Status (primary kry8): supported** — G1, G2 and G3 hold for kry8

- G1: 12/12 gate cells, kappas [10, 100, 1000], meets=True
- G2: 8/12 gate cells, kappas [10, 100], meets=True
- G1_exact: 12/12 gate cells, kappas [10, 100, 1000], meets=True
- G3: qualifying pairs ['k10|0', 'k10|pi/4', 'k100|0', 'k100|pi/4', 'k1000|0', 'k1000|pi/4'], decreasing ['k10|0', 'k10|pi/4', 'k100|0', 'k100|pi/4', 'k1000|0', 'k1000|pi/4'], meets=True
- challenged (a) = False, challenged (b) = False; G1 cells where a matched placement is at least as good as kry8: []

## Gate cells (sigma = 0.01, w in {8, 32}): median E ratio [wins of 5]

| cell | kry8/base | kry8/xsync_kry8 | kry8/xramp_kry8 | exact/base | kry4/base | kry1/base | lr8/base | kry8/lr8 |
|---|---|---|---|---|---|---|---|---|
| k10, 0, w8, s0.01 | 0.079 [5] | 0.154 [5] | 0.340 [5] | 0.003 [5] | 0.111 [5] | 0.539 [5] | 0.444 [5] | 0.175 [5] |
| k10, 0, w32, s0.01 | 0.091 [5] | 0.124 [5] | 0.232 [5] | 0.006 [5] | 0.130 [5] | 0.575 [5] | 0.472 [5] | 0.179 [5] |
| k10, pi/4, w8, s0.01 | 0.076 [5] | 0.136 [5] | 0.326 [5] | 0.006 [5] | 0.096 [5] | 0.478 [5] | 0.356 [5] | 0.210 [5] |
| k10, pi/4, w32, s0.01 | 0.089 [5] | 0.110 [5] | 0.218 [5] | 0.007 [5] | 0.113 [5] | 0.509 [5] | 0.404 [5] | 0.209 [5] |
| k100, 0, w8, s0.01 | 0.558 [5] | 0.745 [5] | 0.870 [5] | 0.003 [5] | 0.705 [5] | 0.915 [5] | 0.818 [5] | 0.563 [5] |
| k100, 0, w32, s0.01 | 0.596 [5] | 0.731 [5] | 0.862 [5] | 0.001 [5] | 0.746 [5] | 0.927 [5] | 0.847 [4] | 0.575 [5] |
| k100, pi/4, w8, s0.01 | 0.431 [5] | 0.615 [5] | 0.792 [5] | 0.010 [5] | 0.595 [5] | 0.875 [5] | 0.765 [5] | 0.563 [5] |
| k100, pi/4, w32, s0.01 | 0.464 [5] | 0.589 [5] | 0.754 [5] | 0.001 [5] | 0.643 [5] | 0.905 [5] | 0.809 [4] | 0.558 [5] |
| k1000, 0, w8, s0.01 | 0.885 [5] | 0.940 [5] | 0.969 [5] | 0.123 [5] | 0.927 [5] | 0.984 [5] | 1.103 [2] | 0.756 [3] |
| k1000, 0, w32, s0.01 | 0.898 [5] | 0.940 [5] | 0.972 [5] | 0.026 [5] | 0.938 [5] | 0.987 [5] | 1.120 [2] | 0.754 [3] |
| k1000, pi/4, w8, s0.01 | 0.841 [5] | 0.905 [5] | 0.942 [5] | 0.066 [5] | 0.901 [5] | 0.978 [5] | 0.866 [3] | 0.822 [3] |
| k1000, pi/4, w32, s0.01 | 0.852 [5] | 0.901 [5] | 0.943 [5] | 0.010 [5] | 0.911 [5] | 0.984 [5] | 0.867 [3] | 0.825 [3] |

## G3: kry8 benefit by width (sigma = 0.01); A = absolute (decides), B = relative (reported)

| (kappa, phi) | A w=8 | A w=32 | A w=128 | B w=8 | B w=32 | B w=128 | qualifies | decreasing |
|---|---|---|---|---|---|---|---|---|
| k10, 0 | 0.921 | 0.41 | 0.123 | 0.921 | 0.909 | 0.892 | True | True |
| k10, pi/4 | 0.924 | 0.393 | 0.122 | 0.924 | 0.911 | 0.907 | True | True |
| k100, 0 | 0.442 | 0.339 | 0.217 | 0.442 | 0.404 | 0.371 | True | True |
| k100, pi/4 | 0.569 | 0.419 | 0.234 | 0.569 | 0.536 | 0.518 | True | True |
| k1000, 0 | 0.115 | 0.0977 | 0.0803 | 0.115 | 0.102 | 0.0927 | True | True |
| k1000, pi/4 | 0.159 | 0.142 | 0.108 | 0.159 | 0.148 | 0.128 | True | True |

## Secondary (never set the status)

### Better-than counts in the {8, 32}-width cells per sigma

| sigma | exact | kry8 | kry4 | kry1 | lr8 | kry8_vs_matched | kry8_vs_xsync_kry8 | kry8_vs_xramp_kry8 | kry8_vs_matched_lz | kry8_vs_xall_kry8 | kry4_vs_matched | lr8_vs_matched | kry8_vs_lr8 | kry8_vs_kry4 | kry8_vs_kry1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 12/12 [10, 100, 1000] | 12/12 [10, 100, 1000] | 9/12 [10, 100, 1000] | 5/12 [10, 100] | 5/12 [10, 100] | 8/12 [10, 100] | 8/12 [10, 100] | 8/12 [10, 100] | 8/12 [10, 100] | 0/12 [] | 8/12 [10, 100] | 4/12 [10] | 11/12 [10, 100, 1000] | 8/12 [10, 100] | 11/12 [10, 100, 1000] |
| 0.01 | 12/12 [10, 100, 1000] | 12/12 [10, 100, 1000] | 8/12 [10, 100] | 5/12 [10, 100] | 8/12 [10, 100] | 8/12 [10, 100] | 8/12 [10, 100] | 8/12 [10, 100] | 8/12 [10, 100] | 0/12 [] | 8/12 [10, 100] | 2/12 [10] | 8/12 [10, 100] | 8/12 [10, 100] | 10/12 [10, 100, 1000] |
| 0.1 | 9/12 [10, 100, 1000] | 11/12 [10, 100, 1000] | 10/12 [10, 100, 1000] | 6/12 [10, 100] | 8/12 [10, 100] | 8/12 [10, 100] | 9/12 [10, 100, 1000] | 8/12 [10, 100] | 8/12 [10, 100] | 0/12 [] | 8/12 [10, 100] | 1/12 [10] | 10/12 [10, 100, 1000] | 4/12 [100] | 10/12 [10, 100, 1000] |

- lr8 (H-0022's primary) on these instances: G1-type 8/12 [10, 100], G2-type 2/12 [10], G3-type decreasing ['k10|0', 'k10|pi/4', 'k100|0', 'k100|pi/4'] of qualifying ['k10|0', 'k10|pi/4', 'k100|0', 'k100|pi/4']

### Absolute benefit A_w by width (sigma = 0.01)

- exact: k10, 0: 0.997/0.449/0.135 dec; k10, pi/4: 0.994/0.425/0.129 dec; k100, 0: 0.997/0.837/0.552 dec; k100, pi/4: 0.99/0.779/0.45 dec; k1000, 0: 0.877/0.942/0.861; k1000, pi/4: 0.934/0.939/0.827
- kry8: k10, 0: 0.921/0.41/0.123 dec; k10, pi/4: 0.924/0.393/0.122 dec; k100, 0: 0.442/0.339/0.217 dec; k100, pi/4: 0.569/0.419/0.234 dec; k1000, 0: 0.115/0.0977/0.0803 dec; k1000, pi/4: 0.159/0.142/0.108 dec
- kry4: k10, 0: 0.889/0.392/0.118 dec; k10, pi/4: 0.904/0.385/0.118 dec; k100, 0: 0.295/0.213/0.131 dec; k100, pi/4: 0.405/0.289/0.157 dec; k1000, 0: 0.0729/0.0592/0.0449 dec; k1000, pi/4: 0.0985/0.0848/0.0614 dec
- kry1: k10, 0: 0.461/0.193/0.0541 dec; k10, pi/4: 0.522/0.219/0.0648 dec; k100, 0: 0.0854/0.0581/0.031 dec; k100, pi/4: 0.125/0.0774/0.0386 dec; k1000, 0: 0.0163/0.0125/0.00838 dec; k1000, pi/4: 0.0219/0.015/0.00923 dec
- lr8: k10, 0: 0.556/0.248/0.0714 dec; k10, pi/4: 0.644/0.252/0.078 dec; k100, 0: 0.182/0.121/0.0347 dec; k100, pi/4: 0.235/0.148/0.0854 dec; k1000, 0: -0.103/-0.115/-0.0874; k1000, pi/4: 0.134/0.129/0.101 dec

### Slow-mode split (sigma = 0.01; d/4 slowest eigenvectors of H_lambda_t; medians over instances)

share = E_slow/E of the arm; slow, fast = E_slow and E - E_slow relative to base; 'unavailable (k/n finite)' when an arm or base run of the cell diverged

| cell | base share / slow / fast | exact share / slow / fast | kry8 share / slow / fast | lr8 share / slow / fast |
|---|---|---|---|---|
| k10, 0, w8, s0.01 | 0.554 / 1 / 1 | 0.463 / 0.0022 / 0.00322 | 0.795 / 0.111 / 0.0337 | 0.812 / 0.565 / 0.234 |
| k10, 0, w32, s0.01 | 0.632 / 1 / 1 | 0.442 / 0.0038 / 0.00951 | 0.828 / 0.113 / 0.0425 | 0.845 / 0.558 / 0.255 |
| k10, pi/4, w8, s0.01 | 0.558 / 1 / 1 | 0.555 / 0.00567 / 0.00569 | 0.742 / 0.104 / 0.0478 | 0.807 / 0.501 / 0.218 |
| k10, pi/4, w32, s0.01 | 0.668 / 1 / 1 | 0.43 / 0.00437 / 0.0116 | 0.77 / 0.0962 / 0.0665 | 0.852 / 0.534 / 0.232 |
| k100, 0, w8, s0.01 | 0.713 / 1 / 1 | 0.925 / 0.00432 / 0.00101 | 0.88 / 0.658 / 0.197 | 0.823 / 0.972 / 0.613 |
| k100, 0, w32, s0.01 | 0.778 / 1 / 1 | 0.774 / 0.00101 / 0.00124 | 0.901 / 0.659 / 0.224 | 0.857 / 0.98 / 0.665 |
| k100, pi/4, w8, s0.01 | 0.769 / 1 / 1 | 0.546 / 0.00757 / 0.00924 | 0.896 / 0.514 / 0.203 | 0.868 / 0.783 / 0.577 |
| k100, pi/4, w32, s0.01 | 0.826 / 1 / 1 | 0.696 / 0.000987 / 0.0029 | 0.92 / 0.516 / 0.214 | 0.899 / 0.8 / 0.607 |
| k1000, 0, w8, s0.01 | 0.784 / 1 / 1 | 0.997 / 0.157 / 0.00498 | 0.844 / 0.943 / 0.601 | 0.851 / 1.26 / 0.818 |
| k1000, 0, w32, s0.01 | 0.803 / 1 / 1 | 0.994 / 0.0285 / 0.00107 | 0.852 / 0.943 / 0.636 | 0.866 / 1.26 / 0.817 |
| k1000, pi/4, w8, s0.01 | 0.868 / 1 / 1 | 0.981 / 0.0734 / 0.0072 | 0.951 / 0.899 / 0.46 | 0.898 / 0.859 / 0.822 |
| k1000, pi/4, w32, s0.01 | 0.898 / 1 / 1 | 0.986 / 0.0103 / 0.00122 | 0.957 / 0.899 / 0.464 | 0.911 / 0.86 / 0.949 |

### Fast switch + control vs the 4x slower base switch (median E ratio, sigma = 0.01)

| cell | base | exact | kry8 | kry4 | lr8 |
|---|---|---|---|---|---|
| k10, 0, w8, s0.01 | 2.22 | 0.00564 | 0.175 | 0.247 | 0.943 |
| k10, 0, w32, s0.01 | 3.26 | 0.018 | 0.297 | 0.425 | 1.53 |
| k10, pi/4, w8, s0.01 | 2.34 | 0.0129 | 0.181 | 0.231 | 0.852 |
| k10, pi/4, w32, s0.01 | 3.29 | 0.0223 | 0.296 | 0.377 | 1.33 |
| k100, 0, w8, s0.01 | 1.19 | 0.00387 | 0.666 | 0.842 | 1 |
| k100, 0, w32, s0.01 | 1.52 | 0.00158 | 0.894 | 1.12 | 1.5 |
| k100, pi/4, w8, s0.01 | 1.28 | 0.0134 | 0.551 | 0.757 | 0.979 |
| k100, pi/4, w32, s0.01 | 1.73 | 0.00244 | 0.803 | 1.08 | 1.43 |
| k1000, 0, w8, s0.01 | 1.04 | 0.128 | 0.92 | 0.964 | 1.16 |
| k1000, 0, w32, s0.01 | 1.11 | 0.0285 | 0.992 | 1.04 | 1.29 |
| k1000, pi/4, w8, s0.01 | 1.05 | 0.0699 | 0.878 | 0.941 | 0.916 |
| k1000, pi/4, w32, s0.01 | 1.14 | 0.0106 | 0.966 | 1.03 | 1.06 |

### d = 128 (sigma = 0.01; reported only)

- exact: 12/12 gate cells, kappas [10, 100, 1000]
- kry8: 12/12 gate cells, kappas [10, 100, 1000]
- kry4: 8/12 gate cells, kappas [10, 100]
- kry1: 5/12 gate cells, kappas [10, 100]
- lr8: 5/12 gate cells, kappas [10, 100]
- kry8_vs_matched: 8/12 gate cells, kappas [10, 100]
- kry8_vs_xsync_kry8: 8/12 gate cells, kappas [10, 100]
- kry8_vs_xramp_kry8: 8/12 gate cells, kappas [10, 100]
- kry8_vs_matched_lz: 8/12 gate cells, kappas [10, 100]
- kry8_vs_xall_kry8: 2/12 gate cells, kappas [10]
- lr8_vs_matched: 0/12 gate cells, kappas []
- kry8 absolute benefit A by width: k10, 0: 0.929/0.404/0.118; k10, pi/4: 0.913/0.383/0.116; k100, 0: 0.485/0.374/0.209; k100, pi/4: 0.533/0.413/0.22; k1000, 0: 0.129/0.115/0.0894; k1000, pi/4: 0.155/0.139/0.107

### Low-rank diagnostics (main, sigma = 0.01, gate cells, median over instances)

| cell | arm | r_eff min-max | calls_used | calls_all | align | resid | max_ratio | disabled |
|---|---|---|---|---|---|---|---|---|
| k10, 0, w8 | exact | 0-0 | 0 | 0 | 1 | 0.00542 | 69.7 |  |
| k10, 0, w8 | kry8 | 8-8 | 30 | 480 | 0.823 | 0.2 | 31 |  |
| k10, 0, w8 | kry4 | 4-4 | 14 | 224 | 0.81 | 0.224 | 30.7 |  |
| k10, 0, w8 | kry1 | 1-1 | 2 | 32 | 0.545 | 0.565 | 22.4 |  |
| k10, 0, w8 | lr8 | 8-8 | 16 | 220 | 0.6 | 0.522 | 25.1 | rank0 |
| k10, 0, w32 | exact | 0-0 | 0 | 0 | 1 | 0.00248 | 19.3 |  |
| k10, 0, w32 | kry8 | 8-8 | 30 | 480 | 0.823 | 0.2 | 12.2 |  |
| k10, 0, w32 | kry4 | 4-4 | 14 | 224 | 0.81 | 0.224 | 12.1 |  |
| k10, 0, w32 | kry1 | 1-1 | 2 | 32 | 0.545 | 0.565 | 7.06 |  |
| k10, 0, w32 | lr8 | 8-8 | 16 | 220 | 0.6 | 0.522 | 8.7 | rank0 |
| k10, pi/4, w8 | exact | 0-0 | 0 | 0 | 1 | 0.0429 | 61.2 |  |
| k10, pi/4, w8 | kry8 | 8-8 | 30 | 480 | 0.863 | 0.214 | 35.3 |  |
| k10, pi/4, w8 | kry4 | 4-4 | 14 | 224 | 0.849 | 0.233 | 34.6 |  |
| k10, pi/4, w8 | kry1 | 1-1 | 2 | 32 | 0.591 | 0.524 | 24.8 |  |
| k10, pi/4, w8 | lr8 | 8-8 | 16 | 220 | 0.644 | 0.489 | 28.2 | rank0 |
| k10, pi/4, w32 | exact | 0-0 | 0 | 0 | 1 | 0.0111 | 21.6 |  |
| k10, pi/4, w32 | kry8 | 8-8 | 30 | 480 | 0.863 | 0.212 | 13 |  |
| k10, pi/4, w32 | kry4 | 4-4 | 14 | 224 | 0.849 | 0.23 | 12.2 |  |
| k10, pi/4, w32 | kry1 | 1-1 | 2 | 32 | 0.585 | 0.528 | 7.37 |  |
| k10, pi/4, w32 | lr8 | 8-8 | 16 | 220 | 0.639 | 0.491 | 8.54 | rank0 |
| k100, 0, w8 | exact | 0-0 | 0 | 0 | 0.998 | 0.027 | 100 |  |
| k100, 0, w8 | kry8 | 8-8 | 30 | 480 | 0.602 | 0.47 | 36.6 |  |
| k100, 0, w8 | kry4 | 4-4 | 14 | 224 | 0.518 | 0.56 | 33.5 |  |
| k100, 0, w8 | kry1 | 1-1 | 2 | 32 | 0.262 | 0.796 | 23.8 |  |
| k100, 0, w8 | lr8 | 8-8 | 16 | 220 | 0.392 | 0.723 | 31.1 | rank0 |
| k100, 0, w32 | exact | 0-0 | 0 | 0 | 1 | 0.0126 | 28 |  |
| k100, 0, w32 | kry8 | 8-8 | 30 | 480 | 0.602 | 0.469 | 15.7 |  |
| k100, 0, w32 | kry4 | 4-4 | 14 | 224 | 0.518 | 0.56 | 14.7 |  |
| k100, 0, w32 | kry1 | 1-1 | 2 | 32 | 0.262 | 0.797 | 6.74 |  |
| k100, 0, w32 | lr8 | 8-8 | 16 | 220 | 0.392 | 0.722 | 9.4 | rank0 |
| k100, pi/4, w8 | exact | 0-0 | 0 | 0 | 0.997 | 0.0824 | 111 |  |
| k100, pi/4, w8 | kry8 | 8-8 | 30 | 480 | 0.692 | 0.43 | 53.2 |  |
| k100, pi/4, w8 | kry4 | 4-4 | 14 | 224 | 0.625 | 0.511 | 49.7 |  |
| k100, pi/4, w8 | kry1 | 1-1 | 2 | 32 | 0.266 | 0.809 | 26.2 |  |
| k100, pi/4, w8 | lr8 | 8-8 | 16 | 220 | 0.39 | 0.733 | 34.9 | rank0 |
| k100, pi/4, w32 | exact | 0-0 | 0 | 0 | 1 | 0.0216 | 39.7 |  |
| k100, pi/4, w32 | kry8 | 8-8 | 30 | 480 | 0.692 | 0.429 | 18.6 |  |
| k100, pi/4, w32 | kry4 | 4-4 | 14 | 224 | 0.622 | 0.513 | 16.3 |  |
| k100, pi/4, w32 | kry1 | 1-1 | 2 | 32 | 0.263 | 0.812 | 7.02 |  |
| k100, pi/4, w32 | lr8 | 8-8 | 16 | 220 | 0.388 | 0.733 | 9.42 | rank0 |
| k1000, 0, w8 | exact | 0-0 | 0 | 0 | 0.986 | 0.178 | 170 |  |
| k1000, 0, w8 | kry8 | 8-8 | 30 | 480 | 0.405 | 0.677 | 36.2 |  |
| k1000, 0, w8 | kry4 | 4-4 | 14 | 224 | 0.342 | 0.735 | 33.3 |  |
| k1000, 0, w8 | kry1 | 1-1 | 2 | 32 | 0.147 | 0.892 | 22.7 |  |
| k1000, 0, w8 | lr8 | 8-8 | 16 | 220 | 0.235 | 0.853 | 36.1 | rank0 |
| k1000, 0, w32 | exact | 0-0 | 0 | 0 | 1.01 | 0.0775 | 50.5 |  |
| k1000, 0, w32 | kry8 | 8-8 | 30 | 480 | 0.404 | 0.678 | 16.5 |  |
| k1000, 0, w32 | kry4 | 4-4 | 14 | 224 | 0.342 | 0.735 | 15.6 |  |
| k1000, 0, w32 | kry1 | 1-1 | 2 | 32 | 0.147 | 0.892 | 5.87 |  |
| k1000, 0, w32 | lr8 | 8-8 | 16 | 220 | 0.235 | 0.854 | 11.3 | rank0 |
| k1000, pi/4, w8 | exact | 0-0 | 0 | 0 | 0.997 | 0.139 | 134 |  |
| k1000, pi/4, w8 | kry8 | 8-8 | 30 | 480 | 0.418 | 0.675 | 45.6 |  |
| k1000, pi/4, w8 | kry4 | 4-4 | 14 | 224 | 0.351 | 0.735 | 41 |  |
| k1000, pi/4, w8 | kry1 | 1-1 | 2 | 32 | 0.164 | 0.885 | 19.6 |  |
| k1000, pi/4, w8 | lr8 | 8-8 | 16 | 220 | 0.199 | 0.863 | 32.1 | rank0 |
| k1000, pi/4, w32 | exact | 0-0 | 0 | 0 | 1 | 0.0454 | 52.3 |  |
| k1000, pi/4, w32 | kry8 | 8-8 | 30 | 480 | 0.417 | 0.675 | 19.6 |  |
| k1000, pi/4, w32 | kry4 | 4-4 | 14 | 224 | 0.349 | 0.736 | 17.5 |  |
| k1000, pi/4, w32 | kry1 | 1-1 | 2 | 32 | 0.164 | 0.885 | 5.6 |  |
| k1000, pi/4, w32 | lr8 | 8-8 | 16 | 220 | 0.197 | 0.864 | 9.52 | rank0 |

## Interpretation limits

- `exact` is an uncosted oracle (H^-1 h every step); it serves only as the branch (a) reference and is not a competitor.
- lr8, kry4, kry1, the Lanczos-count and all-calls matched arms and the slow-mode split are secondary and never set the status. kry8 beats xall_kry8 (kry8's products of every refresh, calls_all, spread over the ramp) in 0/12 gate cells at every sigma (2/12 [10] at d = 128), i.e. kry8 does not win against that arm; it is a secondary comparison, not part of G2.
- Only the GD base was run; Adam is a later step.
- Synthetic quadratics, pure numpy float64 on CPU; five fresh instances (5-9) per cell.
- The status line is the pre-registered rule's output on these instances. Observations that sit near the rule's margins: G2 holds in exactly the minimum 8/12 gate cells and only for kappa 10 and 100 (kappa 1000 cells are better than base in 12/12 but not by the paired criterion against the matched placements); lr8 on these instances gets 8/12 on G1 but only 2/12 on the G2-type test, and lr8's absolute benefit A is negative at k1000, phi 0 (-0.103/-0.115/-0.0874 for w 8/32/128).

## Process notes (record-keeping, not results)

- RUN-0325/ATT-0325-1: my first registration used `--seed 5-9`, which rl flagged as a deviation (not a manifest seed). It was never started and is cancelled. RUN-0326 (main) and RUN-0327 (d128) are the evidence runs: one run per set as dispatched; the registered seed is 5 (the first manifest seed) and each run covers instances 5-9 (stated in the result metrics). RES-0119/0120 were imported without `split` (unverified, not evidence); RES-0121/0122 are the same files imported with split and are the ones in EV-0011.
- Evidence level chosen: screening (the design names none).
- ATT-0300-1 (RUN-0300) is the earlier dev dry run on instances 900-904, a trial, never evidence.
- research/work/T-0032/e13/: summary.json, summary.md, per_cell.csv.gz, runs_main.csv.gz, runs_d128.csv.gz, OUT.txt.

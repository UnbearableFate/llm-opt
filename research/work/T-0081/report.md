# T-0081 · Discrete harmonic grid

The single sealed attempt completed all 126 cells. The aligned slope predictions met the numerical tolerance in **12/12** comparisons with the early probes and **4/12** at cadence 64 alone. Both cadences yielded **0/12** eligible aligned comparisons. The finite thermometer contrasts were negative in both spectra, so both missed the required positive difference.

ATT-0448-1 / RES-0425 ran the deterministic `harmonic_grid` arm, seed 0, at `4e05ac5b8a0e0ac6519bc2a184cc3a25ac2b5027` on AMD EPYC 9354P logical CPU 0 with one thread. GNU time recorded 41.20 s wall, 39.87 s user CPU and 0.30 s system CPU (0.01115833 core-hours, U-0065), with 155,840 KiB peak RSS and exit status 0. The attempt used zero GPUs, training tokens and trials.

The raw files, full summary, lock, resolved manifest, interpreter provenance and usage log are retained in `/home/yu/workspace/llm-opt-runs/T-0081-harmonic-grid-seed0.ZOKVWdZF`. SHA-256 verification is recorded in `/home/yu/workspace/llm-opt-runs/T-0081-harmonic-grid-seed0.ZOKVWdZF/SHA256SUMS`. The complete machine-readable summary is `/home/yu/workspace/llm-opt-runs/T-0081-harmonic-grid-seed0.ZOKVWdZF/cells/summary.json`. Readback verified the expected inputs and independently recomputed all 42 observed slopes from the raw endpoints.

## Fitted integral times and slope eligibility

The primary cadence adds steps 1–63 to the original 64-step probes. Each calibration uses its own three-exponential fits. Eligibility requires solver convergence and a fitted/exact stationary integral time ratio in [0.90, 1.10] on all three legs. The quarter leg starts from the end of the half leg, so its comparison to a stationary response also captures initialization error. Ratios below use full floating-point precision. **Bold** marks a failed leg.

| Spectrum | κ | Probes | γ̂ | Small ratio | Half ratio | Quarter ratio | Eligible |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single | — | Early + 64 | 0.75770680 | **1.3767101854297674** | 1.0000000040415336 | 1.0000000019814579 | no |
| single | — | 64 only | -4.65651363 | **1244.7188900123858** | 1.0248341785468686 | 1.0000000000000084 | no |
| log_uniform | 0 | Early + 64 | 0.97289928 | **0.0486676715126769** | **0.05734171782746269** | **0.04674766170375171** | no |
| log_uniform | 0 | 64 only | 0.78821095 | **0.07645133359444241** | **0.08232663968151374** | **0.059216624835220916** | no |
| log_uniform | 0.5 | Early + 64 | 1.15505147 | **0.11828842120801383** | **0.12697885104319512** | **0.12757835346657806** | no |
| log_uniform | 0.5 | 64 only | 0.88223598 | **0.21676678073415365** | **0.20789443039009972** | **0.17053986771108012** | no |
| log_uniform | 1 | Early + 64 | 1.20547173 | **0.47222290338202966** | **0.4818474399381652** | **0.5165650513658826** | no |
| log_uniform | 1 | 64 only | 0.64399369 | **1.3359751558142985** | 1.038213540633261 | **0.7598102250011212** | no |
| inverse_sqrt | 0 | Early + 64 | 1.15215280 | **0.1222719001098458** | **0.13148367044345502** | **0.13170687752776278** | no |
| inverse_sqrt | 0 | 64 only | 0.88176049 | **0.22310463326546892** | **0.2141328359455009** | **0.175752521696623** | no |
| inverse_sqrt | 0.5 | Early + 64 | 1.20372984 | **0.4735483051314773** | **0.4876122888279605** | **0.5187776092847006** | no |
| inverse_sqrt | 0.5 | 64 only | 0.64637402 | **1.3277923990206517** | 1.0340250371782858 | **0.7590881583362425** | no |
| inverse_sqrt | 1 | Early + 64 | 1.12561548 | 0.9012134781362151 | **0.8908499645408047** | 0.9056677548802917 | no |
| inverse_sqrt | 1 | 64 only | 0.62701187 | **3.0664860697811207** | **0.35972555173060966** | **1.373649439466176** | no |

Fit residuals follow the small / half / quarter order. The trace RMSE is normalized by the observed peak loss change. The log-time residuals are from the regression used to estimate γ̂.

| Spectrum | κ | Probes | Trace RMSE / peak | Log-time residuals | Solver status |
| --- | --- | --- | --- | --- | --- |
| single | — | Early + 64 | 8.37e-11 / 9.53e-11 / 1.37e-10 | +0.073974 / -0.124134 / +0.050160 | 1 / 1 / 1 |
| single | — | 64 only | 2.13e-08 / 2.13e-10 / 1.25e-16 | +1.656357 / -2.779486 / +1.123129 | 1 / 1 / 1 |
| log_uniform | 0 | Early + 64 | 0.00525 / 0.00539 / 0.00546 | -0.069486 / +0.116602 / -0.047116 | 2 / 2 / 2 |
| log_uniform | 0 | 64 only | 0.000449 / 0.000999 / 0.00182 | -0.068302 / +0.114616 / -0.046314 | 1 / 2 / 2 |
| log_uniform | 0.5 | Early + 64 | 0.0032 / 0.00363 / 0.00306 | -0.011270 / +0.018912 / -0.007642 | 2 / 2 / 2 |
| log_uniform | 0.5 | 64 only | 0.000132 / 0.000328 / 0.000723 | -0.017072 / +0.028648 / -0.011576 | 1 / 1 / 2 |
| log_uniform | 1 | Early + 64 | 0.000898 / 0.000973 / 0.000942 | +0.010959 / -0.018390 / +0.007431 | 2 / 2 / 2 |
| log_uniform | 1 | 64 only | 1.94e-05 / 5.21e-05 / 0.000142 | +0.014111 / -0.023679 / +0.009568 | 1 / 1 / 1 |
| inverse_sqrt | 0 | Early + 64 | 0.00318 / 0.00363 / 0.00305 | -0.012228 / +0.020519 / -0.008291 | 2 / 2 / 2 |
| inverse_sqrt | 0 | 64 only | 0.000133 / 0.000331 / 0.000728 | -0.017233 / +0.028919 / -0.011686 | 1 / 1 / 2 |
| inverse_sqrt | 0.5 | Early + 64 | 0.000899 / 0.000974 / 0.000947 | +0.007548 / -0.012667 / +0.005118 | 2 / 2 / 2 |
| inverse_sqrt | 0.5 | 64 only | 1.98e-05 / 5.3e-05 / 0.000144 | +0.014033 / -0.023548 / +0.009515 | 1 / 1 / 1 |
| inverse_sqrt | 1 | Early + 64 | 0.000351 / 0.000242 / 0.000235 | +0.005215 / -0.008752 / +0.003536 | 1 / 1 / 1 |
| inverse_sqrt | 1 | 64 only | 2.38e-06 / 1.55e-05 / 2.19e-05 | +0.713574 / -1.197428 / +0.483854 | 1 / 1 / 1 |

The solver flagged no time constants at a parameter bound.

All 42 calibration solves converged. The primary aligned `log_uniform` times were 5.001, 8.557 and 20.251 steps against stationary references of 10.590, 17.760 and 39.203. The aligned `inverse_sqrt` primary fit missed the band only on the half leg, at 4.547 versus 5.104 steps. In the scalar small leg, components with small weights and very long times inflated the integral from the exact 12.248 steps to 16.862 with early probes and 15,245.689 at cadence 64 alone. The latter gave γ̂ = −4.657 and a nonpositive prediction denominator at all three powers.

## Six-point cooling slopes

The observed total and late-replica slopes are shared by both cadences because they use the same six cooling endpoints. Each comparison gives signed error, observed slope minus independently fitted β̂. **Agree** means |error| ≤ 0.05. **Pass** additionally requires eligible fitted times for that cadence.

| Spectrum | κ | p | Total slope | Replica slope | Early + 64 β̂ / eligible | Total Δ / agree / pass | Replica Δ / agree / pass | 64 only β̂ / eligible | Total Δ / agree / pass | Replica Δ / agree / pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| inverse_sqrt | 0 | 0.5 | 0.296603 | 0.257092 | 0.317244 / no | -0.020640 / yes / no | -0.060152 / no / no | 0.34701 / no | -0.050407 / no / no | -0.089919 / no / no |
| inverse_sqrt | 0 | 1 | 0.395856 | 0.345894 | 0.464651 / no | -0.068795 / no / no | -0.118757 / no / no | 0.531417 / no | -0.135561 / no / no | -0.185523 / no / no |
| inverse_sqrt | 0 | 2 | 0.455081 | 0.402524 | 0.605271 / no | -0.150190 / no / no | -0.202747 / no / no | 0.723714 / no | -0.268633 / no / no | -0.321191 / no / no |
| inverse_sqrt | 0.5 | 0.5 | 0.334878 | 0.328676 | 0.312136 / no | +0.022742 / yes / no | +0.016540 / yes / no | 0.377876 / no | -0.042998 / yes / no | -0.049199 / yes / no |
| inverse_sqrt | 0.5 | 1 | 0.490214 | 0.477464 | 0.453776 / no | +0.036438 / yes / no | +0.023688 / yes / no | 0.607395 / no | -0.117181 / no / no | -0.129931 / no / no |
| inverse_sqrt | 0.5 | 2 | 0.631418 | 0.609163 | 0.586948 / no | +0.044470 / yes / no | +0.022215 / yes / no | 0.872316 / no | -0.240898 / no / no | -0.263153 / no / no |
| inverse_sqrt | 1 | 0.5 | 0.338953 | 0.338215 | 0.319937 / no | +0.019016 / yes / no | +0.018278 / yes / no | 0.380661 / no | -0.041707 / yes / no | -0.042446 / yes / no |
| inverse_sqrt | 1 | 1 | 0.501655 | 0.499605 | 0.470452 / no | +0.031203 / yes / no | +0.029153 / yes / no | 0.614624 / no | -0.112969 / no / no | -0.115018 / no / no |
| inverse_sqrt | 1 | 2 | 0.664302 | 0.658976 | 0.615152 / no | +0.049150 / yes / no | +0.043825 / yes / no | 0.887302 / no | -0.223000 / no / no | -0.228326 / no / no |
| log_uniform | 0 | 0.5 | 0.150290 | -0.026156 | 0.336372 / no | -0.186082 / no / no | -0.362528 / no / no | 0.358653 / no | -0.208363 / no / no | -0.384809 / no / no |
| log_uniform | 0 | 1 | 0.174725 | -0.010713 | 0.506868 / no | -0.332143 / no / no | -0.517581 / no / no | 0.559218 / no | -0.384493 / no / no | -0.569931 / no / no |
| log_uniform | 0 | 2 | 0.180098 | -0.004453 | 0.678933 / no | -0.498835 / no / no | -0.683386 / no / no | 0.77627 / no | -0.596173 / no / no | -0.780723 / no / no |
| log_uniform | 0.5 | 0.5 | 0.296695 | 0.257402 | 0.316952 / no | -0.020257 / yes / no | -0.059551 / no / no | 0.346953 / no | -0.050258 / no / no | -0.089551 / no / no |
| log_uniform | 0.5 | 1 | 0.395937 | 0.346255 | 0.464026 / no | -0.068089 / no / no | -0.117771 / no / no | 0.531283 / no | -0.135346 / no / no | -0.185028 / no / no |
| log_uniform | 0.5 | 2 | 0.455137 | 0.402909 | 0.604211 / no | -0.149074 / no / no | -0.201301 / no / no | 0.723465 / no | -0.268328 / no / no | -0.320556 / no / no |
| log_uniform | 1 | 0.5 | 0.334952 | 0.328809 | 0.311967 / no | +0.022986 / yes / no | +0.016842 / yes / no | 0.378216 / no | -0.043264 / yes / no | -0.049407 / yes / no |
| log_uniform | 1 | 1 | 0.490313 | 0.477656 | 0.453418 / no | +0.036895 / yes / no | +0.024238 / yes / no | 0.608275 / no | -0.117962 / no / no | -0.130619 / no / no |
| log_uniform | 1 | 2 | 0.631614 | 0.609489 | 0.586348 / no | +0.045266 / yes / no | +0.023141 / yes / no | 0.874131 / no | -0.242517 / no / no | -0.264642 / no / no |
| single | — | 0.5 | 0.335077 | 0.335077 | 0.36262 / no | -0.027543 / yes / no | -0.027543 / yes / no | undefined / no | — / undefined / no | — / undefined / no |
| single | — | 1 | 0.501250 | 0.501248 | 0.568923 / no | -0.067673 / no / no | -0.067676 / no / no | undefined / no | — / undefined / no | — / undefined / no |
| single | — | 2 | 0.667860 | 0.667668 | 0.795098 / no | -0.127238 / no / no | -0.127430 / no / no | undefined / no | — / undefined / no | — / undefined / no |

| Aligned comparisons | Slope | Agree | Eligible | Pass |
| --- | --- | --- | --- | --- |
| Early + 64 | total | 6/6 | 0/6 | 0/6 |
| Early + 64 | replica | 6/6 | 0/6 | 0/6 |
| 64 only | total | 2/6 | 0/6 | 0/6 |
| 64 only | replica | 2/6 | 0/6 | 0/6 |

These comparisons change numerical agreement from the primary probes to cadence 64 alone. The all-aligned continuation gate fails at both cadences.

| Spectrum | κ | p | Slope | Agreement | Pass |
| --- | --- | --- | --- | --- | --- |
| inverse_sqrt | 0 | 0.5 | total | yes → no | no → no |
| inverse_sqrt | 0.5 | 1 | total | yes → no | no → no |
| inverse_sqrt | 0.5 | 1 | replica | yes → no | no → no |
| inverse_sqrt | 0.5 | 2 | total | yes → no | no → no |
| inverse_sqrt | 0.5 | 2 | replica | yes → no | no → no |
| inverse_sqrt | 1 | 1 | total | yes → no | no → no |
| inverse_sqrt | 1 | 1 | replica | yes → no | no → no |
| inverse_sqrt | 1 | 2 | total | yes → no | no → no |
| inverse_sqrt | 1 | 2 | replica | yes → no | no → no |
| log_uniform | 0.5 | 0.5 | total | yes → no | no → no |
| log_uniform | 1 | 1 | total | yes → no | no → no |
| log_uniform | 1 | 1 | replica | yes → no | no → no |
| log_uniform | 1 | 2 | total | yes → no | no → no |
| log_uniform | 1 | 2 | replica | yes → no | no → no |
| single | — | 0.5 | total | yes → undefined | no → no |
| single | — | 0.5 | replica | yes → undefined | no → no |
| single | — | 1 | total | no → undefined | no → no |
| single | — | 1 | replica | no → undefined | no → no |
| single | — | 2 | total | no → undefined | no → no |
| single | — | 2 | replica | no → undefined | no → no |

## Single-mode discrete mechanism and prefactors

| p | Observed total slope | p/(1+p) | Absolute error | ≤ 0.005 | Ratio at D = 8000 |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 0.335077241 | 0.333333333 | 0.001743908 | yes | 1.002567785 |
| 1 | 0.501249899 | 0.500000000 | 0.001249899 | yes | 1.000942532 |
| 2 | 0.667860356 | 0.666666667 | 0.001193689 | yes | 1.000477846 |

All three observed total slopes meet the 0.005 benchmark in N9 §3(a). The obtained prefactor is the forward total loss multiplied by D raised to p/(1+p). The ratio compares the independent finite-step product sum with the continuum endpoint asymptote.

| p | D | Obtained prefactor | Asymptotic prefactor | Finite / asymptotic | Absolute product vs forward loss difference |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 250 | 0.555371 | 0.550569 | 1.008721206 | 0 |
| 0.5 | 500 | 0.554318 | 0.550569 | 1.006809528 | 6.94e-17 |
| 0.5 | 1000 | 0.553501 | 0.550569 | 1.005325318 | 6.94e-17 |
| 0.5 | 2000 | 0.552865 | 0.550569 | 1.004170606 | 0 |
| 0.5 | 4000 | 0.55237 | 0.550569 | 1.003270550 | 9.71e-17 |
| 0.5 | 8000 | 0.551983 | 0.550569 | 1.002567785 | 6.94e-18 |
| 1 | 250 | 0.996173 | 0.990832 | 1.005390102 | 2.78e-17 |
| 1 | 500 | 0.994594 | 0.990832 | 1.003796862 | 1.39e-16 |
| 1 | 1000 | 0.993485 | 0.990832 | 1.002677387 | 0 |
| 1 | 2000 | 0.992704 | 0.990832 | 1.001889509 | 7.63e-17 |
| 1 | 4000 | 0.992154 | 0.990832 | 1.001334243 | 3.47e-18 |
| 1 | 8000 | 0.991766 | 0.990832 | 1.000942532 | 4.68e-17 |
| 2 | 250 | 2.18937 | 2.17898 | 1.004769909 | 1.39e-17 |
| 2 | 500 | 2.18561 | 2.17898 | 1.003045192 | 4.16e-17 |
| 2 | 1000 | 2.18315 | 2.17898 | 1.001915288 | 2.08e-17 |
| 2 | 2000 | 2.1816 | 2.17898 | 1.001205341 | 3.82e-17 |
| 2 | 4000 | 2.18063 | 2.17898 | 1.000758836 | 1.91e-17 |
| 2 | 8000 | 2.18002 | 2.17898 | 1.000477846 | 1.21e-17 |

Across all late and early forks the largest absolute discrepancies were 1.39e-16 for the forward vs product total loss, 1.32e-16 for the forward vs product replica loss, and 5.55e-17 for the midpoint identity.

## Thermometers and replica capture

The finite replica thermometer uses the primary fitted time at η₀ and the first integer step at or after three times that estimate. Its ratio is replica loss divided by the fitted staircase C(η₀)η₀. The infinite-time replica loss is the exact stationary loss at η₀. The last column divides that stationary loss by the exact derivative times η₀. Gaps are absolute deviations of the ratios from 1.

| Spectrum | κ | Steps | Finite ratio | Finite gap | Equilibrium loss still shared | Infinite ratio | Infinite gap | Infinite ratio with exact derivative |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single | — | 40 | 0.963814 | 0.0361859 | 0.0165154 | 0.979999 | 0.0200009 | 0.975 |
| log_uniform | 0 | 700 | 0.861976 | 0.138024 | 0.33385 | 1.29397 | 0.293968 | 0.970432 |
| log_uniform | 0.5 | 66 | 0.851691 | 0.148309 | 0.0947598 | 0.940845 | 0.0591547 | 0.901603 |
| log_uniform | 1 | 12 | 0.828893 | 0.171107 | 0.0697915 | 0.891083 | 0.108917 | 0.861002 |
| inverse_sqrt | 0 | 66 | 0.852179 | 0.147821 | 0.0955205 | 0.942176 | 0.057824 | 0.903128 |
| inverse_sqrt | 0.5 | 12 | 0.829416 | 0.170584 | 0.0708948 | 0.892704 | 0.107296 | 0.863045 |
| inverse_sqrt | 1 | 7 | 0.824332 | 0.175668 | 0.0559822 | 0.873217 | 0.126783 | 0.840252 |

| Spectrum | Finite Δ gap | Infinite Δ gap | Infinite Δ gap with exact derivative |
| --- | --- | --- | --- |
| inverse_sqrt | -0.027846534 | -0.068959042 | -0.062876539 |
| log_uniform | -0.033083248 | +0.185051590 | -0.109429826 |

A cut strictly between 0.147821134 and 0.171106771 separates the pairs with both aligned gaps larger. The observed ordering runs opposite to the sealed discrimination criterion.

At D = 1000, the early fork receives 1000 extra constant-rate steps before cooling. The replica capture fraction is the fresh-noise share of endpoint total loss. The shared fraction measures surviving common initial loss. κ = 0 gives isotropic noise.

| Spectrum | κ | p | Late capture | Late shared | Early capture | Early shared |
| --- | --- | --- | --- | --- | --- | --- |
| single | — | 0.5 | 1.000000 | 0.000000 | 1.000000 | 0.000000 |
| single | — | 1 | 1.000000 | 0.000000 | 1.000000 | 0.000000 |
| single | — | 2 | 1.000000 | 0.000000 | 1.000000 | 0.000000 |
| log_uniform | 0 | 0.5 | 0.416896 | 0.583104 | 0.555681 | 0.444319 |
| log_uniform | 0 | 1 | 0.321351 | 0.678649 | 0.502059 | 0.497941 |
| log_uniform | 0 | 2 | 0.248366 | 0.751634 | 0.478951 | 0.521049 |
| log_uniform | 0.5 | 0.5 | 0.873308 | 0.126692 | 0.926621 | 0.073379 |
| log_uniform | 0.5 | 1 | 0.777618 | 0.222382 | 0.883207 | 0.116793 |
| log_uniform | 0.5 | 2 | 0.670281 | 0.329719 | 0.851413 | 0.148587 |
| log_uniform | 1 | 0.5 | 0.990522 | 0.009478 | 0.996281 | 0.003719 |
| log_uniform | 1 | 1 | 0.974682 | 0.025318 | 0.991720 | 0.008280 |
| log_uniform | 1 | 2 | 0.941296 | 0.058704 | 0.985595 | 0.014405 |
| inverse_sqrt | 0 | 0.5 | 0.873040 | 0.126960 | 0.926529 | 0.073471 |
| inverse_sqrt | 0 | 1 | 0.777390 | 0.222610 | 0.883191 | 0.116809 |
| inverse_sqrt | 0 | 2 | 0.670121 | 0.329879 | 0.851480 | 0.148520 |
| inverse_sqrt | 0.5 | 0.5 | 0.990433 | 0.009567 | 0.996245 | 0.003755 |
| inverse_sqrt | 0.5 | 1 | 0.974502 | 0.025498 | 0.991659 | 0.008341 |
| inverse_sqrt | 0.5 | 2 | 0.940993 | 0.059007 | 0.985517 | 0.014483 |
| inverse_sqrt | 1 | 0.5 | 0.999424 | 0.000576 | 0.999855 | 0.000145 |
| inverse_sqrt | 1 | 1 | 0.998015 | 0.001985 | 0.999619 | 0.000381 |
| inverse_sqrt | 1 | 2 | 0.993544 | 0.006456 | 0.999194 | 0.000806 |

At D = 1000, the aligned late replicas capture 94.1–99.9% of total loss and capture more with the early fork. In the isotropic settings, the late shared fraction is 58.3–75.2% for `log_uniform` and 12.7–33.0% for `inverse_sqrt`, so shared loss dominates only the former. The corresponding total slope for `log_uniform` varies from 0.150 to 0.180, while the late-replica slopes are slightly negative.

These deterministic measurements cover N9 §3(a,b). The same settings were partly inspected during development, so the completed arm measures finite-grid reproducibility without a sampling confidence interval. Applicability to Adam, adaptive curvature, schedule shape and the 11M protocol remains untested.

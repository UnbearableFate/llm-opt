# T-0084 · CPU perturbations and finite cooling shapes

The sole E-0033@1 attempt completed all eight cases. The fixed low-curvature and moving scalar sharpness controls each passed all six primary slope comparisons. Both aligned river spectra recovered the progress term to numerical precision, while neither passed the three-leg integral audit. Adam favored η/√B over η/B and passed all six paired slope-difference comparisons at the prespecified setting.

Both NS and predicted p* attained at least half of the D2Z-to-reference gain in the same 11 of 20 shape cells. Each rule failed in eight cells and remained unresolved in one. The unresolved cell was inverse_sqrt at D=1000 and ρ=0.05, where the reference projected gradient exceeded 2×10⁻⁶. The attainable reference gave the lowest feasible J in all 20 cells, including that cell. Among tested comparators, SC won eight cells, the matched-area control six, cosine three, predicted p* two and the frozen power baseline one.

The shape result is empirical on this finite quadratic grid. All 20 shape integral audits were unresolved. Seven of the 11 passing cells had infeasible matched-area controls, leaving attribution beyond integrated LR unresolved there. In the other four passing cells, the feasible matched-area control reproduced the NS gain. The run applies to synthetic conditions and the attainable 32-knot reference. EV-0036 continues to govern the 11M progression gate.

## Attempt and retention

ATT-0450-1 / RES-0427 ran `cpu_extensions`, seed 20261203, at commit `58496f57abfd7d37efe4c71f440e63d7c3630baf`. The one thread was pinned to logical CPU 7 on fern02. GNU time recorded 99.66 s wall, 90.95 s user CPU, 6.92 s system CPU, 131,112 KiB peak RSS and exit status 0. Usage U-0067 records 0.02718611 CPU core-hours. The attempt used zero GPUs, GPU-hours, training tokens and trials.

The eight raw files, summary, resolved inputs, provenance, lock, process logs, status and checksums are retained at `/home/yu/workspace/llm-opt-runs/T-0084-ATT-0450-1`. All 17 SHA-256 entries verified. The imported result records those files and the checksum list. The launcher uses one process-group timeout for all eight sequential cases.

RV-0109 found that GNU time may undercount CPU and peak RSS when the timeout process dies with its descendants. A post-run engineering fix marks those meters unavailable on SIGKILL and records the conservative one-core bound. Synthetic checks exercised group termination and partial-output retention. The formal run finished before the cap, so its metering came from the normal reaping path.

## River drift

Both spectra have 32 aligned modes and a declared progress coefficient of 0.0001 per unit applied LR. We recover the coefficient from the progress score versus the actual LR-area deficit. The cooling progress check uses the recorded progress channel. The replica-derived progress estimate also contains shared thermal loss.

**log_uniform** gives γ = 1.223009. The primary integral audit is unresolved. Across cooling endpoints, the maximum absolute progress-coefficient error is 1.355e-20 and the maximum absolute error in progress score relative to −rS1 is 0.

**inverse_sqrt** gives γ = 1.125481. The primary integral audit is unresolved. Across cooling endpoints, the maximum absolute progress-coefficient error is 1.355e-20 and the maximum absolute error in progress score relative to −rS1 is 0.

| Spectrum | Leg | Recovered r | Corrected loss at window | Exact contrast at window | Max absolute trace error | Fitted τ | Exact τ | Ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| log_uniform | small | 0.0001 | -0.00359818749504 | -0.00359818749504 | 2.689e-17 | 4.208538 | 8.940973 | 0.4707024 |
| log_uniform | half | 0.0001 | -0.00851286215889 | -0.00851286215889 | 3.296e-17 | 6.969383 | 15.13206 | 0.4605706 |
| log_uniform | quarter | 0.0001 | -0.00372369436829 | -0.00372369436829 | 1.362e-16 | 17.30846 | 34.03009 | 0.5086224 |
| inverse_sqrt | small | 0.0001 | -0.0113401767782 | -0.0113401767782 | 2.429e-17 | 2.718118 | 3.015963 | 0.9012439 |
| inverse_sqrt | half | 0.0001 | -0.0268641346389 | -0.0268641346389 | 6.245e-17 | 4.549257 | 5.106482 | 0.8908789 |
| inverse_sqrt | quarter | 0.0001 | -0.0117735056181 | -0.0117735056181 | 1.405e-16 | 10.04793 | 11.0943 | 0.9056837 |

The six-duration slopes below are positive decay exponents. Each observable gives the measured slope, finite-model predicted slope, signed difference from β, and decision.

| Spectrum | Power | β | Total slope / finite model / Δ / decision | Replica slope / finite model / Δ / decision |
| --- | --- | --- | --- | --- |
| log_uniform | 0.5 | 0.3102691 | 0.3357963 / 0.3111768 / 0.02552725 / ineligible | 0.3303006 / 0.3109953 / 0.02003153 / ineligible |
| log_uniform | 1 | 0.4498407 | 0.4913804 / 0.4497323 / 0.04153964 / ineligible | 0.4797961 / 0.4483822 / 0.02995535 / ineligible |
| log_uniform | 2 | 0.58038 | 0.6337459 / 0.5789489 / 0.05336592 / ineligible | 0.6131678 / 0.5713947 / 0.0327878 / ineligible |
| inverse_sqrt | 0.5 | 0.3199507 | 0.338945 / 0.3212185 / 0.01899424 / ineligible | 0.3382135 / 0.3212148 / 0.01826274 / ineligible |
| inverse_sqrt | 1 | 0.4704817 | 0.5016302 / 0.4705206 / 0.03114852 / ineligible | 0.4996149 / 0.470451 / 0.02913315 / ineligible |
| inverse_sqrt | 2 | 0.6152025 | 0.6642436 / 0.6150869 / 0.04904115 / ineligible | 0.6590199 / 0.6141402 / 0.04381739 / ineligible |

| Spectrum at D=1000 | Power | Fork | S1 | Scored progress | Replica-derived progress |
| --- | --- | --- | --- | --- | --- |
| log_uniform | 0.5 | late | 667.1601 | -0.06671601 | -0.06669943 |
| log_uniform | 0.5 | early | 667.1601 | -0.06671601 | -0.06670949 |
| log_uniform | 1 | late | 500.5 | -0.05005 | -0.05002783 |
| log_uniform | 1 | early | 500.5 | -0.05005 | -0.05004273 |
| log_uniform | 2 | late | 333.8335 | -0.03338335 | -0.03335002 |
| log_uniform | 2 | early | 333.8335 | -0.03338335 | -0.03337515 |
| inverse_sqrt | 0.5 | late | 667.1601 | -0.06671601 | -0.06671273 |
| inverse_sqrt | 0.5 | early | 667.1601 | -0.06671601 | -0.06671508 |
| inverse_sqrt | 1 | late | 500.5 | -0.05005 | -0.05004498 |
| inverse_sqrt | 1 | early | 500.5 | -0.05005 | -0.05004894 |
| inverse_sqrt | 2 | late | 333.8335 | -0.03338335 | -0.03337419 |
| inverse_sqrt | 2 | early | 333.8335 | -0.03338335 | -0.03338212 |

## Sharpness controls

The moving scalar uses trajectory curvature λdyn = 1.8/η, so ηλdyn = 1.8 and the state multiplier is −0.8. For positive η the Gaussian gradient-noise variance is 1.8/η, giving update-kick variance 1.8η. Both fixed controls use gradient-noise variance 1.8 and trajectory curvatures 0.05 or 1.8. All three score the same observable, 1.8x²/2.

Each γ is minus the ordinary least-squares slope of log integral time against log destination η at 0.8, 0.5 and 0.25. Bold denotes the primary fit order. The exact time uses the stationary variance kernel. The third-order fit places 27.4% of the fixed control's small-leg integral beyond the window, and more than 95% on every leg of the moving and high-curvature controls.

| Arm | Order | Small τ | Half τ | Quarter τ | γ | Fraction of integral beyond windows |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | Exact | 12.24829913 | 19.7489451 | 39.74947589 | 1.011866448 | — |
| fixed | **1** | 12.24829913 | 19.7489451 | 39.74947589 | 1.011866448 | 1.216e-71 / 1.0887e-88 / 3.9235e-88 |
| fixed | 3 | 16.86235855 | 19.74894518 | 39.74947596 | 0.7577067786 | 0.27353 / 1.6997e-17 / 3.9397e-38 |
| edge | Exact | 2.240710059 | 2.240710059 | 2.240710059 | -3.040002321e-17 | — |
| edge | **1** | 2.240710059 | 2.240710059 | 2.240710059 | -2.524215261e-14 | 0 / 0 / 0 |
| edge | 3 | 12013.87955 | 54.20089449 | 4800.600123 | -0.2422250571 | 0.99971 / 0.95844 / 0.99943 |
| fixed_high_diagnostic | Exact | 0.609027825 | 0.217147241 | 0.8363483681 | 0.398635924 | — |
| fixed_high_diagnostic | **1** | 0.609027825 | 0.217147241 | 0.8363483681 | 0.398635924 | 0 / 0 / 0 |
| fixed_high_diagnostic | 3 | 1055.875916 | 23906.82556 | 1225.557065 | -0.2042214654 | 0.99932 / 0.99989 / 0.99921 |

The high-curvature fixed comparator is diagnostic. Its first probe misses more than 90% of the primary half-leg response.

| Arm | Power | β | Total slope / finite model / Δ / decision | Replica slope / finite model / Δ / decision |
| --- | --- | --- | --- | --- |
| fixed | 0.5 | 0.33202 | 0.3350772 / 0.3323028 / 0.003057207 / within tolerance | 0.3350772 / 0.3323028 / 0.003057184 / within tolerance |
| fixed | 1 | 0.4970509 | 0.5012499 / 0.4970632 / 0.004199013 / within tolerance | 0.5012475 / 0.4970608 / 0.004196615 / within tolerance |
| fixed | 2 | 0.6614341 | 0.6678604 / 0.6614237 / 0.006426271 / within tolerance | 0.6676678 / 0.6612336 / 0.006233712 / within tolerance |
| edge | 0.5 | 0.5 | 0.5 / 0.5 / -6.550316e-15 / within tolerance | 0.5 / 0.5 / -6.550316e-15 / within tolerance |
| edge | 1 | 1 | 1 / 1 / -2.597922e-14 / within tolerance | 1 / 1 / -2.597922e-14 / within tolerance |
| edge | 2 | 2 | 2 / 2 / -1.028067e-13 / within tolerance | 2 / 2 / -1.028067e-13 / within tolerance |
| fixed_high_diagnostic | 0.5 | 0.4169036 | 0.3591435 / 0.4446018 / -0.05776015 / ineligible | 0.3591435 / 0.4446018 / -0.05776015 / ineligible |
| fixed_high_diagnostic | 1 | 0.7149824 | 0.5079505 / 0.7321153 / -0.2070319 / ineligible | 0.5079505 / 0.7321153 / -0.2070319 / ineligible |
| fixed_high_diagnostic | 2 | 1.112798 | 0.6707025 / 1.114342 / -0.4420952 / ineligible | 0.6707025 / 1.114342 / -0.4420952 / ineligible |

## Adam preconditioning

The factorial uses 96 independent ensembles of 128 paths and seed 20261203. The stationary score averages λx²/2 over modes and paths after 512 burn-in steps. The drift check compares two adjacent 256-step windows. Its full 95% paired ensemble bootstrap interval must fit within ±2%.

| η | B | Excess loss | 95% interval | Drift % | 95% interval % | ±2% check |
| --- | --- | --- | --- | --- | --- | --- |
| 0.02 | 16 | 0.0005573066 | [0.0005555533, 0.0005590192] | -0.047683 | [-0.75985, 0.7377] | Resolved |
| 0.02 | 64 | 0.0002803498 | [0.0002797163, 0.0002810611] | 0.28957 | [-0.098223, 0.74817] | Resolved |
| 0.02 | 256 | 0.0001433851 | [0.0001431547, 0.0001436147] | 0.1545 | [-0.1813, 0.47534] | Resolved |
| 0.04 | 16 | 0.001124915 | [0.001122665, 0.001127252] | 0.11655 | [-0.31555, 0.55393] | Resolved |
| 0.04 | 64 | 0.000572992 | [0.0005720702, 0.0005738398] | -0.13134 | [-0.40926, 0.17907] | Resolved |
| 0.04 | 256 | 0.00029811 | [0.0002977574, 0.0002984462] | 0.040185 | [-0.17589, 0.2485] | Resolved |
| 0.08 | 16 | 0.002290453 | [0.002287167, 0.002293631] | 0.16512 | [-0.11642, 0.44768] | Resolved |
| 0.08 | 64 | 0.001193075 | [0.001191785, 0.001194344] | 0.11086 | [-0.10478, 0.31974] | Resolved |
| 0.08 | 256 | 0.0006477988 | [0.0006473188, 0.0006482657] | -0.17748 | [-0.3092, -0.039736] | Resolved |

The fixed laws each fit one intercept. The log-score MSE is 0.001979911 for η/√B and 0.3546869 for η/B. The paired MSE difference η/B minus η/√B is 0.352707 with 95% interval [0.35205, 0.35342]. All nine drift checks qualify the comparison, and the paired difference favors η/√B.

| Fixed axis | Level | Varying-axis slope | 95% interval | Error vs η/√B | Error vs η/B |
| --- | --- | --- | --- | --- | --- |
| batch | 16 | 1.019545 | [1.017, 1.022] | 0.01954482 | 0.01954482 |
| batch | 64 | 1.044692 | [1.0428, 1.0466] | 0.0446924 | 0.0446924 |
| batch | 256 | 1.087825 | [1.0866, 1.0891] | 0.08782542 | 0.08782542 |
| rate | 0.02 | -0.489644 | [-0.49095, -0.48839] | 0.01035597 | 0.510356 |
| rate | 0.04 | -0.4789747 | [-0.47976, -0.47824] | 0.0210253 | 0.5210253 |
| rate | 0.08 | -0.4555037 | [-0.45611, -0.45491] | 0.04449627 | 0.5444963 |

| Factorial exponent | Estimate | 95% interval |
| --- | --- | --- |
| rate exponent at fixed batch | 1.050688 | [1.0496, 1.0518] |
| batch exponent at fixed rate | -0.4747075 | [-0.47522, -0.47415] |

The prespecified η = 0.04, B = 64 response gives finite-window γ = 1.012422 with 95% interval [0.95742, 1.067]. A terminal contrast interval within ±10% of the point amplitude qualifies the plateau. All three response plateaus resolved.

| Leg | Window | Amplitude | 95% interval | Finite τ | 95% interval | Tail contrast 95% interval / amplitude % | Plateau |
| --- | --- | --- | --- | --- | --- | --- | --- |
| small | 24 | 0.0001184634 | [0.00011689, 0.00011998] | 3.84372 | [3.6213, 4.0537] | [-4.2951, -1.4358] | Resolved |
| half | 32 | 0.0002876864 | [0.00028429, 0.00029101] | 6.014237 | [5.7493, 6.2789] | [-5.0056, -1.8977] | Resolved |
| quarter | 64 | 0.0001370923 | [0.00013537, 0.0001387] | 12.43675 | [11.82, 12.992] | [-5.4669, -1.9272] | Resolved |

| Power | Score | Measured slope | β | Δ | 95% interval for Δ | Draws | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5 | total | 0.3361154 | 0.3319588 | 0.004156619 | [-0.0029369, 0.011382] | 1000/1000 | within tolerance |
| 0.5 | replica | 0.3361976 | 0.3319588 | 0.004238743 | [-0.0036091, 0.011473] | 1000/1000 | within tolerance |
| 1 | total | 0.4991143 | 0.4969137 | 0.002200585 | [-0.011798, 0.016012] | 1000/1000 | within tolerance |
| 1 | replica | 0.4986395 | 0.4969137 | 0.00172584 | [-0.013072, 0.015535] | 1000/1000 | within tolerance |
| 2 | total | 0.6667708 | 0.6611912 | 0.005579635 | [-0.019659, 0.028922] | 1000/1000 | within tolerance |
| 2 | replica | 0.6658673 | 0.6611912 | 0.004676097 | [-0.021453, 0.028697] | 1000/1000 | within tolerance |

The Δ intervals pair the resampled response forecast and the cooling slope by ensemble. Agreement requires qualified response measurements and the entire interval within ±0.05. This run tests one seed and one optimizer and curvature setting.

## Finite cooling shape

J uses the terminal thermal score minus r times the actual applied LR sum. The reference is an attainable schedule from a box-constrained 32-knot local search. We give both the best feasible tested comparator and the minimum when the attainable reference is included. Entries within 10⁻¹⁰ loss of the minimum are ties. Rule decisions follow the sealed reference and response eligibility checks. Each integral audit separately requires all three fitted/exact ratios in [0.90, 1.10].

The frozen baseline choices from the D=192 scalar development condition were power 1.5 and reciprocal half-life 0.5 × D.

| Rule | Pass | Fail | Unresolved | Total |
| --- | --- | --- | --- | --- |
| NS | 11 | 8 | 1 | 20 |
| p* | 11 | 8 | 1 | 20 |
| Either | 11 | 8 | 1 | 20 |

| Spectrum | D | ρ | Best comparator | Minimum including reference | Headroom | NS fraction | p* fraction | NS | p* | Either |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| log_uniform | 250 | 0 | SC | Reference | 0.000816092046 | 0.89433898 | 0.57261744 | Pass | Pass | Pass |
| log_uniform | 250 | 0.05 | SC | Reference | 0.000643884303 | 0.80047125 | 0.56796146 | Pass | Pass | Pass |
| log_uniform | 250 | 0.2 | Power | Reference | 0.000409571311 | -0.09029547 | 0.32386822 | Fail | Fail | Fail |
| log_uniform | 250 | 0.8 | p* | Reference | 0.0016841334 | -1.1327236 | 0.09826331 | Fail | Fail | Fail |
| log_uniform | 250 | 3.2 | S1 match | Reference | 0.0107989406 | 0.64114333 | 0.53648482 | Pass | Pass | Pass |
| log_uniform | 1000 | 0 | SC | Reference | 0.000547558411 | 0.7954354 | 0.7281494 | Pass | Pass | Pass |
| log_uniform | 1000 | 0.05 | Cosine | Reference | 0.000500044081 | -0.83719808 | 0.087978548 | Fail | Fail | Fail |
| log_uniform | 1000 | 0.2 | S1 match | Reference | 0.00238613072 | -0.53662505 | 0.10576177 | Fail | Fail | Fail |
| log_uniform | 1000 | 0.8 | S1 match | Reference | 0.0123737692 | 0.82323066 | 0.50638922 | Pass | Pass | Pass |
| log_uniform | 1000 | 3.2 | S1 match | Reference | 0.0565977908 | 0.98331586 | 0.6075432 | Pass | Pass | Pass |
| inverse_sqrt | 250 | 0 | SC | Reference | 0.00283637878 | 0.95580263 | 0.57880035 | Pass | Pass | Pass |
| inverse_sqrt | 250 | 0.05 | SC | Reference | 0.00264663182 | 0.94815337 | 0.57724936 | Pass | Pass | Pass |
| inverse_sqrt | 250 | 0.2 | SC | Reference | 0.00210129588 | 0.90639143 | 0.57228253 | Pass | Pass | Pass |
| inverse_sqrt | 250 | 0.8 | Cosine | Reference | 0.0018861838 | -0.24863691 | 0.14029904 | Fail | Fail | Fail |
| inverse_sqrt | 250 | 3.2 | p* | Reference | 0.00821059663 | -0.89404304 | 0.11798639 | Fail | Fail | Fail |
| inverse_sqrt | 1000 | 0 | SC | Reference | 0.00180442108 | 0.90871368 | 0.726953 | Pass | Pass | Pass |
| inverse_sqrt | 1000 | 0.05 | SC | Reference | 0.00135335335 | — | — | Unresolved | Unresolved | Unresolved |
| inverse_sqrt | 1000 | 0.2 | Cosine | Reference | 0.0024689003 | -0.76744237 | 0.0020584584 | Fail | Fail | Fail |
| inverse_sqrt | 1000 | 0.8 | S1 match | Reference | 0.0109270657 | 0.024587298 | 0.19341677 | Fail | Fail | Fail |
| inverse_sqrt | 1000 | 3.2 | S1 match | Reference | 0.0521766231 | 0.87655695 | 0.5312445 | Pass | Pass | Pass |

Objective J in original loss units, rounded for display. A dash denotes an unavailable objective.

| Spectrum | D | ρ | D2Z | 1−√t | Cosine | Power | Reciprocal | NS | SC | p* | S1 match | Reference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| log_uniform | 250 | 0 | 0.001862047261 | 0.001441759963 | 0.0017614268285 | 0.0015329893881 | 0.0023881458574 | 0.0011321843365 | 0.0010682582575 | 0.0013947387257 | — | 0.0010459552147 |
| log_uniform | 250 | 0.05 | 0.0016169300735 | 0.0012779976299 | 0.001516309641 | 0.0013366993616 | 0.0022533862444 | 0.0011015192034 | 0.00099772893915 | 0.001251228602 | — | 0.00097304577034 |
| log_uniform | 250 | 0.2 | 0.00088157851096 | 0.00078671063059 | 0.00078095807851 | 0.00074782928223 | 0.0018491074055 | 0.00091856094508 | 0.0007727915261 | 0.00074893137874 | — | 0.00047200720025 |
| log_uniform | 250 | 0.8 | -0.002059827739 | -0.0011784373666 | -0.0021604481715 | -0.0016076510354 | 0.00023199204949 | -0.00015217011186 | -0.00061857906337 | -0.002225316261 | — | -0.0037439611395 |
| log_uniform | 250 | 3.2 | -0.013825452739 | -0.0090390293553 | -0.013926073171 | -0.011029572306 | -0.0062364693744 | -0.020749121471 | -0.020749274516 | -0.019618920399 | -0.022024507712 | -0.024624393291 |
| log_uniform | 1000 | 0 | 0.00094871445543 | 0.00070739021605 | 0.00076944327015 | 0.00069557936838 | 0.0018110988929 | 0.00051316711008 | 0.0004335297444 | 0.00055001012783 | — | 0.00040115604454 |
| log_uniform | 1000 | 0.05 | -2.8824607071e-05 | 5.5359228541e-05 | -0.00020809579235 | -8.6647436684e-05 | 0.0012764571349 | 0.00038981133571 | 0.00024235184205 | -7.2817759481e-05 | — | -0.00052886868803 |
| log_uniform | 1000 | 0.2 | -0.0029614417946 | -0.001900733734 | -0.0031407129798 | -0.0024333278519 | -0.00032746813905 | -0.0016809842796 | -0.0010625331682 | -0.0032138031981 | -0.0049608484816 | -0.0053475725187 |
| log_uniform | 1000 | 0.8 | -0.014691910545 | -0.0097251055841 | -0.01487118173 | -0.011820049513 | -0.006743169235 | -0.024878376671 | -0.024878532568 | -0.020957853866 | -0.025806496162 | -0.027065679721 |
| log_uniform | 1000 | 3.2 | -0.061613785545 | -0.041022592985 | -0.06179305673 | -0.049366936156 | -0.032405973619 | -0.11726729112 | -0.11726791755 | -0.095999388458 | -0.11819541061 | -0.11821157633 |
| inverse_sqrt | 250 | 0 | 0.0050137223769 | 0.0037368556561 | 0.0045377212681 | 0.0039288741885 | 0.0070501318187 | 0.0023027040735 | 0.0022083888936 | 0.00337202536 | — | 0.0021773435997 |
| inverse_sqrt | 250 | 0.05 | 0.0047686051894 | 0.003573093323 | 0.0042926040806 | 0.003732584162 | 0.0069153722057 | 0.0022591923109 | 0.0021437206386 | 0.0032408386738 | — | 0.0021219733727 |
| inverse_sqrt | 250 | 0.2 | 0.0040332536269 | 0.0030818063237 | 0.0035572525181 | 0.0031437140826 | 0.0065110933668 | 0.0021286570518 | 0.0019497158693 | 0.0028307187007 | — | 0.0019319577434 |
| inverse_sqrt | 250 | 0.8 | 0.0010918473769 | 0.0011166583266 | 0.00061584626808 | 0.00078823376498 | 0.0048939780108 | 0.0015608222903 | 0.0011201935914 | 0.00082721759119 | — | -0.0007943364279 |
| inverse_sqrt | 250 | 3.2 | -0.010673777623 | -0.0067439336621 | -0.011149778732 | -0.0086336875056 | -0.0015744834131 | -0.0033331508182 | -0.0050512004922 | -0.011642516285 | — | -0.018884374248 |
| inverse_sqrt | 1000 | 0 | 0.0024997321069 | 0.0018120919642 | 0.0018637229845 | 0.0017134009486 | 0.0054898516517 | 0.00086002997697 | 0.0007193178632 | 0.0011880027872 | — | 0.00069531102418 |
| inverse_sqrt | 1000 | 0.05 | 0.0015221930444 | 0.0011600609767 | 0.00088618392202 | 0.0009311741435 | 0.0049552098937 | 0.00076910399461 | 0.00057262750586 | 0.00071586571164 | — | 0.00016883968954 |
| inverse_sqrt | 1000 | 0.2 | -0.0014104241431 | -0.00079603198581 | -0.0020464332655 | -0.0014155062717 | 0.0033512846197 | 0.00048431453999 | 5.5358277207e-05 | -0.0014155062717 | — | -0.0038793244386 |
| inverse_sqrt | 1000 | 0.8 | -0.013140892893 | -0.008620403836 | -0.013776902015 | -0.010802227932 | -0.0030644164763 | -0.013409559914 | -0.013409703501 | -0.015254370635 | -0.0164113265 | -0.024067958548 |
| inverse_sqrt | 1000 | 3.2 | -0.060062767893 | -0.039917891237 | -0.060698777015 | -0.048349114576 | -0.02872722086 | -0.10579854941 | -0.10579912601 | -0.087781311881 | -0.108800316 | -0.112239391 |

The matched-area decision checks whether the feasible S1 control reproduces a positive NS gain within the objective tolerance.

| Spectrum | D | ρ | r | Reference projected gradient | Reference headroom check | Response fit | Integral ratios | Time audit | Matched area |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| log_uniform | 250 | 0 | 0 | 1.055e-06 | Resolved | Eligible | 0.4707 / 0.46057 / 0.50862 | Unresolved | Infeasible |
| log_uniform | 250 | 0.05 | 1.953125e-06 | 1.026e-07 | Resolved | Eligible | 0.4707 / 0.46057 / 0.50862 | Unresolved | Infeasible |
| log_uniform | 250 | 0.2 | 7.8125e-06 | 7.917e-08 | Resolved | Eligible | 0.4707 / 0.46057 / 0.50862 | Unresolved | Infeasible |
| log_uniform | 250 | 0.8 | 3.125e-05 | 3.561e-08 | Resolved | Eligible | 0.4707 / 0.46057 / 0.50862 | Unresolved | Infeasible |
| log_uniform | 250 | 3.2 | 0.000125 | 2.438e-09 | Resolved | Eligible | 0.4707 / 0.46057 / 0.50862 | Unresolved | Reproduces NS gain |
| log_uniform | 1000 | 0 | 0 | 6.392e-07 | Resolved | Eligible | 0.4707 / 0.46057 / 0.50862 | Unresolved | Infeasible |
| log_uniform | 1000 | 0.05 | 1.953125e-06 | 1.833e-07 | Resolved | Eligible | 0.4707 / 0.46057 / 0.50862 | Unresolved | Infeasible |
| log_uniform | 1000 | 0.2 | 7.8125e-06 | 9.224e-10 | Resolved | Eligible | 0.4707 / 0.46057 / 0.50862 | Unresolved | Feasible, does not reproduce NS gain |
| log_uniform | 1000 | 0.8 | 3.125e-05 | 2.603e-10 | Resolved | Eligible | 0.4707 / 0.46057 / 0.50862 | Unresolved | Reproduces NS gain |
| log_uniform | 1000 | 3.2 | 0.000125 | 0 | Resolved | Eligible | 0.4707 / 0.46057 / 0.50862 | Unresolved | Reproduces NS gain |
| inverse_sqrt | 250 | 0 | 0 | 3.579e-07 | Resolved | Eligible | 0.90124 / 0.89088 / 0.90568 | Unresolved | Infeasible |
| inverse_sqrt | 250 | 0.05 | 1.953125e-06 | 2.537e-07 | Resolved | Eligible | 0.90124 / 0.89088 / 0.90568 | Unresolved | Infeasible |
| inverse_sqrt | 250 | 0.2 | 7.8125e-06 | 4.874e-07 | Resolved | Eligible | 0.90124 / 0.89088 / 0.90568 | Unresolved | Infeasible |
| inverse_sqrt | 250 | 0.8 | 3.125e-05 | 2.645e-07 | Resolved | Eligible | 0.90124 / 0.89088 / 0.90568 | Unresolved | Infeasible |
| inverse_sqrt | 250 | 3.2 | 0.000125 | 3.534e-09 | Resolved | Eligible | 0.90124 / 0.89088 / 0.90568 | Unresolved | Infeasible |
| inverse_sqrt | 1000 | 0 | 0 | 1.889e-06 | Resolved | Eligible | 0.90124 / 0.89088 / 0.90568 | Unresolved | Infeasible |
| inverse_sqrt | 1000 | 0.05 | 1.953125e-06 | 2.058e-06 | gradient | Eligible | 0.90124 / 0.89088 / 0.90568 | Unresolved | Infeasible |
| inverse_sqrt | 1000 | 0.2 | 7.8125e-06 | 1.788e-07 | Resolved | Eligible | 0.90124 / 0.89088 / 0.90568 | Unresolved | Infeasible |
| inverse_sqrt | 1000 | 0.8 | 3.125e-05 | 2.039e-09 | Resolved | Eligible | 0.90124 / 0.89088 / 0.90568 | Unresolved | Reproduces NS gain |
| inverse_sqrt | 1000 | 3.2 | 0.000125 | 1.675e-08 | Resolved | Eligible | 0.90124 / 0.89088 / 0.90568 | Unresolved | Reproduces NS gain |

The matched-area control was infeasible in 14 cells. Five of the six feasible controls reproduced a positive NS gain. In the remaining cell, log_uniform at D=1000 and ρ=0.2, NS itself gave a higher J than D2Z.

Forecast selections at candidate grid edges were NS upper in 5 cells, SC upper in 5 cells, p* lower in 4 cells.

The plateau start reached the 800-iteration limit at inverse_sqrt, D=1000 and ρ=0. The selected solution there passed the projected-gradient check.

## Numerical checks

Readback matched every readable case to the resolved sealed inputs and independently recomputed 36 cooling slopes.

The Gaussian fit solver reported no active time-constant bounds.

The Gaussian fit solver reported convergence for every recorded fit order.

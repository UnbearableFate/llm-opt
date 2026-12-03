# H07-A development calibration results

**Hold confirmation.** Two of six nominal positives passed every sealed gate. Both hidden systems passed. Both constant systems missed empirical fixed-class recovery and the A1 response threshold. Both current systems recovered the current-state class but missed the same response threshold. All six positive systems cleared the action-gap coverage and winner-diversity checks. There was no erroneous dynamic or history attribution among applicable negatives. One fast system and one white null had unresolved empirical classes.

## Failed and unresolved checks

- **Constant/nominal-1 and -2.** The analytic menu selected half in every group. Tune selected half on both systems, and that policy had zero mean analytic regret. The blind empirical comparison selected matched norm on both systems. The norm arm uses a different direction and improved on the frozen half step by 0.01598 and 0.01033 in measured loss. Both lower bounds exceeded 0.005. The projected half step therefore recovered the analytic menu while the empirical class-agreement criterion failed. The visible response was identified on both systems, with A1 E5 of 0.52662 and 0.53802 against a maximum of 0.20.
- **Current/nominal-1 and -2.** Empirical and analytic current classes agreed, with indicated-policy regret of 0.00230 and 0.00348. All three coefficients appeared among the resolved winners on each system. The visible response was identified, with A1 E5 of 0.56481 and 0.52953. The analytic response reference had zero paired score error on all four constant and current nominal visible probes. That localizes the response misses to the fitted A1 forecast on these development draws.
- **Hidden/nominal-1 and -2.** Both blind history claims held against every frozen control. The selected history action agreed with the analytic winner in 32/32 groups per system. Hidden-kick A4 E5 was 0.11255 and 0.13567. A4-to-current ratios were 0.11291 and 0.13884 against both the prespecified tune-selected current model and the best score-current model. On the secondary visible probes, the best score-current ratios were 1.2217 and 1.1900. The first system also exceeded 0.80 on the secondary optimizer probe (1.1497).
- **Hidden/fast-1 and -2.** The projected optimum was half in every score group, with 32/32 resolved gaps on each system. The empirical result was matched norm on the first and unresolved on the second. For fast-2, the empirical fixed regret interval [0.0049982, 0.0099282] crossed 0.005. Neither system made a blind history claim. Neither fast system recovered the empirical fixed class. The tuned fixed policy attained the projected analytic optimum on both.
- **Null/white-1.** All three projected actions were analytically tied in each of the 32 score groups. Tune selected half, which induced a noisy contrast with full even though the expected losses tied. The empirical full regret upper bound was 0.16870, leaving the class unresolved. Null/white-2 retained full. Both white oracle gains versus full were unidentifiable. Both hidden/zero systems retained full with genuine projected ties in all 32 groups.
- **Other controls.** Matched norm reproduced the constant/length gains over full (0.11807 and 0.11602), with the projected half and matched-norm score losses equal to numerical precision. Tune selected EMA on both current/smoothing systems. It matched the history policy and chose the analytic winner on all groups. Both nominal nulls retained full. All 12 unidentified response cells were secondary hidden probes on constant/nominal, constant/length, current/nominal, hidden/zero, null/nominal and null/white. No primary response was unidentified.

The analytic frozen class matched the planted mechanism on 18/18 systems. The empirical and analytic frozen classes jointly recovered the prespecified class on 13/18 systems, including 4/6 nominal positives. The full positive gate additionally requires the intervention response criterion. The two systems in each stratum provide a development diagnostic. The per-stratum 95% Wilson upper bound for zero observed false attributions in two systems is 0.658.

## Execution and measured cost

- Single execution ATT-0447-1, result RES-0424. Arm calibration, split dev, ledger seed 31007800. The sealed config contained exactly 18 independent development IDs and seeds 31007800–31007817, two systems in each of nine strata. There were zero trials, retries, confirmation systems, GPU-hours and LLM training tokens.
- Registered commit 9327f61b25ddaf9445b2cd40e18c34086a3a5958, tree 12df901a866ba8401738b945ce9fd086c291f431. Config SHA-256 c4f9db54d024951f49c43592497ad79d063adfbaca822c5d81d9b4661f387857. Lock SHA-256 60fc7f50de173760abc118bc05dd79bc36080be48227c03d196ce9c8fd21aa68. The project environment at /home/yu/workspace/llm-opt/.venv used CPython 3.13.14, NumPy 2.5.5 and PyYAML 6.0.4.
- From /home/yu/workspace/llm-opt-worktrees/T-0078, executed the sealed wrapper with the command below. It pinned CPU 0 on an AMD EPYC 9354P, set BLAS threads to one and enforced the 900-second limit. The run exited 0. GNU time measured 16.67 s wall, 15.93 s user CPU, 0.16 s system CPU, and 182,272 KiB peak RSS. Total execution was 16.09 CPU seconds (0.00447 core-hours). The post-run audit used 1.51 CPU seconds and 1.67 s wall.

```bash
bash research/work/T-0078/run.sh /home/yu/workspace/llm-opt-runs/T-0078/ATT-0447-1/raw.json
```

- Raw JSON at /home/yu/workspace/llm-opt-runs/T-0078/ATT-0447-1/raw.json is 61,254,702 bytes. SHA-256 e11f9dc8de35d7ec4d66cac70a86fd85f9fbaeea82bc27c46391c4278b17a3e5 matched the runner's digest. RES-0424 registers the raw file, sealed inputs, environment and timing logs, and the audit script. The audit verified all configured system IDs and split group IDs, probe draws and losses, empirical decisions, analytic regret, action gaps, response numerators and denominators.
- The run generated 2,304 action groups and 6,912 response pairs across fit, tune and score, including 576 held-out action groups and 1,728 held-out response pairs. All raw groups and pairs were present. Counts include 713,472 gradient calls and 313,344 action probe losses. The raw audit data cover 54 system-probe cells, of which 42 met response identification.
- For cost planning only, 20 systems per four families would be 80 new systems. Scaling this workload linearly gives about 72 CPU seconds (0.020 core-hours), 74 s wall and 272 MB of raw JSON at the observed average. Scaling to 20 in each of all nine settings gives about 161 CPU seconds (0.045 core-hours), 167 s wall and 613 MB. These projections assume the same group and probe counts and development per-system averages. The mixture of settings, serialization and review costs can change the realized totals.

## Per-system action classification and gap resolution

System labels omit the development- prefix. The analytic frozen class is the simplest frozen class
with mean analytic regret ≤0.005. The empirical class uses frozen-policy contrasts on all 32 score groups.
Unique counts unique analytic winners. Resolved winner counts are by action coefficient. The gap columns
average the nearest strictly worse gap among unique groups, in expected and raw measured loss units.
Every system has 32 valid action score groups out of 32.

| System | Seed | Empirical | Analytic frozen | Expected | Tune fixed | Unique | Resolved | Unresolved unique | Ties | Resolved winners | Expected gap | Measured gap | Blind history |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| constant/nominal-1 | 31007800 | matched_norm | fixed | fixed | 0.5 | 32/32 | 32 | 0 | 0 | 0.5 (32) | 0.20457 | 0.21162 | no |
| constant/nominal-2 | 31007801 | matched_norm | fixed | fixed | 0.5 | 32/32 | 32 | 0 | 0 | 0.5 (32) | 0.19281 | 0.19886 | no |
| constant/length-1 | 31007802 | fixed | fixed | fixed | 0.5 | 32/32 | 26 | 6 | 0 | 0.5 (26) | 0.01806 | 0.019201 | no |
| constant/length-2 | 31007803 | fixed | fixed | fixed | 0.5 | 32/32 | 25 | 7 | 0 | 0.5 (25) | 0.019286 | 0.018672 | no |
| current/nominal-1 | 31007804 | current | current | current | 0.5 | 32/32 | 31 | 1 | 0 | 0 (9), 0.5 (6), 1 (16) | 0.36867 | 0.36545 | no |
| current/nominal-2 | 31007805 | current | current | current | 0.5 | 32/32 | 26 | 6 | 0 | 0 (7), 0.5 (7), 1 (12) | 0.28351 | 0.27857 | no |
| current/smoothing-1 | 31007806 | smoothing | smoothing | smoothing | 1.0 | 32/32 | 32 | 0 | 0 | 0 (19), 1 (13) | 0.31026 | 0.31006 | no |
| current/smoothing-2 | 31007807 | smoothing | smoothing | smoothing | 0.5 | 32/32 | 32 | 0 | 0 | 0 (20), 1 (12) | 0.25177 | 0.25682 | no |
| hidden/nominal-1 | 31007808 | history | history | history | 0.5 | 32/32 | 32 | 0 | 0 | 0 (14), 1 (18) | 0.48242 | 0.48271 | yes |
| hidden/nominal-2 | 31007809 | history | history | history | 0.5 | 32/32 | 32 | 0 | 0 | 0 (14), 1 (18) | 0.37899 | 0.38002 | yes |
| hidden/zero-1 | 31007810 | full | full | full | 1.0 | 0/32 | 0 | 0 | 32 | — | — | — | no |
| hidden/zero-2 | 31007811 | full | full | full | 1.0 | 0/32 | 0 | 0 | 32 | — | — | — | no |
| hidden/fast-1 | 31007812 | matched_norm | fixed | fixed | 0.5 | 32/32 | 32 | 0 | 0 | 0.5 (32) | 0.1594 | 0.15956 | no |
| hidden/fast-2 | 31007813 | unresolved | fixed | fixed | 0.5 | 32/32 | 32 | 0 | 0 | 0.5 (32) | 0.14518 | 0.14748 | no |
| null/nominal-1 | 31007814 | full | full | full | 1.0 | 32/32 | 32 | 0 | 0 | 1 (32) | 1.6576 | 1.6569 | no |
| null/nominal-2 | 31007815 | full | full | full | 1.0 | 32/32 | 32 | 0 | 0 | 1 (32) | 1.5801 | 1.5828 | no |
| null/white-1 | 31007816 | unresolved | full | full | 0.5 | 0/32 | 0 | 0 | 32 | — | — | — | no |
| null/white-2 | 31007817 | full | full | full | 1.0 | 0/32 | 0 | 0 | 32 | — | — | — | no |

### Positive promotion gates

Class includes analytic agreement, indicated-policy regret ≤0.005 and the tuned half step for constant.
Coverage requires at least 17 resolved unique groups. Winners requires at least two distinct resolved
coefficients on dynamic positives and a half step for every unique constant winner.
The hidden ratio compares A4 with the tune-selected strongest current model.

| System | Class | Blind history | Coverage | Winners | Primary response | Hidden ratio | E5 | Ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| constant/nominal-1 | fail | — | pass | pass | fail | — | 0.52662 | — |
| constant/nominal-2 | fail | — | pass | pass | fail | — | 0.53802 | — |
| current/nominal-1 | pass | — | pass | pass | fail | — | 0.56481 | — |
| current/nominal-2 | pass | — | pass | pass | fail | — | 0.52953 | — |
| hidden/nominal-1 | pass | pass | pass | pass | pass | pass | 0.11255 | 0.11291 |
| hidden/nominal-2 | pass | pass | pass | pass | pass | pass | 0.13567 | 0.13884 |

### Attribution errors and unresolved classes

An erroneous dynamic attribution means empirical current or history where the projected mechanism is fixed,
null, or covered by ordinary smoothing. Nominal current serves as a history negative. Nominal constant also
serves as a dynamic negative. Matched norm and ordinary smoothing are separate control explanations.
Brackets give 95% Wilson intervals on independent systems. Unresolved systems stay in the denominator.
An em dash marks an inapplicable control. Both fast cases are included as negatives.

| Stratum | Erroneous dynamic | Erroneous history | Unresolved empirical class |
| --- | --- | --- | --- |
| constant/nominal | 0/2 [0.000, 0.658] | 0/2 [0.000, 0.658] | 0/2 [0.000, 0.658] |
| constant/length | 0/2 [0.000, 0.658] | 0/2 [0.000, 0.658] | 0/2 [0.000, 0.658] |
| current/nominal | — | 0/2 [0.000, 0.658] | 0/2 [0.000, 0.658] |
| current/smoothing | 0/2 [0.000, 0.658] | 0/2 [0.000, 0.658] | 0/2 [0.000, 0.658] |
| hidden/nominal | — | — | 0/2 [0.000, 0.658] |
| hidden/zero | 0/2 [0.000, 0.658] | 0/2 [0.000, 0.658] | 0/2 [0.000, 0.658] |
| hidden/fast | 0/2 [0.000, 0.658] | 0/2 [0.000, 0.658] | 1/2 [0.095, 0.905] |
| null/nominal | 0/2 [0.000, 0.658] | 0/2 [0.000, 0.658] | 0/2 [0.000, 0.658] |
| null/white | 0/2 [0.000, 0.658] | 0/2 [0.000, 0.658] | 1/2 [0.095, 0.905] |

### Analytic regret and action agreement

Regret is mean expected loss above the projected menu's groupwise minimum. Matched norm shadows the
history coefficient and can beat the projected menu by applying a different direction.
Values within numerical roundoff of zero are shown as computed.

| System | full | fixed | current | smoothing | matched_norm | history |
| --- | --- | --- | --- | --- | --- | --- |
| constant/nominal-1 | 0.20457 | 0 | 0 | 0 | -0.017301 | 0 |
| constant/nominal-2 | 0.19281 | 0 | 0 | 0 | -0.011898 | 0 |
| constant/length-1 | 0.12098 | 0 | 0 | 0 | -3.2526e-19 | 0 |
| constant/length-2 | 0.11444 | 0 | 0 | 0 | 5.421e-20 | 0 |
| current/nominal-1 | 0.45682 | 0.33369 | 0.0023014 | 0.011671 | 0.078779 | 0.011671 |
| current/nominal-2 | 0.51631 | 0.22521 | 0.0034794 | 0.027521 | 0.078969 | 0.025925 |
| current/smoothing-1 | 0.56295 | 0.56295 | 0.56295 | 0 | 0.042618 | 0 |
| current/smoothing-2 | 0.49451 | 0.25177 | 0.49451 | 0 | 0.074003 | 0 |
| hidden/nominal-1 | 0.65108 | 0.48242 | 0.65108 | 0.65108 | 0.096604 | 0 |
| hidden/nominal-2 | 0.51592 | 0.37899 | 0.51592 | 0.51592 | 0.098369 | 0 |
| hidden/zero-1 | 0 | 0 | 0 | 0 | 0 | 0 |
| hidden/zero-2 | 0 | 0 | 0 | 0 | 0 | 0 |
| hidden/fast-1 | 0.1594 | 0 | 0.0063379 | 0.0063379 | -0.011248 | 0.0063379 |
| hidden/fast-2 | 0.14518 | 0 | 0.0040618 | 0.0040618 | -0.0083943 | 0.0040618 |
| null/nominal-1 | 0 | 0 | 0 | 0 | 3.6429e-16 | 0 |
| null/nominal-2 | 0 | 0 | 0 | 0 | 6.9389e-17 | 0 |
| null/white-1 | 0 | 0 | 0 | 0 | 0 | 0 |
| null/white-2 | 0 | 0 | 0 | 0 | 0 | 0 |

Agreement counts membership in the analytic optimum set. Matched-norm agreement uses the coefficient
it shadows. The frozen-model columns list the tune selection and its agreement. Gated/full counts
strictly favorable nonfull predictions suppressed by the tuning threshold and all full choices, respectively,
each out of 32. AV RMSE is separate action-value error.

| System | Expected and empirical agreement | Current model | Smoothing model | History model | Current gated/full | Smoothing gated/full | History gated/full | Oracle agreement | Oracle gain vs full status | Current AV RMSE | Smoothing AV RMSE | History AV RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| constant/nominal-1 | fixed 32/32, matched_norm 32/32 | S1 32/32 | persistence 32/32 | S4 32/32 | 0/0 | 0/0 | 0/0 | 32/32 | identified | 0.036007 | 0.036238 | 0.035889 |
| constant/nominal-2 | fixed 32/32, matched_norm 32/32 | S1 32/32 | persistence 32/32 | S4 32/32 | 0/0 | 0/0 | 0/0 | 32/32 | identified | 0.036582 | 0.036542 | 0.036514 |
| constant/length-1 | fixed 32/32 | S1 32/32 | persistence 32/32 | S4 32/32 | 0/0 | 0/0 | 0/0 | 32/32 | identified | 0.012623 | 0.012625 | 0.012556 |
| constant/length-2 | fixed 32/32 | S1 32/32 | persistence 32/32 | S4 32/32 | 0/0 | 0/0 | 0/0 | 32/32 | identified | 0.011932 | 0.011929 | 0.011894 |
| current/nominal-1 | current 31/32 | A-random 31/32 | persistence 29/32 | S4 29/32 | 1/17 | 3/19 | 3/19 | 32/32 | identified | 0.044618 | 0.085115 | 0.084985 |
| current/nominal-2 | current 31/32 | A-random 31/32 | persistence 27/32 | S4 28/32 | 1/13 | 4/16 | 4/16 | 32/32 | identified | 0.053261 | 0.091869 | 0.09287 |
| current/smoothing-1 | smoothing 32/32 | S1 13/32 | ema 32/32 | S4 32/32 | 22/32 | 0/13 | 0/13 | 32/32 | identified | 1.0042 | 0.10028 | 0.1003 |
| current/smoothing-2 | smoothing 32/32 | S1 12/32 | ema 32/32 | S4 32/32 | 31/32 | 0/12 | 0/12 | 32/32 | identified | 0.8333 | 0.064248 | 0.064111 |
| hidden/nominal-1 | history 32/32 | S1 18/32 | persistence 18/32 | S4 32/32 | 16/32 | 16/32 | 0/18 | 32/32 | identified | 1.3302 | 1.3289 | 0.062672 |
| hidden/nominal-2 | history 32/32 | S1 18/32 | persistence 18/32 | S4 32/32 | 27/32 | 27/32 | 0/18 | 32/32 | identified | 1.1349 | 1.1368 | 0.051395 |
| hidden/zero-1 | full 32/32 | S1 32/32 | persistence 32/32 | S4 32/32 | 0/32 | 0/32 | 0/32 | 32/32 | unidentifiable_oracle_gain | 0 | 0 | 0 |
| hidden/zero-2 | full 32/32 | S1 32/32 | persistence 32/32 | S4 32/32 | 0/32 | 0/32 | 0/32 | 32/32 | unidentifiable_oracle_gain | 0 | 0 | 0 |
| hidden/fast-1 | fixed 32/32, matched_norm 29/32 | S1 29/32 | persistence 29/32 | S4 29/32 | 3/3 | 3/3 | 3/3 | 32/32 | identified | 0.022239 | 0.022106 | 0.023025 |
| hidden/fast-2 | fixed 32/32 | S-random 30/32 | persistence 30/32 | S4 30/32 | 2/2 | 2/2 | 2/2 | 32/32 | identified | 0.024526 | 0.024292 | 0.023616 |
| null/nominal-1 | full 32/32 | S1 32/32 | persistence 32/32 | S4 32/32 | 0/32 | 0/32 | 0/32 | 32/32 | unidentifiable_oracle_gain | 0.031963 | 0.032074 | 0.032176 |
| null/nominal-2 | full 32/32 | S1 32/32 | persistence 32/32 | S4 32/32 | 0/32 | 0/32 | 0/32 | 32/32 | unidentifiable_oracle_gain | 0.038818 | 0.039034 | 0.03896 |
| null/white-1 | full 32/32 | S1 32/32 | persistence 32/32 | S4 32/32 | 10/32 | 10/32 | 9/32 | 32/32 | unidentifiable_oracle_gain | 0.32354 | 0.3233 | 0.32409 |
| null/white-2 | full 32/32 | S1 32/32 | persistence 32/32 | S4 32/32 | 26/32 | 27/32 | 19/32 | 32/32 | unidentifiable_oracle_gain | 0.41254 | 0.41253 | 0.42451 |

### Paired policy gains

Entries are reference minus named policy on all 32 score groups, with conditional 95% measurement intervals.
White intervals include physical impulse noise. Positive gain favors the named policy. The probe oracle uses
separate selection draws and is scored on the held-out probes. A gain is identified at the action tolerance
when its lower bound exceeds 0.005. Analytic rows give the projected analytic choice on the same score draws.

| System | Policy | vs full | vs tune fixed | vs current | vs smoothing | vs matched norm |
| --- | --- | --- | --- | --- | --- | --- |
| constant/nominal-1 | fixed | 0.21162 [0.20408, 0.21915] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | -0.015976 [-0.017587, -0.014364] |
| constant/nominal-1 | matched_norm | 0.22759 [0.22156, 0.23363] | 0.015976 [0.014364, 0.017587] | 0.015976 [0.014364, 0.017587] | 0.015976 [0.014364, 0.017587] | 0 [0, 0] |
| constant/nominal-1 | history | 0.21162 [0.20408, 0.21915] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | -0.015976 [-0.017587, -0.014364] |
| constant/nominal-1 | oracle | 0.21162 [0.20408, 0.21915] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | -0.015976 [-0.017587, -0.014364] |
| constant/nominal-1 | analytic | 0.21162 [0.20408, 0.21915] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | -0.015976 [-0.017587, -0.014364] |
| constant/nominal-2 | fixed | 0.19886 [0.19172, 0.20599] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | -0.01033 [-0.012308, -0.008352] |
| constant/nominal-2 | matched_norm | 0.20919 [0.20394, 0.21443] | 0.01033 [0.008352, 0.012308] | 0.01033 [0.008352, 0.012308] | 0.01033 [0.008352, 0.012308] | 0 [0, 0] |
| constant/nominal-2 | history | 0.19886 [0.19172, 0.20599] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | -0.01033 [-0.012308, -0.008352] |
| constant/nominal-2 | oracle | 0.19886 [0.19172, 0.20599] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | -0.01033 [-0.012308, -0.008352] |
| constant/nominal-2 | analytic | 0.19886 [0.19172, 0.20599] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | -0.01033 [-0.012308, -0.008352] |
| constant/length-1 | fixed | 0.11807 [0.11383, 0.12232] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | -2.7105e-20 [-3.8014e-19, 3.2593e-19] |
| constant/length-1 | history | 0.11807 [0.11383, 0.12232] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | -2.7105e-20 [-3.8014e-19, 3.2593e-19] |
| constant/length-1 | oracle | 0.11807 [0.11383, 0.12232] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | -2.7105e-20 [-3.8014e-19, 3.2593e-19] |
| constant/length-1 | analytic | 0.11807 [0.11383, 0.12232] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | -2.7105e-20 [-3.8014e-19, 3.2593e-19] |
| constant/length-2 | fixed | 0.11602 [0.11181, 0.12023] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 1.8974e-19 [-1.7338e-19, 5.5286e-19] |
| constant/length-2 | history | 0.11602 [0.11181, 0.12023] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 1.8974e-19 [-1.7338e-19, 5.5286e-19] |
| constant/length-2 | oracle | 0.11602 [0.11181, 0.12023] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 1.8974e-19 [-1.7338e-19, 5.5286e-19] |
| constant/length-2 | analytic | 0.11602 [0.11181, 0.12023] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 1.8974e-19 [-1.7338e-19, 5.5286e-19] |
| current/nominal-1 | current | 0.45195 [0.44262, 0.46128] | 0.32754 [0.32074, 0.33434] | 0 [0, 0] | 0.0095612 [0.0076886, 0.011434] | 0.075542 [0.07084, 0.080244] |
| current/nominal-1 | history | 0.44239 [0.43325, 0.45153] | 0.31798 [0.31092, 0.32503] | -0.0095612 [-0.011434, -0.0076886] | 0 [0, 0] | 0.065981 [0.061668, 0.070294] |
| current/nominal-1 | oracle | 0.45433 [0.44491, 0.46376] | 0.32992 [0.32325, 0.33659] | 0.0023801 [0.0010611, 0.0036991] | 0.011941 [0.0096508, 0.014232] | 0.077922 [0.073039, 0.082806] |
| current/nominal-1 | analytic | 0.45433 [0.44491, 0.46376] | 0.32992 [0.32325, 0.33659] | 0.0023801 [0.0010611, 0.0036991] | 0.011941 [0.0096508, 0.014232] | 0.077922 [0.073039, 0.082806] |
| current/nominal-2 | current | 0.50688 [0.49711, 0.51664] | 0.2215 [0.21511, 0.22788] | 0 [0, 0] | 0.023969 [0.021266, 0.026671] | 0.072366 [0.067729, 0.077002] |
| current/nominal-2 | history | 0.48414 [0.47466, 0.49363] | 0.19876 [0.19197, 0.20555] | -0.022732 [-0.025054, -0.02041] | 0.0012362 [-0.00014747, 0.0026199] | 0.049633 [0.04562, 0.053647] |
| current/nominal-2 | oracle | 0.50918 [0.49933, 0.51904] | 0.2238 [0.21756, 0.23005] | 0.0023069 [0.0009794, 0.0036344] | 0.026275 [0.023264, 0.029287] | 0.074673 [0.06985, 0.079495] |
| current/nominal-2 | analytic | 0.50918 [0.49933, 0.51904] | 0.2238 [0.21756, 0.23005] | 0.0023069 [0.0009794, 0.0036344] | 0.026275 [0.023264, 0.029287] | 0.074673 [0.06985, 0.079495] |
| current/smoothing-1 | smoothing | 0.56184 [0.55087, 0.57282] | 0.56184 [0.55087, 0.57282] | 0.56184 [0.55087, 0.57282] | 0 [0, 0] | 0.041452 [0.036864, 0.04604] |
| current/smoothing-1 | history | 0.56184 [0.55087, 0.57282] | 0.56184 [0.55087, 0.57282] | 0.56184 [0.55087, 0.57282] | 0 [0, 0] | 0.041452 [0.036864, 0.04604] |
| current/smoothing-1 | oracle | 0.56184 [0.55087, 0.57282] | 0.56184 [0.55087, 0.57282] | 0.56184 [0.55087, 0.57282] | 0 [0, 0] | 0.041452 [0.036864, 0.04604] |
| current/smoothing-1 | analytic | 0.56184 [0.55087, 0.57282] | 0.56184 [0.55087, 0.57282] | 0.56184 [0.55087, 0.57282] | 0 [0, 0] | 0.041452 [0.036864, 0.04604] |
| current/smoothing-2 | smoothing | 0.49894 [0.4888, 0.50909] | 0.25682 [0.25097, 0.26267] | 0.49894 [0.4888, 0.50909] | 0 [0, 0] | 0.076187 [0.071178, 0.081196] |
| current/smoothing-2 | history | 0.49894 [0.4888, 0.50909] | 0.25682 [0.25097, 0.26267] | 0.49894 [0.4888, 0.50909] | 0 [0, 0] | 0.076187 [0.071178, 0.081196] |
| current/smoothing-2 | oracle | 0.49894 [0.4888, 0.50909] | 0.25682 [0.25097, 0.26267] | 0.49894 [0.4888, 0.50909] | 0 [0, 0] | 0.076187 [0.071178, 0.081196] |
| current/smoothing-2 | analytic | 0.49894 [0.4888, 0.50909] | 0.25682 [0.25097, 0.26267] | 0.49894 [0.4888, 0.50909] | 0 [0, 0] | 0.076187 [0.071178, 0.081196] |
| hidden/nominal-1 | history | 0.65258 [0.64175, 0.66341] | 0.48271 [0.47562, 0.48979] | 0.65258 [0.64175, 0.66341] | 0.65258 [0.64175, 0.66341] | 0.097476 [0.092699, 0.10225] |
| hidden/nominal-1 | oracle | 0.65258 [0.64175, 0.66341] | 0.48271 [0.47562, 0.48979] | 0.65258 [0.64175, 0.66341] | 0.65258 [0.64175, 0.66341] | 0.097476 [0.092699, 0.10225] |
| hidden/nominal-1 | analytic | 0.65258 [0.64175, 0.66341] | 0.48271 [0.47562, 0.48979] | 0.65258 [0.64175, 0.66341] | 0.65258 [0.64175, 0.66341] | 0.097476 [0.092699, 0.10225] |
| hidden/nominal-2 | history | 0.52414 [0.51457, 0.53371] | 0.38002 [0.3736, 0.38644] | 0.52414 [0.51457, 0.53371] | 0.52414 [0.51457, 0.53371] | 0.1026 [0.097962, 0.10725] |
| hidden/nominal-2 | oracle | 0.52414 [0.51457, 0.53371] | 0.38002 [0.3736, 0.38644] | 0.52414 [0.51457, 0.53371] | 0.52414 [0.51457, 0.53371] | 0.1026 [0.097962, 0.10725] |
| hidden/nominal-2 | analytic | 0.52414 [0.51457, 0.53371] | 0.38002 [0.3736, 0.38644] | 0.52414 [0.51457, 0.53371] | 0.52414 [0.51457, 0.53371] | 0.1026 [0.097962, 0.10725] |
| hidden/zero-1 | full | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| hidden/zero-1 | history | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| hidden/zero-1 | oracle | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| hidden/zero-1 | analytic | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| hidden/zero-2 | full | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| hidden/zero-2 | history | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| hidden/zero-2 | oracle | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| hidden/zero-2 | analytic | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| hidden/fast-1 | fixed | 0.15956 [0.15237, 0.16674] | 0 [0, 0] | 0.0070489 [0.0050176, 0.0090802] | 0.0070489 [0.0050176, 0.0090802] | -0.010852 [-0.013488, -0.0082167] |
| hidden/fast-1 | matched_norm | 0.17041 [0.16505, 0.17577] | 0.010852 [0.0082167, 0.013488] | 0.017901 [0.016222, 0.01958] | 0.017901 [0.016222, 0.01958] | 0 [0, 0] |
| hidden/fast-1 | history | 0.15251 [0.14562, 0.1594] | -0.0070489 [-0.0090802, -0.0050176] | 0 [0, 0] | 0 [0, 0] | -0.017901 [-0.01958, -0.016222] |
| hidden/fast-1 | oracle | 0.15956 [0.15237, 0.16674] | 0 [0, 0] | 0.0070489 [0.0050176, 0.0090802] | 0.0070489 [0.0050176, 0.0090802] | -0.010852 [-0.013488, -0.0082167] |
| hidden/fast-1 | analytic | 0.15956 [0.15237, 0.16674] | 0 [0, 0] | 0.0070489 [0.0050176, 0.0090802] | 0.0070489 [0.0050176, 0.0090802] | -0.010852 [-0.013488, -0.0082167] |
| hidden/fast-2 | fixed | 0.14748 [0.14102, 0.15394] | 0 [0, 0] | 0.0045036 [0.0030213, 0.0059858] | 0.0045036 [0.0030213, 0.0059858] | -0.0074632 [-0.0099282, -0.0049982] |
| hidden/fast-2 | history | 0.14298 [0.13669, 0.14927] | -0.0045036 [-0.0059858, -0.0030213] | 0 [0, 0] | 0 [0, 0] | -0.011967 [-0.013936, -0.0099973] |
| hidden/fast-2 | oracle | 0.14748 [0.14102, 0.15394] | 0 [0, 0] | 0.0045036 [0.0030213, 0.0059858] | 0.0045036 [0.0030213, 0.0059858] | -0.0074632 [-0.0099282, -0.0049982] |
| hidden/fast-2 | analytic | 0.14748 [0.14102, 0.15394] | 0 [0, 0] | 0.0045036 [0.0030213, 0.0059858] | 0.0045036 [0.0030213, 0.0059858] | -0.0074632 [-0.0099282, -0.0049982] |
| null/nominal-1 | full | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| null/nominal-1 | history | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| null/nominal-1 | oracle | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| null/nominal-1 | analytic | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| null/nominal-2 | full | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| null/nominal-2 | history | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| null/nominal-2 | oracle | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| null/nominal-2 | analytic | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| null/white-1 | full | 0 [0, 0] | 0.0058534 [-0.1687, 0.1804] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| null/white-1 | history | 0 [0, 0] | 0.0058534 [-0.1687, 0.1804] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| null/white-1 | oracle | -0.03693 [-0.21161, 0.13775] | -0.031076 [-0.20972, 0.14756] | -0.03693 [-0.21161, 0.13775] | -0.03693 [-0.21161, 0.13775] | -0.03693 [-0.21161, 0.13775] |
| null/white-1 | analytic | 0 [0, 0] | 0.0058534 [-0.1687, 0.1804] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| null/white-2 | full | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| null/white-2 | history | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| null/white-2 | oracle | 0.045271 [-0.2245, 0.31504] | 0.045271 [-0.2245, 0.31504] | 0.045271 [-0.2245, 0.31504] | 0.045271 [-0.2245, 0.31504] | 0.045271 [-0.2245, 0.31504] |
| null/white-2 | analytic | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |

## Five-step paired response

Score RMS is the absolute RMS of held-out twin differences. Fit RMS uses the corresponding 64 fit pairs.
Raw score pairs each supply five forecast entries. Identification compares the conditional signal with the replay
and independent-draw floors. E5 divides paired prediction error RMS by fit response RMS. An em dash means
unidentified. The prespecified primary probes and representations determine promotion.

| System | Probe | Valid/total pairs | Score RMS | Fit RMS | Signal RMS | Noise RMS | Replay RMS | Identified | A1 E5 | A4 E5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| constant/nominal-1 | visible | 32/32 | 0.057141 | 0.051346 | 0.057141 | 0 | 0 | yes | 0.52662 | 0.52631 |
| constant/nominal-1 | hidden | 32/32 | 4.3885e-18 | 3.0246e-17 | 4.3885e-18 | 0 | 0 | no | — | — |
| constant/nominal-1 | optimizer | 32/32 | 0.0039847 | 0.0038141 | 0.0039847 | 0 | 0 | yes | 0.8399 | 0.84668 |
| constant/nominal-2 | visible | 32/32 | 0.051807 | 0.050216 | 0.051807 | 0 | 0 | yes | 0.53802 | 0.53759 |
| constant/nominal-2 | hidden | 32/32 | 3.2841e-17 | 3.4833e-17 | 3.2841e-17 | 0 | 0 | no | — | — |
| constant/nominal-2 | optimizer | 32/32 | 0.0036663 | 0.0037074 | 0.0036663 | 0 | 0 | yes | 0.78912 | 0.79769 |
| constant/length-1 | visible | 32/32 | 0.0528 | 0.051784 | 0.0528 | 0 | 0 | yes | 0.62244 | 0.62197 |
| constant/length-1 | hidden | 32/32 | 4.6651e-17 | 3.6189e-17 | 4.6651e-17 | 0 | 0 | no | — | — |
| constant/length-1 | optimizer | 32/32 | 0.0034895 | 0.0038233 | 0.0034895 | 0 | 0 | yes | 0.9042 | 0.89612 |
| constant/length-2 | visible | 32/32 | 0.057498 | 0.053138 | 0.057498 | 0 | 0 | yes | 0.50491 | 0.50469 |
| constant/length-2 | hidden | 32/32 | 4.9844e-17 | 3.4971e-17 | 4.9844e-17 | 0 | 0 | no | — | — |
| constant/length-2 | optimizer | 32/32 | 0.0040393 | 0.0037252 | 0.0040393 | 0 | 0 | yes | 0.70841 | 0.70499 |
| current/nominal-1 | visible | 32/32 | 0.050971 | 0.0527 | 0.050971 | 0 | 0 | yes | 0.56481 | 0.56483 |
| current/nominal-1 | hidden | 32/32 | 2.6331e-17 | 5.2479e-17 | 2.6331e-17 | 0 | 0 | no | — | — |
| current/nominal-1 | optimizer | 32/32 | 0.0037051 | 0.0036462 | 0.0037051 | 0 | 0 | yes | 0.76987 | 0.77678 |
| current/nominal-2 | visible | 32/32 | 0.053385 | 0.055096 | 0.053385 | 0 | 0 | yes | 0.52953 | 0.52923 |
| current/nominal-2 | hidden | 32/32 | 2.2377e-17 | 3.5382e-17 | 2.2377e-17 | 0 | 0 | no | — | — |
| current/nominal-2 | optimizer | 32/32 | 0.0038877 | 0.0037999 | 0.0038877 | 0 | 0 | yes | 0.83748 | 0.84043 |
| current/smoothing-1 | visible | 32/32 | 0.027145 | 0.024711 | 0.027145 | 0 | 0 | yes | 0.36109 | 0.35365 |
| current/smoothing-1 | hidden | 32/32 | 0.19424 | 0.19381 | 0.19424 | 0 | 0 | yes | 1.0022 | 0.13622 |
| current/smoothing-1 | optimizer | 32/32 | 0.087476 | 0.099897 | 0.087476 | 0 | 0 | yes | 0.62572 | 0.64341 |
| current/smoothing-2 | visible | 32/32 | 0.024456 | 0.026323 | 0.024456 | 0 | 0 | yes | 0.61053 | 0.49854 |
| current/smoothing-2 | hidden | 32/32 | 0.19205 | 0.19366 | 0.19205 | 0 | 0 | yes | 0.99166 | 0.1236 |
| current/smoothing-2 | optimizer | 32/32 | 0.077907 | 0.099729 | 0.077907 | 0 | 0 | yes | 0.6245 | 0.63253 |
| hidden/nominal-1 | visible | 32/32 | 0.054407 | 0.0574 | 0.054407 | 0 | 0 | yes | 0.68537 | 0.61387 |
| hidden/nominal-1 | hidden | 32/32 | 0.23584 | 0.23658 | 0.23584 | 0 | 0 | yes | 0.99687 | 0.11255 |
| hidden/nominal-1 | optimizer | 32/32 | 0.0043513 | 0.0039412 | 0.0043513 | 0 | 0 | yes | 0.80649 | 0.92724 |
| hidden/nominal-2 | visible | 32/32 | 0.055561 | 0.061184 | 0.055561 | 0 | 0 | yes | 0.578 | 0.63663 |
| hidden/nominal-2 | hidden | 32/32 | 0.23539 | 0.24089 | 0.23539 | 0 | 0 | yes | 0.97718 | 0.13567 |
| hidden/nominal-2 | optimizer | 32/32 | 0.0037221 | 0.0039265 | 0.0037221 | 0 | 0 | yes | 2.6267 | 1.1497 |
| hidden/zero-1 | visible | 32/32 | 0.022866 | 0.027674 | 0.022866 | 0 | 0 | yes | 0.73517 | 0.73516 |
| hidden/zero-1 | hidden | 32/32 | 0 | 0 | 0 | 0 | 0 | no | — | — |
| hidden/zero-1 | optimizer | 32/32 | 0.01133 | 0.01276 | 0.01133 | 0 | 0 | yes | 0.57524 | 0.57521 |
| hidden/zero-2 | visible | 32/32 | 0.028282 | 0.028207 | 0.028282 | 0 | 0 | yes | 0.58572 | 0.58547 |
| hidden/zero-2 | hidden | 32/32 | 0 | 0 | 0 | 0 | 0 | no | — | — |
| hidden/zero-2 | optimizer | 32/32 | 0.011779 | 0.012095 | 0.011779 | 0 | 0 | yes | 0.46466 | 0.4647 |
| hidden/fast-1 | visible | 32/32 | 0.055657 | 0.050091 | 0.055657 | 0 | 0 | yes | 0.53067 | 0.52536 |
| hidden/fast-1 | hidden | 32/32 | 0.10277 | 0.10222 | 0.10277 | 0 | 0 | yes | 1.0053 | 0.07858 |
| hidden/fast-1 | optimizer | 32/32 | 0.0038679 | 0.0036802 | 0.0038679 | 0 | 0 | yes | 1.0873 | 0.92059 |
| hidden/fast-2 | visible | 32/32 | 0.052902 | 0.053532 | 0.052902 | 0 | 0 | yes | 0.48925 | 0.4938 |
| hidden/fast-2 | hidden | 32/32 | 0.10169 | 0.10236 | 0.10169 | 0 | 0 | yes | 0.99339 | 0.076584 |
| hidden/fast-2 | optimizer | 32/32 | 0.0035632 | 0.0037128 | 0.0035632 | 0 | 0 | yes | 1.637 | 0.60595 |
| null/nominal-1 | visible | 32/32 | 0.050575 | 0.053973 | 0.050575 | 0 | 0 | yes | 0.64594 | 0.64667 |
| null/nominal-1 | hidden | 32/32 | 3.3133e-17 | 2.3428e-17 | 3.3133e-17 | 0 | 0 | no | — | — |
| null/nominal-1 | optimizer | 32/32 | 0.0039214 | 0.003639 | 0.0039214 | 0 | 0 | yes | 0.68223 | 0.69015 |
| null/nominal-2 | visible | 32/32 | 0.050394 | 0.053691 | 0.050394 | 0 | 0 | yes | 0.55965 | 0.5594 |
| null/nominal-2 | hidden | 32/32 | 2.1499e-17 | 3.8384e-17 | 2.1499e-17 | 0 | 0 | no | — | — |
| null/nominal-2 | optimizer | 32/32 | 0.0040266 | 0.0038598 | 0.0040266 | 0 | 0 | yes | 0.7354 | 0.73879 |
| null/white-1 | visible | 32/32 | 0.05467 | 0.049286 | 0.054764 | 0.0094127 | 0 | yes | 0.55469 | 0.55542 |
| null/white-1 | hidden | 32/32 | 2.7406e-17 | 2.9926e-17 | 5.6372e-17 | 2.2161e-17 | 0 | no | — | — |
| null/white-1 | optimizer | 32/32 | 0.0038802 | 0.0038992 | 0.0037952 | 0.00057067 | 0 | yes | 4.0713 | 4.0082 |
| null/white-2 | visible | 32/32 | 0.057832 | 0.054982 | 0.054154 | 0.011189 | 0 | yes | 0.50377 | 0.50405 |
| null/white-2 | hidden | 32/32 | 3.3422e-17 | 4.0222e-17 | 3.0405e-17 | 3.6056e-17 | 0 | no | — | — |
| null/white-2 | optimizer | 32/32 | 0.003858 | 0.004076 | 0.0038178 | 0.00082376 | 0 | yes | 3.582 | 3.5961 |

### Hidden nominal comparator errors

The model columns give paired score error RMS. Each ratio divides A4 error by the reference error.
The tune-current comparison is prespecified. Best score current and ordinary smoothing are diagnostics.
Miss flags a best-score-current ratio above 0.80.

| System | Probe | A4 | S1 | A1 | S-random | A-random | persistence | linear | ema | Tune current ratio | Best score current ratio | Best ordinary ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hidden/nominal-1 | visible | 0.035236 | 0.039322 | 0.03934 | 0.028842 | 0.031975 | 0.054407 | 0.054407 | 0.054407 | S-random 1.2217 | S-random 1.2217 (miss) | persistence 0.64765 |
| hidden/nominal-1 | hidden | 0.026628 | 0.23584 | 0.23584 | 0.23584 | 0.23584 | 0.23584 | 0.23584 | 0.23584 | S-random 0.11291 | S1 0.11291 | persistence 0.11291 |
| hidden/nominal-1 | optimizer | 0.0036544 | 0.0031915 | 0.0031785 | 0.0077663 | 0.0083842 | 0.013639 | 0.012966 | 0.023805 | A1 1.1497 | A1 1.1497 (miss) | linear 0.28184 |
| hidden/nominal-2 | visible | 0.038951 | 0.035312 | 0.035364 | 0.032732 | 0.037347 | 0.055561 | 0.055561 | 0.055561 | S-random 1.19 | S-random 1.19 (miss) | persistence 0.70105 |
| hidden/nominal-2 | hidden | 0.032681 | 0.23539 | 0.23539 | 0.23539 | 0.23539 | 0.23539 | 0.23539 | 0.23539 | A1 0.13884 | S1 0.13884 | persistence 0.13884 |
| hidden/nominal-2 | optimizer | 0.0045143 | 0.0091035 | 0.010314 | 0.010901 | 0.011642 | 0.012893 | 0.01346 | 0.023138 | S1 0.49589 | S1 0.49589 | persistence 0.35015 |

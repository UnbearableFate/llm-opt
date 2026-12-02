# E-0020@2 dev calibration

Both smoke trials and the formal R4 and calibration ran from sealed commit `4db96deae9d3311695692f4bac072fb2ebfba842`. Formal runs used one Miyabi GH200 with seed 0 and the dev split. The frozen Python environment for all GH200 stages was `0c24bf4b58d2-cu130`.

## Frozen inputs for E-0021

- Peak fork LR is **6e-4**. Its final fast-arm V_end was 0.0289462778 lower than at 3e-4, exceeding the 0.005 override threshold.
- The paired noise floor is **0.000473263532261**. The frozen margin is **0.005**, set by the 0.005 floor. Slow set **V_target = 2.30152775612385** at step 2745.
- Control uses **c_mu = 0.1, alpha = 0.25, cap = 0.3**, with rank 8 and a refresh interval of 32. The winning cap was active on 0% of ramp steps, so the alternate-cap arm was skipped by the sealed rule.
- R4 ended with `steps_reached` at 6,103 steps and 99,991,552 committed tokens. Its checkpoint remains on Miyabi at `/work/xg24i002/x10041/llm-opt/runs/T-0052/calib/r4/20261202T121615-p1-prefix-r4-v2-c50a5d51-1ea6/checkpoints/step-006103`.
- The authoritative Miyabi freeze is `/work/xg24i002/x10041/llm-opt/runs/T-0052/calib/frozen.json`. Its SHA-256 matches the delivered [frozen.json](frozen.json), `0043fb19a865727705862109dee57ca530ba5d966692521b7a7ea47184682716`. [choices.json](choices.json) records the inputs to each rule.

## Final evaluations and wall time

R4 training took 458.87 s in the driver. Fork wall times are active seconds from the ledger. Each resumed fork counts the work from its own invocation.

| Arm | Result | Stop step | V_A | V_B | V_end | V_lambda | Active s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fast_1e-4 | RES-0402 | 3051 | 3.890129646 | 2.021112989 | 2.394916320 | 2.394916320 | 284.47 |
| fast_3e-4 | RES-0403 | 3051 | 3.867100648 | 1.945755668 | 2.330024664 | 2.330024664 | 258.09 |
| fast_6e-4 | RES-0404 | 3051 | 3.872260123 | 1.908282952 | 2.301078386 | 2.301078386 | 284.15 |
| slow | RES-0405 | 3051 | 3.852104547 | 1.892423260 | 2.284359518 | 2.284359518 | 299.59 |
| fastpert | RES-0406 | 3051 | 3.872209788 | 1.908281438 | 2.301067108 | 2.301067108 | 153.71 |
| tune_c0.1_a0.25 | RES-0407 | 1830 | 3.955619738 | 2.103711674 | 2.474093287 | 2.474093287 | 60.93 |
| tune_c0.1_a1 | RES-0408 | 1830 | 3.955418466 | 2.103852939 | 2.474166044 | 2.474166044 | 54.63 |
| tune_c1_a0.25 | RES-0409 | 1830 | 3.955944324 | 2.103958978 | 2.474356047 | 2.474356047 | 62.06 |
| tune_c1_a1 | RES-0410 | 1830 | 3.955708529 | 2.103912302 | 2.474271547 | 2.474271547 | 57.26 |

The four tuning forks paused at step 1830 as designed. The fast and fastpert sample-sequence digests match, and their evaluations before step 1374 agree exactly. The RV-0059 delivery check passed. The first post-kick difference at step 1525 is positive, and the maximum at step 2135 equals n_hat.

Post-kick steps and absolute V_end differences were 1525 → 5.94590396e-05, 1830 → 6.64762987e-05, 2135 → 0.000473263532, 2440 → 0.000145313567, 2745 → 7.12196465e-06, 3050 → 2.5619076e-05, 3051 → 1.12784062e-05.

## Smoke checks and PBS accounting

L4 ATT-0387-1 (RES-0360) and GH200 ATT-0386-1 (RES-0361) each passed all seven checks. R4 paused at step 100, all three 96-step forks finished, the control refresh grid and ramp-only motion checks passed, and the control and extra arms matched at 24 units. The GH200 smoke budget check passed and sized R4 at 20 min and calibration at 45 min.

The L4 smoke ran for 5 min 38 s. Its step-100 checkpoint remains available for E-0021 at `/home/yu/workspace/llm-opt-runs/T-0052/calib/smoke/r4/20261202T061011-p1-prefix-r4-v2-c50a5d51-a853/checkpoints/step-000100`.

| PBS job | Attempt(s) | Queue | Outcome | Wall time | GH200 h |
| --- | --- | --- | --- | ---: | ---: |
| 4361607.opbs | ATT-0380-1 | small-g | Smoke withdrawn before start | — | 0 |
| 4361783.opbs | ATT-0386-1 | debug-g | Smoke passed | 00:02:13 | 0.036944 |
| 4364765.opbs | ATT-0400-1 | small-g | R4 withdrawn before start | — | 0 |
| 4365969.opbs | ATT-0400-2 | debug-g | R4 passed (RES-0384) | 00:07:55 | 0.131944 |
| 4366152.opbs | ATT-0413-1 through ATT-0421-1 | small-g | Calibration passed | 00:27:20 | 0.455556 |
| **Total** | | | | **00:37:28** | **0.624444** |

Usage records U-0036, U-0054, and U-0057 charge each PBS allocation once. Queue wait varied by queue and was outside PBS wall time. The superseded revision 1 L4 R4 attempt ATT-0373-1 was cancelled at step 223 after 76.5 s.

These single-seed dev results select inputs for E-0021. The noise floor comes from one paired perturbation.

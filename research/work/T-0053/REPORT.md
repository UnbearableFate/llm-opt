# E-0021 revision 2 dev result

The sealed seed-0 dev rule returned **challenged**. Ctrl cleared the margin against extra. Its gains over fast and rand were both about 0.00007, below the frozen margin of 0.005, and its loss at slow's finish was 0.01665 higher than slow's. The dev gate kept the test split closed.

## Run identity and validation

All five arms completed 3,051 steps from the same Miyabi R4 step-6103 checkpoint on one GH200 under PBS job `4368616.opbs`. The reviewed execution commit was `0887ae7ce921fbb6667126d000e90f38a938b15b` (RV-0097), and the frozen environment was `0c24bf4b58d2-cu130`. The copied freeze matched accepted T-0052 byte for byte, with SHA-256 `0043fb19a865727705862109dee57ca530ba5d966692521b7a7ea47184682716`.

The data verification and in-job GH200 smoke gate passed. The driver summary verified paired samples and base schedules, all 12 dev evaluations per arm, and extra's match to ctrl's cost digest. All arms share sample-sequence digest `751f10b439df57f5effc8d80940596f6561ac3b94fa1b0b78d29ff7500ec7906`. Ctrl and rand each charged 132 units, and extra took 132 matched updates.

## Final dev losses and timing

Training seconds start at the end of each arm's step-0 evaluation. Driver seconds include setup and the first evaluation. Main-update time is per step, and evaluation time sums all dev evaluations.

| Arm | Result | V_A | V_B | V_end | Training s | Driver s | Setup s | Main ms/step | Eval s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| slow | RES-0419 | 3.852104547 | 1.892423260 | 2.284359518 | 280.86 | 288.47 | 6.24 | 78.09 | 43.48 |
| fast | RES-0420 | 3.872260123 | 1.908282952 | 2.301078386 | 260.04 | 267.16 | 5.74 | 72.03 | 40.75 |
| ctrl | RES-0421 | 3.872274208 | 1.908191879 | 2.301008345 | 269.79 | 276.95 | 5.79 | 72.05 | 40.05 |
| rand | RES-0422 | 3.872210226 | 1.908297422 | 2.301079983 | 270.79 | 277.95 | 5.78 | 72.20 | 40.65 |
| extra | RES-0423 | 3.936611699 | 1.937989614 | 2.337714031 | 281.01 | 288.34 | 5.94 | 76.85 | 42.01 |

| Sealed comparison | Gap, comparator minus ctrl | Required | Pass |
| --- | ---: | ---: | --- |
| Fast, final | +0.000070042 | ≥ +0.005 | No |
| Extra, final | +0.036705686 | ≥ +0.005 | Yes |
| Rand, final | +0.000071638 | ≥ +0.005 | No |
| Slow, equal time | −0.016648827 | ≥ −0.005 | No |

Ctrl finished 11.07 seconds before slow on the training clock, so the sealed equal-time rule used ctrl's final value at slow's finish. Slow's mean main step took 78.09 ms versus 72.05 ms for ctrl, and slow spent 3.43 more seconds in dev evaluation. RV-0097 flagged that same-node timing variation can materially shift equal-time comparisons. Here the comparison used two measured endpoints, and the fast and rand dev comparisons each failed independently of the clock.

## Trajectory and control diagnostics

Fast and extra agreed through step 1220. Extra had higher dev loss at every later evaluation. The table includes the ramp-window evaluations at 1525 and 1830 and shows the rise relative to fast after the matched extra updates began.

| Step | Fast V_end | Extra V_end | Extra minus fast |
| ---: | ---: | ---: | ---: |
| 1525 | 2.534180 | 2.726269 | +0.192090 |
| 1830 | 2.474323 | 2.555071 | +0.080749 |
| 2135 | 2.401058 | 2.453416 | +0.052358 |
| 2440 | 2.352480 | 2.395311 | +0.042831 |
| 2745 | 2.318456 | 2.357509 | +0.039052 |
| 3050 | 2.301344 | 2.337860 | +0.036516 |
| 3051 | 2.301078 | 2.337714 | +0.036636 |

At steps 1525 and 1830, ctrl had V_end 2.533964 and 2.474093, while rand had 2.534213 and 2.474108. Both control arms recorded 306 nonzero ramp steps with 0% cap activation. Mean cosine of the displacement with the negative gradient was 0.00543 for ctrl and −0.00102 for rand. Mean displacement norm divided by the base displacement EMA was 0.06768 and 0.06741, respectively. Ctrl spent 10.42 seconds on the recorded control components, or 3.76% of driver time. Extra spent 5.20 seconds on the matched updates.

The driver recorded times to the frozen target on its driver clock of 283.43 s (slow), 265.78 s (fast), 275.58 s (ctrl), and 276.57 s (rand). Extra stayed above the target. The full driver summary and timing diagnostics are in [decision_dev.json](decision_dev.json).

## Design trials and accounting

The initial five-arm L4 trial was stopped at 180 s when projected runtime exceeded the five-minute limit. Slow completed 96 steps, fast reached step 86, and the remaining arms and checks awaited the revised design. The interrupted run remains recorded as RES-0411.

The revised L4 rand trial (RES-0414) completed 96 steps in 100 s with all six checks passing and 24 charged units. The GH200 trial (RES-0418) completed all five 96-step arms and passed all 13 checks, with 24 matched ctrl/extra units. Its estimate requested 40 minutes for the formal job and passed the one-hour cap. Local replay reproduced both GH200 checks and the estimate after transfer.

| PBS job | Purpose | PBS wall time | GH200 h | Usage |
| --- | --- | ---: | ---: | --- |
| 4367774.opbs | Five-arm smoke | 00:03:23 | 0.056389 | U-0063 |
| 4368616.opbs | Five formal arms | 00:24:38 | 0.410556 | U-0064 |

Each allocation is charged once. The measured total was 1,681 GH200 seconds, or 0.46694 GH200 h. Formal job `4368616.opbs` ended on 2026-12-02 at 23:26:42 UTC with PBS exit 0.

## Scope and artifacts

EV-0034 records the comparisons for one seed, one order, one parent and one GH200 job. The frozen margin relied on one paired perturbation from E-0020.

The decision JSON, logs, configs and job records are retained in `/home/yu/workspace/llm-opt-runs/T-0053/formal` and `/home/yu/workspace/llm-opt-runs/T-0053/formal-admin`. The archive SHA-256 is `1b9d2c1f9f0d737fb2350ffb760149ecdc16e01f3d2c42ed132863ba9380a284`. Checkpoint payloads and block snapshots remain at `miyabi:/work/xg24i002/x10041/llm-opt/runs/T-0053/formal` for provenance and ramp audit.

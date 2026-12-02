# T-0047 · H07-P1 Gate 1

**Gate 1 failed at both ranks.** At all three R1 forks, the full AdamW arm lowered dev NLL by an identifiable amount at 128 steps. Both fixed-basis projection arms increased dev NLL relative to the fork baseline. No fork triggered a 512-step extension.

The test used Dense42M, seed 0, and the R1 data-v2 train stream. Each dev evaluation used the same 980 sequences and 1,003,520 tokens. The gate required retention of at least 0.90 at every identifiable fork, with at least two identifiable forks. The intervals below use 10,000 paired bootstrap resamples of dev sequences.

| R1 fork | Fork dev NLL | Full dev NLL at step 128 | Full improvement (95% interval) | Rank-8 retention (95% interval) | Rank-16 retention (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50M | 4.041380 | 4.018798 | 0.022582 [0.020771, 0.024409] | -0.567 [-0.623, -0.520] | -0.606 [-0.665, -0.556] |
| 100M | 3.729979 | 3.720869 | 0.009110 [0.007780, 0.010445] | -1.091 [-1.286, -0.948] | -1.116 [-1.320, -0.965] |
| 150M | 3.584983 | 3.580734 | 0.004249 [0.003454, 0.005048] | -1.231 [-1.521, -1.031] | -1.278 [-1.578, -1.073] |

The accompanying [summary.json](summary.json) contains the machine-readable final analysis, including intermediate horizons, complement and fresh-basis arms, captured fractions, and subspace diagnostics.

## Integrity checks

All 18 arms completed 128 updates. Within each fork, batch identities, clocks, backward passes and cumulative decay matched. Fork-state dev evaluations repeated bitwise and matched the Runner totals. All sampled intended-span residuals were below the 1e-5 threshold. Each full arm matched the R1 learning-rate log and passed the relative loss check at all 128 steps.

| R1 fork | Maximum replay loss relative difference | Parameter relative L2 | AdamW first-moment relative L2 | AdamW second-moment relative L2 | Original state rule at 0.01 | Maximum full-arm loss relative difference |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| 50M | 0.00013219 | 0.002131 | 0.019888 | 0.006129 | Fail (first moment) | 0.00015288 |
| 100M | 0.00010778 | 0.001305 | 0.016969 | 0.010727 | Fail (first moment and second moment) | 9.2911e-05 |
| 150M | 9.6378e-05 | 0.000530 | 0.015076 | 0.006203 | Fail (first moment) | 8.6291e-05 |

All three 321-step replays passed the sealed E-0016@3 limits. The 50M rank-8 and rank-16 maximum angles against the L4 fixed bases were 0.980° and 0.988° against a 10° limit. The 50M angle check was the only one configured. D-0052 applies the stopping threshold of 0.01 to parameter drift and retains the original moment-inclusive rule as a reported diagnostic. The branch arms used the saved R1 fork states.

## Runs and artifacts

| Run | Checkpoint steps | Attempt | PBS job | Result | Usage | GH200 seconds |
| --- | --- | --- | --- | --- | --- | ---: |
| GH200 smoke | S | ATT-0388-1 | 4364299.opbs | RES-0372 | U-0047 | 206 |
| 50M primary | 2731 → 3052 | ATT-0396-1 | 4364565.opbs | RES-0373 | U-0048 | 256 |
| 100M primary | 5783 → 6104 | ATT-0398-1 | 4364698.opbs | RES-0374 | U-0049 | 234 |
| 150M primary | 8834 → 9155 | ATT-0399-1 | 4364733.opbs | RES-0375 | U-0050 | 243 |
| Final CPU analysis | All three forks | ATT-0401-1 | — | RES-0376 | — | 0 |

Production used 733 GH200 seconds (0.20361 GH200·h). Total GH200 use including smoke was 939 seconds (0.26083 GH200·h) against the 0.5 GH200·h cap. The earlier L4 cancellation is recorded separately under ATT-0374-1 and U-0032.

The production Git snapshot was `0798202e7b949b587a224272c9af717e33e41e92` on Miyabi-G, with one GH200 per job, environment `0c24bf4b58d2-cu130`, and data manifest fingerprint `59c327ffc4cf`. Smoke RES-0372 exercised the same engine at `995cf3f799b4`. The intervening commit changes are limited to the handoff document. R1 used `04b620e6ecb2ebb2a87f9680701c1456d8447fe3` on the L4.

EV-0021 links the three production results and the final analysis. Per-attempt result manifests, PBS accounting, replay and arm logs, and evaluation inputs are in `/home/yu/workspace/llm-opt/research/artifacts/` under their attempt IDs. The final CPU analysis reproduced the 150M interim summary byte for byte. Miyabi raw outputs, including bases, window series and checkpoints, are under `/work/xg24i002/x10041/llm-opt/runs/T-0047/e16/rev3`.

The screening result covers one seed, one model and the three fixed-basis forks of its R1 trajectory. The replay crosses GPU platforms and the reported AdamW moment differences apply under that comparison.

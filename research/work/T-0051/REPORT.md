# T-0051 · E-0019@1 on Miyabi-G

Sealed commit `6ecc76bdd595eccb589ad99616902f94fdbe91fe`. Seed 0, data v2, matrix LR 0.001.
Frozen environment `0c24bf4b58d2-cu130`, GPU NVIDIA GH200 120GB, PyTorch 2.12.1+cu130, CUDA 13.0, Python 3.13.13.

All five rows completed and all 25 forks passed batch pairing. The sealed C1 rule returned `no_fingerprint`. No main row had a qualifying intermediate peak at K = 8, 16, or 32 with τ = 0.000685955226. The rule challenges H-0007 and stops the experiment with an empty set of Stage E bands.

## PBS execution

Submitted via SSH and qsub under RQ-0008. The smoke result was verified before prefix submission.

| Arm | PBS job | Attempt | Queue | Dependency | Requested | Used | Exit | Result |
|---|---|---|---|---|---:|---:|---:|---|
| smoke | 4364672.opbs | ATT-0397-1 | debug-g | - | 00:20:00 | 00:00:55 | 0 | RES-0377 |
| prefix | 4364992.opbs | ATT-0402-1 | debug-g | - | 00:18:00 | 00:12:01 | 0 | RES-0378 |
| row_b0.8 | 4364993.opbs | ATT-0403-1 | debug-g | afterok:4364992.opbs | 00:25:00 | 00:15:57 | 0 | RES-0413 |
| row_b0.9 | 4364994.opbs | ATT-0404-1 | debug-g | afterok:4364992.opbs | 00:25:00 | 00:15:32 | 0 | RES-0415 |
| row_b0.95 | 4364996.opbs | ATT-0405-1 | debug-g | afterok:4364992.opbs | 00:25:00 | 00:15:14 | 0 | RES-0416 |
| row_b0.98 | 4364997.opbs | ATT-0406-1 | debug-g | afterok:4364992.opbs | 00:25:00 | 00:15:07 | 0 | RES-0412 |
| rep_b0.9 | 4364998.opbs | ATT-0407-1 | debug-g | afterok:4364992.opbs,afterany:4364993.opbs | 00:25:00 | 00:16:10 | 0 | RES-0417 |

PBS reported 5,456 allocated seconds (1.51556 GH200·h) across all attempts using `resources_used.walltime`. The task ceiling was 7 GH200·h.

## 100M-token prefix

The prefix completed 6,104 updates and 100,007,936 tokens. The training call took 695.84 s. Restore evaluation gave dev NLL 3.71746145. The last 100 logged training losses averaged 3.69549033. The maximum logged-loss spike was 0.32325649 at zero-based logged-loss index 318.

## Sweep rows

| Row | Fork | Outcome | Updates | Pairing | Wall seconds |
|---|---|---|---:|---|---:|
| row_b0.8 | ref_b0.8 | finished | 1221 | matched | 334.20 |
| row_b0.8 | F_b0.8_K8 | finished | 1221 | matched | 153.60 |
| row_b0.8 | F_b0.8_K16 | finished | 1221 | matched | 159.64 |
| row_b0.8 | F_b0.8_K32 | finished | 1221 | matched | 136.95 |
| row_b0.8 | F_b0.8_K64 | finished | 1221 | matched | 132.86 |
| row_b0.9 | ref_b0.9 | finished | 1221 | matched | 337.88 |
| row_b0.9 | F_b0.9_K8 | finished | 1221 | matched | 151.02 |
| row_b0.9 | F_b0.9_K16 | finished | 1221 | matched | 139.18 |
| row_b0.9 | F_b0.9_K32 | finished | 1221 | matched | 131.74 |
| row_b0.9 | F_b0.9_K64 | finished | 1221 | matched | 128.84 |
| row_b0.95 | ref_b0.95 | finished | 1221 | matched | 335.29 |
| row_b0.95 | F_b0.95_K8 | finished | 1221 | matched | 145.76 |
| row_b0.95 | F_b0.95_K16 | finished | 1221 | matched | 133.07 |
| row_b0.95 | F_b0.95_K32 | finished | 1221 | matched | 132.37 |
| row_b0.95 | F_b0.95_K64 | finished | 1221 | matched | 122.88 |
| row_b0.98 | ref_b0.98 | finished | 1221 | matched | 320.60 |
| row_b0.98 | F_b0.98_K8 | finished | 1221 | matched | 145.52 |
| row_b0.98 | F_b0.98_K16 | finished | 1221 | matched | 139.76 |
| row_b0.98 | F_b0.98_K32 | finished | 1221 | matched | 134.83 |
| row_b0.98 | F_b0.98_K64 | finished | 1221 | matched | 126.63 |
| rep_b0.9 | ref_b0.9 | finished | 1221 | matched | 345.73 |
| rep_b0.9 | F_b0.9_K8 | finished | 1221 | matched | 153.44 |
| rep_b0.9 | F_b0.9_K16 | finished | 1221 | matched | 144.08 |
| rep_b0.9 | F_b0.9_K32 | finished | 1221 | matched | 136.49 |
| rep_b0.9 | F_b0.9_K64 | finished | 1221 | matched | 133.43 |

## Execution notes

All seven jobs completed on their first attempt. The replicate had an explicit prefix-success dependency as well as its dependency on the first row ending. The PBS total above covers the full allocations, including smoke and job overhead. The driver output below gives application timing for the prefix and rows.

All seven manifests matched their registered identities. Their 15 declared artifacts passed local digest verification. The fetched artifacts and PBS logs are under `/home/yu/workspace/llm-opt-worktrees/T-0051/research/work/T-0051/e0019/`. Miyabi retains the original outputs and checkpoints under `/work/xg24i002/x10041/llm-opt/runs/e0019-6ecc76bdd595/`. The prefix result records the checkpoint address and its manifest digest.

# E-0019 analysis (C1 of H-0007)

**outcome: no_fingerprint** — no frequency fingerprint: H-0007 challenged, stop

tau = 0.00069 (replicate d_K: {8: 1e-05, 16: 0.00033, 32: -0.00069, 64: -0.0001})

dL(beta, K) = mean paired excess train loss over the reference, fork steps 611..1221

| beta1 | K=8 | K=16 | K=32 | K=64 | shape | K* | margin |
|---|---|---|---|---|---|---|---|
| 0.8 | 0.01131 | 0.01443 | 0.01840 | 0.01854 | monotone_up | — | — |
| 0.9 | 0.00379 | 0.00901 | 0.01276 | 0.01570 | monotone_up | — | — |
| 0.95 | 0.00005 | 0.00265 | 0.00581 | 0.01027 | monotone_up | — | — |
| 0.98 | -0.00195 | -0.00104 | 0.00097 | 0.00294 | other | — | — |
| rep 0.9 | 0.00378 | 0.00868 | 0.01345 | 0.01580 | monotone_up | — | — |

bands for stage E: []

## Peaks and spike checks


## Secondary (not used by the rule)

| row | arm | outcome | dL 1st half | dL window | dev end - ref | phase amplitude | grad-norm line power | R_t median | wall s |
|---|---|---|---|---|---|---|---|---|---|
| row_b0.8 | F_b0.8_K16 | finished | 0.01539 | 0.01443 | 0.01407 | 0.00450 | 6.18 | 0.1462 | 160 |
| row_b0.8 | F_b0.8_K32 | finished | 0.01653 | 0.01840 | 0.01791 | 0.00948 | 11.56 | 0.1693 | 137 |
| row_b0.8 | F_b0.8_K64 | finished | 0.01843 | 0.01854 | 0.01541 | 0.01003 | 3.75 | 0.1915 | 133 |
| row_b0.8 | F_b0.8_K8 | finished | 0.01056 | 0.01131 | 0.01115 | 0.00449 | 7.11 | 0.1229 | 154 |
| row_b0.8 | ref_b0.8 | finished | — | — | 0.00000 | — | — | 0.0617 | 334 |
| row_b0.9 | F_b0.9_K16 | finished | 0.00827 | 0.00901 | 0.00612 | 0.00462 | 7.87 | 0.1439 | 139 |
| row_b0.9 | F_b0.9_K32 | finished | 0.01173 | 0.01276 | 0.00785 | 0.01327 | 2.28 | 0.1692 | 132 |
| row_b0.9 | F_b0.9_K64 | finished | 0.01481 | 0.01570 | 0.01078 | 0.01921 | 4.16 | 0.1945 | 129 |
| row_b0.9 | F_b0.9_K8 | finished | 0.00416 | 0.00379 | 0.00319 | 0.00151 | 13.67 | 0.1187 | 151 |
| row_b0.9 | ref_b0.9 | finished | — | — | 0.00000 | — | — | 0.0492 | 338 |
| row_b0.95 | F_b0.95_K16 | finished | 0.00307 | 0.00265 | 0.00176 | 0.00350 | 8.52 | 0.1390 | 133 |
| row_b0.95 | F_b0.95_K32 | finished | 0.00627 | 0.00581 | 0.00444 | 0.00581 | 3.30 | 0.1697 | 132 |
| row_b0.95 | F_b0.95_K64 | finished | 0.00994 | 0.01027 | 0.00760 | 0.01782 | 7.38 | 0.1909 | 123 |
| row_b0.95 | F_b0.95_K8 | finished | 0.00022 | 0.00005 | 0.00035 | 0.00190 | 2.88 | 0.1101 | 146 |
| row_b0.95 | ref_b0.95 | finished | — | — | 0.00000 | — | — | 0.0403 | 335 |
| row_b0.98 | F_b0.98_K16 | finished | -0.00112 | -0.00104 | -0.00191 | 0.00249 | 4.95 | 0.1280 | 140 |
| row_b0.98 | F_b0.98_K32 | finished | 0.00011 | 0.00097 | -0.00047 | 0.00522 | 5.49 | 0.1621 | 135 |
| row_b0.98 | F_b0.98_K64 | finished | 0.00227 | 0.00294 | 0.00124 | 0.00565 | 11.73 | 0.1876 | 127 |
| row_b0.98 | F_b0.98_K8 | finished | -0.00186 | -0.00195 | -0.00216 | 0.00098 | 7.47 | 0.0959 | 146 |
| row_b0.98 | ref_b0.98 | finished | — | — | 0.00000 | — | — | 0.0337 | 321 |
| rep_b0.9 | F_b0.9_K16 | finished | 0.00723 | 0.00868 | 0.00813 | 0.00327 | 3.08 | 0.1440 | 144 |
| rep_b0.9 | F_b0.9_K32 | finished | 0.01084 | 0.01345 | 0.01258 | 0.00652 | 2.07 | 0.1692 | 136 |
| rep_b0.9 | F_b0.9_K64 | finished | 0.01301 | 0.01580 | 0.01430 | 0.01175 | 5.21 | 0.1893 | 133 |
| rep_b0.9 | F_b0.9_K8 | finished | 0.00367 | 0.00378 | 0.00391 | 0.00229 | 20.11 | 0.1189 | 153 |
| rep_b0.9 | ref_b0.9 | finished | — | — | 0.00000 | — | — | 0.0492 | 346 |

prefix: complete, dev NLL {'nll': 3.717461451705621, 'sequences': 980, 'tokens': 1003520}, wall 695.8370096419239
GPU hours: {'prefix': 0.19328805823386777, 'rows': 1.240616741002248}

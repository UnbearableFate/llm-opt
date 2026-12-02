# T-0046 · Local L4 smoke

Five trials ran on one NVIDIA L4 at commit `c11de0230dda26a3bfdfe56dd5eb9a76131a85d2` from the
complete 6,103-step R4 pilot checkpoint `/home/yu/workspace/llm-opt-runs/T-0040/pilot/r4/ckpt`.
Run records were ATT-0351-1, ATT-0352-1, ATT-0353-1, ATT-0354-1, ATT-0355-1.
Each trial used 48 real updates and full v1 dev evaluations at steps 0 and 48.

Combined run time was 314.69 s
(0.087 L4·h) for 3,932,160 committed main tokens.
All five arms saw the same ordered sample IDs.
The sequence digest was `982fdb10cf003bb55cbb30193a0240c9d0b3942e806f98a398653fc9ac7ae504`.
Fast, ctrl, extra and rand had bitwise-identical model, AdamW, clock, schedule,
cursor, RNG and method state at the step-20 checkpoint.
Ctrl and rand had 5 and 5 nonzero
displacements respectively, all at steps with nonzero Δλ.

| Arm | Main step tokens/s | End-to-end main tokens/s | Peak allocated GiB | Peak reserved GiB | Wall s |
|---|---:|---:|---:|---:|---:|
| slow | 48,832 | 13,725 | 5.96 | 6.19 | 57.30 |
| fast | 48,712 | 13,609 | 5.96 | 6.19 | 57.79 |
| ctrl | 48,586 | 11,225 | 5.96 | 6.19 | 70.06 |
| extra | 48,644 | 12,669 | 5.96 | 6.19 | 62.08 |
| rand | 48,514 | 11,655 | 5.97 | 6.19 | 67.47 |

## Refresh costs

| Arm | Step | GGN products | Derivative units | h s | GGN s | Solve and basis s | Extra updates s | Allocated GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ctrl | 21 | 8 | 12 | 0.776 | 2.728 | 0.373 | — | 5.96 |
| ctrl | 23 | 8 | 12 | 0.427 | 2.668 | 0.010 | — | 5.96 |
| ctrl | 25 | 8 | 12 | 0.429 | 2.663 | 0.009 | — | 5.96 |
| rand | 21 | 8 | 12 | 0.479 | 2.738 | 0.058 | — | 5.96 |
| rand | 23 | 8 | 12 | 0.443 | 2.709 | 0.009 | — | 5.96 |
| rand | 25 | 8 | 12 | 0.442 | 2.701 | 0.009 | — | 5.96 |
| extra | 21 | 0 | 12 | — | — | — | 1.089 | 5.96 |
| extra | 23 | 0 | 12 | — | — | — | 1.102 | 5.96 |
| extra | 25 | 0 | 12 | — | — | — | 1.094 | 5.96 |

The paired ctrl overhead took 3.069×
the time of the 36 matched extra updates.
The extra arm recorded 147,456 repeated probe tokens.

The logs, summary JSON, block snapshots and checkpoints are under `/home/yu/workspace/llm-opt-runs/T-0046/l4-20261202T005915`.
These are preparation trials on a compressed path.

A separate CPU-only H07 pytest process initialized a 186 MiB CUDA context during
parts of the extra and fast trials. NVIDIA process monitoring showed GPU compute
from the H06 trial alone in the sampled intervals.

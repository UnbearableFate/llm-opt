# E-4 delivery (T-0014) · H03-P0 generator B

Run: one execution of the sealed grid at commit 61a71c363c25 (clean tree, provenance dirty=false), `--workers 12`,
34,020 runs, wall 1,354 s, cpu 16,191 s. No code or config change, no retry. Outputs in this folder:
runs.csv.gz, result.json, summary.md, provenance.json. Attempt ATT-0018-1, result RES-0014, evidence EV-0004.

## verdict_B: no_online_advantage

Predicted-cell classes: advantage 0, no_benefit 6, imprecise 0, unexercised 0. Numerical failures: 0 (all arms, all cells).

## The 6 predicted cells (gm ratio of E_final, share / comparator, 95 % CI; ratio < 1 means share is lower)

| cell | class | share/transport | share/align | share/full_ref (reference) | share engagement | lr (share, align, transport, full_ref) |
|---|---|---|---|---|---|---|
| rep4x256;d=0;s=1;r=0;none | no_benefit | 1.0009 [1.0006, 1.0013] | 1.0009 [1.0004, 1.0013] | 1.0008 [1.0003, 1.0014] | 1.00 | 0.01 (none at edge) |
| rep4x256;d=0;s=1;r=0.002;curv | no_benefit | 0.9951 [0.9932, 0.9971] | 0.9948 [0.9930, 0.9967] | 0.9942 [0.9920, 0.9965] | 0.71 | 0.01 (none at edge) |
| rep4x256;d=0;s=1;r=0.002;noise | no_benefit | 1.0001 [0.9998, 1.0006] | 1.0001 [0.9997, 1.0004] | 1.0066 [1.0041, 1.0097] | 0.27 | 0.01 (none at edge) |
| rep4x256;d=0.01;s=1;r=0;none | no_benefit | 1.0008 [1.0004, 1.0012] | 1.0005 [1.0000, 1.0010] | 1.0007 [1.0003, 1.0011] | 1.00 | 0.01 (none at edge) |
| rep4x256;d=0.01;s=1;r=0.002;curv | no_benefit | 0.9977 [0.9963, 0.9990] | 0.9977 [0.9965, 0.9990] | 0.9972 [0.9955, 0.9988] | 0.73 | 0.01 (none at edge) |
| rep4x256;d=0.01;s=1;r=0.002;noise | no_benefit | 0.9999 [0.9996, 1.0003] | 1.0000 [0.9997, 1.0004] | 1.0035 [1.0021, 1.0048] | 0.40 | 0.01 (none at edge) |

All six: lr 0.01 for all four arms, none at the grid edge. The >= 5 % benefit is excluded in every cell (every share/transport and share/align CI lower bound is above 0.99, and above 0.95 as the rule requires).
The largest observed benefit is 0.5 % (rot 0.002, curv, delta 0 and 0.01 cells). Sharing is slightly worse than transport/align (by 0.05-0.09 %) in the rot 0 cells.
Reference endpoint (share vs full_ref, not part of verdict_B): share is not >= 5 % lower than full_ref in any cell (share_beats_reference = 0) and a >= 5 % benefit over full_ref is excluded in 6/6. Ratios are 0.994-1.0066: share is 0.3-0.6 % lower in the two curv cells (rot 0.002, CIs below 1), full_ref is 0.35-0.66 % lower in the two noise cells, about equal in the rot 0 cells.

## Engagement caveat

Share engagement (fraction of refreshes with sharing active) is 1.00 / 0.71 / 0.27 and 1.00 / 0.73 / 0.40 for the cells in the table order. The two `noise` cells (0.27, 0.40) clear the 0.25 threshold but engage only weakly; in them share is within 0.02 % of transport and align, so their `no_benefit` rests on weak engagement. The four cells with engagement >= 0.71 carry the verdict.

## doc4x4 engagement

doc4x4 share engagement is 0.000-0.002 in every sigma > 0 cell (30 of 39 cells), as the brief anticipated (estimated pair gap never under tau_in). In the 9 sigma = 0 cells it is 0.91-1.00: with zero gradient noise E_final reaches 1e-10..1e-12 (the cause of the engagement, probably near-degenerate estimated factors, was not investigated). In those cells share's E_final is 2.1-48x that of transport, align and full_ref (all three comparators are lower in every one of the 9 cells); they are not predicted cells and are not part of verdict_B.

## Numerical failures, divergences, lr at the grid edge

- Numerical failures: none (cell, arm, seed, step): the list is empty. Finite divergences: 0 in every arm and cell.
- lr at the grid edge (lowest value, 0.001) for share, align, transport and full_ref: only the 3 doc4x4 sigma = 0, rot 0 cells (delta 0, 0.01, 0.1); none in the 6 predicted cells, none in the rep4x256 or het16 cells.

## Post-alignment reconstruction residual (max over runs)

- Predicted cells: align and share both <= 2.3e-4 (largest rep4x256;d=0.01;s=1;r=0.002;curv). Orthogonality error <= 4.1e-15 in every arm and cell.
- Whole grid: align 0.73 (doc4x4;d=0.1;s=0;r=0.01;curv) and share 0.59 (doc4x4;d=0.01;s=0;r=0.01;curv), both in doc4x4 sigma = 0 cells (the degenerate-factor regime above); in sigma > 0 cells it is <= 0.0089 for both, and in rep4x256 sigma = 0 cells up to 0.033 (align) and 0.14 (share). plain, transport and full_ref residuals are at machine precision (<= 4.6e-15); eo_refresh reaches 0.46 (it does not align).

## Reported, not gated (see summary.md for all 84 cells)

share vs share_random: in the six predicted cells share is 3-16 % lower than share_random (ratios 0.838-0.967), i.e. randomly drawn groups of the same sizes do worse; this is not a share-vs-transport benefit. het16 cells (sharing harm probe): share is 0.3-9 % worse than transport/align (ratios up to 1.093 at delta 0, rot 0).

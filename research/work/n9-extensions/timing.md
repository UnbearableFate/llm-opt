# T-0082 · Bounded development timing

One pinned local CPU thread, locked Python environment, project scratch, zero GPU use and zero training tokens. These were two toy invocations under 300 s each. Neither used the formal duration grid. Both timed a 24-mode deterministic prototype, a single shape setting at D=256 with the physical coefficient `r = 0.2 × 0.01/(256η₀)`, one Adam stationary cell and one aligned staircase. The 24-ensemble trial sampled p=1 at D=256 and 1,024. The 96-ensemble trial sampled the three powers at D=256 and 2,048. The former supplied a precision baseline and the latter priced the proposed setting.

| Trial | Wall s | User CPU s | System CPU s | Peak RSS KiB |
| --- | ---: | ---: | ---: | ---: |
| 24 Adam ensembles | 1.80 | 1.47 | 0.07 | 93,128 |
| 96 Adam ensembles | 10.12 | 9.78 | 0.08 | 133,916 |
| Development subtotal | 11.92 | 11.25 | 0.15 | 133,916 |

Raw outputs are retained at `/home/yu/workspace/llm-opt-runs/tmp/T-0082-meter.WzlSHH5o/timing.json` and `/home/yu/workspace/llm-opt-runs/tmp/T-0082-meter.rETtrxso/timing.json`. Both trials predate the review revisions to the shape solver iteration cap and scalar sharpness controls. The final coefficient unit gives the same physical `r` in the timed D=256 cell. Local semantic rechecks and the recorded done checks are metered separately. The handoff reports their combined cost.

## Adam precision at the proposed setting

The 24-ensemble toy projected 95% half-widths as large as 0.077 against the 0.05 tolerance. At 96 ensembles the aligned toy's drift interval was `[−0.0030, 0.0043]`, and its finite-window γ interval was `[0.9574, 1.0670]`. Using the larger of the two toy log-score standard errors per power and observable, multiply it by 1.96 and the L1 norm of the six-duration regression weights. Add the half-width from transforming the γ interval through the forecast formula.

| p | Projected half-width of total slope minus β | Projected half-width of replica slope minus β |
| --- | ---: | ---: |
| 0.5 | 0.0152 | 0.0175 |
| 1 | 0.0214 | 0.0245 |
| 2 | 0.0328 | 0.0349 |

The projection assumes the two toy endpoints represent log-score variability over the wider grid. It addresses sampling precision at this setting. The wider-grid endpoints, drift and finite-window bias remain unresolved until an evidence run. Even a narrow interval can straddle the tolerance boundary. The runner retains those results as unresolved.

## Later grid estimate

| Scope | Measured basis and scaling | Planning allowance |
| --- | --- | ---: |
| Gaussian river and sharpness | Toy slices took 0.095 s per condition. The proposed grid has five conditions at six durations and three powers, with early reruns at D=1000 and longer staircase windows. Each sharpness control uses one mode. | 30 s |
| Adam | About 0.00115 s per two-replica update pair. 53,250 update pairs including early reruns plus nine 0.625 s stationary cells, a 0.292 s checkpoint and a 0.133 s staircase give about 67 s before overhead and margin. | 150 s |
| Shape | One D=256 cell with 24 modes and four starts took 0.409 s. Final solver evaluations were 168–221 per start. Price 20 cells with 32 modes, mean D=625 and up to roughly 1,020 evaluations per start including a line search. This gives about 142 s before margin. | 300 s |
| Total | Sequential on one pinned CPU thread. The allowances are estimates with margin for setup, serialization, variable fit cost and host variation. | 480 s |

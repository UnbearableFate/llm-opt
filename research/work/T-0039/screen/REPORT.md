# H08-P1 screen (T-0039 trials, not evidence)

Runs: RUN-0364 / RUN-0365, attempt 2 each (attempt 1 failed at a full-manifest data check, 4 s; Miyabi holds
only `text.train`). Commit 394d645, `p1_h08/screen.yaml` with `--set runtime.microbatch_size=16
experiment.seed=7 optimizer.matrix.seed=7 optimizer.lr={3e-4,1e-3}`, data v1 `text.train`, GH200
(mg0004 / mg0016), 3,052 updates (50.0M tokens) each, all selected matrices in full mode, observer on
(shadows r = 8/16/32/64 on `layers.{1,4,7}.mlp.down_proj.weight`). 0.155 GH200 node·h in all (4 jobs, incl.
the 2 failed starts). Results RES-0352/0353; arrays in research/artifacts/ATT-036{4,5}-2/run/observer; analysis
`screen_analysis.py`, outputs `screen-lr*.json`.

## Training

| LR | loss @1000 / 2000 / 3050 | clipped steps | tokens/s (GH200, observer on) |
|---|---|---|---|
| 3e-4 | 4.818 / 4.398 / 4.100 | 8.2 % | 217k |
| 1e-3 | 4.721 / 4.207 / 3.854 | 1.3 % | 203k |

LR 1e-3 is stable and better at 50M tokens → used for R5. (Optimizer step ≈ 40 % of step time: h08_rowcol is
a per-parameter Python loop; adequate for P1.)

## Shadows (decision points t0 = 512 … 2816, 19 windows; window means of cos(P⊙V_r, P⊙V_full))

LR 1e-3 (3e-4 is the same picture, ~0.02–0.04 lower):

| layer | r8 | r16 | r32 | r64 | e_now at r16 |
|---|---|---|---|---|---|
| 2 (`layers.1`) | 0.484 ± 0.014 | 0.519 ± 0.019 | 0.575 ± 0.024 | 0.657 ± 0.027 | 0.943 |
| 5 (`layers.4`) | 0.490 ± 0.011 | 0.526 ± 0.014 | 0.583 ± 0.019 | 0.665 ± 0.020 | 0.937 |
| 8 (`layers.7`) | 0.581 ± 0.011 | 0.621 ± 0.009 | 0.673 ± 0.011 | 0.739 ± 0.011 | 0.823 |

(± = SD over windows.) Phases 0–512 / 512–1526 / 1526–3052 differ by ≤ 0.02.

- **Label at 0.8 is degenerate:** every window of every (layer, rank) fails (base rate 1.000, both LRs); at 0.7
  only rank 64 sometimes passes. Window-label noise is small (adjacent-window SD 0.002–0.009, within-window
  per-step SD ≈ 0.013), so the problem is the level, not noise; 0.8 stays the frozen threshold.
- **Why:** these gradients are close to full rank at 42M / 16k-token batches. A fresh rank-16 basis built from
  the current G leaves residual 0.87 (it holds ~24 % of ‖G‖²), one step later 0.94; consecutive CountSketch
  directions are nearly orthogonal (dsk ≈ 0.93). A history kept in any r ≤ 64 subspace of 512 keeps little of
  the full momentum, so the compressed update agrees with the full-momentum update at cos 0.45–0.74.
- **Allocation headroom ≈ 0:** over the budget-feasible allocations {(16,16,16), perms of (8,8,32)}, the
  per-window oracle beats fixed 16 (= uniform) by 0.0001 (1e-3) / 0.0003 (3e-4) in layer-mean window cos and by
  0 in failure count; the best static allocation in hindsight is (16,16,16). The cosine is concave in rank, so
  spreading rank evenly is already the best this budget allows. The oracle ignores lost history on rank
  switches, so it is an upper bound for any adaptive policy.

## Consequence for the plan

If R5 (v2 data, two seeds) shows the same, the source's § 4 rule applies ("若还没有差距，停止边界驱动控制器的升级")
and the statement's challenged branch holds (a simple rule — uniform / fixed 16 — achieves the same). So the
next step is experiment A = R5 cal + hold with a pre-registered headroom gate evaluated first; the forks run
only if headroom exists. Screen numbers are not evidence and are not used to fit anything.

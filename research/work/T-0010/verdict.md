# H-0010 (H03-P0) · verdict rationale: challenged

## Decision rule (source, used as it is)

Supported = full sharing reduces basis-change sensitivity **and** its online advantage is not fully
explained by correct transport / alignment. Challenged = fixing the omitted transport alone solves
the problem. Operationalised before any run in research/work/T-0010/plan.md (E-2 gates A0-A3; E-4
verdict_B, revised after RV-0009 and frozen before dispatch). The plan maps E-2 pass with verdict_B =
no_online_advantage to challenged; the online margin it registered is 5 %.

## Static half — holds (EV-0002, E-2, T-0011, commit 1c7ef40)

FP64, 48 configurations × 50 seeds, rotation of the refreshed basis inside the near-degenerate
subspace only, state held fixed. Full sharing leaves the update unchanged to rounding (max S_basis
5.3e-14 against a 1e-10 tolerance); diagonal transport and the exact full-C reference keep a median
S_basis of at least 0.105 at in-cluster ratio 1:16 and 45°; the δ = 0.1 control forms no cluster and
sharing equals transport exactly. The 90° column separates the two defects: for a 2-member cluster a
90° rotation is a permutation, which transport handles exactly and no-transport does not. Alignment
also gives S ≈ 0 here because the old basis is known, so this half cannot separate sharing from
alignment.

## Online half — fails at the registered margin (EV-0004, E-4, T-0014, commit 61a71c3)

Online quadratic, factors estimated from gradients, 84 cells × 9 arms, lr tuned per (cell, arm) on 5
seeds, 20 paired evaluation seeds, 34,020 runs, no numerical failure, no divergence.

- The source's 4×4 problem cannot exercise sharing under gradient noise: in all 30 noisy 4×4 cells
  (σ = 0.1, 1) engagement is 0.000-0.002, as trials RUN-0011/12 predicted. (The 9 noise-free 4×4
  cells engage 0.91-1.00; they are not predicted cells, see below.) The decision is carried by the
  one-sided 4×256 family, pre-registered on that ground.
- Pre-registered result: verdict_B = no_online_advantage. All 6 predicted cells are no_benefit and
  none is unexercised (engagement 1.00/0.71/0.27 and 1.00/0.73/0.40). Share vs transport and share vs
  align lie in 0.995-1.001, every CI lower bound above 0.99, so a gain of 5 % or more is excluded in
  6/6. The two noise-rotation cells engage weakly (0.27, 0.40); the four cells with engagement ≥ 0.71
  carry the verdict on their own.
- Smaller effects are resolved, in both directions. In the two curvature-rotation cells share's loss
  is 0.2-0.5 % lower than transport's and align's (δ = 0: 0.995, CI 0.993-0.997 vs transport and
  0.993-0.997 vs align; δ = 0.01: 0.998, CI upper 0.999). In the two static cells it is 0.05-0.09 %
  higher (CI lower bound ≥ 1.000). In the two noise-rotation cells no difference is resolved. So
  sharing does change the loss here, by under 1 %; the data exclude a 5 % gain, not every gain, and do
  not show equality.
- Reference endpoint (share vs exact full-C transport, not part of verdict_B): 0.994-1.007, a gain of
  5 % or more excluded in 6/6.

## Which form the challenge takes

The challenge rests on the registered 5 % margin: the online advantage the supported branch
requires is absent at that margin. The data do not show that correcting transport repaired a defect
of the untransported baseline. Transport vs plain (no V transport) has a CI below 1 in three
predicted cells, but the effect is 0.07-0.10 % (0.999); in the other three no difference is
resolved. Every pair of plain, transport, align and share lies within 0.6 % in each predicted cell.
In this regime the loss differences that transport, alignment and sharing act on are below 1 %, so
none of them has an online problem of registered size to fix; "transport alone fixes it" is not what
was observed, and "no effect on the objective" is not claimed either.

Online basis sensitivity (S_basis probe every 64 steps in the 2nd half, rotation inside the gap
groups of the current state, each arm's own V handling; per-seed run medians at the chosen lr,
seeds with at least one probe):

- Static and curvature-rotation cells: share's run median is ≤ 7.4e-16 in 20/20 seeds in three
  cells; in δ = 0.01 curvature rotation 2/20 seeds lie above 1e-6 (0.005, 0.007).
- Noise-rotation cells (engagement 0.27, 0.40): fewer seeds have a probe state (11/20 at δ = 0,
  14/20 at δ = 0.01). 4 of 11 and 4 of 14 have a run median above 1e-6, up to 0.053; the median among
  those is 0.020 and 0.027, the size of transport's.
- Transport, align and plain: median 0.025-0.028, 0.040-0.044 and 0.083-0.092 across the six cells.

So online, sharing makes the probe near zero in most seeds, not in every state: when the probe's gap
group is not an active, fully ramped cluster, sharing has not acted on it. That is weaker than E-2,
which tests a fixed state with full sharing active and finds the update unchanged to rounding. The
reduced sensitivity, where it exists, still does not show up as a loss gain of registered size.

## Reported, not gated (they bear on any later use of sharing)

- het16 (near-degenerate factor, unequal coordinates): share's loss is 0.3-9 % above transport's and
  align's (CI above 1 in 5 of 6 cells vs transport, 4 of 6 vs align); the largest costs are in the two
  static cells (5.9-9.3 %), where engagement is 0.99-1.00.
- Noise-free 4×4 cells (σ = 0, 9 cells): share engages 0.91-1.00 in all nine and its final loss is
  3.0-17.3× transport's, 2.1-13.9× align's and 2.1-47.8× full_ref's. Six of the nine have a designed
  near-degenerate pair (δ = 0 or 0.01); the separated-spectrum subset (δ = 0.1, designed gap above
  tau_out) still links at the same rate (0.91-1.00), with ratios 3.0-12.6× vs transport, 2.1-12.3× vs align and
  2.1-39.9× vs full_ref. Engagement counts a link between the 3rd and 4th estimated eigenvalues;
  with a deterministic gradient the estimated factor is not the curvature, so that link need not be
  the designed pair. These ratios describe a cost of sharing in these
  cells; what causes it (which clusters formed, and whether they were spurious) was not tested.
- Share's loss is 3-16 % below size-matched random groups in the predicted cells: spectral grouping
  is better than random grouping, but not better than no grouping.
- Under fast noise rotation (0.01 rad/step, 4×256) the arms without V transport do better:
  transport/plain 1.018-1.025 and share's loss 12-16 % above eo_refresh's. Not predicted, not gated.

## Limitations

Synthetic P0: quadratic losses on 4×4 and 4×256 matrices, FP64, one problem family carries the
decision, and that family was chosen from trials of the gap rule's engagement (not of losses). The
endpoint is the final loss after a cosine cooldown; per-arm lr tuning on a 5-value grid (no arm at the
grid edge in the predicted cells). The online sensitivity probe has no state in 9 and 6 of 20 seeds
in the two noise-rotation cells. eo_refresh reproduces only EO v0.5.0's refresh rule. Nothing here
speaks for LLM gradient statistics, where clusters may be larger (up to the 8-member cap) and
heterogeneity structured differently.

## Consequence

By the source's Go rule for P0 ("若仅修复遗漏输运即解决问题，停止新机制论证") as operationalised in the plan,
and by the constraints (P0 not supported → the theoretical claim stops; a later stage starts only
after the earlier one is supported), the spectral-cluster sharing mechanism claim stops at P0: sharing
gives no online gain of 5 % or more over storable transport or alignment where it engages, and the
sub-percent effects it does have go both ways. The next phase (H-0011, H03-P1) is not warranted by
this evidence; that call is the coordinator's.

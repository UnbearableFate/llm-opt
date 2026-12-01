# H-0010 (H03-P0) · verdict rationale: challenged

## Decision rule (source, used as it is)

Supported = full sharing reduces basis-change sensitivity **and** its online advantage is not fully
explained by correct transport / alignment. Challenged = fixing the omitted transport alone solves
the problem. Operationalised before any run in research/work/T-0010/plan.md (E-2 gates A0-A3; E-4
verdict_B, revised after RV-0009 and frozen before dispatch).

## Static half — holds (EV-0002, E-2, T-0011, commit 1c7ef40)

FP64, 48 configurations × 50 seeds, rotation of the refreshed basis inside the near-degenerate
subspace only. Full sharing leaves the update unchanged to rounding (max S_basis 5.3e-14 against a
1e-10 tolerance); diagonal transport and the exact full-C reference keep a median S_basis of at least
0.105 at in-cluster ratio 1:16 and 45°; the δ = 0.1 control forms no cluster and sharing equals
transport exactly. The 90° column separates the two defects: for a 2-member cluster a 90° rotation is a
permutation, which transport handles exactly and no-transport does not. Alignment also gives S ≈ 0
here because the old basis is known, so this half cannot separate sharing from alignment.

## Online half — fails (EV-0004, E-4, T-0014, commit 61a71c3)

Online quadratic, factors estimated from gradients, 84 cells × 9 arms, lr tuned per (cell, arm) on 5
seeds, 20 paired evaluation seeds, 34,020 runs, no numerical failure, no divergence.

- The source's 4×4 problem cannot exercise sharing: its estimated pair gap stays above tau_in, and
  engagement is 0.000-0.002 in every noisy 4×4 cell (trials RUN-0011/12 predicted this). The decision
  is carried by the one-sided 4×256 family, pre-registered on that ground.
- Pre-registered result: verdict_B = no_online_advantage. All 6 predicted cells are no_benefit and
  none is unexercised (engagement 1.00/0.71/0.27 and 1.00/0.73/0.40). Share vs transport and share vs
  align lie in 0.995-1.001, every CI lower bound above 0.99, so a ≥ 5 % benefit is excluded; the
  largest observed gain is 0.5 %. The two noise-rotation cells engage weakly (0.27, 0.40); the four
  cells with engagement ≥ 0.71 carry the verdict on their own.
- Reference endpoint (share vs exact full-C transport, not part of verdict_B): 0.994-1.007, a ≥ 5 %
  benefit excluded in 6/6.

## Which form the challenge takes

In the predicted cells transport vs plain (no transport at all) is 0.999-1.0005: in the regime where
sharing engages there is no measurable online problem for either transport or sharing to fix.
Sharing does remove the online basis sensitivity of the update (median probe 0 vs 0.025-0.09 for
transport, align, plain), but that sensitivity does not reach the objective. The source's challenge
branch ("fixing the omitted transport alone solves the problem") is met in its strong form: no fix
beyond the plain diagonal state is needed here, so the online advantage the hypothesis requires is
absent, not merely explained.

## Reported, not gated (they bear on any later use of sharing)

- Cost of sharing: in het16 (near-degenerate factor, unequal coordinates) share is 0.3-9 % worse
  than transport/align (CI above 1 in 5 of 6 cells vs transport, 4 of 6 vs align); in the noise-free
  4×4 cells, where clusters form
  without a designed degeneracy, share's final loss is 2-48× that of transport, align and full_ref.
- Share is 3-16 % better than size-matched random groups in the predicted cells: spectral grouping
  is better than random grouping, but not better than no grouping.
- Under fast noise rotation (0.01 rad/step, 4×256) the arms without V transport do better than
  transport (transport/plain ≈ 1.02; eo_refresh ≈ 12 % better than share). Not predicted, not gated.

## Limitations

Synthetic P0: quadratic losses on 4×4 and 4×256 matrices, FP64, one problem family carries the
decision, and that family was chosen from trials of the gap rule's engagement (not of losses). The
endpoint is the final loss after a cosine cooldown; per-arm lr tuning on a 5-value grid (no arm at the
grid edge in the predicted cells). eo_refresh reproduces only EO v0.5.0's refresh rule. Nothing here
speaks for LLM gradient statistics, where clusters may be larger (up to the 8-member cap) and
heterogeneity structured differently.

## Consequence

By the source's Go rule for P0 ("若仅修复遗漏输运即解决问题，停止新机制论证") and constraints
(P0 not supported → the theoretical claim stops; a later stage starts only after the earlier one is
supported), the spectral-cluster sharing mechanism claim stops at P0. The next phase (H-0011, H03-P1)
is not warranted by this evidence; that call is the coordinator's.

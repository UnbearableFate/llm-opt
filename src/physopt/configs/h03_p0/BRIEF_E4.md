# E-4 brief · H03-P0 generator B (online quadratic, FP64 CPU)

Hypothesis H-0010 (H03-P0), source docs/start/H03_degenerate_subspace_soap.md § 4 P0 生成器 B.
Manifest with the pre-registered rule: src/physopt/configs/h03_p0/arms_b.yaml. Plan:
research/work/T-0010/plan.md on branch sr/T-0010. E-2 (generator A, T-0011) is the static half.

## What it tests

The second half of the decision rule: is the online advantage of spectral-cluster sharing (B3 =
transport + alignment + sharing) explained by correct diagonal transport (B1) or alignment (B2)?
That decides verdict_B. Sharing against the exact full-C reference is a separate endpoint (exact
transport needs the full C, which a diagonal-state SOAP cannot store). A challenge needs negative
evidence: a >= 5 % benefit excluded in cells where sharing actually acted; imprecise or unexercised
cells are inconclusive. Factors are estimated from gradients (no oracle). The source's 4×4 problem
is run as specified (doc4x4), but trials showed its estimated pair gap (~0.2) never falls under
tau_in = 0.03, so sharing cannot switch on there; the decision is carried by the one-sided 4×256
family, where the left factor sees 256 columns per step and the pair is linked in 40-75 % of
refreshes. het16 probes the case where the near-degenerate factor hides unequal coordinates.

## How to run (researcher)

1. Clean tree at the dispatched commit; `uv sync --frozen` if needed.
2. `OUT=$(mktemp -d)/e4` (outside the repository), then
   `OMP_NUM_THREADS=1 uv run --frozen python -m physopt.p0.h03.gen_b --out $OUT --workers 12`
   (~34,000 runs of 0.2-0.7 s: about 4-5 CPU·h, ~25 min with 12 workers; do not raise the worker
   count — the 32 cores are shared with H00). It prints the decision block.
3. Check provenance.json: commit = dispatched commit, dirty = false.
4. `mkdir -p research/work/T-0014/e4 && gzip -k $OUT/runs.csv && cp $OUT/{runs.csv.gz,result.json,summary.md,provenance.json} research/work/T-0014/e4/`,
   commit, deliver. No code or config changes; one retry only for an infrastructure failure.
5. In the delivery: verdict_B and the class counts; for each of the 6 predicted cells its class,
   the share vs transport / align ratios with CIs, the share vs full_ref ratio (reference endpoint)
   and the engagement; the doc4x4 engagement range; any numerical failure (cell, arm, seed, step,
   cause), finite divergences, or lr at the grid edge for share, align, transport, full_ref; the
   largest post-alignment reconstruction residual of align and share.

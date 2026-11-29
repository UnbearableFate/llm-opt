# E-2 brief · H03-P0 generator A (basis-change sensitivity, FP64 CPU)

Hypothesis H-0010 (H03-P0), source docs/start/H03_degenerate_subspace_soap.md § 4 P0 生成器 A.
Criteria are pre-registered in src/physopt/configs/h03_p0/arms_a.yaml and `gen_a.criteria`; the test plan
is research/work/T-0010/plan.md on branch sr/T-0010.

## What it tests

A fixed physical state (factors L, R; full second-moment history C; first moment M) whose left factor
has a near-degenerate cluster. A refresh may return any basis inside that cluster; only the angle
theta of that basis changes. Each arm maps (state, refreshed basis) to a SOAP update; S_basis
measures how much the update moves with the angle. Expected: full sharing gives S at FP64 rounding;
diagonal transport and the exact full-C reference keep a clear sensitivity when the in-cluster
second moments differ by 1:16 (the gate; 1:4 is reported, descriptive only); at delta = 0.1 no
cluster forms (control). Any non-finite S fails the run (A0).

The 90 deg column separates the two defects: at 90 deg (k = 2) the new basis is a permutation of the
old one, so `transport` must be exact (S ~ 1e-16) while `plain` (no transport) is not.

## How to run (researcher)

1. Clean tree at the dispatched commit; `uv sync --frozen` if needed.
2. `OUT=$(mktemp -d)/e2` (outside the repository), then
   `OMP_NUM_THREADS=1 uv run --frozen python -m physopt.p0.h03.gen_a --out $OUT --seeds 50`
   (about 30 s on one core). It prints criteria.json.
3. Check provenance.json: commit = dispatched commit, dirty = false.
4. `mkdir -p research/work/T-0011/e2 && cp $OUT/{summary.csv,extras.csv,criteria.json,provenance.json,summary.md,raw.npz} research/work/T-0011/e2/`,
   commit, deliver. No code or config changes; one retry only for an infrastructure failure.
5. In the delivery: pass/fail of A0, A1, A2, A3 with their numbers; the theta = 45 and 90 deg medians of
   `plain`, `transport`, `full_ref`, `align`, `share_w0.5`, `share_w1` for ratio 16 (both sizes, rho 0);
   the median transport_err at rho 0.5; median share_bias at ratio 16.

# T-0011 · E-2 delivery (H03-P0 generator A, FP64 CPU)

Run RUN-0017 / ATT-0017-1 → RES-0012 → EV-0002 (diagnostic). Commit 1c7ef40 (dispatched design commit), tree clean,
`provenance.json`: dirty=false, commit = 1c7ef405a908…, numpy 2.5.5, OMP_NUM_THREADS=1, wall 13.4 s, 50 seeds.
Command exactly as in the manifest, OUT in a mktemp dir outside the repository; exit 0; one attempt, no retry.
No code or config change. (Only handling detail: stdout/stderr of the command went to files next to OUT, outside
the repo; criteria.json on stdout is the same content as the copied file.)

## Criteria (pre-registered in arms_a.yaml / gen_a.criteria)

| | pass | number | threshold |
|---|---|---|---|
| A0 all S finite | PASS | no non-finite config | any non-finite fails |
| A1 full sharing invariant | PASS | max S (full-sharing arms, clustered configs) = 5.27e-14 | 1e-10 |
| A2 sensitivity without sharing | PASS | min over size/rho/clustered delta of median S(transport, full_ref) at ratio 16, 45 deg = 0.105 | 0.05 |
| A3 control (delta 0.1, no cluster) | PASS | max abs diff S(share_w1) − S(transport) = 0.0 | (equal) |
| overall | PASS | | |

## Median S_basis, ratio 16, rho 0, delta 0 (clustered; summary.csv has delta 1e-4 and 1e-2, same picture)

| theta | size | plain | transport | full_ref | align | share_w0.5 | share_w1 |
|---|---|---|---|---|---|---|---|
| 45 | 4 | 0.480 | 0.183 | 0.183 | 4.48e-16 | 0.0622 | 3.82e-16 |
| 45 | 8 | 0.189 | 0.125 | 0.125 | 1.24e-15 | 0.0466 | 9.65e-16 |
| 90 | 4 | 0.679 | 3.24e-16 | 1.45e-15 | 3.09e-16 | 2.51e-16 | 2.30e-16 |
| 90 | 8 | 0.267 | 0.104 | 0.104 | 1.37e-15 | 0.0348 | 9.56e-16 |

Reading: at size 4 the left cluster is 2 (cluster sizes 1+1+2), so 90 deg is a permutation and `transport` is exact
there while `plain` is not (the separation the brief names). At size 8 the cluster is 4 (1+1+1+1+4), so 90 deg is
not a permutation: `transport` and `full_ref` keep S = 0.104 there. This follows from k = 4, it is not a failure of
the k = 2 statement. `align` and `share_w1` are at rounding (1e-15) in both sizes and angles.
Ratio 4 (descriptive only, delta 0, rho 0, 45 deg): transport = full_ref = 0.116 (size 4), 0.0578 (size 8).

## Median transport_err at rho 0.5 (delta 0; same at the other deltas to the digits shown at size 4, 45 deg)

| theta | size | ratio 1 | ratio 4 | ratio 16 |
|---|---|---|---|---|
| 45 | 4 | 0.0222 | 0.0178 | 0.0105 |
| 45 | 8 | 0.00494 | 0.00496 | 0.00463 |
| 90 | 4 | 2.62e-15 | 2.53e-15 | 2.21e-15 |
| 90 | 8 | 0.00404 | 0.00410 | 0.00323 |

## Median share_bias at ratio 16 (does not depend on theta)

| size | rho | delta 0 | delta 1e-4 | delta 1e-2 | delta 0.1 (control) |
|---|---|---|---|---|---|
| 4 | 0 | 0.183 | 0.152 | 0.185 | 0 |
| 4 | 0.5 | 0.154 | 0.163 | 0.152 | 0 |
| 8 | 0 | 0.136 | 0.122 | 0.117 | 0 |
| 8 | 0.5 | 0.118 | 0.118 | 0.127 | 0 |

Files: summary.csv, extras.csv, criteria.json, provenance.json, summary.md, raw.npz (all in this directory).

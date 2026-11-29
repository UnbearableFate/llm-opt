# T-0013 · E-0003 (H02-P0 oscillator) run report

Sealed commit 1072977c5316 (clean tree, provenance `dirty: false` for F, P, J). OUT (outside the repository, per-seed
result.json files stay there): `/home/yu/workspace/llm-opt-runs/h02-p0-1072977-qxhVdC` (path also in OUT.txt).
One attempt per arm, no retry. Runs: F RUN-0014/ATT-0014-1 (RES-0010), P RUN-0015/ATT-0015-1 (RES-0011),
J RUN-0016/ATT-0016-1 (RES-0013). Evidence EV-0003 (confirmatory). Summary: summary.json, summary.md, configs_{F,P,J}.csv.

## Verdict by the pre-registered rule: `supported`

| criterion | result | detail |
|---|---|---|
| G1 | **true** | 346 amplified F configs; clusters of 264, 79 and 3; qualifying (contain f in {0.25, 0.5}): 79 and 3; 82 amplified configs at f = 0.25 |
| G2 | **true** | all 82 G1-cluster configs match (median slope within tolerance, all 20 seeds grow); grid share matching 0.99900 (1002 graded, 0 excluded as unreliable) |
| G3 | **true** | 507 K>=4 configs where P and J differ (70 classification flips, 507 by rate), one adjacent cluster of 507; P more unstable in 331 |

## Secondary (one line each)

- **S1** amplified count at beta = 0: **0** (by beta: 0.8 -> 52, 0.9 -> 79, 0.95 -> 99, 0.98 -> 116; by f: 0.25 -> 82, 0.5 -> 0, 0.8 -> 119, 0.95 -> 145).
- **S2** band shape in K over amplified (kappa, phi, beta, f) groups: none 73, interior peak 35, peak at K = 2 72, peak at K = 64 0.
- **S3** noise, F: sigma 0.01 and 0.1 both give divergence fraction 1.0 over 346 amplified cells (slope error median 2e-14, max 0.0063/0.0063, all within G2 tolerance); stationary floor, 561/575 cells: log10 RMS/prediction median -0.004/-0.008, 99.1%/99.5% within a factor 1.5; marginal grew fraction 0.13/0.27; 95/81 decaying cells are finite-horizon endpoints only. P: 208 amplified cells, divergence fraction 0.99976 (207/208 cells all seeds grew) at 0.01 and 1.0 at 0.1, slope error max 0.016, floor 545/554 cells within x1.5 in 99.3%/98.7%.
- **S4** J-rep Floquet vs J-fresh product rate: median abs diff 0.0012 per period; J trajectories vs product rate share 1.0.
- **S5** amplified at K >= 4: F 262, P 208, J median 207; P trajectories vs Floquet share 1.0.
- **S6** balanced-dwell control Pbal over the 70 P/J flip cells: Pbal is closer to **J in 55** and closer to P in 15 (amplified: P 208, Pbal 212). J's A-dwell per 1024-step window averages 512 (range 416 to 608 over K = 4..64) against P's 384.

Also: eta_star analytic vs bisection max relative error 9.3e-16; max rho of the fixed systems 0.9999991.

## Interpretation limit (as the brief requires)

G3 shows whether two schedules with the same gap multiset and pooled age histogram differ. It does not by itself attribute
the difference to periodicity: P always gives A the short gaps (A dwells 384 of 1024 steps at K = 32), while J mixes them.
S6 is the descriptive check of that confound, and in the flip cells it points to dwell balance (Pbal sides with J in 55 of
70), not periodicity. G3 is unchanged by it.

## Process notes (not changes to the design)

- Registration: `rl run register` takes one seed and the sealed manifest requires it to be one of 0-19, but each arm is one
  process covering seeds 0-19. Each arm is registered as one run with seed 0 (as the task card said: one run per arm); the
  result manifests report `seeds_covered: 20` (0-19) in their metrics.
- The arms ran as three parallel single-threaded processes (OMP/OPENBLAS/MKL threads = 1, 3 cores in total) rather than the
  brief's OMP_NUM_THREADS=2; summarize ran with 2. No code, constants, seeds or tolerances were changed.
- OUT was created with one `mktemp -d` call (RV-0008 F4 condition).
- RES-0008 and RES-0009 are first imports of F and P that lacked `split` in the manifest (unverified, not evidence);
  RES-0010 and RES-0011 are the verified re-imports.

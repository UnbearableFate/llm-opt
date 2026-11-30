# T-0020 · E-0007 H05-P0 momentum stage: run report

Sealed design commit 79897b7 (clean tree, no code, constant, criterion, seed or tolerance changed). One run per set, one
attempt, no retry. OUT = `/home/yu/workspace/llm-opt-runs/h05-p0-79897b7-WcSgRI` (also in `OUT.txt`; the per-cell json
files stay there). Host fern02, python 3.13.14, numpy 2.5.5, 1 thread per worker, 3 workers. Wall time about 3 min
(main 169 s), under the 10 min estimate. Runs: RUN-0075 main, RUN-0076 iso, RUN-0077 n2, RUN-0078 n3 (ATT-0075-1 ..
ATT-0078-1), results RES-0069 .. RES-0072, evidence EV-0006 (level `exploratory`, my choice: the design was shaped by the
T-0016 trials).

Source tables: `summary.md`, `summary.json`, `per_cell.csv.gz`, `runs.csv.gz` in this directory.

## 1. Verdict (pre-registered rule, DESIGN.md § 6)

**Primary arm est_doc: challenged.** It has no S-cell at any kappa. Its negatives pass.

| arm | status | kappas with S (main) | S-cells main | n2 qual / exec share / refusal | n3 qual / exec share / refusal | negatives ok | S_fixed cells (descriptive) |
|---|---|---|---|---|---|---|---|
| exact_doc | challenged | 10, 100 | 11 | 383 / 0.796 / 0.204 | 560 / 0.000 / 1.000 | no | 3 at kappa 10 |
| exact_doc_cur | challenged | 100 | 1 | 383 / 0.530 / 0.470 | 560 / 0.000 / 1.000 | no | 0 |
| exact_open | challenged | 10, 100 | 17 | 383 / 1.000 / 0.000 | 560 / 0.000 / 1.000 | no | 8 at kappa 10, 100 |
| **est_doc** | **challenged** | none | 0 | 383 / 0.000 / 1.000 | 560 / 0.098 / 0.902 | yes | 0 |
| est_doc_cur | challenged | none | 0 | 383 / 0.000 / 1.000 | 560 / 0.080 / 0.920 | yes | 0 |
| est_open | challenged | 10, 100 | 3 | 383 / 0.000 / 1.000 | 560 / 0.109 / 0.891 | no | 3 at kappa 10, 100 |

Qualified counts and shares are the rule's own (exact target; n2: |a_true(t0)| <= stationary SD; n3: exact ctrl < 0.05).
Each arm's S-cell count in n2 and n3: 0, except exact_open in n2 (4 S-cells).

### n2 and n3, primary arm and probes

- **est_doc, n2** (noise re-excitation, 36 cells): 383 qualified instances, 0 executed, refusal 100 %. Its reasons are
  `pred_1step` 719 and `no_real_mode_in_window` 1 (of 720 instances): the estimator never reaches an action in n2.
- **est_doc, n3** (actuator overlap 0.02, 48 cells): 560 qualified, 55 executed, share 9.82 %, refusal 90.18 %. The limit
  is 10 %: 56 executions would still pass, 57 would fail. The primary verdict does not depend on this (no S-cells).
- **est_open, n3**: 61 of 560 executed = 10.89 % > 10 %, so its negatives fail (its n2: 0 executed). est_open is a
  mechanism probe, not decisive.
- **Exact controllers** (oracle target, not the doc's algorithm): in n2 they execute on 79.6 % (doc), 53.0 % (doc_cur)
  and 100 % (open) of qualified instances, and exact_open has 4 n2 S-cells. In n3 they refuse every qualified instance
  (`uncontrollable` 560 per arm).

## 2. S-cells as they came out (full lines with numbers: `summary.md`)

Main grid (432 cells; S needs |E| >= 5 and >= 0.5|O|, median true drop >= 0.5, mean and median net > 0, >= 75 % of E with
net > 0, mean gross above the matched random pulse):

- **est_doc, est_doc_cur: none.**
- **est_open (3, all d = 2):** d2 k100 b0.9 e0.5 s0 (acted 8 of 8 open, resolved 8, drop 0.62, net mean 84.2 med 78.5);
  d2 k10 b0.9 e0.05 s0 (15 / 15, resolved 13, drop 0.62, net mean 107 med 118); d2 k10 b0.9 e0.05 s0.001 (open 16,
  acted 12, resolved 12, drop 0.62, net mean 66.7 med 76). The drop medians sit close to the 0.5 threshold.
- **exact_doc (11):** kappa 10: d16 b0.9 e0.05 at sigma 0 / 1e-3 / 1e-2, d64 b0.9 e0.05 at sigma 0 / 1e-3 / 1e-2;
  kappa 100: d128 b0.9 e0.2 at sigma 1e-3 / 1e-2, d16 b0.9 e0.2 at sigma 0 / 1e-3, d2 b0.99 e0.2 s0.
- **exact_doc_cur (1):** d2 k100 b0.99 e0.2 s0.
- **exact_open (17):** the 11 of exact_doc plus d2 k100 b0.9 e0.5 at sigma 0 / 1e-3 / 1e-2 and d2 k10 b0.9 e0.05 at
  sigma 0 / 1e-3 / 1e-2.
- No S-cell at kappa 1000 or 1e4 for any arm. S-cells at beta 0 : none. At beta 0.99: one (d2 k100 e0.2 s0).
- **n2 S-cells (exact_open only, 4):** d2 k100 b0.9 e0.5 s0.1; d2 k10 b0.9 e0.05 at sigma 0.1 / 0.3 / 1.
  `summary.md` lists them under the heading "S-cells (main)"; they are the last four lines and are n2 cells.
- iso: reported only; no arm acted on any iso instance (see reasons), so there is nothing to score.

Descriptive S_fixed (not in the rule): exact_doc 3 cells (kappa 10), exact_open 8, est_open 3 (kappa 10, 100), others 0.

## 3. Rejection reasons (instances, `summary.md` has all lines)

Main (8640 instances per arm):

- est_doc: `pred_1step` 4797, `no_real_mode_in_window` 1849, `bootstrap` 807, executed 400, `amplitude_sign_adjacent` 239,
  `amplitude_se` 228, `pred_10step` 98, `uncontrollable` 97, `residual_correlated` 47, `probe_validation` 43,
  `transient` 20, `degenerate` 15. Of 5298 open instances it acted on 289 (E) and the estimated mode was resolved on 90.
- est_doc_cur: same, with `pred_drop` 20 in place of `transient` 20.
- est_open: executed 473 (E = 324, resolved 123), `uncontrollable` 44, otherwise as est_doc.
- exact_doc: executed 4448, `uncontrollable` 2520, `no_real_mode_in_window` 1560, `pred_drop` 87, `transient` 25.
  exact_doc_cur: executed 3281, `pred_drop` 1279. exact_open: executed 4560.
- The estimated arms lose most instances at the identification gates (`pred_1step`, `no_real_mode_in_window`,
  `bootstrap`), before any pulse is planned. Where the exact-target pulse has S-cells (kappa 10 and 100), the
  estimated pipeline acts on 5.5 % of open instances (289 of 5298) and resolves the estimated mode on 90 of those 289.

iso (2160 instances per arm): exact arms: `no_real_mode_in_window` 1920, `uncontrollable` 240. Estimated arms:
`pred_1step` 1038, `no_real_mode_in_window` 513, `residual_correlated` 320, `bootstrap` 153, `probe_validation` 79,
`amplitude_se` 32, `degenerate` 13, `amplitude_sign_adjacent` 10, `uncontrollable` 2. No iso instance executed.

n2: exact_doc executed 391, `pred_drop` 190, `no_real_mode_in_window` 120, `transient` 19; exact_doc_cur `pred_drop` 387,
executed 211; exact_open executed 600; all three estimated arms: `pred_1step` 719, `no_real_mode_in_window` 1.
n3: exact arms `uncontrollable` 560, `no_real_mode_in_window` 400. est_doc: `pred_1step` 404, `no_real_mode_in_window` 246,
`bootstrap` 100, executed 70, `residual_correlated` 62, `uncontrollable` 36, `amplitude_sign_adjacent` 17, `amplitude_se`
11, `pred_drop` 8, `probe_validation` 5, `degenerate` 1 (est_doc_cur executed 59, est_open 79).

## 4. Context arms (main grid, cells with a net time gain by the same metric; descriptive)

mzero 37 cells (kappa 10, 100); lr1.5 115 cells and lr2 128 cells (all four kappas); anderson 114 cells (all four kappas).
lr1.5, lr2 and anderson have net-gain cells at kappa 1000 and 1e4, where no pulse arm has an S-cell.

## 5. Interpretation limits (BRIEF.md) and observations

- `open` relaxes the doc's cap and transient gate and uses the lowest controllability check: a mechanism probe, not the
  doc's algorithm. `doc_cur` is the stricter cap reading (current norm only), reported beside the primary `doc`.
  S_fixed is descriptive. Anderson is uncapped. Only the fixed-preconditioner momentum stage was run; Adam's second
  moment is a later step.
- The exact arms use the true target and are not part of the primary rule. Their S-cells (kappa 10 and 100, mostly beta
  0.9) are what the pulse achieves when the mode is known; exact_open also executes on every qualified n2 instance
  (no refusal under noise re-excitation).
- `logL_100/300/500` columns in `runs.csv.gz` contain -inf or NaN where L is exactly 0 in the arm or in the base:
  153 / 155 / 203 rows are -inf and 85 / 85 / 206 are NaN of 212,160 rows. This is the origin of the 9 numpy
  RuntimeWarnings in the run log (`run.py:283`). The rule does not read these columns (hit, prehit, drop, net and
  gross are used); I did not change the code. Anyone averaging `logL_*` must drop non-finite rows.
- `n_exec` counts executions on all instances including pre-hit ones, so it can exceed `n_open` (n2 exact_open: 600 vs
  531). The rule uses E (acted among open), reported here as `n_eval`.
- Process notes: my wrapper script ran the BRIEF commands unchanged and added `rl run record` calls between sets. The
  first import of each run (RES-0065 .. RES-0068) lacked `split` in my manifest and was marked unverified; the
  evidence uses the re-imports RES-0069 .. RES-0072.

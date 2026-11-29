# H-0018 (H05-P0) verdict rationale — challenged (not supported)

Evidence: EV-0006 (E-0007/T-0020; sealed design 79897b7 after review RV-0014 passed; one run per set main/iso/n2/n3,
20 instances per cell; re-summarized from the raw per-cell results by the scientist: identical verdict, reasons and
per-cell table). Route: D-0009 (momentum stage first; primary arm = the doc § 2.4 controller as written).

## Rule (DESIGN.md § 6, pre-registered) and outcome

Supported needs S-cells of the primary arm `est_doc` at ≥ 2 distinct κ in the main grid with the negatives OK. An
S-cell judges the policy over all open instances: repeatable action, median true drop of the targeted (resolved)
mode ≥ 0.5, and faster to L/L0 ≤ 1e-3 with preparation counted, above the matched random pulse.

- `est_doc`: 0 S-cells in 432 main cells → **challenged** by the rule. Negatives OK (n2: 383 qualified, none acted;
  n3: 560 qualified, 9.8 % acted). `est_doc_cur` (stricter cap) identical: 0 S-cells.

## The doc's three "challenged" clauses, each observed (main grid, from runs.csv.gz)

1. **Only the exactly known mode works.** The oracle with the same controller (`exact_doc`) has 11 S-cells at κ 10
   and 100; `est_doc` has none. On the 2,785 open instances where `exact_doc` acted, `est_doc` acted on 262 and its
   estimated mode matched a real in-window true mode on 90.
2. **The estimate is unstable / not identified.** Of 8,640 main instances, `est_doc` stopped at the one-step
   prediction gate in 4,797, found no real mode in the window in 1,849, failed the bootstrap in 807; it acted on
   289 of 5,298 open instances (5.5 %), resolved on 90.
3. **Preparation costs more than it saves.** Where it acted, the mean gross gain was 0.3 steps against 14–20
   preparation evaluations; median true drop over acted instances 0; 2 % of acted instances net positive; mean net
   −19 steps per open instance.

## Context that bounds the reading

- Mechanism probe `est_open` (no cap, no transient gate, controllability 0.05): 3 S-cells, all d = 2 at κ 10 and
  100, median drop ≈ 0.62, but it acts on 10.9 % of qualified n3 instances (> 10 %) → also challenged. Relaxing the
  doc's constraints does not rescue the estimated controller beyond the 2-D case.
- No pulse arm, exact or estimated, has an S-cell at κ 1e3 or 1e4, while LR ×1.5 / ×2 and one Anderson step have
  net-gain cells at all four κ (115 / 128 / 114 cells; descriptive, same net metric). Doc § 6: where Anderson or an
  LR step explains the gains, the physical-algorithm claim is not kept.
- The estimated arms' refusals in n2 come from identification failure (`pred_1step` 719 of 720), not from
  recognising noise re-excitation; the exact arms act on most n2 qualified instances. "Negatives OK" therefore
  shows no false action, not a working discrimination.
- Not run: the Adam second-moment stage. Pre-registered in plan.md and D-0009: it runs only if the momentum stage
  is supported or inconclusive; adding a state block cannot repair an estimator that fails identification on the
  simpler fixed-preconditioner system, and a relaxed-cap variant would be a new hypothesis with its own gate (the
  open variant does not pass its negatives, so none is proposed).
- Evidence level recorded as exploratory by the researcher (the design was shaped by the T-0016 trials); the rule
  and all thresholds were sealed before the run and nothing was changed after it.

Conclusion in the constraints' wording: **not supported** at P0 (CPU quadratics, fixed-preconditioner momentum).

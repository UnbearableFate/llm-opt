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

1. **With the prescribed controller, only the exactly known mode works.** The oracle with the same controller
   (`exact_doc`) has 11 S-cells at κ 10 and 100; `est_doc` has none. On the 2,785 open instances where `exact_doc`
   acted, the estimate resolved the mode (matched a real in-window true mode, |cos| ≥ 0.9) on 226; `est_doc` acted
   on 262, of which 90 were resolved. (This clause is about the doc's controller; the relaxed estimated controller
   did gain in three 2-D cells, see Context.)
2. **The estimate is unstable / not identified.** Of 8,640 main instances, `est_doc` stopped at the one-step
   prediction gate in 4,797, found no real mode in the window in 1,849, failed the bootstrap in 807. Of the 5,298
   open instances, the estimated mode was resolved on 348 (336 at d = 2, 12 at d = 16); `est_doc` acted on 289
   (5.5 %), and 90 of those actions were on a resolved mode, all at d = 2. The other 258 resolved instances were
   stopped by later gates (one-step prediction 80, bootstrap 72, controllability 49, amplitude SE 39, adjacent
   sign 14, probe validation 4).
3. **No repeatable net benefit across open instances; preparation costs more than the pulse saves.** Of the 289
   open instances where `est_doc` acted, 199 targeted a mode that matches no real in-window true mode (scored as
   zero drop by design). On the 90 resolved actions (all d = 2) the pulse did reduce the true mode — 55 by ≥ 0.5,
   median 0.62 — but this did not turn into time: gross gain median 0 and mean 3.7 steps against 14–16 preparation
   evaluations (14–20 over all acted instances), net positive on 6 of 90. Over all open instances the mean net is −19 steps. The failure is the
   absence of a repeatable net speed-up, not an absence of mode reduction when the mode is resolved. No cell met
   the S-cell criteria; one main cell (d 2, κ 100, β 0.99, ηλ 0.2, σ 0) had a positive mean net (+1.5 steps) but a
   negative median (−12.5), with 5 of 15 actions gaining time.

## Context that bounds the reading

- Mechanism probe `est_open` (no cap, no transient gate, controllability 0.05): 3 S-cells, all d = 2 at κ 10 and
  100, median drop ≈ 0.62, with real net speed-ups there (net mean 67–107 steps per open instance). It acts on
  10.9 % of qualified n3 instances (> 10 %), so it fails the negatives and is challenged by the rule; that failure
  defeats overall support but not those 2-D gains. Without the doc's constraints the estimated pulse can save time
  in isolated-mode 2-D cells; no such cell exists for d ≥ 16.
- No pulse arm, exact or estimated, has an S-cell at κ 1e3 or 1e4, while LR ×1.5 / ×2 and one Anderson step have
  net-gain cells at all four κ (115 / 128 / 114 cells; descriptive, same net metric). Doc § 6: where Anderson or an
  LR step explains the gains, the physical-algorithm claim is not kept.
- Negatives: in n2 `est_doc` took no false action (0 of 383 qualified), but its refusals come from identification
  failure (`pred_1step` 719 of 720), not from recognising noise re-excitation; the exact arms act on most n2
  qualified instances. In n3 it acted on 55 of 560 qualified, near-uncontrollable instances (9.8 %): within the
  pre-registered ≤ 10 % cutoff, but these are false actions.
- Not run: the Adam second-moment stage. Pre-registered in plan.md and D-0009: it runs only if the momentum stage
  is supported or inconclusive, so it was skipped after this result. Whether an added second-moment state block
  would change identification was not measured; that it would not is an untested conjecture, not a finding. A
  relaxed-cap variant would be a new hypothesis with its own gate; none is proposed because the open variant fails
  its negatives.
- Evidence level recorded as exploratory by the researcher (the design was shaped by the T-0016 trials); the rule
  and all thresholds were sealed before the run and nothing was changed after it.

Conclusion in the constraints' wording: **not supported** at P0 (CPU quadratics, fixed-preconditioner momentum).

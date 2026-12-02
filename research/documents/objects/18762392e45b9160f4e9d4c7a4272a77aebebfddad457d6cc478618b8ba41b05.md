# H-0035 (H06-P0b) verdict rationale

**Status: supported.** This is the pre-registered rule's output (src/physopt/configs/h06_p0b/DESIGN.md § 4): G1, G2 and
G3 hold for kry8 on the fresh instances 5–9. G2 holds at its minimum, 8 of 12 cells, at κ 10 and 100 only.

## Record and provenance

- Experiment E-0013, sealed at e4962a4 after design review RV-0035 (round of 2; F1, on the slow-mode split, fixed
  at e4962a4, recheck passed). T-0032 ran it once per set (main, d128) on a clean tree at the sealed commit, with
  no retry: main 26.1 s and d128 24.5 s on 3 workers. Evidence EV-0011, from results RES-0121 and RES-0122.
  Outputs are in research/work/T-0032/e13/ (merged 19c2222). The report is REPORT.md there; its tables are
  copied from summary.md, and I checked that the gate-cell table is identical.
- Process notes from the researcher: RUN-0325 was registered with a seed outside the manifest, never started, and
  cancelled. RES-0119 and RES-0120 were imported without a split and reimported as RES-0121 and RES-0122. Neither
  affects the data.
- Exposure before sealing (DESIGN.md § 5): kry8 on instances 0–4 in E-0010 (a secondary arm there), and the dev dry
  run on 900–904 (RUN-0300, trial). No code path touched instances 5–9 before sealing. The rule and its
  thresholds are E-0010's, unchanged. kry8 replaced lr8 as the primary arm, and branch (a) was restricted to kry8.

## Numbers (summary.md, σ = 0.01, gate cells w ∈ {8, 32})

| condition | result | needed |
|---|---|---|
| G1: kry8 better than base | 12/12 (κ 10, 100, 1000), 5 of 5 wins in every cell | 8/12, ≥ 2 κ |
| G2: kry8 better than xsync_kry8 and xramp_kry8 | 8/12 (κ 10, 100), 5 of 5 wins against each in those cells | 8/12, ≥ 2 κ |
| G3: absolute benefit falls with width | 6/6 qualifying (κ, φ) pairs | ≥ 2 pairs, ⌈2/3⌉ of them |
| exact (reference for branch (a)) | 12/12 | |
| challenged (b) | no G1 cell where a placement is at least as good as kry8 | |

- kry8's median error relative to base is 0.08–0.09 at κ 10, 0.43–0.60 at κ 100 and 0.84–0.90 at κ 1000. The
  exact inverse gets 0.001–0.12.
- Against the placements, the median ratios of kry8 to xramp_kry8 are 0.22–0.34 at κ 10 and 0.75–0.87 at κ 100.
  The closest κ 100 cell is 0.870 against the 0.9 margin. At κ 1000 kry8 wins every paired instance against both
  placements, but its median ratios are 0.90–0.94 (xsync) and 0.94–0.97 (xramp), so those cells miss the margin.
  So G2 is decided by the eight κ 10 and κ 100 cells, which was known and written down before the run.
- The three instance sets agree on the decisive counts. On 0–4 (E-0010, secondary) kry8 had G1 12/12, G2 8/12
  (κ 10, 100) and G3 6/6. The dev set 900–904 gave the same counts, and so did the evidence set 5–9.

## Secondary results (reported, never set the status)

- **The cost accounting matters.** With every refresh charged (xall_kry8, as if the switch time were not known),
  kry8 wins 0 of 12 cells. With the Lanczos count, r products per refresh instead of 2r − 1, it wins 8/12, the
  same as G2. So the support rests on charging only the refreshes used during the switch. This is justified when
  the λ path is designed in advance, as it is in the doc's P1 to P3. It would not hold for a switch whose time is
  unknown.
- **The curvature directions do the work.** kry1, a basis of the current h alone with one product per refresh,
  beats base in only 5/12 cells (κ 10 and 100, ratios 0.48–0.93). kry4 beats base in 8/12 and its own placements
  in 8/12. kry8 is better than kry4 in 8/12 cells. So the gain over the history basis does not come from using
  the fresh h. It comes from the Krylov directions Hh, H²h, …. More rank helps at κ ≥ 100.
- **Mechanism: the slow modes.** The table below shows the median slow-mode error (the d/4 slowest eigenvectors)
  relative to base.

  | κ | kry8 | lr8 | exact |
  |---|---|---|---|
  | 10 | 0.10–0.11 | 0.50–0.57 | |
  | 100 | 0.51–0.66 | 0.78–0.98 | |
  | 1000 | 0.90–0.94 | 0.86–1.26 | 0.01–0.16 |

  At κ 1000, φ 0, lr8 makes the slow-mode error worse (1.26). The history basis leaves the slow modes lagging, and
  the Krylov basis reaches them in part. At κ 1000, eight Krylov directions reach only a small part of the slow
  spectrum, which is why the margin over matched compute shrinks there. This bears out the mechanism the
  H-0022 verdict proposed. I take it as a diagnostic, not a separate test.
- **lr8 replication (H-0022's primary) on 5–9.** lr8 beats base in 8/12 cells (κ 10, 100), against 5/12 on
  instances 0–4, and beats its placements in 2/12 (1/12 on 0–4). Its G1 count is sensitive to the instance draw,
  while its failure against matched compute is stable. D-0025 is not revisited. Its branch (a) depended on lr8
  missing G1 by 3 cells on 0–4, and these instances show that count is not robust. The finding that holds on both
  sets is that lr8 does not beat call-matched extra updates.
- At d = 128 (reported only): kry8 12/12 against base and 8/12 against both placements (κ 10, 100); lr8 5/12 and
  0/12.
- Other noise levels: at σ = 0, kry8 is 12/12 against base and 8/12 against its placements. At σ = 0.1, it is 11/12
  and 8/12.

## Meaning

In this P0 setup (GD base, isotropic relative gradient noise, quadratics), low-rank counterdiabatic control works
when the basis is curvature-informed. kry8 uses an 8-dimensional Krylov basis of the current domain-gradient
difference, refreshed every 32 steps and charged 2r − 1 products per refresh. It reduces the switching-lag error
at medium noise for every κ and φ tested. It beats call-matched extra GD updates by the pre-registered margin at
κ 10 and 100, but not at κ 1000, where its paired edge is under 10 %. Its absolute benefit falls as the switch
slows. So H-0022's failure is attributed to the doc § 2 basis rule (the last 2r gradient differences), not to
low-rank control as such.

For P1 the basis rule should be a Krylov or Lanczos basis built from the current h, at r = 8, with r GGN products
per refresh in a Lanczos implementation. Refreshes should run only during the designed switch. Expect the margin
over matched extra compute to shrink as conditioning worsens. LLM curvature is badly conditioned, so the P1
matched-compute arm remains the decisive comparison.

## Limits

- GD base only (Adam is not run). Isotropic relative gradient noise. Quadratics, where GGN equals the Hessian and the
  Krylov solve is close to an r-step iterative solve of the exact control. No noise in the curvature products.
- The support holds only under calls_used accounting with a known switch schedule (xall_kry8 0/12).
- G2 holds at its threshold, at κ ≤ 100 only. Five instances per cell.
- kry8 on instances 0–4 was seen before this hypothesis was written. The evidence set 5–9 was not.
- This is mechanism only ("机制成立", plan.md § 3.1). Training benefit and resource benefit are P1 questions.

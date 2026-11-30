# T-0031 · H-0035 (H06-P0b) test plan

Source: docs/start/H06_counterdiabatic_training.md § 4 P0 (algorithm § 2). Parent H-0022 was judged challenged (a) in
D-0025 (research/work/T-0026/verdict.md): only the exact inverse met G1 among exact, diag, lr4 and lr8. CPU only,
numpy float64. Envelope: this machine, < 0.1 cpu·h, no GPU, no Miyabi.

## What is already known (E-0010, instances 0–4, secondary arm, never decided anything)

kry8, the Arnoldi basis span[h, Hh, …, H⁷h] at r = 8 with 2r − 1 = 15 products per refresh, was better than base
in 12/12 gate cells and better than both of its call-matched placements in 8/12 (κ 10 and 100; κ 1000 fails G2,
kry8/xramp_kry8 about 0.96). Its absolute benefit fell with width in 6/6 pairs. So G2 sits on its threshold:
κ 100 cells have kry8/xramp_kry8 medians of E around 0.73–0.86 against the 0.9 margin. Those instances were seen
when H-0035 was written; the evidence for H-0035 is fresh instances 5–9.

## The test (one experiment, one execute task)

Reuse the sealed E-0010 core (src/physopt/p0/h06/core.py, unchanged) through a new runner
src/physopt/p0/h06/run_kry.py with its own manifest, design and brief in src/physopt/configs/h06_p0b/.

- System, path, base, noise, metric, call accounting and the "better" / "at least as good" tests are E-0010's,
  unchanged. Grid: d = 32, κ {10, 100, 1000}, φ {0, π/4}, w {8, 32, 128}, σ {0, 0.01, 0.1}; instances 5–9.
  d = 128 at σ = 0.01 is reported only. No d = 2 set (E-0010 has the trajectories).
- Primary arm kry8 (K 32, c_μ 0.1, α 1, no cap); matched xsync_kry8 and xramp_kry8; exact as the reference
  for branch (a).
- Rule (from the statement, E-0010's rule with kry8 as the primary): G1 kry8 better than base in ≥ 8/12 gate
  cells over ≥ 2 κ; G2 kry8 better than each placement in ≥ 8/12 over ≥ 2 κ; G3 absolute benefit falls with
  width. supported ⇔ G1 ∧ G2 ∧ G3; challenged (a) exact meets the G1 count and kry8 does not; challenged (b)
  G1 holds and in more than half of kry8's G1 cells a placement is at least as good; otherwise inconclusive.
- Secondary arms, reported only, chosen to answer the purpose (which basis rule P1 should use):
  - lr8 with xsync8/xramp8 replicates the parent's primary on fresh instances.
  - kry4 with its two placements is the doc's lower rank, about half the products.
  - kry1 (U = h/‖h‖, 1 product) separates "the current h" from "curvature directions".
  - xall_kry8 gives kry8's calls_all, the accounting without the known schedule.
  - A slow-mode split E_slow: the error in the d/4 slowest eigenvectors of H_λt for base, exact, kry8 and lr8.
    It tests the mechanism the parent verdict proposed, that the history basis leaves the slow modes lagging.

Cost: E-0010 main took 26 s with 17 arms on 3 workers. Here there are about 16 arms plus four trajectories per
instance, so the run is well under 0.05 cpu·h.

## Steps

1. Now: write the runner, manifest, design and tests in the execute task's worktree. Run a dev dry run on dev
   instances 900–904 as a trial (pipeline and timing only; the rule is fixed before it). Then test, review and
   dispatch to a researcher.
2. Verdict from the rule as written. If kry8 is supported, the finding for P1 is that the basis rule, not the
   low-rank formula, failed in H-0022, and P1 should use a curvature (Krylov) basis with its products charged.
   If it is challenged (b) or inconclusive on G2, the low-rank control does not clearly beat matched extra
   compute even with a good basis, and P1 should not go ahead on this mechanism without a new reason.
   Nothing in the rule changes after the run.

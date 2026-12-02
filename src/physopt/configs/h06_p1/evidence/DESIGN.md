# E-0021 · H06-P1 evidence (H-0036)

Scientist: scientist-H1.6.2.1 (T-0040). Execute task T-0053. Code: src/physopt/experiments/h06_p1_evidence.py
on the T-0046 driver src/physopt/experiments/h06_p1.py; job ops/miyabi_h06_p1.{pbs,sh}. Manifest arms.yaml;
run instructions BRIEF.md; tests tests/h06_p1_evidence (rule, configs, test-split path) and tests/h06_p1 (driver).

## Question

From the shared R4 checkpoint (data v2, 100M tokens at λ = 0.2), does the Krylov/Lanczos low-rank
counterdiabatic control (r = 8, every refresh that serves the ramp kept, GGN products charged) make the fast
λ ramp end better than the fast ramp alone, than the same number of extra plain updates, and than a random
direction in the same basis, and at equal wall time come close to or beat the slow ramp?

## Inputs (fixed before this experiment)

- **R4**: E-0020's step-006103 checkpoint of `p1_prefix/r4_v2.yaml`, built once on Miyabi GH200 (E-0020
  revision 2, constraint 36adc0c) and read in place; the driver checks its RunSpec digest and clock. Every arm
  starts from it.
- **frozen.json** from E-0020 (T-0052), copied unchanged: fork peak LR, margin m, V_target, control
  (c_μ, α, cap, r = 8, K = 32). The job writes the five arm configs from it (`configs`); `decide` refuses a run
  whose recorded config differs from that derivation.
- Data v2 (`src/physopt/configs/data/v2.json`, fingerprint 59c327ffc4cf); dev for the rule, test once (below).

## Arms (one GH200 node, one process at a time, in this order)

| arm | λ ramp | method | config |
|---|---|---|---|
| slow | w = 0.6 (steps 610–2441) | AdamW | h06_p1/slow.yaml + frozen |
| fast | w = 0.1 (steps 1373–1678) | AdamW | h06_p1/fast.yaml + frozen |
| ctrl | w = 0.1 | AdamW + control δ = −α·Δλ·U(C+μI)⁻¹Uᵀh on layers.3.mlp.up_proj, 11 refreshes 1345…1665 | ctrl.yaml + frozen |
| rand | w = 0.1 | ctrl's basis and refreshes, coefficients ‖a‖·z/‖z‖ | rand.yaml + frozen |
| extra | w = 0.1 | per ctrl refresh, as many extra AdamW updates on the probe sequences as ctrl's charged units | extra.yaml + frozen, `--match-control ctrl` |

Each fork: 3051 steps × 16,384 tokens (49.99M), re-warm 5 % to the peak, cosine to 10 %; evaluations of the full
dev A and B splits every 305 steps and at 3051. All arms see the same sample sequence (the driver's summary
checks it, and that extra's units equal ctrl's).

## Rule (code: `decide`, `value_at_wall`)

V_end = 0.2·V_A + 0.8·V_B at step 3051 (H06 doc § 5). m = frozen margin.

1. ctrl better than X ⇔ V_end(ctrl) ≤ V_end(X) − m, for X = fast, extra, rand (dev).
2. Equal time with slow, on the training clock (wall time since the end of the arm's step-0 evaluation, so
   process setup is not counted): W = slow's training-clock time at its step-3051 evaluation; V_ctrl(W) =
   ctrl's V_end linear in its training-clock time between the bracketing evaluations (its final value if it
   finished within W). Condition: V_ctrl(W) ≤ V_end(slow) + m (dev).
3. If 1–2 all hold: the final test split, opened once on the local L4 from the five step-3051 checkpoints
   through the driver's own evaluator (`test-eval`), must give V_test(ctrl) < V_test(X) for X = fast, extra, rand.
   A marker written before the first access makes an interrupted opening refuse a second one.

**supported** ⇔ 1, 2 and 3 hold. **challenged** otherwise; a dev failure decides without opening the test
split. The verdict names the failed conditions and reads the diagnostics (below); a challenge is diagnosed, not
scaled up (H-0036).

Secondary (never set the status): the driver summary (time to V_target, excess-loss area, F_A, overhead,
units), the ramp-window evaluations at 1525 and 1830, and for ctrl and rand on the ramp steps the cap-active
share, mean cos(δ, −g) and mean |δ|/EMA; ctrl's control-time share of its wall time; per arm the setup
seconds, main-update seconds per step and evaluation seconds, read beside the equal-time gap.

## Choices and their reasons

- **One node, sequential arms** (the draft had one node per arm): the equal-time condition compares wall times,
  so slow and ctrl run on the same GPU in the same job. Each arm is its own process; order puts extra after ctrl
  (it reads ctrl's records).
- **Training clock includes the evaluations and the step-1344 checkpoint, not process setup**: every arm does
  the same 11 later evaluations and checkpoint, so they add the same cost and control overhead is what differs.
  Setup (model build, R4 load, step-0 evaluation) is excluded because slow runs first and may start colder
  (RV-0060#F1); the job also hashes all train/dev files before slow, which warms the page cache.
- **One platform**: R4, the E-0020 calibration (LR, m, V_target, control) and these forks all run on GH200,
  so the noise floor behind m was measured where the comparisons are made; the comparisons are among forks of
  one parent in one job. The test check is a short evaluation (~5 min) of the five final checkpoints on the
  local L4 (the Miyabi copy of v2 has no test split); all five are evaluated there, so it is within platform.
- **Test split only after a dev pass, once**: the method is frozen (frozen.json); a dev failure already decides,
  so the split stays closed for later work. The access is logged (`final_test_access` events).
- **Platform trials (DOC-0106)**: the L4 trial uses the 96-step random-direction arm and
  the accepted local step-100 parent. This exercises the control path absent from E-0020's
  three-arm smoke. RES-0411 measured 89 s for slow and E-0020 measured 97 s for ctrl.
  Allow about two minutes for rand, with a 240-second GPU timeout. Verify its resolved
  config, all metrics and evaluations, both refreshes, positive charged units and ramp-only motion.
  The earlier interrupted five-arm trial remains a partial result. The GH200 smoke runs
  all five arms from the formal parent, checks paired samples, schedules, ctrl/rand refresh
  and motion, and matches extra units to ctrl. Both platform gates precede formal dispatch.
  The formal job repeats the full GH200 smoke check against the accepted freeze.
  `walltime_estimate` sizes the formal walltime from the GH200 smoke by event counts (setup once per arm,
  3051 steps; on w = 0.1 arms 11 refresh-grid steps and 1 ramp-end step, each priced from its own smoke steps;
  12 evaluations, 2 checkpoints), × 1.5; over 1 h stops the task.

## Limits

One seed, one data order, one parent; m rests on one paired perturbation (E-0020). A supported result says the
control beats these controls at this scale on this lineage, not that the margin holds across seeds.

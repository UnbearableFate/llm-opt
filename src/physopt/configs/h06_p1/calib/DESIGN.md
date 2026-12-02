# E-0020 · H06-P1 dev calibration (H-0036) — revision 2: Miyabi GH200

Revision 2 (constraint 36adc0c, 2026-12-02: the local L4 runs only tests and smokes; GPU runs over 10 minutes go
to Miyabi). The stages, rules and code of revision 1 are unchanged; they now run on one Miyabi GH200 node as two
PBS jobs (`r4`, then `calib`), after a smoke stage run locally and on GH200 (trials). Revision 1 never ran
(its one local attempt was cancelled before any result).

Scientist: scientist-H1.6.2.1 (T-0040). Execute task T-0052. Code: src/physopt/experiments/h06_p1_calib.py on the
T-0046 driver src/physopt/experiments/h06_p1.py. Manifest arms.yaml; run instructions BRIEF.md; tests
tests/h06_p1_calib (rules) and tests/h06_p1 (driver).

## Purpose

Fix, on the dev split and before any evidence run, the values the H-0036 evidence experiment (E-b, Miyabi
GH200) needs: the fork peak LR, the decision margin m, V_target, and the control setting. Also produce the
formal R4 prefix once (it is the shared start of E-b; reused, not rerun). None of these runs is evidence for or
against H-0036; they choose parameters by rules written here, and E-b's rule uses the outcomes unchanged.

Background: H06 doc § 3 (base LR in {1e-4, 3e-4, 6e-4}; control grid; 10M-token tuning branches), § 5
(V_target "fixed by an independent pilot"), H-0035/D-0028 (Krylov basis, r = 8, used-refresh accounting).
Data v2 (RQ-0004): R4 + one fork use 75M of 500M text and 100M code train tokens; no sequence repeats.

## Stages and rules (one Miyabi GH200 node, one process at a time; dev evaluations only)

1. **R4.** `physopt run --config src/physopt/configs/p1_prefix/r4_v2.yaml` (T-0034 entry, data v2): 6103
   steps, 99.99M tokens, λ = 0.2, AdamW peak 3e-4, 5 % warmup, cosine to 10 %.
2. **Base LR.** fast arms (w = 0.1, AdamW only) at peak 1e-4, 3e-4, 6e-4, full fork (3051 steps, re-warm 5 %,
   cosine to 10 % over the fork). Rule: lowest V_end at T; keep 3e-4 unless another LR is lower by more than
   0.005 (`choose_lr`). Reason for the tie rule: 3e-4 is the prefix's LR, and 0.005 is the margin floor below.
3. **Noise floor, margin, V_target** at the chosen LR. `slow` (w = 0.6). `fastpert`: the chosen fast arm
   branched at its step-1344 checkpoint, with a seeded Gaussian kick of relative norm 1e-3 added to the
   controlled block just before step 1374 (the first step with λ > 0.2). n̂ = max over evaluations after 1374
   of |V_end(fastpert) − V_end(fast)|; **m = max(0.005, 2·n̂)**. **V_target = slow's V_end at step 2745**
   (45M fork tokens; slow then passes at 2745 and 3050 if its curve is monotone).
4. **Control setting.** Four ctrl branches from the same step-1344 checkpoint (the last step before the first
   executed refresh; all w = 0.1 arms are identical there), c_μ ∈ {0.1, 1} × α ∈ {0.25, 1}, r 8, K 32, cap 0.3,
   stopped at step 1830 (8.0M tokens: the ramp 1373–1678 plus 152 steps; an evaluation step). Rule: lowest
   V_end at 1830 (`choose_control`; ties in grid order). If the pick's cap is active on more than half of its
   306 ramp steps, run the pick with cap 1.0 (`tune_cap1`) and keep the cap with the lower V_end at 1830.
   r = 8 is fixed by H-0036; K = 32 is the doc's fixed value. The doc's K = 16/64 checks are not run.
5. **Freeze.** OUT/frozen.json: lr, margin, n̂, V_target, control (c_μ, α, cap, r, K), R4 checkpoint path.

The rules are code (`choose_lr`, `noise_floor`, `margin`, `choose_control`, `cap_active_fraction`) and the
stage order is enforced by OUT/choices.json (a recorded choice cannot change).

## Recorded

Per run (driver): eval.jsonl (V_A, V_B, V_end, V_λ, wall), metrics.jsonl (per step, incl. control norms,
cap flag, cos(δ, −g), refresh diagnostics and costs), block snapshots, result.json, ledger. Calibration:
choices.json, frozen.json, configs/<arm>.yaml (resolved).

## Choices and their reasons

- **Selection on dev, then E-b also reports dev.** The selection bias from four control branches is bounded by
  the margin (2·n̂ ≥ the paired noise of a tiny perturbation); E-b adds a one-time test-split direction check.
- **Tuning at the branch length 8.0M tokens** (doc: 10M-token branches): ends at the first evaluation step after
  the ramp plus 150 steps; the doc's 10M would end between evaluations.
- **Base-LR selection on the fast arm**: the decisive comparisons are among w = 0.1 arms; tuning the baseline,
  not the method, is the conservative direction. The control gets four 0.49M-token-step branches; the base gets
  three full forks.
- **One noise sample.** n̂ is a single paired perturbation (max over 7 evaluations), doubled. It is a floor for
  "differences this small are noise", not a confidence interval; the verdict says so.
- **Platform.** All calibration runs on GH200, as E-b's forks do, from the same R4: the choices, the noise floor
  behind m and V_target come from the platform E-b compares on. Runs: `ops/miyabi_h06_p1_calib.pbs` with
  `H06_STAGE=r4`, then `H06_STAGE=calib` (ops/h06_p1_calib_stages.sh lists the commands; one process per arm).
- **Trials first** (not evidence): stage `smoke` locally on the L4 (~3 min) and as a GH200 job: a 100-step R4
  (`--stop-after-steps`), then 96-step fast, ctrl and extra smoke forks from it (calib/smoke/*.yaml: the formal
  arms with steps 96, K 8, evals every 48). `smoke_check` must pass: the R4 checkpoint at 100, all three forks
  complete, ctrl refreshes exactly on its grid and moves the block only on ramp steps, extra runs ctrl's units.
  On GH200 it also sizes the two jobs' walltimes: measured unit costs (setup, ordinary step, extra cost of an
  event step, evaluation, checkpoint; R4 per-step time) times their counts in the formal jobs (`arm_counts`:
  e.g. a full fork 3051 steps, 11 refresh-grid steps and 1 ramp-end step (each priced from its own smoke
  steps), 12 evaluations, 2 checkpoints; a tuning branch 486, 11 + 1, 2, 1), × 1.5; over 1 h (r4), 2 h
  (calib) or 2.25 h together stops the task. The L4 smoke gates on the functional checks only (its timings
  are not GH200's). Before each submission the GH200 time already used (all attempts) plus the requested
  walltimes must stay within 2.5 GH200·h.

## Limits

One seed, one data order. The calibration does not test H-0036; it fixes E-b's parameters.

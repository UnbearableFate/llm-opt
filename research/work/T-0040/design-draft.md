# H06-P1 (H-0036) design draft — to be frozen after the S0 pilot on the decided data

Status: draft. Numbers marked ⟨pilot⟩ are fixed by the stated rule from the S0 pilot before any method arm is
run; nothing else changes after the pilot. Driver: src/physopt/experiments/h06_p1.py (T-0046, a1af00d).

## Fixed choices (and why)

| choice | value | reason |
|---|---|---|
| start | R4 final checkpoint (100M tokens, λ = 0.2, AdamW 3e-4) | doc § P1; T-0034 config, data version per RQ-0004 |
| fork length | T = 3051 updates × 16,384 tokens (50M budget, whole steps) | doc § P1 |
| fork LR | re-warm: 5 % warmup to peak, cosine to 10 % over the fork | doc § 3 schedule rule applied per run; R4 ends at 10 % of peak, so a continuation without re-warm would barely move |
| peak LR | ⟨pilot⟩ from {1e-4, 3e-4, 6e-4} | doc § 3; rule below |
| controlled block | `model.layers.3.mlp.up_proj.weight` | doc § 2 "第 4 层 FFN up" = 4th of 8 layers (0-based index 3) |
| basis | Lanczos from the current h, r = 8, products charged r_eff per refresh | H-0035 / D-0028 |
| refreshes | grid 1 + 32k; run those whose cache serves a step with Δλ ≠ 0 (fast: 1345 … 1665, 11) | D-0028 "Meaning"; H-0036 statement |
| h | per-domain token-mean gradient difference of the block on the step's main batch (4 units) | doc § 2 step 1 |
| curvature | GGN of step t's weighted loss on 2 A + 2 B sequences of the batch (FP32) | doc § 2 step 2 |
| extra arm | per executed refresh, units = r_eff + 4 extra AdamW updates on the probe sequences, current LR, no weight decay, LR clock fixed | doc § P1; H-0036 "等调用的额外普通更新对照照旧" |
| rand arm | ctrl's U and refreshes; a → ‖a‖·z/‖z‖ | doc § P1 |
| evals | every 305 steps (≈5M tokens) and at T: full dev A and B | doc §§ P1, 5 |
| seed | 0, one lineage; same sample order in every arm (verified by the summary) | doc § P1 |

## Pilot rules (S0; base arms only, local L4, dev split)

1. Peak LR: fast arm at 1e-4, 3e-4, 6e-4. Choose the lowest V_end(T); if the best is within 0.005 of 3e-4's,
   choose 3e-4 (the prefix's LR).
2. At the chosen LR: slow arm, and fast_pert = fast with a relative 1e-3 Gaussian perturbation of the block at
   t = 1374 (seeded). Noise floor n̂ = max over evals after 1374 of |V_end(fast_pert) − V_end(fast)|.
   Margin m = max(0.005, 2·n̂).
3. V_target (secondary metric) = the pilot slow arm's V_end at the eval of t = 2745 (45M tokens).

## Control tuning (S2, calibration on dev, local L4)

From the chosen-LR fast pilot's checkpoint at t = 1344 (common parent of all w = 0.1 arms), four branches
c_μ ∈ {0.1, 1} × α ∈ {0.25, 1} (r 8, K 32, cap 0.3), stopped at t = 1830 (8.0M tokens; ramp 1373–1678 plus
152 steps). Pick the lowest V_end at 1830. If the pick's cap is active on more than half of its ramp steps, also
run it with cap 1.0 and keep the better. The ctrl, extra and rand arms of S3 use the pick.

## Evidence (S3, Miyabi GH200, sealed)

R4 from the sealed commit, then slow, fast, ctrl, rand (parallel, one node each) and extra after ctrl
(it reads ctrl's per-refresh units). All arms on GH200.

## Decision rule (H-0036; primary metric doc § 5)

V_end = 0.2·V_A + 0.8·V_B on dev at T. "ctrl better than X" ⇔ V_end(ctrl) ≤ V_end(X) − m.
Equal time with slow: W = slow's total elapsed wall time; V_ctrl(W) = ctrl's V_end at W, linear in elapsed time
between its two bracketing evals (V_end(ctrl) if ctrl finished within W). "Close to or better" ⇔
V_ctrl(W) ≤ V_end(slow) + m.

- **supported** ⇔ ctrl better than fast, than extra and than rand, and close to or better than slow, on dev;
  and on the final test split (used once, after freezing) V_test(ctrl) < V_test(X) for X ∈ {fast, extra, rand}.
- **challenged** ⇔ not supported (H-0036). The verdict names the failed conditions and the diagnosis
  (direction: cos(δ, −g), drift vs. predicted displacement from the block snapshots; cost: overhead share).

Secondary (never set the status): time to V_target (two consecutive passes), ∫[V_end(t) − V_target]_+ dt in
wall time, V_A, V_B, F_A, the ramp-window evals, ctrl's overhead share, a wall-matched extra arm if run.

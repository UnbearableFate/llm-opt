# T-0039 · H-0031 (H08-P1) test plan

Source: docs/start/H08_information_budget_transition.md § 4 (with § 2.1–2.2 for the algorithm), the H-0031
statement, docs/constraints.md, docs/plans/p1-merge-plan.md (R5 is H08-only; low-rank probe T-0035 and fork
executor T-0036 are reusable). P0 (H-0030, D-0030) holds at the engineering layer only, so P1 tests only the
engineering claim: risk prediction and budget allocation. No phase-transition wording.

## What has to be shown (gates, used as stated)

- **G-pred.** On the held-out seed's trajectory, the frozen ≤5-coefficient risk model predicts window failure
  better than "current residual only" (PR-AUC difference, block-bootstrap CI excluding 0). A size/gradient-norm
  baseline (log2 rank, log ||G||, layer dummies) is added; if it does as well, the model "only predicted layer
  size/gradient norm" → challenged.
- **G-alloc.** At the same persistent-state hard byte cap, adaptive risk allocation beats the strongest of fixed
  rank 16, AdaRankGrad-style residual threshold, and AdaPM-style static allocation, at both pre-specified
  held-out checkpoints. (Uniform allocation = fixed rank 16 here: the three matrices have the same shape, and
  rank 16 is the fixed point nearest the cap.)
- Supported = both. Challenged = the model only matches the residual or size/gnorm baselines, or a simple rule
  does as well as adaptive (this includes "no headroom": full vs rank 16 gap too small for any allocation to
  differ). The primary online endpoint and margin are frozen in the fork experiment's manifest before forks run.

## Fixed design facts

- Model/data: Dense 42M (8 layers, width 512, FFN 1376, 32k vocab), FineWeb-Edu v1 `text.train`, seq 1024,
  16,384 tokens/update, deterministic. v1 train text is ~25M unique tokens, so a 0.1B prefix sees it ~4 times
  (framework limit, reported).
- Optimizer (all arms): source § 2.1 — Adafactor-style row/col second moment (β2 0.95, bias-corrected, floor)
  for matrices, full second moment for vectors; EMA momentum β1 0.9 without bias correction; decoupled weight
  decay; global clip as in the framework. Compressed history only on the selected matrices
  `layers.{1,4,7}.mlp.down_proj.weight` (layers 2/5/8, 512×1376, U on the 512 side); every other parameter keeps
  full momentum. One LR schedule for every arm (forks inherit the parent's) — deviation from "tune LR per
  method", justified because only 3 small matrices differ between arms.
- Refresh every 128 real updates at global steps ≡ 0 mod 128: Gaussian range finder (oversampling 8) + QR +
  small SVD of QᵀG, fixed seeds; transport M ← U_newᵀ U_old M; no power iteration. Decisions at the same steps,
  before the refresh, so a rank change takes effect with the new basis.
- Budget: Σ over the 3 matrices of 4[r(m+n)+m+n] at r = 16 → feasible allocations are (16,16,16) and the
  permutations of (8,8,32); rank 64 is unreachable under the cap (shadows still track 8–64 offline).
- Features (P0 form, minus constants): e_now (residual at t0−1 vs the current rank-r basis), e_4 (mean e_now
  over the last 4 decision points), dsk (mean 16-d CountSketch gradient-direction change over [t0−128, t0)),
  log2(r/512). Basis age and K are constant here and dropped. Label: mean cos(P⊙V_full, P⊙V_r) over
  [t0, t0+128) < 0.8 (0.8 frozen only after the screen's noise check).
- Controller: source § 2.2 rules (up after 2 risks > 0.5, down-eligible after 4 risks < 0.1, 256-step cooldown,
  risk/added-bytes order, frees lowest risk first, reject when unfundable), as in src/physopt/p0/h08/alloc.py.
- Residual threshold arm = the same controller with the 1-feature residual logistic fitted on the same
  calibration data (a calibrated threshold on e_now). Static arm = the feasible allocation with the lowest
  calibration-seed failure rate, fixed for the fork. MLorc-style reference = momentum stored as a rank-16
  randomized SVD, recompressed every step (reference only, not in the gate).

## Steps (cheapest first)

1. **Prep (researcher): the H08 optimizer and the offline shadow observer** — modes full / lowrank(r) /
   mlorc(r) / none, rank changes at refresh, full→lowrank by projection or from zero, persistent-byte
   accounting, bitwise resume; observer logs per-step cos/relerr/residual/CountSketch/‖G‖ for ranks 8–64 on the
   3 matrices against the same-flow full reference using the optimizer's own P_t; R5 and screen configs. CPU
   tests + L4 smoke.
2. **Screen (trial, ~0.05B tokens).** Moved to Miyabi GH200 (2026-12-02: the shared L4 was busy, and this is
   also the GH200 test of the new optimizer before formal runs): two 3,052-step runs with shadows, LR 3e-4 and
   1e-3, seed 7 (independent of R5 seeds 1/2), ATT-0364-1 / ATT-0365-1, analysis screen_analysis.py.
   Read: failure base rate per rank/layer, window-label noise near 0.8, feature ranges, full vs rank-16 cos gap
   (headroom). Freeze threshold and features, or stop early if labels are degenerate / no headroom.
3. **Experiment A = E-0018 (T-0050, Miyabi): R5 prefixes** on data v2 (user decision RQ-0004), seeds 1 (cal)
   and 2 (hold), 6,103 updates each, LR 1e-3 (screen), shadows on, checkpoints 1536/2560/3584/final. After the
   screen (D-0044) the first gate is **headroom**: oracle gain of any budget-feasible allocation over fixed 16
   (G_cos ≥ 0.01 or G_fail ≥ 0.05 on a seed). No headroom on either seed → challenged, no forks. Otherwise
   G-pred on the hold seed (risk vs residual-only vs size/gnorm, block-bootstrap PR-AUC CIs), then forks.
   Analysis src/physopt/experiments/h08_p1a.py, manifest src/physopt/configs/p1_h08/e18_arms.yaml.
4. **Prep (researcher), parallel to 3: controller arms and fork configs** on the T-0036 executor.
5. **Experiment B (Miyabi): forks**, 2,048 steps from the 2 hold-seed checkpoints: full reference, fixed 16
   (= uniform), adaptive, residual threshold, static, MLorc-16; plus fixed 16 from zero at one checkpoint.
   Reference momentum rides along only for measurement; a separate memory run without it. Random allocation is
   added only if adaptive shows an advantage. → G-alloc.
6. Verdict, review, deliver.

Cost: GH200 Dense42M runs at ~290k tok/s (E-3); ~0.7B tokens total ≈ 1–2 GH200·h with overheads, inside the
P1 node budget (100 GPU·h) and the ~8 GPU·h envelope. Screen and smokes on L4 (not counted).

**Verdict wording (RV-0055 note 1).** If E-0018 ends in "no headroom", the verdict says the headroom is the
offline direction-cosine proxy on the full-momentum flow (an approximate upper bound: carry-over after a rank
switch decays at β1 0.9), not an NLL result; G-pred is then descriptive only. Before analysis, each arm must pass
the manifest checks (steps_reached, 6,103 steps, 99,991,552 tokens, observer rows to 6,102; RV-0055 note 2).

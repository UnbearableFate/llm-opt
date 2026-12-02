# T-0038 · Test plan for H-0007 (H02-P1): a momentum-dependent refresh-frequency fingerprint in Dense 42M

Owner: scientist-H1.2.1. Source: docs/start/H02_preconditioner_resonance.md § 2–5 (P1 in § 4). Parent verdict:
D-0005 (H02-P0 supported, with the limit that P vs J alone does not isolate periodicity). Revision 1, written before any
P1 number exists.

## 1. Decision rule (as stated in H-0007; used as it is)

- **Supported** = all four: (C1) the instability peak position in K moves with β1; (C2) age-matched P and J differ
  repeatably; (C3) that P/J difference is not removed by the 2607.20548 per-step QR repair that includes the current
  gradient; (C4) the winning configuration reproduces on two new seeds.
- **Challenged** = no frequency fingerprint: only F/J differences, monotone "staler is worse", or an artificial large
  spike. The resonance explanation then stops, even if ordinary limiting/clipping helps.
- Otherwise inconclusive.

The numeric operationalisation of C1–C4 (thresholds, metric, windows) is written into each experiment's manifest before
that experiment's numbers exist; § 5 gives the intended form.

## 2. Fixed recipe (every arm)

- Model Dense 42M (8 × 512 / 1376, tied, SwiGLU, RoPE, RMSNorm; 41,689,600 params), data v1 FineWeb-Edu `text.train`,
  dev split for evaluation, seq 1024, 16 sequences = 16,384 target tokens per update. FP32 params with BF16 autocast;
  optimizer arithmetic FP32 with TF32 off (matmul precision `highest`); deterministic kernels.
- Matrix parameters: **Shampoo with a refresh scheduler** (new research optimizer, § 3), math equal to EO v0.5.0
  `Shampoo`: EMA momentum β1, Kronecker factors L, R updated every step with bias-corrected `shampoo_beta` 0.95,
  ε 1e-8, `p_root_inv` 4, spectral scale from the current factor traces (this is the fixed grafting rule), decoupled wd
  0.1. Blocks: max edge 1024 (1376 → 1024 + 352). Other parameters: AdamW (0.9, 0.95), wd 0.1. Global clip 1.0.
- LR: 2 % linear warmup over the 100M prefix horizon, then constant (min_lr_ratio = 1) through the prefix and every
  fork. P1 is a mechanism scan in the stable segment (source § 3); no cooldown.
- Why Shampoo, not SOAP: Shampoo applies the preconditioner to an explicit momentum, d = P m (the P0 system), and the
  source restricts S to Shampoo. SOAP confirmation is a P2 requirement (source § 4 P2), not P1.

## 3. Engineering (prep task, local only)

ScheduledShampoo (registered research optimizer) with: event schedules F / P / J / S (source § 2 table; δ = K/4;
1024-step windows; schedule seed independent of init seed); stored preconditioners replaced only at events (eigh of the
current factors, which include the current gradient; K = 1 equals stock EO Shampoo); S blends d = (1−α)P_old m + α P_new m,
α = min(1, j/4); QR-repair mode after 2607.20548 Alg. 2 (each step, after the factor update with the current gradient:
Q ← QR(L Q) warm-started, eigenvalue estimate diag(QᵀLQ)), with a switch for basis-only repair (eigenvalues held until the
next event); diagnostics (per-block age, events, R_t at events from the same m, update RMS, eigh/QR time, failures);
fork helpers that change β1 and the schedule at a fork; checkpoint/resume of all of it. Tests, L4 smoke and L4 timing.

Measured trial (RUN-0348, L4, synthetic SPD): one full refresh of all 42M blocks costs 0.37 s batched eigh (0.83 s
looped); one batched QR repair of all blocks 0.36 s. On L4 a QR-repair arm therefore roughly doubles step time.

## 4. Stages and gates (cheapest first)

| stage | what | tokens | where | gate / decision it feeds |
|---|---|---|---|---|
| A | prep task: optimizer, schedules, diagnostics, fork helpers; unit/contract tests; L4 smoke + timing | ~5M | L4 | code fit to run |
| B | calibration experiment: GH200 smoke + throughput per mode; LR screen from scratch (matrix LR 3 magnitudes in [1e-4, 1e-1], ≤ 8 short runs, β1 0.9, F K = 10); paired-noise probe | ≤ 150M | Miyabi | prefix LR; GH200 cost per stage; noise level for τ |
| C+D | prefix 100M from scratch (seed 0, β1 0.9, F with K_p = 10, a value outside the grid, SOAP's reference frequency) → 16 F forks β1 ∈ {0.8, 0.9, 0.95, 0.98} × K ∈ {8, 16, 32, 64}, 20M each (1,221 steps), same batches; per β1 one K = 1 (refresh every step) reference fork; one replicate row on a shifted data stream for the noise threshold | 100M + ~500M | Miyabi | **C1**. No fingerprint (all rows monotone within τ, or spike-only) → challenged, stop. Else pick two bands |
| E | two bands × {F, P, J, J′ (2nd schedule seed), S} + {P, J} with QR repair, 6 full windows (6,144 steps ≈ 100.7M) each | ~1.4B | Miyabi | **C2**, **C3**; winner |
| F | winner (P and J at the winning band) on two new seeds: new 100M prefix each + forks | ~0.6B | Miyabi | **C4** → verdict |
| (G) | 110M re-check of the winning mechanism only if C1–C4 hold; a separate step, not part of the gate | — | — | — |

Total ≈ 2.6B tokens, consistent with the node estimate (≈ 15 GPU·h on GH200, envelope 15 GPU·h; node cap 100 GPU·h).
GH200 Dense42M AdamW runs at 290k tokens/s (E-0014); Shampoo with refreshes is to be measured in B and the estimates of
C–F re-derived from it before each is sealed. Formal runs on Miyabi from sealed commits only; local L4 for tests and
smoke (constraints 2026-12-02). Pbal (balanced-dwell periodic [K−δ, K+δ, K+δ, K−δ], D-0005 limit) is an optional extra
arm in E, decided when E is designed.

## 5. Intended form of the criteria (finalised in each manifest before numbers)

- Primary quantity per fork: excess loss over the K = 1 reference at the same β1, ΔL(β, K) = mean training loss over
  the fork's second half (same batches in every fork, so paired) minus the reference's. Secondary: dev NLL at fork end,
  spike count, grad-norm power at the refresh frequency, phase-folded loss by age, R_t.
- Noise threshold τ from the replicate row (paired differences between the two data streams).
- C1: a row β has a fingerprint peak at K* if ΔL(β, K*) exceeds ΔL at every larger K by more than τ and exceeds the next
  shorter K (K = 1 reference for K* = 8) by more than τ; C1 holds if ≥ 2 rows have peaks, their K* differ, and K* is
  monotone in β1. A peak that disappears when the ±50 steps around the largest single spike are removed is spike-only.
- C2: |P − J| on the primary quantity over complete windows exceeds the J − J′ schedule-seed difference by a factor set
  from B, with the same sign in both bands or in ≥ 4 of 6 windows. C3: the same P − J difference under QR repair keeps
  its sign and at least half its size. C4: both new seeds give the same sign beyond their own J − J′.

## 5a. Open items (log)

- 2026-12-02 · Data. Locked v1 `text.train` has 25.0M tokens (T-0003 report), so one 200M lineage (100M prefix +
  100M fork) would repeat it 8 times, and overfitting would confound dev NLL and the loss dynamics. RQ-0004 asks the user
  for a v2 build from the same FineWeb-Edu file with a 0.5B train quota (dev/test/probe identical to v1). Stages B–F wait
  on the answer; the prep task (T-0045) does not.
- Stage B sketch (finalised after the T-0045 smoke shows the update RMS): one shared LR for the Shampoo and AdamW parts
  (the spectral-scaled Shampoo update has O(1) element RMS, as in 2607.20548's RMS matching), three values a factor 3
  apart chosen from the measured update RMS, 20M tokens from scratch each, F K = 10, β1 0.9, same warmup as the prefix;
  extend by one value if the best is at an edge; at most 8 runs. Pick the lowest dev NLL; within 0.01, the smaller LR.
  GH200 timing of F K = 8, F K = 64, `every`, `qr_full`, 20 + 200 steps each, to re-derive C–F costs.

- 2026-12-02 · Stage A done: T-0045 accepted and merged (0db9ac3; merge check passed: h02_refresh + optim suites).
  `shampoo_refresh` equals EO Shampoo bit for bit at K = 1 (one block). L4 smoke: an event costs 0.36–0.42 s; a QR
  repair step costs about as much as an event (0.41 s), so `qr_*` arms run at the speed of `every` (~22k vs 41–46k
  tokens/s on the L4).
- 2026-12-02 · Stage B designed: E-0017 / T-0048 at f120492 (driver `experiments/h02_p1/calib.py`, manifest
  `configs/h02_p1/calib/arms.yaml`): `gpu_tests` on GH200 first; LR ladder 1e-4…1e-1 in half decades, round 1
  3e-4/3e-3/3e-2, then neighbours of the best until bracketed (≤ 8 runs); AdamW part fixed at 1e-3; choice = smallest
  LR within 0.01 nats of the best dev NLL at 20M; timing of F K=8, F K=64, every, qr_full K=16. Runs on v1 (20M < one
  epoch), so it does not wait on RQ-0004. Design review RV-0052 requested.

- 2026-12-02 · RQ-0004 answered by the user: option A, widened (text.train 0.5B, code.train >= 100M from the same two
  codeparrot files; dev/test/probe byte-identical to v1; R1/R2/R4 and later P1 use v2). D-0043. Prep T-0049 builds v2
  and copies it to Miyabi. R2 (stage C) and every H02 fork use v2.
- 2026-12-02 · E-0017 design review RV-0052 passed at 531c52a after fixes (bugs inside the optimizer no longer count as an
  unstable LR; at_edge flag). T-0048 dispatched, design sealed.
- 2026-12-02 · Data v2 ready: T-0049 accepted (manifest `src/physopt/configs/data/v2.json`, commit 2db42db, fingerprint
  59c327ffc4cf; text train 488,283 sequences of 1024 = 30,517 updates, so prefix + all forks of C–E read no batch twice;
  dev byte-identical to v1). Miyabi copy `/work/xg24i002/x10041/llm-opt/data/59c327ffc4cf/v2`. Miyabi jobs now go
  through `ssh miyabi-g` + qsub (RQ-0008: MCP registration removed by the user).
- 2026-12-02 · Stage C+D drafted as E-0019 / T-0051 (driver `experiments/h02_p1/sweep.py`, manifest
  `configs/h02_p1/sweep/arms.yaml`, recipe `configs/h02_p1/sweep/gh200_prefix.yaml`), before any number of it exists.
  Jobs: GH200 `smoke` (whole pipeline at toy length) → `prefix` (6,104 updates, one checkpoint, dev NLL) → rows
  β1 ∈ {0.8, 0.9, 0.95, 0.98} (every-step reference + F K ∈ {8,16,32,64}, 1,221 updates each, same batches) →
  replicate row β1 0.9 on the next 1,221 batches. The prefix spec has final_checkpoint false and one scheduled
  checkpoint, so forks save none (no deletions needed). C1 as § 5, made exact: dL = mean paired excess over fork
  updates 611–1221; τ = max_K |dL(0.9,K) − dL_rep(0.9,K)| (not 2×: C1 already needs ≥ 2 rows); a diverged arm has
  dL = +∞; spike check on the paired excess (±50 updates around its largest spike removed from every arm of the row);
  outcomes holds / no_fingerprint (challenged) / no_momentum_shift and not_evaluable (inconclusive, stop); bands =
  largest-margin row, then largest margin with another K*. LR, GPU-hour cap and walltimes wait on E-0017.
- 2026-12-02 · E-0017 gate failed at 531c52a (ATT-0368-1, 37 s of GPU): nvc++ from the nvidia/25.9 module broke torch
  Inductor's C++ builds; the S-blend test's atol was below its own FP32 read-back resolution. Revision 2 (job script
  uses /usr/bin/gcc, g++; test atol adds the read-back resolution; gate needs the exact expected counts) passed
  RV-0063 and was sealed at d498c0f; T-0048 re-dispatched from gpu_tests. The fix is merged into T-0051 as well.
- 2026-12-02 · E-0017 gate passed at d498c0f (ATT-0372-1: 17 passed, 1 skipped, 165 deselected). Revision 3 (manifest
  lists concrete arm names; result manifests importable by rl: arm split/config as declared, repo-relative artifacts
  with blake2b digests, 2c5a77e) passed RV-0066; T-0048 re-dispatched at 2c5a77e. Same manifest writer merged into
  T-0051 (64f0867, import test; E-0019 CUDA test passed on the L4 in 24 s) and the E-0019 brief drafted with a queue
  section for the Miyabi backlog (smoke on debug-g, prefix/rows on debug-g or short-g by measured walltime, rows
  queued afterok behind the prefix; 50f0f63).
- 2026-12-02 06:15 UTC · **Paused by the user (via the coordinator): finish submitted jobs, submit nothing new.**
  State at the pause:
  - T-0048 / E-0017@3 (researcher-T-0048): two jobs queued on debug-g, left to finish: 4361647 `lr_3e-4`
    (ATT-0381-1, 20 min, est. start 19:22 JST) and 4361649 `timing_F_K8` (ATT-0382-1, 10 min, est. start 15:41 JST),
    output `/work/xg24i002/x10041/llm-opt/runs/e0017-2c5a77e1e16b/`. Not submitted: the rest of round 1 (`lr_3e-3`,
    `lr_3e-2`), `timing_F_K64`, `timing_every`, `timing_qr_full_K16`, later LR rounds, `summarize`.
  - T-0051 / E-0019@1 (draft, not sealed, held by me), branch sr/T-0051 at 50f0f63: code, tests, manifest and brief
    ready; missing the matrix LR (`gh200_prefix.yaml`, 0.003 placeholder) and the GPU-hour cap and walltimes, all
    from E-0017's summary.
  - Next on resume: researcher fetches/imports the two finished arms, checks they import as evidence, submits the
    remaining E-0017 arms (debug-g), runs `summarize`; I accept T-0048, merge into T-0051, set LR, cap and walltimes,
    `rl experiment set E-0019`, `rl task test T-0051`, design review, dispatch. Stages E, F follow (plan § 4).

- 2026-12-02 · Coordinator authorized resumption. E-0017 accepted at 6b19ffa (EV-0019,
  EV-0020). Five LR arms selected matrix LR 0.001 at final dev NLL 4.25337. Four timing
  arms estimate 1.246 GH200 h of training for C+D and 6.968 for C–F. Allocation for E-0017
  including both gate runs and the QR timeout was 0.374 GH200 h. MSG-0215 records retention.
  The calibration archive is in the main checkout at `research/work/T-0048/e0017/` with
  report `research/work/T-0048/REPORT.md`. T-0051 design 4f8c9c3 uses the selected LR,
  18 min for the prefix and 25 min per row. Local semantic checks covered 28 CPU cases
  and the CUDA case separately. RV-0071 reviews the design before dispatch (D-0053).

- 2026-12-02 · E-0019 accepted (T-0051, mainline 5bccb35). The four main momentum rows and
  the alternate-cursor replicate completed all 25 paired forks. The maximum disagreement on the
  replicate row gave τ = 0.000685955226. No main row had an intermediate peak at K = 8, 16 or
  32. EV-0033 records `no_fingerprint`; Stage E has no candidate bands. The C1 stop rule
  ended the sweep before P/J, QR repair or independent-seed confirmation. D-0071 is the draft
  verdict challenging H-0007 on the tested Dense42M configuration, submitted for review RV-0096.
- The permanent local archive is `/home/yu/workspace/llm-opt-runs/T-0051/e0019-6ecc76bdd595`.
  Its 228 SHA256SUMS entries and the 15 declared artifact digests were checked at acceptance.
  The archive contains the report, both analyses, all seven job directories and PBS logs.
  Raw checkpoints remain on Miyabi. MSG-0305 and MSG-0308 record retention and release authority.

- 2026-12-02 · RV-0096 passed. Final verdict D-0071: H-0007 challenged. The stop applies to
  this single Dense42M training prefix at matrix LR 0.001 and the tested periods 8, 16, 32, 64.
  The grid doubles at each point and the sweep had no positive control for recovering a narrow
  band between points. At β1 = 0.98, K = 8 and 16 had lower paired training loss than the
  every-step reference (differences −0.00195 and −0.00104). These secondary observations
  coexist with the absence of a qualifying peak. Smoothing and clipping remain untested.

## 6. Known limits of the design

- The QR control removes basis staleness and also shrinks the refresh jumps. A P/J difference that vanishes under QR
  is not specific to staleness; it says the known fix removes the effect, which is enough to stop the resonance claim
  (H-0007's rule). The basis-only variant keeps scale jumps at the events and doubles as the source's
  "basis change vs scale-only change" ablation.
- One seed per sweep cell (source § 4: diagnostic budget, not independent validation).

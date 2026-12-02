# Prep spec · H06-P1 fork driver and Krylov counterdiabatic control (T-0040, H-0036)

Read first: docs/start/H06_counterdiabatic_training.md §§ 2, 4 (P1), 5; research/work/T-0031/verdict.md
("Meaning" paragraph: the P0b method to reproduce); research/work/T-0034/BRIEF.md (R4 prefix entry);
src/physopt/services/{krylov,probes}.py (T-0035); src/physopt/experiments/p1_forks.py (T-0036);
research/work/T-0040/pilot/pilot.py (a throwaway pilot that already forks R4 with a λ ramp and evaluates
dev; reuse ideas, not its shortcuts such as mutating `runner.config` between steps).

Put the code in src/physopt/experiments/h06_p1.py (or a small package), configs in
src/physopt/configs/h06_p1/, tests in tests/h06_p1/. Do not change the default behaviour of the Runner or
of any existing entry point; any Runner extension must be opt-in and covered by a test that the old path is
unchanged.

## 1. Fork, path and schedule

- Start: a complete checkpoint of `p1_prefix/r4.yaml` (restore model, AdamW state, cursor, RNG, clock).
  Fork length: T = 3051 real updates (50M-token budget, whole steps), 16 × 1024 tokens, 8 A + 8 B per
  batch as in R4. All arms consume the identical sample-id sequence (verify and record it).
- λ_t = λ_w(u_t), u_t = (t − 0.5)/T, λ_w(u) = 0.2 + 0.6·clip((u − (1 − w)/2)/w, 0, 1); w = 0.1 (fast) or
  0.6 (slow). Δλ_t = λ_{t+1} − λ_t, with λ_{T+1} from the same formula. Step t's loss is
  (1 − λ_t)·mean_A + λ_t·mean_B (per-domain valid-token means, as R4 does with fixed weights).
  Test λ_t + λ_{T+1−t} = 1 and the ramp step sets (fast Δλ ≠ 0 on t = 1373..1678).
- LR: peak `lr` (config; default 3e-4), linear warmup over the first 5 % of fork tokens, cosine to 10 % of
  the peak at the fork's end, as a function of fork-committed main tokens. Extra updates never advance it.
- Base optimizer: the R4 AdamW unchanged (betas 0.9/0.95, eps 1e-8, wd 0.1 on matrices, global clip 1.0).

## 2. Arms (one config each; method parameters in the config, not in code)

`slow` (w 0.6), `fast` (w 0.1), `ctrl`, `extra`, `rand` (all w 0.1). One active method per run.

### ctrl (doc § 2 with the H-0035 basis rule)

Controlled block B = `model.layers.3.mlp.up_proj.weight` (4th of 8 layers; 1376 × 512).

- Refresh grid t_k = 1 + 32k (K = 32). Refresh k serves steps t_k .. t_k + 31. **Execute refresh k iff some
  step it serves has Δλ ≠ 0** (fast: k = 42..52, 11 refreshes; this includes the last pre-ramp one at 1345).
  Other refreshes are skipped and cost nothing. The cached vector is used for at most K steps.
- At an executed refresh step t, at the pre-update θ_t:
  1. h_t = g_B − g_A for block B: unclipped gradients of the per-domain token-mean NLL over this step's
     main batch (8 A and 8 B sequences). Any extra forward/backward this needs is control cost (count it).
     It must not alter `.grad` of the main step, the optimizer, cursor, clocks or main RNG.
  2. Probe set: a fixed subset of this step's batch, 4096 tokens = the first 2 A and first 2 B sequences.
  3. GGN operator on the probe for block B: G v = Jᵀ H_ℓ J v with per-token softmax-CE Hessian
     H_ℓ = diag(p) − ppᵀ, token weights (1 − λ_t)/N_A for A and λ_t/N_B for B (the curvature of step t's
     loss). FP32, no autocast. One product = one call of the operator; count JVP/VJP and forward passes.
  4. Lanczos (`services.krylov`, symmetric=True) from h_t with rank r = 8: basis U (r_eff ≤ 8 columns,
     first column h/‖h‖), C = the projected tridiagonal (UᵀGU from the recurrence: r_eff products, no
     second pass). Zero or non-finite h, or r_eff = 0 → control off until the next refresh.
  5. μ = c_μ·max(tr(C)/r_eff, 1e-8); a = (C + μI)⁻¹Uᵀh; cache v = U a. Non-finite values, a failed
     solve or a normalised residual > 1e-3 → control off for this cache (log the reason).
- Every step t with an active cache: δ_t = −α·Δλ_t·v (a parameter displacement, **not** multiplied by LR),
  clipped to ‖δ_t‖ ≤ cap·EMA_t, where EMA_t is the 0.9-EMA of ‖base AdamW displacement of block B‖
  (the gradient part only: θ_after − θ_before·(1 − lr·wd); no decay, no control). Apply δ_t after the
  AdamW step. Adam moments only see the real weighted gradient; weight decay is applied once (by AdamW).
  Defaults: c_μ 0.1, α 1, cap 0.3, r 8, K 32 (config; cap may be null = off; tuning will vary
  c_μ ∈ {0.1, 1}, α ∈ {0.25, 1}).
- Track the EMA in **every** w = 0.1 arm (observational), so that fast, ctrl, extra and rand are bitwise
  identical up to step 1344 and one pre-ramp checkpoint can parent all of them (tuning branches use this).

### extra (same extra derivative budget, plain updates)

- At each refresh step the ctrl schedule executes (same t_k), after the main update, run n_k extra AdamW
  updates of the whole model, each on that refresh's probe set (same 4 sequences), loss
  (1 − λ_t)·mean_A + λ_t·mean_B, global clip 1.0, the current LR, **weight decay 0 for these updates**
  (so cumulative decay per main batch equals the main arm), Adam moments and step count updated as in a
  normal step. The LR clock and committed main tokens do not move; count the tokens as repeated exposure.
- n_k = the control's cost at refresh k in units of one forward + reverse pass over 4096 tokens: one GGN
  product = 1 unit; the h computation = (its extra forward+reverse tokens)/4096 units; round the total up.
  For a fixed method this is a constant per refresh (e.g. r_eff + 4 if h takes one extra full-batch pass);
  derive it from the ctrl implementation, write the rule in the config, and also report the wall-time
  ratio of the ctrl overhead to the extra-update overhead.

### rand (same subspace, same refreshes, random coefficients)

- Run the ctrl refresh exactly (same cost), then replace a by ‖a‖·z/‖z‖, z ~ N(0, I_{r_eff}) from a
  dedicated, checkpointed generator (seeded from the run seed and k). Everything after (Δλ scaling, cap,
  cache) as ctrl. Log ‖a‖, ‖a_rand‖ and cos(Ua, Ua_rand).

## 3. Evaluation, logs and outputs

- Evaluate at fork step 0, every 305 steps (≈5M tokens) and at T: full dev A and dev B (v1 dev splits,
  1024-token sequences), V_end = 0.2·V_A + 0.8·V_B and V_λ = (1 − λ_t)V_A + λ_tV_B. Eval wall time is
  logged separately (it counts in time-to-target).
- Per step (doc § 5): step, sample ids digest, main A/B tokens, probe and extra tokens, λ_t, Δλ_t, LR,
  loss and domain means, grad norm, clip coefficient, ‖base block displacement‖, EMA, ‖δ_t‖ before/after
  cap, cap-active flag, cache age, cos(δ_t, −g_t^B) with g_t^B the block's unclipped weighted gradient of
  step t (available after backward), timings by part (main step, h, GGN products, solve, displacement,
  extra updates, eval, checkpoint), peak CUDA memory.
- Per executed refresh: ‖h‖, the A/B block gradient norms and their angle, r_eff, Lanczos tail norm, C's
  min/max eigenvalue, μ, residual, ‖a‖, cos(Ua, h), disable reason, products, passes, wall time. Save a
  copy of block B (fp32) at each executed refresh and at the ramp end (t = 1679) in w = 0.1 arms, for
  post-hoc drift-vs-prediction analysis.
- Checkpoints: at a configurable list of fork steps (default: 1344 and T), resumable with method state
  (cache, EMA, generators, counters); resuming at 1344 and running on must equal the uninterrupted run.
- Run directory with manifest (commit, config digest, platform, uv lock hash), result.json, per-step and
  per-eval JSONL; ledger entries via the existing RunLedger; a summary script that tabulates the five arms
  (V_end, V_A, V_B, F_A = V_A^end − V_A^start, ∫[V_end(t) − V_target]_+ dt, time-to-target with two
  consecutive passes, total and per-part wall time, control/extra derivative units).
- Entry point usable both locally and from a PBS script: e.g. `uv run --frozen python -m
  physopt.experiments.h06_p1 run --config <arm.yaml> --parent <r4 ckpt> --out <dir> [--stop-at-step N]
  [--resume <ckpt>]`.

## 4. Tests (tests/h06_p1, CPU, tiny model) and smoke

- λ path symmetry and ramp sets; LR schedule values; Δλ = 0 ⇒ δ = 0; δ not scaled by LR; cap holds.
- h equals the explicit per-domain gradient difference of block B; main `.grad`, optimizer state, cursor
  and RNG unchanged by the refresh.
- GGN product equals an explicit Jᵀ H_ℓ J (FP64, tiny model, small vocab) including the λ token weights;
  Lanczos basis orthonormal, first column h/‖h‖, C symmetric; zero h ⇒ control off.
- Solve with damping, residual check and each disable path.
- extra: LR clock and committed tokens unchanged, no weight decay in extra updates, n_k as configured.
- rand: same U, ‖Ua_rand‖ = ‖Ua‖, deterministic across resume.
- Pairing: all arms see the same sample ids; w = 0.1 arms identical to fast before the first executed
  refresh's effects; resume at a mid-fork checkpoint reproduces the uninterrupted run.
- L4 smoke (local, trial runs): each arm for a compressed path on the real 42M model (e.g. from a short R4
  prefix, T small enough to finish in minutes, fast ramp containing ≥ 3 executed refreshes); report memory,
  per-refresh cost (h, 8 products, solve), extra-update cost, tokens/s, and that ctrl/rand displacements are
  non-zero only where Δλ ≠ 0.

Out of scope: the formal R4 prefix, tuning, Miyabi runs, data changes.

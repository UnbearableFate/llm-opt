# T-0017 plan: H-0026 (H07-P0) solvable memory dynamics

Source: docs/start/H07_mori_zwanzig_training.md § 4 P0 (with § 2 for the predictor form and § 5 for metrics).
Claim tested (narrowed, user 2026-11-29): the gain of an explicit Mori–Zwanzig memory term over Markov
prediction (DMD / linear extrapolation) in a controlled system. Support = with timescale separation a short
memory is accurate and predicts the response to independent perturbations; challenged = it works only on
replay of the original trajectories, or the history it needs grows with the hidden-system size.

Envelope: this machine's CPU only (cores shared with H00/H03; ≤ 8 workers), no GPU, no Miyabi.
Expected cost: < 1 CPU·h for everything below.

## 1. System (doc § 4 P0, choices the doc leaves open are fixed here)

- Observed x ∈ R^8, hidden y ∈ R^32: ẋ = −Ax − By, ẏ = −Bᵀx − Cy, A = I + BC⁻¹Bᵀ (so M = [[A,B],[Bᵀ,C]] ≻ 0,
  Schur complement of C = I: adiabatic elimination of y gives ẋ = −x exactly).
- C = κ R diag(λ) Rᵀ, λ log-spaced in [1, 4] (32 values), R Haar; κ ∈ {1, 10, 100} = the hidden/observed
  timescale ratio ("快慢比": the slowest hidden rate is κ × the observed rate 1).
- B = g · B0 / ‖B0 C^{-1/2}‖₂, B0 i.i.d. N(0,1), g ∈ {0.1, 0.5, 1}. **Normalization choice.** The doc says
  "B normalized, times coupling strength" without the norm. Normalizing ‖B C^{-1/2}‖₂ = 1 makes ‖BC⁻¹Bᵀ‖₂ = g²
  for every κ, so κ moves only the hidden timescale and g only the size of the hidden effect. The literal
  alternative ‖B‖₂ = 1 confounds them: the hidden effect falls as g²/κ, and the analytic trial
  (trials/calib_literal.out) gives an analytic Markov 5-step error ≤ 1.2e-3 for every κ ≥ 10 cell, i.e. nothing
  for memory to do exactly where separation holds. The literal grid is still run and reported (secondary S2).
- Sampling Δt = 0.1: κ·Δt = 0.1 / 1 / 10, i.e. the slowest hidden mode decays e⁻¹ per 10 steps / 1 step /
  0.1 step, while x decays e⁻¹ per ~10 steps. Reference trajectories by the exact matrix exponential (FP64).
- Initial states z0 ~ N(0, I_40). Observation noise x_obs(t) = x(t) + σ‖x(t)‖/√8 · ξ_t, σ ∈ {0, 0.01, 0.1}
  (relative: constant SNR along the decaying trajectory), independent per trajectory and branch.
- 27 cells = κ × g × σ; seeds 0–9 draw the initial states, noise and kick directions. The system (R, B0) is
  fixed per hidden size (system seed 2026); system seeds 2027, 2028 are a replicate (S3).

## 2. Data, predictors, fitting (doc § 2 transposed to P0)

- Per (cell, seed): 8 training trajectories, fit window = transitions n ∈ [16, 40) → 8 × 24 = 192 transitions
  (the doc's fit-window size). Steps 0–15 serve only as history. Test: 8 new initial states.
- Doc parametrization, u_n = x_n − x_{n−1}: û_{n+1} = b + A_x x_n + Σ_{ℓ<h} K_ℓ u_{n−ℓ}; x̂_{n+1} = x_n + û_{n+1}.
  Inputs standardized on the fit window; ridge λ = λ_rel · mean diag(XᵀX), λ_rel ∈ {1e-4, 1e-2, 1}, intercept
  unpenalized; λ chosen per model by leave-one-training-trajectory-out CV (8 folds) on the 5-step free-roll
  error against the held-out trajectory's own noisy observations (launches 20, 24, 28). No test data, no clean
  truth in any fitting or selection.
- Predictors
  - nomem (= DMD, Markov): h = 0.
  - linext (linear extrapolation): x̂_{t+k} = x_t + k(x_t − x_{t−1}).
  - rf (same input size, no history; doc § 2 control): [x_n, tanh(standardized W x_n)], W ∈ R^{32×8} fixed
    seed, 40 inputs = mem_4's input size.
  - mem_h (ridge memory): h ∈ {1, 2, 4, 8}; **mem_4 is the tested model** (doc default h = 4).
  - Analytic closures (references, known Φ, no fitting): Mori projection (y → E[y|x] = −C⁻¹Bᵀx under the
    equilibrium measure; Markov part Ω = Φxx − ΦxyC⁻¹Bᵀ) truncated at 0 / 4 / all available lags, and the
    plain projection (y → 0; Markov part Φxx) at 4 / all lags. The orthogonal (unobserved) term is dropped.
- All predictions are free rolls: after the launch only the model's own outputs enter its history; future
  observations are used only for scoring.

## 3. Evaluations and metrics

- Trajectory error D_k = ‖x̂_{t+k} − x_{t+k}‖ / ‖x_{t+k} − x_t‖ (clean truth; 1 = "stay put"), k ∈ {1, 5, 10};
  launches t ∈ {16, 24}. replay = on the training trajectories (in-sample), test = on the new initial states.
- Kicks on each test trajectory at t_p = 16 (state z_16 → z_16 + δ): x-kick δ_x = ε‖x_16‖ v (v uniform on the
  sphere); y-kick δ_y with random direction scaled so its static x-footprint ‖BC⁻¹δ_y‖ = ε‖x_16‖ (so x- and
  y-kicks move x comparably at every κ); ε ∈ {1, 0.1}. Pre-kick observations are shared with the base branch,
  post-kick noise is independent.
  - Launch "first": as soon as the kick is visible in x (x-kick t = 16, y-kick t = 17).
  - Launch "delayed": after h = 4 post-kick observations, t = 20 (doc P1 convention).
  - Response error R_k = ‖r̂_{t+k} − r_{t+k}‖ / ‖r_{t+k} − r_t‖, r = x^kicked − x^base (clean), r̂ = the same
    predictor launched at the same t on the kicked and on the base observations.
- Per (cell, seed, model, evaluation): median over launches → per-seed value; cell value = geometric mean over
  the 10 seeds; ratios = paired geometric-mean ratio over seeds with a percentile bootstrap 95 % CI
  (10,000 resamples). Non-finite predictions are numerical failures, never imputed.

## 4. Analytic expectations (trials, analytic closures only — no fitted model was run)

trials/calib_sqrtkappa.out, calib_kick.out, calib_kick_delayed.out (RUN-0020, RUN-0021 and the kick trials):
- On trajectories under separation the Mori Markov closure is already accurate: κ = 10, g = 1, σ = 0 D5 = 1.3e-2,
  below the σ = 0.01 floor (1.4e-2). On-trajectory memory gain under separation is therefore expected to be
  immaterial. At κ = 1 memory matters (D5 0.43 → 0.13 with full history) but 4 lags are not enough.
- Off the slow manifold, right after an x-kick, a short memory matters under moderate separation:
  κ = 10, g = 1, first launch R5 Mori-Markov 0.046 (σ = 0) / 0.056 (σ = 0.01) vs plain-4 ≈ 0 / 0.025.
  The plain kernel is exact for x-kicks (y is not touched); the Mori closure is not (the kick moves y off
  E[y|x]). At κ = 100 the transient is < 0.006; at g = 0.5 it is ≤ 0.012.
- The open question is empirical: training trajectories under separation lie on the slow manifold, where the
  lag coefficients that encode the off-manifold relaxation are not identifiable. A ridge memory fitted there may
  not reproduce the kick transient (the replay-only failure the hypothesis names). S4 (process noise) tests
  whether excitation of off-manifold directions makes it learnable.

## 5. Decision rule (pre-registered; κ = 1, g = 0.1 and σ = 0.1 cells are reported, not gated)

Revised after design review RV-0013 (F1–F4), before any fitted model was run.

SEP = κ ∈ {10, 100} × g ∈ {0.5, 1} × σ ∈ {0, 0.01} (8 cells). Markov set = {nomem, linext, rf}. All on mem_4, ε = 1.
Ratio against the Markov set (no comparator is selected on the evaluation seeds, RV-0013 F1): the ratio vs the
best comparator is max_m (mem / m); each of the three mean paired log-ratios gets a Student-t interval
(df 9) at level 1 − 0.05/3 (Bonferroni), and [max_m lo_m, max_m hi_m] is a simultaneous 95 % bound for it.
(Student-t rather than a 10-seed percentile bootstrap, whose coverage is only nominal at these tail levels —
RV-0013 recheck remark.) Single ratios use the Student-t 95 % interval.
- G1 accurate on new initial states: test D5 ≤ 0.1 in all 8 SEP cells.
- G2 predicts perturbation responses: R5 ≤ 0.2 for x-kick first, x-kick delayed and y-kick delayed in all 8
  SEP cells. (y-kick first is reported: no x-only closure can see a hidden kick one step after it.)
- G3 memory gain over Markov (the narrowed claim) in the analytically predicted cells PRED = x-kick first at
  κ = 10, g = 1, σ ∈ {0, 0.01}: set ratio ≤ 0.8 with upper bound < 1 in both. G3 is excluded if the lower bound
  is > 0.8 in both (a 20 % gain over every Markov comparator ruled out; 20 % is the doc's P1 screening margin).
- G4 the history needed to keep the gain does not grow with hidden size (RV-0013 F2, F3): sweep at κ = 10,
  g = 1, 192 fit transitions, for each σ ∈ {0, 0.01} and system draw (seeds 2026, 2027, 2028, each a fresh
  (R, B0) per size): h_min(n_y) = smallest h ∈ {1,2,3,4,6,8,12,16} whose mem_h beats the Markov set
  {mem_0, linext, rf} on x-kick-first R5 (set ratio ≤ 0.8, upper < 1). Per system: not evaluable if
  h_min(32) is None; balloon if h_min(128) is None or h_min(128) ≥ h_min(32) + 2 and ≥ 2·h_min(32); else flat.
  Per σ: balloon if ≥ 2 of the 3 systems balloon, flat if ≥ 2 are flat, otherwise inconclusive (mixed or not
  evaluable). G4 holds when every σ is flat; balloon = any σ balloon. (The history needed for absolute accuracy
  is reported only: at κ = 10 even h = 0 meets the 0.1/0.2 thresholds, so it cannot test growth.)
- replay_gap = mem_4 replay D5 ≤ 0.1 in all 8 SEP cells and G1 fails in ≥ 4 of them (generalization from the
  training trajectories to new initial states fails).
- response_fail = ≥ 4 SEP cells pass G1 and fail G2 (accurate on held-out unperturbed trajectories, not on the
  perturbation responses). RV-0013 F4: reported separately from replay_gap so the verdict names the failing part.

Verdict: any numerical failure in a gated series → check code (no verdict). supported = G1 ∧ G2 ∧ G3 ∧ G4.
challenged = replay_gap ∨ response_fail ∨ balloon ∨ G3 excluded (each named). Otherwise inconclusive.

## 6. Secondary (reported, not gated)

- S1 dimension sweep: n_y ∈ {32, 64, 128} × system seeds {2026, 2027, 2028}, κ ∈ {1, 10}, g = 1,
  σ ∈ {0, 0.01}, h ∈ {0,1,2,3,4,6,8,12,16} plus linext and rf; 192 and 768 (32 trajectories) fit transitions.
  G4 uses κ = 10 at 192; κ = 1 and 768 show whether a growing need is memory or data.
- S2 literal normalization ‖B‖₂ = 1, all 27 cells.
- S3 system replicate: all 27 cells at system seeds 2027, 2028; G1–G3 recomputed and shown beside the primary.
- S4 process noise: z_{n+1} = Φz_n + ξ_n, ξ ~ N(0, T M⁻¹(I − Φ²)) (exact OU discretization), T set so the
  stationary x RMS per coordinate is 0.05; κ ∈ {1, 10, 100}, g = 1, σ ∈ {0, 0.01}; kicked and base branches
  share the process noise. Question: does excitation make the x-kick transient learnable (mem_4 vs Markov)?
- Everything else: κ = 1, g = 0.1, σ = 0.1 cells, ε = 0.1, k = 1/10, mem_1/2/8, analytic closures, replay vs test,
  doc-style velocity error E_k (fit-window median ‖u‖ normalization) on replay/test.

## 7. Steps

1. E-x (one execute task): code src/physopt/p0/h07/, manifest src/physopt/configs/h07_p0/arms.yaml, BRIEF,
   semantic tests tests/h07_p0; test; review; dispatch to a researcher (run + summarize, ~0.5 CPU·h).
2. Accept → verdict draft from the pre-registered rule → conclusion review → final → deliver.
3. If replay_only fires and S4 shows that excitation fixes it, that is a candidate question for the H07-P1
   design (the LLM trajectory has SGD noise), raised as a candidate hypothesis, not tested here.

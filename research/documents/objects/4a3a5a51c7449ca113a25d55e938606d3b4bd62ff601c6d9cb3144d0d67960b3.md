# H06-P0 (E-0010, H-0022) design and pre-registered decision rule

Source: docs/start/H06_counterdiabatic_training.md § 4 P0 (the control algorithm is § 2). Code:
src/physopt/p0/h06/{core,run}.py; manifest arms.yaml; run instructions BRIEF.md; tests tests/h06_p0.
Pure numpy float64 on CPU.

## 1. System

- Two quadratics `L_D = (θ − c_D)ᵀ H_D (θ − c_D)/2`. `H_A = Q diag(λ) Qᵀ` with `λ_k = κ^{k/(d−1)}`: geometric on
  [1, κ], the deterministic version of the doc's log-uniform spectrum, so the condition number is exactly κ.
  `H_B = R H_A Rᵀ`: R rotates eigen-slot k with slot k + d/2 by φ for every even k < d/2. That is 8 pairs (16 of 32
  directions) at d = 32, 32 pairs at d = 128, and slots 0 and 1 at d = 2. Each pair couples a slow direction
  with one about √κ faster. φ = 0 gives H_B = H_A, so only the centres differ.
  `c_A, c_B` are independent unit-norm Gaussian directions.
- Mixture `L(θ, λ) = (1−λ)L_A + λL_B`. Its exact optimum `θ*(λ)` comes from a linear solve.
- Path (doc § 2, with the width in steps): `u_t = (t−0.5)/T`,
  `λ_t = 0.2 + 0.6·clip((u_t − (1−w/T)/2)/(w/T), 0, 1)`, t = 1..T+1, T = 1024. The path satisfies
  `λ_t + λ_{T+1−t} = 1`. The ramp of width w is centred at T/2.
- Base: plain GD, `η = 1/κ = 1/λ_max`, `θ_1 = θ*(0.2)`. This stands in for the shared checkpoint trained at
  λ = 0.2 in P1.
- Gradient noise: relative, isotropic, per domain and per step: `g̃_D = g_D + σ‖g_D‖ξ_D` with
  `ξ_D ~ N(0, I/d)`, so the noise norm is about σ‖g_D‖. The step uses `g = (1−λ_t)g̃_A + λ_t g̃_B` and the control uses
  `h_t = g̃_B − g̃_A`. All arms of an instance share the noise draws, and instance i has the same system and noise
  in every cell (paired design). Extra updates use their own stream.
- Metric: the tracking-error integral `E = Σ_{t=449}^{1024} ‖θ_t − θ*(λ_t)‖²`, where θ_t is the iterate before
  update t. The window starts at the first ramp step of the widest switch (w = 128), so it is identical for every
  w and excludes the pre-switch stretch, where all arms coincide. Also recorded: E over the ramp, E after the
  ramp, the final error, and the control diagnostics (§ 3).

Grid (doc § 4): d = 32, κ ∈ {10, 100, 1000}, φ ∈ {0, π/4}, w ∈ {8, 32, 128}, σ ∈ {0, 0.01, 0.1}, 5 instances
(0–4). That is 54 cells and 270 instances. Following the doc ("128 维只验证已出现的机制; 二维用于画轨迹"), there are
two reported-only sets: d = 128 at σ = 0.01 (18 cells × 5) and d = 2 trajectories (36 cells × instance 0).

## 2. Arms

The control is a parameter displacement, applied once together with the base step and not multiplied by η:
`δ_t = −α(λ_{t+1} − λ_t)·v_t`, with α = 1 (the counterdiabatic displacement). It is zero whenever Δλ = 0.

| arm | v_t | role |
|---|---|---|
| base | none | fast/slow base update (w = 8 is the fast switch, w = 128 the slow one) |
| exact | `H_λ⁻¹ h_t`, true Hessian, every step | the exact full-inverse control (oracle) |
| diag | `h_t / diag(H_λ)`, true diagonal, every step | the diagonal control (oracle diagonal) |
| **lr8** (primary), lr4 | `U a` cached from the last refresh (doc § 2, steps 2–3) | the low-rank control |
| xsync8, xramp8 (xsync4, xramp4) | none, plus extra GD steps | the call-matched extra plain updates |

The low-rank control (doc § 2) refreshes every K = 32 steps (t ≡ 1 mod 32). U holds the principal directions of
the Gram matrix of the last 2r stored refresh differences h, keeping singular values above 1e-3 × max and at most
r of them. With too little history the rank drops, and with none the control is off: QR does not invent
directions. The current h joins the history after the solve. Then `C = sym(UᵀH_λU)`, which takes r_eff
Hessian–vector products (GGN = Hessian for a quadratic), `μ = c_μ·max(tr(C)/r_eff, 1e-8)` with c_μ = 0.1, and
`a = (C + μI)⁻¹Uᵀh`. If a is non-finite or the normalised residual exceeds 1e-3, the control is off until the
next refresh. The cached Ua is reused for at most K steps. No cap is applied in the primary arm (see § 5).

Call accounting: a base step (the paired g_A, g_B on one batch) counts as 1 call, an extra plain update as 1 call,
and a Hessian–vector product as 1 call. The last is generous to the extra-update baselines: the doc's probe is 1/4
of the batch. The control's cost is `calls_used`, the products of the refreshes whose cached Ua was applied on at
least one step with Δλ ≠ 0. Refreshes outside the switch do nothing and a known schedule would skip them, but
`calls_all` is reported, and `xall8` is given it.
- **xsync** (doc P1 matching, "reuse the control's probe samples"): at each used refresh step, after that step's
  update, as many extra GD steps at λ_t as that refresh's products.
- **xramp** (the best-placed version): the same total, spread evenly over the ramp steps (Δλ ≠ 0), at the current
  λ_t. The path does not advance.
- **xbest8** is, per cell, whichever of xsync8 and xramp8 has the lower median E, chosen on the evidence instances.
  This favours the baseline. The same applies to lr4 and to kry8.

Secondary arms (reported, never set the status): lr8_cmu1 (c_μ = 1); lr8_cap and exact_cap (doc § 2 step 4 cap:
`‖δ‖ ≤ 0.3 × EMA_0.9(‖base step‖)`, EMA updated with the current base step first); kry8 (Arnoldi basis of
span[h, Hh, …, H^{r−1}h], built from r − 1 extra products, so it costs 2r − 1 per refresh, with its own xsync and
xramp); rnd8 (a fresh random r-dimensional basis per refresh); xall8 (xramp with calls_all of lr8).

## 3. Recorded per instance × arm

E, E_ramp, E_post, e_end; divergence (error > 1e12); `align = ⟨Σδ, Δθ*⟩/‖Δθ*‖²` and
`resid = ‖Σδ − Δθ*‖/‖Δθ*‖` with Δθ* = θ*(0.8) − θ*(0.2) (how much of the needed displacement the control
supplied); control-step count, cap-hit fraction, max ‖δ‖/‖base step‖; refreshes (all/used), calls_used,
calls_all, effective rank of the used refreshes (min/max), disabled refreshes and reasons; extra updates done;
the exact arm's notional d products per control step.

## 4. Decision rule (pre-registered; primary arm lr8)

- X **better than** Y in a cell: the median over the 5 instances of E_X/E_Y is ≤ 0.9, and E_X < E_Y in ≥ 4 of 5
  instances. Ratios with divergence: X diverged and Y did not is ∞, both diverged is 1, Y diverged and X did not
  is 0.
- **Gate cells**: σ = 0.01 ("medium noise" = the middle level of {0, 0.01, 0.1}) and w ∈ {8, 32} (the fast and
  middle switches), over κ × φ: 12 cells.
- **G1**: lr8 is better than base in ≥ 8 of the 12 gate cells, covering ≥ 2 κ values.
- **G2**: lr8 is better than xbest8 in ≥ 8 of the 12 gate cells, covering ≥ 2 κ values.
- **G3** (switching speed changes the benefit systematically): define the absolute benefit
  `A_w = median_i (E_base,i(w) − E_lr8,i(w)) / E_base,i(w = 8)` per (κ, φ) at σ = 0.01. The qualifying pairs are
  those where lr8 is better than base at w = 8. G3 holds if ≥ 2 pairs qualify and, in ≥ ⌈2/3⌉ of them,
  `A_8 > A_32 > A_128` with `A_8 − A_128 ≥ 0.1·A_8`.
- **supported** ⇔ G1 ∧ G2 ∧ G3.
- **challenged (a)**, only the exact full inverse works: exact meets the G1 count (≥ 8 of 12, ≥ 2 κ), and neither
  lr8 nor lr4 meets G1.
- **challenged (b)**, the advantage disappears after matching calls: G1 holds, and lr8 is not better than xbest8
  in more than half of the gate cells where lr8 is better than base.
- Otherwise **inconclusive**, with the failed conditions named. This covers, for example, G1 and G2 holding
  without G3, the matched advantage holding at one κ only, or neither lr8 nor exact meeting G1.
- The order is supported → (a) → (b) → inconclusive.

Secondary analyses (never set the status): G1/G2-type counts for every arm at σ = 0 and σ = 0.1; lr4 against base
and xbest4; exact and diag; the caps; c_μ = 1; kry8 against base and against its matched xbest; rnd8; lr8
against xall8; A_w and the relative benefit `B_w = 1 − median E_x/E_base` for exact, lr4, lr8 and kry8; fast
switch plus control against the 4× slower base switch on the same window; d = 128 counts and A_w; the
low-rank diagnostics; d = 2 trajectories (npz).

## 5. Choices, deviations and their reasons

- **No cap in the primary arms.** P0 tests whether the control cancels the lag (§ 4: "确认控制确实抵消滞后").
  The 0.3 × EMA cap in § 2 is the first-version LLM safety rail, and the P0 section does not list it. Both caps
  are run as secondary arms because their effect is what P1 will meet: in the dev dry run they cut the supplied
  displacement (align) to about 4–17 % of what is needed.
- **c_μ = 0.1, α = 1, K = 32, r ∈ {4, 8}.** These are the doc's first-version values and the lower value of the
  doc's c_μ grid, the one closer to the undamped formula. P0 does no tuning. c_μ = 1 is reported. In the trial
  (dev instances) c_μ = 0.1 beat 1 in almost every cell.
- **GD base, η = 1/κ.** The doc uses AdamW for P1+. P0 keeps the classic adiabatic-tracking base, so that mode i
  has relaxation time κ/λ_i ∈ [1, κ] and the widths 8/32/128 straddle those times. Adam is a later step.
- **Isotropic relative noise.** This is the plain reading of "相对梯度噪声". Note that it puts noise of size
  ~σ‖g_D‖/√d into the slow directions, where H⁻¹ amplifies it. At σ = 0.1 and κ = 1000 the exact arm is harmed
  by this.
- **No noise in the Hessian–vector products.** The doc's P0 names gradient noise only. In the trial, relative
  product noise at the same σ changed lr8's E ratio by ≤ 0.015 at σ = 0.01, and by up to 0.08 at σ = 0.1.
- **Only refreshes whose result is used are charged to the control.** xall8 shows the other accounting.
- **G3 measure.** In the dev dry run G3 used the relative benefit B_w. A perfect controller removes about 100 %
  of the lag at every width, so it would fail that test (exact, σ = 0: B ≈ 1 at all w). G3 now uses the absolute
  benefit A_w with a 10 % minimum fall, so that a strictly decreasing but flat profile (e.g. 0.101/0.094/0.091)
  does not count. This was decided before any evidence instance was run.
- **Seeds.** The evidence instances are 0–4 (doc: 5 seeds). The trials used dev instances: 900–902 in a scratch
  prototype (RUN-0114) and 900–904 with this code before the G3 change (RUN-0117).
- **Disclosure.** The dev dry run (RUN-0117) came out challenged (b): lr8 G1 9/12, G2 2/12, exact 12/12. The
  thresholds (0.9, 4/5, 8/12, 2 κ) were the ones written before that run. Only the G3 measure changed, and G3
  does not decide that outcome.

## 6. Interpretation limits

- Quadratics, with GGN = Hessian. The doc's history basis has rank 1 without noise, because before the switch h
  is constant. With noise it fills with noise directions, which act like a random subspace. rnd8 and kry8 show
  whether the basis rule or the low rank limits the method. That diagnosis is for P1 and never decides here.
- With the rotated case (φ = π/4), h depends on θ, so a stale Ua (up to K = 32 steps old) is part of the
  method's error.
- The exact and diag arms are oracles: they use the true matrices and are not costed. They are reference arms.
- This tests mechanism only ("机制成立", plan.md § 3.1). Training benefit and resource benefit are P1 questions.

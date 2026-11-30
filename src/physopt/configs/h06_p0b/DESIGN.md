# H06-P0b (E-0013, H-0035) design and pre-registered decision rule

Source: docs/start/H06_counterdiabatic_training.md § 4 P0 (the control algorithm is § 2). Parent: H-0022, judged
challenged (a) in D-0025 (research/work/T-0026/verdict.md). Code: src/physopt/p0/h06/run_kry.py, which imports
core.py and run.py of E-0010 unchanged. Manifest arms.yaml; run instructions BRIEF.md; tests tests/h06_p0b.
Pure numpy float64 on CPU.

## 1. What is reused unchanged from E-0010 (src/physopt/configs/h06_p0/DESIGN.md §§ 1–3)

- The system: two quadratics with geometric spectrum on [1, κ], B rotates 8 eigen-pairs by φ, unit-norm centres.
  Also the path λ_t (width w centred in T = 1024), the GD base with η = 1/κ from θ*(0.2), the relative isotropic
  gradient noise, and the paired design (instance i has the same system and noise in every cell and arm).
- The metric `E = Σ_{t=449}^{1024} ‖θ_t − θ*(λ_t)‖²`. The simulator `core.simulate` and the control
  `δ_t = −α(λ_{t+1} − λ_t)·Ua`, a parameter displacement with α = 1.
- The call accounting: a base step, an extra plain update and a Hessian–vector product count 1 call each. The
  control is charged `calls_used`, the products of the refreshes whose Ua was applied on a step with Δλ ≠ 0.
- The matched placements: **xsync** runs the products of each used refresh as extra GD steps right after that
  step. **xramp** spreads the same total evenly over the ramp steps.
- The paired tests (`run.compare`, `run.as_good`, `run.count_better`, `run.benefit_by_w`) and their constants:
  0.9, 4 of 5, 8 of 12, 2 κ, 1.0, 3 of 5, and the 10 % G3 drop.

## 2. What is new

- **Instances 5–9.** E-0010 used 0–4 as evidence and 900+ for development. Grid: d = 32, κ ∈ {10, 100, 1000},
  φ ∈ {0, π/4}, w ∈ {8, 32, 128}, σ ∈ {0, 0.01, 0.1}, which is 54 cells × 5 instances. d = 128 at σ = 0.01
  (18 cells × 5) is reported only. There is no d = 2 set, because E-0010 has the trajectories.
- **Primary arm kry8** (it was a secondary in E-0010, with an identical definition). Each refresh, every K = 32
  steps, builds the Arnoldi basis of span[h, Hh, …, H⁷h] from the current observed domain difference h,
  orthonormalised twice. It stops early if the space becomes invariant (relative norm ≤ 1e-3), and that costs
  r − 1 products. Then `C = sym(UᵀH_λU)` (r_eff products), `μ = 0.1·max(tr(C)/r_eff, 1e-8)`,
  `a = (C + μI)⁻¹Uᵀh`, and Ua is cached for at most K steps. There is no cap. The charge is 2r − 1 = 15
  products per refresh.
- **Matched arms of the primary:** xsync_kry8 and xramp_kry8 (E-0010's definitions and rng tags).
- **Reference arm:** exact (`H_λ⁻¹h` every step, an uncosted oracle), used only for branch (a).

Secondary arms (reported, never set the status). Each answers part of the purpose, which is the basis rule for P1:

| arm | what | why |
|---|---|---|
| lr8, xsync8, xramp8 | E-0010's primary (doc § 2 history basis) and its placements | replicates H-0022's result on fresh instances |
| kry4, xsync_kry4, xramp_kry4 | Krylov basis at r = 4 (7 products per refresh) | the doc's lower rank, about half the cost |
| kry1 | U = h/‖h‖, 1 product per refresh (C only) | separates "use the current h" from "add curvature directions" |
| xsync_kry8_lz, xramp_kry8_lz | placements given r_eff products per used refresh | a Lanczos implementation gets C from its recurrence and needs r products, not 2r − 1 |
| xall_kry8 | kry8's calls_all (every refresh, used or not) spread over the ramp | the cost without a known switch schedule |

**Slow-mode split** (reported only) for base, exact, kry8 and lr8:
`E_slow = Σ_{t=449}^{1024} ‖V(λ_t)ᵀ(θ_t − θ*(λ_t))‖²`, where V(λ) holds the d/4 eigenvectors of H_λ with the smallest
eigenvalues. It uses the same window and iterates as E, and recording the trajectory does not change the run.
Per gate cell the summary gives the medians over instances of E_slow/E, of E_slow relative to base, and of
E − E_slow relative to base. The medians use all five pairs. If an arm or base run of the cell diverged, the
split is reported as unavailable with its count of finite pairs, not as a median over the survivors (RV-0035#F1).
This tests the mechanism the parent verdict proposed: the history basis fills with
noise directions and leaves the slow modes lagging, while a Krylov basis built from h reaches them.

## 3. Recorded per instance × arm

E-0010's fields (E, E_ramp, E_post, e_end, divergence, align, resid, n_ctrl, cap_frac, max_ratio, refreshes,
calls_used, calls_all, r_eff, disabled refreshes, n_extra, exact_products) and E_slow (NaN for arms without the
split).

## 4. Decision rule (pre-registered; primary arm kry8)

This is E-0010's rule (DESIGN.md § 4 there) with kry8 in place of lr8, as the statement of H-0035 says.

- X **better than** Y in a cell: the median over the 5 instances of E_X/E_Y is ≤ 0.9, and E_X < E_Y in ≥ 4 of 5.
  Ratios with divergence: X diverged and Y did not is ∞, both diverged is 1, Y diverged and X did not is 0.
- **Gate cells**: σ = 0.01 and w ∈ {8, 32}, over κ × φ: 12 cells.
- **G1**: kry8 is better than base in ≥ 8 of the 12 gate cells, covering ≥ 2 κ values.
- **G2**: kry8 is better than xsync_kry8 **and** better than xramp_kry8 (each paired test separately) in ≥ 8 of the
  12 gate cells, covering ≥ 2 κ values.
- **G3**: `A_w = median_i (E_base,i(w) − E_kry8,i(w)) / E_base,i(w = 8)` per (κ, φ) at σ = 0.01. The qualifying
  pairs are those where kry8 is better than base at w = 8. G3 holds if ≥ 2 pairs qualify and, in ≥ ⌈2/3⌉ of
  them, `A_8 > A_32 > A_128` with `A_8 − A_128 ≥ 0.1·A_8`.
- **supported** ⇔ G1 ∧ G2 ∧ G3.
- Y **at least as good as** X: the median over the 5 instances of E_Y/E_X is ≤ 1, and E_Y < E_X in ≥ 3 of 5.
- **challenged (a)**, the Krylov basis does not reduce the lag: exact meets the G1 count (≥ 8 of 12, ≥ 2 κ) and
  kry8 does not. This is E-0010's branch (a) restricted to the one low-rank arm under test. The statement of
  H-0035 names only branch (b). Branch (a) is included because the statement says "passes the E-0010 rule",
  and that rule has this branch.
- **challenged (b)**, the advantage disappears after matching calls (the statement's challenge condition): G1
  holds, and in more than half of the gate cells where kry8 is better than base, xsync_kry8 or xramp_kry8 is at
  least as good as kry8.
- Otherwise **inconclusive**, with the failed conditions named. Examples: G2 fails while kry8 keeps a paired
  advantage smaller than the 10 % margin, G2 holds at one κ only, or G3 fails.
- The order is supported → (a) → (b) → inconclusive.

Secondary analyses (never set the status) are the better-than counts per σ for exact, kry8, kry4, kry1 and lr8. They
also include:
- kry8 against each placement, against both placements together, against the Lanczos-count placements and
  against xall_kry8.
- kry4 and lr8 against their placements, and kry8 against lr8, kry4 and kry1.
- A_w per arm and the slow-mode split.
- The fast switch with control against the 4× slower base switch.
- lr8's G1/G2/G3-type counts on these instances (D-0025 is not revisited).
- The d = 128 counts.

## 5. Choices, exposure and their reasons

- **2r − 1 products charged (primary).** This is the charge the statement fixes, and it is generous to the
  matched arms. The Lanczos count, r products, is reported as a secondary because it is what an efficient P1
  implementation would pay.
- **Cost uses calls_used.** The switch schedule is known in advance (the λ path is designed), so refreshes outside
  the switch can be skipped. xall_kry8 shows the other accounting.
- **No cap, c_μ = 0.1, K = 32, α = 1.** These are E-0010's primary values. The § 2 cap of 0.3 × EMA removes most
  of any control in this setup (E-0010: lr8_cap 2/12, exact_cap 9/12) and is not run here.
- **Exposure before sealing.**
  (1) E-0010 ran kry8 on instances 0–4 as a secondary (12/12 better than base; 8/12 against both placements at
  κ 10 and 100; G3 in 6/6 pairs). Those numbers motivated H-0035. They are not evidence here.
  (2) The dev dry run of this code on dev instances 900–904 (RUN-0300, trial) gave kry8 G1 12/12, G2 8/12
  (κ 10, 100) and G3 6/6, which is "supported" under this rule. It was run after this rule and its thresholds
  were written (they are E-0010's, unchanged), and nothing was changed after it.
  (3) The semantic tests simulate only dev instances (900+). No code path touched instances 5–9 before sealing.
- **G2 sits at its threshold by construction of the grid.** On instances 0–4 and on the dev instances, kry8 does not
  beat its placements at κ = 1000 (ratios around 0.92–0.97 against the 0.9 margin). So G2 is decided
  by the 8 cells at κ 10 and 100, and losing any one of them fails G2. This was known when the rule was written
  and is not adjusted.

## 6. Interpretation limits

- Quadratics, where GGN = Hessian and the Krylov space of h is exactly the space a CG solve of H a = h would use. A
  Krylov basis on a quadratic is close to an r-step iterative solve of the exact control. Whether that transfers
  to stochastic LLM curvature (GGN products on a 4k-token probe) is a P1 question.
- GD base (Adam is not run); isotropic relative gradient noise; no noise in the curvature products (E-0010's trial
  found its effect on lr8's E ratio ≤ 0.015 at σ = 0.01).
- exact is an uncosted oracle and serves only as a reference.
- This tests mechanism only ("机制成立", plan.md § 3.1). Training benefit and resource benefit are P1 questions.

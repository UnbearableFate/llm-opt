# E-0007 · H05-P0 momentum stage: design and pre-registered decision rule

Hypothesis H-0018 (H05-P0). Source: docs/start/H05_mpemba_state_control.md § 2 (algorithm) and § 3 (P0).
Code: src/physopt/p0/h05/{core,run}.py. Manifest: arms.yaml. Run brief: BRIEF.md. Scientist's staged plan and
the trials that shaped this design: research/work/T-0016/plan.md (branch sr/T-0016).

This experiment is the doc's first P0 stage ("先测试固定预条件器的动量更新"). The Adam second-moment stage is a
later step, run only if this one gives the estimated controller a positive result (plan.md).

## 1. System

`g = H(θ-θ*) + σξ`, `m' = β m + (1-β) g`, `θ' = θ - η m'` (Adam-style EMA momentum, identity preconditioner,
no bias correction). `H = Q diag(λ) Qᵀ`, Q random orthogonal per instance, λ log-uniform on [1/κ, 1] (λ_max = 1,
so η = ηλ_max). `θ* ~ N(0,I)`, `θ0 - θ* ~ N(0,I)`, `m0 = 0`; ξ ~ N(0, I) per step ("每维同一尺度").
20 instances per cell; instance seeds from the cell key (run.seeds_for). A pulse injects momentum after the
base update for H = 3 steps; afterwards the same base iteration continues unchanged.

Horizons fixed before running (doc § 3): κ ≤ 100: T = 1,000, pulse at t0 = 300; κ ∈ {1e3, 1e4} ("困难实例"):
T = 5,000, t0 = 1,000. Identification window: the 256 steps before t0 (plus 32 earlier steps for the
adjacent-window sign check).

## 2. Sets (manifest arms; each is one run)

| set | cells | purpose |
|---|---|---|
| main | d {2,16,64,128} × κ {10,1e2,1e3,1e4} × β {0,0.9,0.99} × ηλ {0.05,0.2,0.5} × σ {0,1e-3,1e-2} = 432 | doc § 3 grid |
| iso | κ = 1 (H = I), d × β × ηλ × σ as main = 108 | negative 1 (isotropic); reported, no pass criterion |
| n2 | d {2,16} × κ {10,100} × β 0.9 × ηλ × σ {0.1,0.3,1.0} = 36 | negative 2: noise re-excites the slow mode (stationary spread ≥ its t0 amplitude) |
| n3 | d {2,16} × κ {10,100} × β {0.9,0.99} × ηλ × σ {0,1e-3}, actuator overlap ε = 0.02 = 48 | negative 3: control matrix nearly orthogonal to the slow left mode |

N3 construction: the method can inject momentum only through a projector P_A whose range is the orthogonal
complement of the target eigen-direction v, with one basis vector tilted toward v by sin = 0.02. Both groups
know their actuator (as the LLM method knows which blocks it writes); B and the random pulses use P_A.

## 3. Treatment arms (paired: same Q, θ*, θ0 and main noise stream in every arm)

- `base` no intervention; `mzero` momentum set to 0 at t0; `lr1.5`, `lr2` η×1.5 / ×2 for 3 steps at t0;
  `anderson` one safeguarded type-II Anderson extrapolation at t0 on the full state (θ, m), depth 5, from the
  trajectory (σ = 0: F(z_i) = z_{i+1}, 1 extra evaluation for the safeguard; σ > 0: F averaged over K = 8 draws
  at each of the 6 points plus 8 for the safeguard, cost counted). Uncapped; no displacement limit.
- Pulse arms `{exact, est}_{doc, doc_cur, open}`:
  - `exact`: the oracle knows J, x*, the modes (full d-dim momentum through the actuator). Target = the slowest
    real eigenvalue of J in (0.90, 0.995); exact amplitude; no identification gates; preparation cost 0.
    Controllability ‖c‖/‖C_H‖₂ (spectral norm: the doc's Frobenius ratio is for the r-dim model and would shrink
    as 1/√d in the full space).
  - `est`: sees only θ, m along the trajectory, the checkpoint at t0, K = 8 shadow updates and symmetric probes
    from it; never H, θ*, Q, λ (test_estimator_reads_no_oracle_fields). Pipeline in § 4.
  - variant `doc` (PRIMARY, doc § 2.4 as written): controllability ≥ 0.1, γ = (0.1·‖C_H‖)², per-step clip
    ‖δm_k‖ ≤ 0.1·max(‖m_t0‖, m_wu), where m_wu is the RMS momentum norm over the warm-up (first 2 % of the
    steps, docs/start/README.md § 2.4) — the doc's "低范数情况使用预热 RMS 作尺度"; predicted drop (after
    clipping) ≥ 0.5, predicted state amplification ≤ 1.5 over H + 20 steps.
  - variant `doc_cur` (reported, not decisive): `doc` with the stricter scale ‖m_t0‖ only.
  - variant `open` (mechanism probe, not decisive): controllability ≥ 0.05 (the doc's lowest check), γ with
    0.05, no cap, no transient gate, predicted drop ≥ 0.5. It tells whether a failure of `doc` comes from the
    cap/transient constraints or from identification itself.
- `rand_<pulse arm>`: same per-step raw norms as that pulse, random unit direction in the actuator range, only
  in instances where that pulse executed (doc: "同范数随机脉冲").

## 4. Estimated pipeline (doc § 2.1–2.4) and the readings chosen

1. Basis: top-r (r = 4, fewer if the singular values fall below 1e-6 of the largest) left singular vectors of
   the θ displacement from θ_t0 and, separately, of the raw momentum over the window; per-direction RMS scales
   frozen. State x = (p/s_θ, q/s_m).
2. Probes and shadows (collected first, doc § 2.4 steps 3–4): symmetric ±ε momentum probes at t0 along each
   momentum basis direction, written through the actuator (δm = ε·P Q_m diag(s_m) e; common noise draw for ±),
   one step; each enters the fit as a differential row whose input is the actual injected input in scaled
   coordinates, Q_mᵀ P Q_m diag(s_m) e / s_m (weight 1, like one ordinary transition) — "补充响应数据". Two
   held-out probes on random momentum-subspace directions (also through P, actual input) validate. Then
   K = 8 independent shadow updates from the checkpoint (§ 2.3).
3. Fit: affine one-step AR, ridge ρ = 1e-3 × mean squared entry of the centred design (literal reading of
   "设计矩阵平均平方尺度"), on the first 75 % of the window; one lagged state is used only if it lowers the
   one-step validation error and its design passes the condition gate (doc: "只有预测误差改善后才扩大维度").
4. Gates (any failure → skip; all are evaluated and logged, the first failing one is the reason): design
   condition ≤ 1e4 (singular-value ratio of the actual unregularised design — centred fit transitions stacked
   with the weighted probe input rows — for the order used; the order-2 choice uses the same number); one-step validation error ≤ 0.8 × persistence; 10-step error ≤ 10-step persistence;
   held-out probe error ≤ 0.8 × persistence; residual lag-1 autocorrelation > 0.5 with residual RMS ≥ 0.1 ×
   persistence → reject; target = the slowest real eigenvalue in (0.90, 0.995) (no fallback to faster modes);
   another eigenvalue within 0.2·(1-μ) → degenerate; 20 moving-block bootstrap refits (block 16): all must match
   the mode (|cos| of unit left vectors ≥ 0.9) with eigenvalues inside (0.90, 0.995); amplitude
   â = ℓᵀ r̄ /(μ-1) from the K = 8 shadow updates, relative SE < 0.3, same sign in both halves of the
   shadows and in the adjacent window: refit 32 steps earlier (same basis, scales, order, probes), its matched
   mode ℓ', μ' (|cos| ≥ 0.9), and its own amplitude at its end, ℓ'ᵀ r̃ /(μ'-1) with r̃ the mean of the last
   8 passive transitions of that window (no extra evaluation).
5. Control: B = (0, Bm, 0) with Bm the actuator in scaled momentum coordinates (= I for the full actuator);
   C_H = [J^{H-1}B … B]; controllability ‖c‖/‖C_H‖_F; u* = -cᵀ μ^H â /(ccᵀ + γ); clip; predicted drop and
   transient recomputed with the clipped sequence (doc § 2.4); transient measured on deviations from the
   model's fixed point, dev0 = pinv(J - I) r̄.
6. Cost: prep = the number of base-map evaluations the estimator actually made (counted at the call; 2(r_m + 2)
   probes + 8 shadows = 20 for r_m = 4; 0 if the window has no momentum basis), charged to every instance
   whether it acts or not. The H pulse steps are ordinary steps.

Ground truth (measurement only): the lifted estimated functional is matched to the real true left mode with the
largest |cos|; "true drop" = 1 - |ℓ_true·z_pulse| / |ℓ_true·z_base| at t0 + H (z = (θ-θ*, m)). The estimated
mode is **resolved** only if that match has |cos| ≥ 0.9 and the true eigenvalue lies in (0.90, 0.995); an
unresolved mode's drop counts as 0 in the rule. For `exact` the target itself. Per instance the exact target's
eigenvalue, controllability, t0 amplitude and stationary noise SD (2×2 Lyapunov equation of its block,
Σ = J_b Σ J_bᵀ + σ²(1-β)²[[η², -η], [-η, 1]]) are recorded for the negative qualification (§ 6).

## 5. Outcomes

Per instance and arm: time to target (first t ≥ t0 with L_t/L_0 ≤ 1e-3; -1 if never), pre-hit (target already
met at some t ≤ t0), log10 loss ratio to base at t0 + 100/300/500, true mode drops, resolution, all scalar gate
diagnostics, prep cost. A miss is censored at T + 1: gross_i = cens(base_hit) − cens(arm_hit) (0 if both miss,
and 0 where the arm declined — it ran the base iteration); net_i = gross_i − prep_i.

## 6. Pre-registered decision rule (run.cell_eval, run.verdict)

O = instances of the cell not pre-hit; E = instances of O where arm A acted. The policy is evaluated on all of
O, so refusals count with gross 0 and still pay their preparation. **S-cell** for A:
- repeatable: |E| ≥ 5 and |E| ≥ 0.5·|O|;
- mode reduced: median over E of the true drop of the targeted mode ≥ 0.5 (unresolved est mode → 0);
- faster to the target, cost included: mean_O net > 0, median_O net > 0, ≥ 75 % of E with net > 0, and
  mean_O (gross_A − gross_rand_A) > 0 (the matched random pulse acts in the same instances).

Only S-cells count for the verdict. A fixed-horizon check (median over E of the log10 loss ratio at t0 + 500
≤ -0.1, ≥ 75 % negative, below the random pulse, with the same repeat and drop conditions) is reported as
`S_fixed` and never counted: the hypothesis is about reaching the target sooner.

**Negatives** (N2, N3): an instance is a genuine negative by ground truth — N3: the exact target exists and its
controllability through the actuator is < 0.05 (the doc's lowest check); N2: the exact target exists and
|a_true(t0)| ≤ its stationary noise SD. Negatives OK for A: in each of N2 and N3 at least 20 qualified
instances, execution share among them ≤ 10 %, and no S-cell in that set. Counts and refusal rates are reported.

Verdict on the PRIMARY arm `est_doc`: **supported** if S-cells exist at ≥ 2 distinct κ in main and negatives
are OK; **inconclusive** if at exactly one κ and negatives OK; **challenged** otherwise. The same rule is
reported for `est_doc_cur`, `est_open`, `exact_doc`, `exact_doc_cur`, `exact_open` (context), with failure
categories read off them: exact-only (exact has S-cells at ≥ 2 κ, est does not); constrained (open passes, doc
does not); preparation cost (gross gain > 0 but net ≤ 0); not identifiable (est rejects or is unresolved where
exact acts). Context arms (`mzero`, `lr*`, `anderson`) are reported by the same net metric over O (mean and
median > 0, ≥ 75 % positive); doc § 6: if Anderson or a restart explains all gains, the physical-algorithm
claim is not kept.

No threshold, seed or grid value may change after the run. The ridge (1e-4/1e-3/1e-2) and controllability
(0.05/0.1/0.2) checks the doc asks P0 to make are logged as diagnostics (ridge_err1; ctrl), not used to choose.

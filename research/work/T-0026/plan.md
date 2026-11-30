# T-0026 · H-0022 (H06-P0) test plan

Source: docs/start/H06_counterdiabatic_training.md § 4 P0 (algorithm § 2). CPU only, numpy float64.

## What the test is

Two quadratics L_A, L_B (d = 32; Hessian spectrum geometric on [1, κ]; B rotates 8 eigen-pairs by φ;
unit-norm centres). The path λ_t follows the doc § 2 formula, going from 0.2 to 0.8 over w steps
centred in T = 1024. The base is plain GD with η = 1/κ, started at θ*(0.2). Gradient noise is relative and
isotropic per domain: g̃_D = g_D + σ‖g_D‖ξ, with ξ ~ N(0, I/d). Metric: Σ‖θ_t − θ*(λ_t)‖² over t = 449..1024
(the window starts at the first ramp step of the widest switch, so it is the same for every w).

Arms: base; exact (H_λ⁻¹ h̃ every step); lr4/lr8 (the doc § 2 low-rank control: U from the Gram matrix of
the last 2r refresh differences, 1e-3 threshold, C = UᵀH U, μ = 0.1·tr(C)/r, a cached for K = 32, δ = −αΔλ·Ua,
α = 1, no cap); diag (oracle diag H_λ); two call-matched extra-update baselines, xsync (extra GD
steps at the control's refresh steps) and xramp (the same count spread evenly over the ramp). The decision uses
the stronger of the two. Secondaries: the 0.3·EMA cap, c_μ = 1, a Krylov basis, a random basis, and an
extra-update arm given every refresh's calls. Also d = 128 at σ = 0.01 and d = 2 trajectories.

## Steps

1. Done (trial RUN-0114, dev seeds 900–902): the doc's history basis has rank 1 without noise (rank 4 = rank 8).
   With σ = 0.01 rank 8 fills with noise directions, which act like a random basis (and a random basis
   is harmful). The call-matched extra updates tie with lr8 at κ = 100. The cap removes most of the effect.
   Curvature-product noise changed nothing, so it is left out. c_μ = 0.1 beat c_μ = 1 almost everywhere.
2. E (this experiment): the full grid on evidence seeds 0–4 with the pre-registered rule in
   src/physopt/configs/h06_p0/DESIGN.md. One execute task, run by a researcher (a few CPU minutes).
3. Verdict from the rule. If the result is challenged because the history basis fails while Krylov or exact
   works, I record that as the finding to hand to P1: the subspace rule, not the formula, is what failed. I do
   not change the rule after the run.

# T-0015 plan: test of H-0014 (H04-P0, learned antisymmetric coupling on quadratics)

Source: docs/start/H04_nonreciprocal_flow.md section 3 P0 (algorithm in section 2). CPU only (numpy, float64).
Experiment E-0005, execute task T-0018 (code: src/physopt/experiments/h04_p0.py).

## 1. What the test must decide

Decision rule (H-0014, used as written): supported = the probe-estimated version is close to the exact-response
version on several condition numbers and beats random C and a strong momentum control, the advantage not only on one
matrix or at a tiny step size; challenged = response-estimation error removes the advantage, or the rotation only
adds update norm without net acceleration.

## 2. Cheapest checks first (trials, not evidence)

1. 2-D spectral radius (scratch): with |c| <= 0.25 the slow-mode rate gains only ~c^2 (5-7 %); the large gains
   need c ~ sqrt(kappa)/2. In 2-D the effect depends on c^2 only, so learned C = random C of the same norm there.
2. Oracle C on d = 16/64 (Nelder-Mead on the true loss): rank-2 coupling can lower the kappa = 1e4 loss at a fixed
   horizon by 1.3-2.6x with large C, 1.05-1.4x with |C| <= 0.25.
3. Pilot of the section-2 algorithm on dev instances 1000-1019 (T-0018 trial):
   - theta0 ~ N(0, I) reaches L/L0 = 1e-3 in ~490 steps, before the first control segment (step 768), so the slow
     modes never matter. The evidence run therefore starts every eigenmode with the same expected loss
     (theta0 = O lambda^{-1/2} z).
   - With the document's first-version constants (horizon 8, c_max 0.2, cap 0.25) the predicted gain is
     <= 3 % and the controller is never accepted: all coupled arms equal the base. The document puts these
     constants up for calibration in P0 ("阈值在 P0 校准后冻结"; horizon 8 / c_max are P1 defaults).
   - Horizon = W (the control segment over which C is held), c_max = 5, no relative cap: at kappa = 1e4 the
     estimated C equals the exact one and beats random C, matched update RMS and beta-tuned momentum on 19-20 of
     20 instances. At kappa = 100 every arm reaches the target (~200 steps) before control starts.
   - c_max sweep {2, 5, 20} and d = 2 / 128 / eta = 0.2 cells: see section 5 once done.

## 3. Design (frozen in the manifest after calibration)

- Quadratic: two blocks of d/2; lambda log-uniform in [1/kappa, 1] on random eigen-slots; O = blockdiag(O1, O2)
  G(phi), G rotating slot i with slot h+i by the cross-block angle phi. Same (d, idx) -> same O1, O2, permutation,
  z for every kappa and phi. P = I (fixed preconditioner first; varying P is a later step only if this passes).
- Gradient noise: independent N(0, sigma^2) per coordinate in every gradient evaluation, probes included. This is
  the pessimistic case for the estimator: probes on a fixed probe batch would cancel additive noise exactly.
- Arms on each cell (20 instances, paired, common training noise): mom_b{beta} for beta in
  {0, .5, .8, .9, .95, .98, .99} (EMA momentum at the same eta; mom_b0.9 = uncoupled base, mom* = per-cell best by
  median steps-to-target then median final loss, chosen in-sample, which favours the control); est (probe-fitted R);
  exact (R = D^T H D); rand (random C, Frobenius norm and active cycles of est); rms (no coupling, step size scaled
  each step by est's ||delta_base + delta_rot|| / ||delta_base||); est_bstar (est on beta*, secondary);
  est_doc (document constants, secondary).
- Momentum is the EMA form of AdamW at the same nominal eta. Heavy-ball momentum at the same eta has an effective
  step eta/(1 - beta) (up to 100x), which is the matched-RMS question, not the momentum question, at a fixed
  step-size scan; it is not used as the control.
- Grid: deterministic d {2,16,64,128} x kappa {10,1e2,1e3,1e4} x phi {0,pi/8,pi/4} x eta {.05,.2,.5,1} (192 cells);
  noise sigma {1e-3,1e-2} on d {16,64} x all kappa x phi {0,pi/4} x eta {.2,1} (64 cells; a fixed subset instead of
  a data-chosen boundary, so the noise cells are pre-registered).
- Metrics per run: steps to L/L0 <= 1e-3 (not reached is recorded, never extrapolated), gradient evaluations to
  target (probes counted), L/L0 at 5000, noise floor (median of the last 500 steps), max update, acceptance and
  rejection reasons, ||C||, rotation/base norm ratio, cap hits.

## 4. Decision rule as applied

Per instance, paired speedup of X over Y: t_Y / t_X if both reach the target, else the progress ratio
P_X / P_Y at step 5000 with P = min(-ln(L/L0), ln 1000). Per cell: S = median over the 20 instances,
wins = instances with speedup > 1.
- better(X, Y): S >= 1.10 and wins >= 15/20. close(est, exact): S(est vs exact) >= 1/1.10.
- pass cell: close(est, exact) and est better than rand, mom* and rms.
- G1 (sigma = 0): pass cells with d >= 16 and eta*lambda_max >= 0.2 cover >= 2 kappa values and >= 2 values of d.
- G2 (sigma = 1e-3): pass cells cover >= 2 kappa values.
- supported = G1 and G2; challenged = not G1 (no learned advantage over the controls, or only update norm), or G1
  and not G2 (the advantage does not survive estimation under noise; the record says whether exact also failed).
- d = 2 cells are the exact 2-D mode-decay demonstration (section 5 item 1 of the source); random C equals learned
  C there by symmetry, so they cannot be pass cells.

## 5. Calibration result and frozen constants

T-0018 trial RUN-0023 on dev instances 1000-1019 (dirty tree, never evidence), gate-type cells
d {16,64,128} x kappa {1e3,1e4} x phi {0,pi/4} x eta {0.2,1}, sigma 0 (24 cells):

| controller | pass cells / 24 | median rotation/base norm |
|---|---|---|
| section-2 values (horizon 8, c_max 0.2, cap 0.25) | 0 (never accepted; predicted gain <= 3 %) | - |
| horizon W, c_max 2, no cap | 9 | ~1.6 |
| horizon W, c_max 5, no cap | 15 | ~2.7 |
| horizon W, c_max 20, no cap | 11 | ~3.5 |

Frozen: horizon W, c_max 5, no relative cap (est_doc keeps the section-2 values as a secondary arm). All other
section-2 values unchanged.

Noise pilot (dev, c_max 5): at sigma 1e-3 and 1e-2 the probe-fitted R fails the held-out check in every cycle
(reason 1, 80/80), so est equals the base, while exact keeps S ~1.3-1.8 over every control on 20/20 instances.
G2 had been written (section 4) before this pilot. With independent noise per probe evaluation, the source's
one probe pair per 32 steps at 0.1 x update norm cannot resolve the slow-subspace response
(signal ~ eps * lambda_slow << sigma). The secondary arm est_common (paired probes share the draw, as a fixed
probe batch would) isolates this.

d = 2: est trails exact (S 0.69-0.92) at kappa >= 1e3 because the ridge (1e-3 of the mean Gram eigenvalue)
biases the 1/kappa eigenvalue of R; learned C equals random C there, as expected.

Smoke test of run/summarize touched three evidence cells (d16 kappa1e3 phi pi/4 eta1 sigma 0 / 1e-3;
d2 kappa1e4 phi0 eta1) after every constant had been fixed. Nothing was changed after it.

Design commit: T-0018 00ad27b.

## 6. After this test

Supported -> varying P (Adam-type diagonal preconditioner with the section-2 drift check) as the next task before a
verdict covers "先固定 P，再加入变化的 P". Challenged -> verdict; P1 (H-0015) would need a different design.

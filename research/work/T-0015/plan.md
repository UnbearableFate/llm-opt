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
- Gradient noise: N(0, sigma^2) per coordinate in every training gradient (shared by the arms of a cell). Probes
  follow section 2.2's fixed probe batch: the + and - evaluations of a pair share one draw, so additive noise
  cancels (revised after RV-0016#F2). est_indep (independent draws) is a stress arm reported separately. In this
  noise model the probe estimate differs from the exact response only through ridge bias and finite directions;
  the probe-batch Hessian error of an LLM is not represented (a P1 question).
- Arms on each cell (20 instances, paired, common training noise): mom_b{beta} for beta in
  {0, .5, .8, .9, .95, .98, .99} (EMA momentum at the same eta; mom_b0.9 = uncoupled base, mom* = per-cell best by
  median steps-to-target then median final loss, chosen in-sample, which favours the control); est (probe-fitted R);
  exact (R = D^T H D); rand (random C, Frobenius norm and active cycles of est); rms (no coupling; on est's
  rotating steps an update of exactly est's total update norm along its own -m, RV-0016#F1); rand_x / rms_x (the
  same controls matched to exact, RV-0016#F3); est_bstar (est on beta*), est_doc (document constants), est_indep
  (stress), rms_ratio (own momentum step times est's total/base norm factor on its rotating steps: the same factor
  rather than the same norm; D8), all secondary. Section 2.2's perturbation-scale check (0.05 / 0.2 x update norm) is run once per cycle
  (RV-0016#F5); the acceptance gain uses the fitted objective with its penalty (RV-0016#F4).
- Momentum is the EMA form of AdamW at the same nominal eta. Heavy-ball momentum at the same eta has an effective
  step eta/(1 - beta) (up to 100x), which is the matched-RMS question, not the momentum question, at a fixed
  step-size scan; it is not used as the control.
- Grid: deterministic d {2,16,64,128} x kappa {10,1e2,1e3,1e4} x phi {0,pi/8,pi/4} x eta {.05,.2,.5,1} (192 cells);
  noise sigma {1e-3,1e-2} on d {16,64} x all kappa x phi {0,pi/4} x eta {.2,1} (64 cells; a fixed subset instead of
  a data-chosen boundary, so the noise cells are pre-registered).
- Metrics per run: steps to L/L0 <= 1e-3 (not reached is recorded, never extrapolated), gradient evaluations to
  target (executed, and with the scheduled drift checks), L/L0 at an evaluation budget of 5000 and at step 5000,
  noise floor (median of the last 500 steps), max update, acceptance and rejection reasons, ||C||, rotation/base
  norm ratio, cap hits. Medians of steps-to-target: unreached = +inf, mean of the 10th and 11th of 20 (RV-0016#F7).

## 4. Decision rule as applied

Per instance, paired speedup of X over Y: t_Y / t_X if both reach the target, else the progress ratio
P_X / P_Y at step 5000 with P = min(-ln(L/L0), ln 1000). Per cell: S = median over the 20 instances,
wins = instances with speedup > 1.
- better(X, Y): S >= 1.10 and wins >= 15/20. close(est, exact): S(est vs exact) >= 1/1.10.
- pass cell: close(est, exact) and est better than rand, mom* and rms.
- G1 (sigma = 0): pass cells with d >= 16 and eta*lambda_max >= 0.2 cover >= 2 kappa values and >= 2 values of d.
- G2 (sigma = 1e-3): pass cells cover >= 2 kappa values.
- exact pass: exact better than rand_x, mom* and rms_x.
- supported = G1 and G2. A challenge needs one of the source's stop conditions to be shown (RV-0016#F2):
  (a) estimation error removes the advantage: in G1/G2 cells, exact passes, est does not and trails exact
  (S < 1/1.10), covering >= 2 kappa values; (b) rotation adds update norm without net acceleration, shown
  positively: in G1/G2 cells the rotation lengthened est's updates before its endpoint (median len_gain >= 1.10:
  sum of ||delta|| up to the target over the plain momentum step norms of the same steps) and the control moving
  exactly est's update length along -m was at least as fast (S(rms over est) >= 1/1.10), covering >= 2 kappa
  values. est against the base is reported separately and never decides (b) (RV-0016#F2 recheck). Status:
  supported if G1 and G2; else challenged (a) if (a); else challenged (b) if (b) and not G1; otherwise
  inconclusive, naming the failed comparison (e.g. losing only to random C or mom*, or the exact-response
  advantage vanishing under noise).
- Revision note: the first version mapped any failure of G1 or G2 to "challenged" and used independent probe noise
  as the primary model; both changed after RV-0016 before any evidence run.
- d = 2 cells are the exact 2-D mode-decay demonstration (section 5 item 1 of the source); random C equals learned
  C there by symmetry, so they cannot be pass cells.

## 5. Calibration result and frozen constants

Dev instances 1000-1019 only (dirty tree, trials, never evidence); gate-type cells d {16,64,128} x kappa {1e3,1e4}
x phi {0,pi/4} x eta {0.2,1}, sigma 0 (24 cells).

First design (T-0018 trial RUN-0023; rms then scaled its own step by est's total/base norm factor):

| controller | pass cells / 24 | median rotation/base norm |
|---|---|---|
| section-2 values (horizon 8, c_max 0.2, cap 0.25) | 0 (never accepted; predicted gain <= 3 %) | - |
| horizon W, c_max 2, no cap | 9 | ~1.6 |
| horizon W, c_max 5, no cap | 15 | ~2.7 |
| horizon W, c_max 20, no cap | 11 | ~3.5 |

After RV-0016 (rms = est's total update norm along its own -m; penalized acceptance gain; scale check; common
probe noise), same 24 cells:

| horizon W, no cap | pass | all pass conditions but rms | est:rms S (wins) | est:mom* S | est:rand better | rot/base |
|---|---|---|---|---|---|---|
| c_max 2 | 0 | 12 | 0.82-0.97 (0-1) | 1.07-1.52 (20) | 12 | 1.6 |
| c_max 5 | 0 | 20 | 0.54-0.92 (0) | 1.29-1.95 (20) | 20 | 2.7 |
| c_max 20 | 0 | 19 | 0.45-0.93 (0-5) | 1.29-2.06 (20) | 19 | 3.5 |

est = exact in every cell (S 1.00), so the estimate is not the problem; exact fails against rms_x the same way.
No c_max gives a pass cell: an update of the same norm along -m reaches the target faster than the rotation. The
eta range (eta lambda_max <= 1, far below the EMA-momentum stability limit 2(1+beta)/(1-beta) = 38 at beta 0.9) is
fixed by the source. (Corrected after RV-0024#F4: an earlier sentence here said a longer step speeds every mode in
this range; that is false for modes with complex characteristic roots, whose modulus is sqrt(beta) at any eta.) Frozen: c_max 5 (tie on pass cells
broken by the cells meeting every other pass condition; the value of the first design), horizon W, no relative cap;
est_doc keeps the section-2 values. A ratio-matched check (c_max 2, 4 cells) gave est over rms_ratio S 1.05-1.12
(17-20 wins), hence the secondary arm rms_ratio (D8): the status depends on which reading of "matched update RMS"
is used, and the rule uses the absolute one (RV-0016#F1).

Expected status if the evidence repeats the dev result: not G1; mechanism (a) not shown (exact also fails); (b)
shown -> challenged (b). Dev check of the revised (b) inputs (c_max 5, 4 cells, kappa 1e3/1e4): len_gain median
1.54-1.98, S(rms over est) 1.10-1.87 with 20/20 wins.

Noise (dev, c_max 5, sigma 1e-3, common probes, d {16,64}, 16 cells): est accepted 97-100 % of cycles, est = exact,
pass 0 (rms ahead, S 0.52-0.87). Earlier pilot with independent noise per probe evaluation: the probe-fitted R fails
the held-out check in every cycle (reason 1, 80/80) and est equals the base, while exact keeps S ~1.3-1.8 over the
controls of the first design; one probe pair per 32 steps at 0.1 x update norm cannot resolve the slow-subspace
response (signal ~ eps lambda_slow << sigma). That case is the stress arm est_indep (D5).

d = 2: est trails exact (S 0.69-0.92) at kappa >= 1e3 because the ridge (1e-3 of the mean Gram eigenvalue) biases
the 1/kappa eigenvalue of R; learned C equals random C there, as expected.

Smoke tests: the first design's smoke test touched three evidence cells (d16 kappa1e3 phi pi/4 eta1 sigma 0 / 1e-3;
d2 kappa1e4 phi0 eta1) after every constant had been fixed; nothing was changed after it. The revised design was
smoke-tested on dev instances only.

Design commits: T-0018 00ad27b (first), 1ee2f47 (after RV-0016), f9471dd (mechanism (b) shown positively).

## 6. After this test

Supported -> varying P (Adam-type diagonal preconditioner with the section-2 drift check) as the next task before a
verdict covers "先固定 P，再加入变化的 P". Challenged -> verdict; P1 (H-0015) would need a different design.

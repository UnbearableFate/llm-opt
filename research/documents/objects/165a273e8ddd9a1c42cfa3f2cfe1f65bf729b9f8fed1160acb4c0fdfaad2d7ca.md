# RV-0016 design review at 00ad27b905ed

The simulator resets the displacement basis and sample window, collects 6r fit and 2r held-out directions, and implements the projected EMA dynamics and antisymmetric update on the current training gradient. Random C uses the accepted cycles and Frobenius norm of est. The momentum scan shares eta and training noise across arms and tunes beta in-sample. The plan and RUN-0023 disclose calibration on indices 1000–1019, the first-version comparison, and the three evidence smoke cells after constants were frozen. Horizon W, c_max 5 and the relaxed rotation cap are defensible for a calibrated P = I variant. Their scientific interpretation depends on the update-matched control.

1. The RMS arm replays est’s total/base ratio on its own momentum. Once the trajectories separate, their base norms differ. In a deterministic d=16 dev check, instance 1000 at step 770 moved 0.172500 in est and 0.169023 in rms. Match the actual per-instance update norm along the control’s own direction and test an active cycle.

2. Failure of G1 or G2 automatically challenges H-0014, even when neither source stopping condition is established. In particular, a failure only with independent probe noise can override a multi-kappa advantage with the source’s same-batch probes. Report that stress result separately and require evidence for the stated mechanism before assigning a hypothesis-level challenge.

3. D1 judges exact against rand and rms matched to est. When est rejects every noisy cycle, both controls are the base even if exact rotates strongly. This can count a pure update-size gain as an exact pass and attribute its loss to estimation. Match those controls to exact for this diagnostic, or restrict D1 and its use in the verdict to what the unmatched comparisons establish.

4. The fitted objective includes gamma times squared Frobenius norm of C. Held-out gain drops that term before the 5% acceptance check. A candidate can pass on rollout energy while missing the required improvement in the predicted objective. Use the fitted penalty in the validation objective or document and justify a different acceptance rule.

5. Section 2.2 calls for checking perturbation scales 0.05 and 0.2 alongside 0.1 and rejecting unreliable scale responses. The simulator uses only 0.1. Exact linearity justifies a shortcut for the noiseless quadratic, but independent noise makes observed signal-to-noise scale-dependent. Account for the check or explicitly scope this variant and its evaluation cost.

6. Control windows increment evals by two per scheduled probe, but all probe evaluations and drift checks are inside in_id. D6 also substitutes fixed-step progress when either arm misses target, even though est spent more evaluations. Distinguish scheduled from executed probe cost and report hit-based evaluation ratios separately from progress at a common evaluation budget.

7. For 20 instances rank_key uses the 11th ordered hit time, while the manifest specifies median steps and cell comparisons use the conventional median. This can select a slower momentum baseline: ten 100s plus ten 120s have median 110 but lose to twenty 115s under rank_key. Use a consistent declared median and censoring convention in selection and reporting.

The RMS observation used the committed simulator on three development instances starting at 1000, kappa 10000, phi pi/4, eta 1, sigma 0 with the cell's prescribed seeds. At least one instance had different update norms on 4231 of the 5000 steps. The existing RMS test supplies an all-ones ratio. A nontrivial check should compare the realized norms once the two directions have separated.

The predeclared G1/G2 thresholds are implemented. A challenge needs more than missing a coverage threshold. For example, the current G1 explanation can say est lacks two condition numbers when it met that criterion and missed only the dimension count. The shared-draw arm D5 compares only to exact and momentum, so the current design cannot reconstruct the complete pass rule for source-style probes. Independent noise is a defensible stress test in its own right.

The 33 semantic tests passed in the clean review worktree. All extra numerical checks used development instances. No evidence grid was run.

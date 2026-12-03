# S0 · R1 evidence and action timing audit

R1's full AdamW improvement is identifiable at each 128-step fork. Fixed rank-8 and rank-16 projection worsened dev NLL relative to the common fork state at all three checkpoints. Rank-8 complement kept 0.765–0.807 of full progress, and both fresh-basis projection arms also worsened dev NLL. The archived result supports stopping the original Gate 1. H07-A's half-strength action, probe-measured action value and advantage from history remain unmeasured on R1.

## Reproduce the audit

From the project checkout containing this delivery, run `bash research/work/T-0076/check.sh`. It pins one allowed CPU, hides GPUs, uses the project's Python with NumPy and CPU PyTorch operations, and prints estimates, differences, fixtures and GNU time output. `S0_PYTHON` selects an equivalent environment. `--archive-root`, `--runs-root` and `--data-root` select relocated inputs. `--archive-only` performs the archive checks without re-running either synthetic fixture. The command fails on changed input fingerprints, misaligned IDs, counts or steps, and absolute estimate discrepancies above $10^{-10}$. The appendix manifests are described below.

## Paired retention at 128 steps

For evaluation $j$, $V_j=\sum_i \mathrm{NLL}_{j,i}/\sum_i n_i$. Each arm's progress is $V_0-V_j$ and retention divides that progress by $\Delta=V_0-V_{\text{full}}$. Matched `text.dev` IDs have identical order and counts in 60 NPZs, including the repeated fork evaluations and the 32- and 64-step files. Each NPZ covers 980 length-1,024 sequences and 1,003,520 tokens on data v2. All three fork repeats reproduced the original sums and the archived Runner totals.

The audit used NumPy PCG64 seed 0, with 10,000 multinomial draws of 980 sequences and the same multiplicities for every paired value. It took the 2.5th and 97.5th percentiles. A nonpositive full improvement makes the retention ratio undefined for that draw. At 128 steps all 10,000 ratios per arm are defined at all three forks. The full-reference retention is exactly one wherever defined. All denominator lower bounds exceed zero, so no 512-step extension applies.

| Fork | $V_0$ | $V_\text{full}$ | Full improvement $\Delta$ [95% interval], nat/token | Largest absolute difference from RES-0376 |
| --- | ---: | ---: | --- | ---: |
| 50M | 4.04137979 | 4.01879798 | 0.02258182 [0.02077082, 0.02440938] | 2.16e-13 |
| 100M | 3.72997918 | 3.72086911 | 0.00911006 [0.00777979, 0.01044467] | 3.58e-13 |
| 150M | 3.58498301 | 3.58073412 | 0.00424889 [0.00345382, 0.00504782] | 1.61e-12 |

| Arm | 50M retention [95% interval] | 100M | 150M |
| --- | --- | --- | --- |
| Full | 1 [1, 1] | 1 [1, 1] | 1 [1, 1] |
| Fixed rank 8 | −0.567 [−0.623, −0.520] | −1.091 [−1.286, −0.948] | −1.231 [−1.521, −1.031] |
| Fixed rank 16 | −0.606 [−0.665, −0.556] | −1.116 [−1.320, −0.965] | −1.278 [−1.578, −1.073] |
| Rank-8 complement | 0.770 [0.746, 0.791] | 0.807 [0.765, 0.840] | 0.765 [0.698, 0.816] |
| Fresh rank 8 | −2.200 [−2.395, −2.038] | −2.165 [−2.533, −1.890] | −3.204 [−3.925, −2.708] |
| Fresh rank 16 | −2.056 [−2.236, −1.903] | −1.829 [−2.140, −1.594] | −3.139 [−3.846, −2.655] |

One of the two fixed ranks needed retention ≥0.90 at every identifiable fork. Both failed. The six gating point estimates agree with the rounded D-0054 table. D-0054 prints 0.01045 as the 100M denominator upper bound, about 0.00000533 above the archived machine value. The CLI reports each signed difference against RES-0376. Across the six arms within each fork, the archived logs carry identical train IDs, LR, real clocks, cumulative decay and microbatch counts over 128 updates. Each arm took 256 backward calls. The one seed produced three correlated checkpoints from one Dense42M trajectory. The intervals quantify paired dev-sequence sampling at those checkpoints. They cannot estimate sensitivity to independent training seeds or controller effects. Complement retention over 128 steps follows its own changing gradients and state, so it does not decompose the full arm's improvement additively with projection retention.

D-0011 (DOC-0033@2) found that a smooth-fit synthetic closure missed immediate observed kicks and delayed hidden kicks, though it predicted delayed observed kicks. D-0018 (DOC-0040@2) found that training with observed-coordinate kicks improved the tested responses, with a narrow advantage under noise. This motivates an action-response and excitation test. Neither synthetic record estimates action value or establishes a memory kernel in R1.

## Replay and decision timing

Let row $n$ label the completed update from $\theta_{n-1}$ to $\theta_n$. The historical writer calls the same pre-update parameters `theta_before`. The fixed basis uses the first 64 replay displacements divided by their actual LR, with $\rho=\exp(-1/256)$. The anchor is the state at the end of those 64 updates. The fresh basis additionally sees the 256 window updates and the final update to the fork. Each rank uses its own weighted sketch. The saved layout has 41,689,600 unique coordinates with FP32 parameters and FP64 projected coordinates.

| R1 fork | Early checkpoint | Fixed-basis updates | Archived window rows | Saved branch origin |
| --- | ---: | --- | --- | ---: |
| 50M | 2731 | 2732–2795 | 2796–3051 | 3052 |
| 100M | 5783 | 5784–5847 | 5848–6103 | 6104 |
| 150M | 8834 | 8835–8898 | 8899–9154 | 9155 |

| Field | Shape per window | When its information becomes available |
| --- | --- | --- |
| `step` | `(256,)` int64 | Accepted-update index stamped after commit |
| `x_r8`, `x_r16` | `(256,8)`, `(256,16)` | Before update $n$, coordinates of the parameter state relative to the anchor |
| `a_ref_r8`, `a_ref_r16` | `(8,)`, `(16,)` | End of the 64-update basis window, projected anchor |
| `lr`, `log_lr`, `loss`, `grad_norm`, `clip_coef`, gradient log-RMS before and after clipping | `(256,)` each | LR is determined by the committed-token clock before $n$. Loss and gradient use the batch and pre-update parameters of $n$. Clipping is determined after backward. |
| `d_norm`, `u_r8`, `u_r16`, `captured_r8`, `captured_r16` | `(256,)` per scalar, `(256,8)` and `(256,16)` for $u$ | After the real AdamW proposal at $n$. $u=U^Td_n/\eta_n$, capture is $\lVert U^Td_n\rVert/\lVert d_n\rVert$. |
| Three moment log-RMS columns | `(256,)` each | After $n$, from raw `exp_avg`, `exp_avg_sq` and its square root without bias correction |
| Legacy branch dev NLL | `(980,)` sums per evaluation | At origin and after each arm's updates 32, 64 and 128. The window `loss` column is training loss, and neither archive carries H07-A's paired probe scores. |

All non-index window arrays are float64. No archived row had zero displacement. The writer's capture ratio has a zero denominator when displacement vanishes, so the CPU reference records a zero diagnostic at that boundary while testing the update separately.

For features after update $n$, align $x$ from the next row's **pre-update** coordinate with $n$'s $u$, gradient scale and moments. This join is valid only inside one trajectory and basis version, across consecutive real updates with no intervening kick or reset. It exposes 255 post-update coordinates per window, or 252 rows with four proposals once the leading three incomplete histories are removed. The last row lacks a matching next coordinate. Adding `lr * u` alone would omit projected weight decay. At a new trajectory or basis, clear the history and require four real observations in the new coordinates. Exclude the perturbation jump from the update target and break alignment where the jump intervenes. A five-update response prediction uses $n+1$ through $n+5$ only as targets.

The writer stored raw quantities and log-RMS transforms. Gate 2 did not run, so the windows carry no fitted scaler, lag state or recorded fit/holdout assignment. For a subsequent offline fit, derive centering and scales only from complete fit groups and freeze them before tune or held-out scoring. Tune groups set hyperparameters and the action-selection error bound. For the action protocol, decide after real update $n$, apply the held coefficient to each unadjusted proposal in the next 16 accepted updates, then score $L_a(n+16)-L_1(n+16)$ on paired training probes. The deployed decision has no access to that score or that block's future gradients. An offline oracle needs separate probe subsets for selecting and scoring its action. The synthetic perturbation begins at update 5, preserves the post-4 features and decision, and changes the later state and score at update 20. A separate basis change confirms history resets.

The actual v2 group ID lists contain 435,261 train, 129 probe and 832 dev text groups with zero pairwise overlap. Train groups supply main batches. The probe candidate pool is held out from the main train stream by the data builder. A new mechanism study must freeze disjoint fit-, tune- and score-probe subsets from eligible training-side groups and keep each trajectory's start, data segment, intervention, history and counterfactual arms together. Dev is reserved for predeclared training-effect evaluation and final test stays closed. The archive identifies the old dev and arm batch roles but has no such intervention/probe assignments, probe labels or independent training groups for action-value validation.

The windows omit full parameter, gradient and moment vectors, full de-decayed displacements, bias-corrected $U^T\widehat m$ and $U^T\operatorname{diag}((\sqrt{\widehat v}+\epsilon)^{-1})U$, as well as per-row batch/RNG state, action choices and perturbed twins. The raw logs and preserved end states are useful provenance. They cannot fill these per-step observability gaps through joins on step number.

## CPU AdamW reference

The reference uses the project's `Runner` and `DisplacementTap` with real stock AdamW on a six-parameter synthetic model, compared step by step with independent FP64 gradient, clipping, moment and bias-correction arithmetic. It tests $a\in\{0,0.5,1\}$ with a rank-one basis that mixes a decayed matrix coordinate and an undecayed bias coordinate. It reuses the R1 decay and moment conventions (matrix decay 0.1, bias decay 0, `betas=(0.9,0.95)`, epsilon $10^{-8}$) and uses a short fixture-only LR schedule and clip threshold. The update is $(1-\eta_n wd_g)\theta_{n-1}+(I-P)d_n+aPd_n$. At $a=1$ it agrees with the untouched proposal; at $a=0$ its displacement is the complement. Within each arm the moment update uses that arm's real current gradient. Different later parameters may generate different moments. The reference checks moment tensors, per-parameter AdamW bias counters, batch IDs and position, consumed and committed synthetic tokens, cumulative decay, LR and backward counts. It includes zero displacement at both zero and positive LR. The full reference check uses 12 accepted toy updates, 48 synthetic token positions and 24 backward calls, with no corpus tokens.

## Archive disposition and reconstruction cost

- [records.json](records.json) pins E-0016@3, the mandate DOC-0140@1 (Git `5862bfd782426a740ac58681b3bba4a6e6f4f805`), the four historical decisions, RES-0373–0376@1 and supporting R1/trial records. For decisions without revision fields, it records finalized and updated timestamps and the rationale revision when present. The record fingerprint is SHA-256 of the `record` object from `rl show ID --json`, serialized with sorted keys, separators `(",", ":")` and UTF-8 without ASCII escaping. The historical writer and fork code are pinned to `0798202e7b949b587a224272c9af717e33e41e92`, R1 to `04b620e6ecb2ebb2a87f9680701c1456d8447fe3`.
- [local-files.tsv](local-files.tsv) lists 330 files fingerprinted directly. Roots are `archive=/home/yu/workspace/llm-opt/research/artifacts`, `runs=/home/yu/workspace/llm-opt-runs`, `data=/home/yu/workspace/llm-opt-data/v2` and `project=/home/yu/workspace/llm-opt`. It includes imported raw evaluations, windows, drift and analysis reports, production logs, seven local R1 checkpoints and the two 50M L4 fixed bases. Recorded import hashes use BLAKE2b-256. The T-0054 SHA-256 staging list matches the local R1 inputs and L4 bases. The CLI rechecks 276 files, including every listed archive file and the R1 log, data manifest and group maps used in the audit.
- [miyabi-files.tsv](miyabi-files.tsv) records 371 read-only path checks over the project's Miyabi SSH connection on 2026-12-03 UTC. Of these, 356 were present, 15 returned ENOENT and none were inaccessible. The six required early/fork checkpoint sets, R1 logs, the two staged L4 bases, production raw logs and all 18 branch-end directories with checkpoint members were present. The 18 checkpoints remain under the RQ-0011 disposition decision. Metadata confirms presence and size, without rehashing remote weights. The three scratch replay states were removed by the historical writer after comparison. Their comparison logs survive.
- All 12 exact rev3 production basis paths are absent, consistent with the deletion receipt MSG-0240/0241. The four reachable RES-0359 trial bases at 50M are candidate exact substitutes. The two archived replay manifests report matching BLAKE2b-128 digests for all four, and the trial files were seen by direct metadata read. Byte identity is inferred from those historical digests, pending content verification on any later reuse. The 50M L4 bases are distinct references for the angle check.
- The 100M and 150M fixed and fresh basis bytes are missing at their registered addresses. The basis-generation procedure is reconstructible from the six preserved R1 early/fork states, aligned data v2 (`59c327ffc4cf`), original RunSpec `18a50f4a49818f28244ca0a6c9105d6f`, logged LR/batch schedule, parameter layout, sealed sketch settings and compatible GH200 environment (`0c24bf4b58d2-cu130`, deterministic BF16 autocast and FP32 parameters). Rebuilding requires real replay, followed by comparison with R1 logs, saved state and basis digests or declared numerical tolerances. The 64-update prefix gives the fixed basis, while a total of 321 updates gives the fresh basis and repeats the fork-state diagnostics. The archived projected windows alone underdetermine those bases and the missing high-dimensional states. Exact cross-platform or replay-to-replay bytes are unverified. Historical H07-A counterfactual branches and probe responses were never collected and require new data collection if authorized.

| Historical cost | 50M | 100M | 150M |
| --- | ---: | ---: | ---: |
| 321-update GH200 replay with sketches and integrity diagnostics, s | 68.12 | 64.02 | 65.55 |
| Six 128-update arms, summed wall s including evaluation | 154.73 | 141.49 | 148.51 |
| 20 archived per-sequence dev evaluations, s included above | 39.67 | 35.92 | 38.09 |
| PBS charged GH200 s | 256 | 234 | 243 |

The historical runs reprocessed 15,777,792 replay tokens across the three replays. The arms processed 37,748,736 train-token positions and the 60 NPZs cover 60,211,200 dev-token positions, plus one matching Runner evaluation at each fork. Historical production charged 733 GH200 seconds, or 939 with the earlier engine smoke. RES-0359's separate 50M trial took 66.75 replay seconds and charged 87 GH200 seconds. Timings for a fixed-only reconstruction, verifying or staging the trial bases on a new host, richer moment observations, and H07-A perturbation/paired probe evaluations are unmeasured. The historical arm timings include old dev scoring and therefore do not price the new three-action protocol.

D-0052 revised the 0.01 fork-state stopping bound after the trial and before evidence to constrain parameters only. The separate per-step loss limit of 0.01 and the 50M fixed-basis angle limit of 10° continued to apply. The recorded max replay loss relative differences were 0.00013219, 0.00010778 and 0.00009638. The original moment-inclusive rule fails every fork, while the revision passes every fork. The archive provides the drift aggregates below, and the temporary replay states are absent. The CLI independently rechecks loss and LR from logs and applies both rules to the stored state and angle measurements. The full arms began at the saved L4 fork checkpoints and compared against R1's next 128 logged LR/loss values.

| Fork | Parameters relative L2 | First moment relative L2 | Second moment relative L2 | Original / revised |
| --- | ---: | ---: | ---: | --- |
| 50M | 0.002131 | 0.019888 | 0.006129 | fail / pass |
| 100M | 0.001305 | 0.016969 | 0.010727 | fail / pass |
| 150M | 0.000530 | 0.015076 | 0.006203 | fail / pass |

Only 50M had an L4 angle reference, with observed maxima 0.980° and 0.988°. The original state discrepancy matters for any later claim of equivalence in richer optimizer coordinates.

## S0 resource accounting

Single-core measured preparation used 13.85 local CPU seconds for inventory/inspection, archive checks and the first fixture invocation. That invocation stopped at the synthetic zero-denominator assertion, which omitted the expected NLL field from the result. The task test records the corrected check and its user/system CPU time. The preparation time excludes ordinary shell and Git inspection. Review accounting belongs to the review record. S0 used zero GPU hours, zero corpus training tokens, zero new model/probe evaluations and no registered evidence runs. Temporary files are in `/home/yu/workspace/llm-opt-runs/scratch-T-0076`. Shared inputs and remote state were read-only.

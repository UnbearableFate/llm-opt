# How sensitive is H07-P1 (H-0039) to R1's data repetition under v1? (for RQ-0004, 2026-12-02)

> Superseded 2026-12-02: the user chose data v2 (RQ-0004, A); R1 runs single-epoch. Kept as the record of the v1 assessment.

Facts (data v1, r1.yaml): text.train = 24,417 sequences of 1024 → 1,526.06 steps per epoch at 16 sequences/step.
R1's forks fall at epoch boundaries: fork 3052 is 2 sequences before the end of epoch 2, 6104 is 4 before the end
of epoch 4, 9155 is 22 before the end of epoch 6. So every H07 branch trains on data seen 2, 4 or 6 times, and
the basis window (the 320 steps before each fork) is the end of the previous epoch. No measurement yet; the
assessment below is a reading, with the published data-constrained result (Muennighoff et al. 2023, "Scaling
Data-Constrained Language Models": up to about 4 epochs of repetition cost little loss, beyond that returns fall
quickly) as the only outside anchor.

| part of the test | sensitivity | why |
|---|---|---|
| Gate 1 denominator (dev-NLL improvement of 128 full steps) | high at 100M/150M, low at 50M | at 4–6 epochs the dev gain per step shrinks and can stall while train loss keeps falling; the plan then extends to 512 steps and excludes a fork that is still not identifiable; fewer than 2 identifiable forks makes gate 1 undetermined → verdict inconclusive |
| Gate 1 meaning (retention R) | high at 100M/150M | the update then mixes generalising and memorising directions; whether the top update subspace keeps dev progress in that regime need not match P2/P3, which plan 500M–20B-token runs (H07 § 4) meant to be single-epoch — a pass or fail could transfer wrongly |
| Gate 2 (kick-fitted closure of projected updates) | moderate | a training-trajectory prediction question (Adam momentum + curvature response); repetition changes gradient-noise statistics and the curvature seen, not the mechanism; less tied to dev NLL |
| Fork at 50M | low | end of epoch 2: within the range where repetition is close to unique data |

Options for H07:

- **A (v2, text.train 0.5B; dev/test identical by checksum):** R1's 200M becomes single-epoch; H07's plan, code
  (T-0044) and dev evaluation are unchanged (the dev split is the same files). Preferred for H07.
- **B (keep v1):** H07 runs as planned and reports repetition as a limit; real risk that gate 1 is undetermined
  (inconclusive) or regime-specific at the 100M/150M forks. I would add a descriptive train-vs-dev gap per fork.
- **C (shorten lengths):** for H07 it would move the forks below 25M tokens (inside one epoch), close to the end of
  the 10M-token warmup, and change H-0039's stated checkpoints (the user's call). Not recommended for H07.

H07 needs nothing else from the decision: under A the R1 needs in plan.md § 1 stay the same (fork steps are set
by token counts, not by the data size).

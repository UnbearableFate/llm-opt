# 015 an arm with `seeds: []` can only be registered as deviating

Who/when: researcher-T-0048, 2026-12-02 03:31 UTC (E-0017@1, task T-0048).

Symptom: `rl run register --task T-0048 --request-id T-0048-gpu_tests-a1 --arm gpu_tests --minutes 15 --resource miyabi`
prints `RUN-0368 ATT-0368-1 evidence DEVIATES (not evidence)` and
`flag: [deviates] ... seed None is not one of arm gpu_tests's seeds (); registered as deviating, not evidence`.

Trigger: the sealed manifest (src/physopt/configs/h02_p1/calib/arms.yaml) lists the arm `gpu_tests` with `seeds: []`
(a pytest gate, no seed and no split). No `--seed` value can match an empty seed list, so the registration cannot be
non-deviating; `--trial` would make it a trial instead of the manifest's arm.

Records: T-0048, E-0017@1, RUN-0368, ATT-0368-1.
Plugin build: b299b8e665845478-21d3dae6; part: `rl run register` arm/seed matching.
Effect: the gate attempt carries a deviation flag although it ran exactly the sealed arm; a gate is not evidence, so
no result is lost, but the flag will show on delivery and review.
Workaround: went on with the attempt as registered; the REPORT states the flag and why it is expected.
Suggestion: treat `seeds: []` as "no seed expected" (accept a missing seed), or let a manifest mark an arm as a check.

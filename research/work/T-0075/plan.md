# H-0061 · H07-A measurement gate

D-0073 and RQ-0015 select the A route. The source design is docs/Hypothesis/H07_mz_state_memory_followup.md §§3, 5–6, 8.1–8.2 and 12.3. This gate asks whether the measurement distinguishes the source of action value on controlled systems. The old three R1 forks are observations on one training trajectory.

1. Audit the existing evidence and reproduce the R1 retention estimates from the archived per-sequence evaluations. Reconcile timing, optimizer/displacement semantics, grouping and provenance. See s0.md.
2. Independently build the CPU experiment and its semantic fixtures from the source protocol. This engineering step can proceed while the old files are checked because it consumes no R1 data. See s1.md. Require both preparations before releasing experimental evidence runs.
3. Seal and dispatch a development-only experiment on a few fresh instances. Check response size, optimal-action distinguishability, stability and actual cost before freezing the independent assessment. Record any change made using development data. If the measurement is invalid, stop or correct and retest with a new record.
4. With a viable development calibration, seal the code, settings, contrasts and held-out seeds in an execute task, with 20 fresh instances per family. Retain all failures, ambiguous comparisons and raw grouped scores. A held-out failure forecloses promotion on this design. Use independent review for the design and the final verdict.
5. Report the scope of each conclusion and whether H-0062 has met its prerequisite. The coordinator owns release of later tasks.

All work local CPU, no training tokens or GPU use. S0 ≤2 CPU core-hours and S1 ≤12 inclusive of tests, review, development, failures and analysis. Run numerical work single-threaded and record measured CPU use. Allocate S1 initially ≤2 core-hours to preparation, ≤2 to development, ≤6 to new-instance execution, reserving ≤2 for reviews and analysis. No automatic retries. Per-task ceilings must fit the remaining stage allowance.

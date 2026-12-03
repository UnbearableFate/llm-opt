# H-0061 · CPU measurement gate

**Proposed verdict: challenged for the sealed calibration. Hold the independent confirmation and H-0062.** The development gate required both systems in each positive stratum to pass individually. Two of six passed. Every nominal positive had an identifiable primary response and enough score groups with resolved action values, so lack of measured action separation does not explain the decision.

| Nominal stratum | Blind action class in the two systems | Primary response E₅ per system | Full gate |
| --- | --- | --- | --- |
| Constant | Matched norm in both. The fixed half step was optimal within the three projected actions. | 0.527, 0.538 | 0 of 2 |
| Current | Current in both, agreeing with analytic recovery | 0.565, 0.530 | 0 of 2 |
| Hidden | History in both, with gains against all frozen controls | 0.113, 0.136 | 2 of 2 |

The sealed A1 forecast fits an affine map of enhanced current-state features. Its visible-kick E₅ exceeded 0.20 on all four nominal constant/current systems. The primary responses were identifiable, and the full-state reference reproduced them with zero paired error.

A post hoc comparison of forecasts already saved in RES-0424 shows that the choice of current-state representation mattered. In the order constant-1, constant-2, current-1, current-2, S-random gave E₅ of 0.235, 0.237, 0.260 and 0.240. A-random gave 0.185, 0.209, 0.249 and 0.211. Both random-feature controls improved on A1 in every one of these four systems. Only A-random on constant-1 reached 0.20 among these nominal comparisons. A-random also reached 0.191 and 0.164 on the two constant/length controls. The lowest visible-kick A1 E₅ across all 18 systems was 0.361. These measurements locate a limitation in the frozen A1 forecast and show a concrete alternative worth evaluating on fresh data. The sealed decision uses A1 throughout.

In the two constant systems, the equal-length full-direction control improved on the best fixed projected half step by 0.0160 and 0.0103 loss units. This control acts outside the three projected actions. The half step recovered the true projected optimum, while the broader empirical comparison selected matched norm.

On the two hidden/nominal systems, the history policy selected the analytic action winner in every score group. A4 met the forecast gates on the primary hidden kick, with errors 0.113 and 0.139 times those of the strongest current model. The best current models themselves had E₅ of 0.997 and 0.977 on that kick. On the secondary visible kick, A4 had E₅ of 0.614 and 0.637, with errors 1.222 and 1.190 times those of the best current model. On the secondary optimizer kick, A4 had E₅ of 0.927 and 1.150, with corresponding best-current ratios of 1.150 and 0.496. The second system shows a relative improvement on the optimizer kick despite a large absolute normalized error.

Each applicable two-system negative stratum had zero erroneous dynamic or history attributions, with a two-sided 95% Wilson interval of approximately [0, 0.658] for 0/2. On both fast-switching systems the projected half step was optimal in every score group. Neither recovered the fixed empirical class: fast-1 selected matched norm and fast-2 was unresolved. White-1 was also unresolved. These development samples leave the population false-positive rate uncertain.

S0 reproduced RES-0376 from paired per-sequence data. Fixed rank-8/16 and fresh projected directions worsened dev loss at all three checkpoints of one R1 seed, while the rank-8 complement retained 76.5%–80.7% of full progress. The CPU fixture verified optimizer clocks, group-specific decay and action timing. The historical windows do not contain independently scored action labels for a new 42M policy.

E-0031 / EV-0035 / RES-0424 is the prospective development screen. The single registered arm ran once at 9327f61b25dd, using 16.09 CPU seconds and zero GPU time, over 18 distinct systems in nine strata. T-0078's report and all 15 registered artifact addresses are available. The raw JSON at /home/yu/workspace/llm-opt-runs/T-0078/ATT-0447-1/raw.json measured 61,254,702 bytes; its SHA-256 was independently verified as e11f9dc8de35d7ec4d66cac70a86fd85f9fbaeea82bc27c46391c4278b17a3e5. The complete attempt directory is retained under MSG-0346 to recheck the response errors, policy contrasts and unresolved controls. RV-0102 passed on the sealed design. The earlier T-0077 engineering review's formal verdict write was denied; its independent assessment of the corrected findings is recorded in MSG-0337.

The single-core screen did not exhaust the computing allowance. Confirmation with 20 new systems per family was withheld under the development gate. No training-effect, resource-benefit or 42M verdict is possible from this run.

# H-0061 · CPU measurement gate

**Proposed verdict: challenged for the sealed calibration. Hold the independent confirmation and H-0062.** The development gate required both systems in each positive stratum to pass individually. Two of six passed. Every nominal positive had an identifiable primary response and enough score groups with resolved action values, so lack of measured action separation does not explain the decision.

| Nominal stratum | Blind action class in the two systems | Primary response E₅ per system | Full gate |
| --- | --- | --- | --- |
| Constant | Matched norm in both. The fixed half step was optimal within the three projected actions. | 0.527, 0.538 | 0 of 2 |
| Current | Current in both, agreeing with analytic recovery | 0.565, 0.530 | 0 of 2 |
| Hidden | History in both, with gains against all frozen controls | 0.113, 0.136 | 2 of 2 |

The visible-kick A1 response errors exceeded 0.20 on all four constant/current systems. The paired full-state reference had zero error on these probes. The miss is specific to the fitted forecast and its inputs; the development data do not identify which representation or fit change would resolve it. Separately, the strongest constant-family competitor applied an equal-length step in the full direction, outside the three projected actions. It improved on the best fixed projected half step by 0.0160 and 0.0103 loss units. The true projected optimum was recovered and the requirement to beat the broader control set failed. Removing this competitor or choosing a different forecast after seeing the results would change the test.

In hidden/nominal, A4's hidden-kick response error was 0.113 and 0.139 times the strongest tune-selected current model's error. The history policy also selected the analytic winner in every score group. These two development systems support the tested hidden-feedback case. The secondary visible probes did not show the same relative forecast gain. Across applicable negatives there were zero erroneous dynamic/history attributions in each two-system stratum; the two-sided 95% Wilson interval for 0/2 is approximately [0, 0.658]. One fast-switching case and one white-noise null had unresolved empirical classes. The low false-positive rate required for general deployment has not been established.

S0 reproduced RES-0376 from paired per-sequence data. Fixed rank-8/16 and fresh projected directions worsened dev loss at all three checkpoints of one R1 seed, while the rank-8 complement retained 76.5%–80.7% of full progress. The CPU fixture verified optimizer clocks, group-specific decay and action timing. The historical windows do not contain independently scored action labels for a new 42M policy.

E-0031 / EV-0035 / RES-0424 is the prospective development screen. The single registered arm ran once at 9327f61b25dd, using 16.09 CPU seconds and zero GPU time, over 18 distinct systems in nine strata. T-0078's report and all 15 registered artifact addresses are available. The raw JSON at /home/yu/workspace/llm-opt-runs/T-0078/ATT-0447-1/raw.json measured 61,254,702 bytes; its SHA-256 was independently verified as e11f9dc8de35d7ec4d66cac70a86fd85f9fbaeea82bc27c46391c4278b17a3e5. The complete attempt directory is retained under MSG-0346 to recheck the response errors, policy contrasts and unresolved controls. RV-0102 passed on the sealed design. The earlier T-0077 engineering review's formal verdict write was denied; its independent assessment of the corrected findings is recorded in MSG-0337.

The single-core screen did not exhaust the computing allowance. Confirmation with 20 new systems per family was withheld under the development gate. No training-effect, resource-benefit or 42M verdict is possible from this run.

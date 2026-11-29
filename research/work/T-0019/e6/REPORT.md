# T-0019 / E-0006 report lines (extracted from summary.md and result.json; no interpretation)

Run: commit 3788ef9, one command (all 5 arms, seeds 0-9), OUT /home/yu/workspace/llm-opt-runs/h07-p0-3788ef9-Vzxzkw, 1860 jobs, wall 61 s, 41 semantic tests passed.

## Verdict, G1-G3, G4 (summary.md, verbatim)

commit 3788ef9e98fe0129ce4b099c557266d31dea1cf1 dirty=False wall 61s cpu 480s jobs 1860

Ratios are mem vs the Markov set (nomem, linext, rf): the largest of the three paired gm ratios (= vs the lowest-error comparator, 'binding'), with Bonferroni-simultaneous Student-t 95 % bounds.

**verdict: challenged** ['response_fail', 'G3_excluded'] — G1 True, G2 False, G3 False (excluded True), replay_gap False, response_fail True, G4 False, balloon False

Rule: check_code if any gated series has a numerical failure; supported = G1 and G2 and G3 and G4 (flat in >= 2 of 3 systems for each sigma); challenged = replay_gap or response_fail or balloon or G3_excluded (each reported); else inconclusive (research/work/T-0017/plan.md § 5)

Numerical failures in gated series: 0

## Gates on SEP cells (mem4)

| cell | test D5 | replay D5 | x_first R5 | x_delayed R5 | y_delayed R5 | G1 | G2 |
|---|---|---|---|---|---|---|---|
| k10_g0.5_s0 | 0.000887 | 8.55e-05 | 2.98 | 0.0109 | 1.13 | True | False |
| k10_g0.5_s0.01 | 0.0296 | 0.00874 | 0.98 | 0.0355 | 0.257 | True | False |
| k10_g1_s0 | 0.000988 | 9.36e-05 | 2.97 | 0.0433 | 1.14 | True | False |
| k10_g1_s0.01 | 0.0298 | 0.00902 | 0.936 | 0.0379 | 0.259 | True | False |
| k100_g0.5_s0 | 0.00383 | 0.000335 | 2.97 | 0.00477 | 0.867 | True | False |
| k100_g0.5_s0.01 | 0.0315 | 0.00866 | 0.995 | 0.0368 | 0.201 | True | False |
| k100_g1_s0 | 0.000924 | 8.45e-05 | 2.98 | 0.00339 | 0.868 | True | False |
| k100_g1_s0.01 | 0.0305 | 0.00868 | 0.991 | 0.0358 | 0.202 | True | False |

G3 (x_first R5, eps 1; mem4 vs Markov set):

- k10_g1_s0: 47.485 [41.444, 54.407] binding nomem passed=False excluded=True (each: nomem 47.485 [41.444, 54.407], linext 0.222 [0.221, 0.223], rf 9.893 [7.412, 13.205])
- k10_g1_s0.01: 5.325 [3.356, 8.448] binding nomem passed=False excluded=True (each: nomem 5.325 [3.356, 8.448], linext 0.070 [0.064, 0.077], rf 2.487 [2.103, 2.942])

## G4: history keeping the PRED gain (kappa 10, g 1, 192 transitions)

- s0: inconclusive (flat 0/3, balloon 0/3); sys2026 {32: None, 64: None, 128: None} not_evaluable; sys2027 {32: None, 64: None, 128: None} not_evaluable; sys2028 {32: None, 64: None, 128: None} not_evaluable
- s0.01: inconclusive (flat 0/3, balloon 0/3); sys2026 {32: None, 64: None, 128: None} not_evaluable; sys2027 {32: None, 64: None, 128: None} not_evaluable; sys2028 {32: None, 64: None, 128: None} not_evaluable

Balloon hits: none



## Numerical failures (result.json decision.numerical_failures)

0 in gated series: []

## S1 (summary.md, verbatim)


- k1_s0_n192_sys2026: abs test_D5 ny32:1, ny64:1, ny128:1; x_first_R5 ny32:None, ny64:None, ny128:None; y_delayed_R5 ny32:None, ny64:None, ny128:None; gain(x_first) {32: None, 64: None, 128: None}
- k1_s0_n192_sys2027: abs test_D5 ny32:1, ny64:1, ny128:1; x_first_R5 ny32:None, ny64:None, ny128:None; y_delayed_R5 ny32:None, ny64:None, ny128:None; gain(x_first) {32: None, 64: None, 128: None}
- k1_s0_n192_sys2028: abs test_D5 ny32:1, ny64:1, ny128:1; x_first_R5 ny32:None, ny64:None, ny128:None; y_delayed_R5 ny32:None, ny64:None, ny128:None; gain(x_first) {32: None, 64: None, 128: None}
- k1_s0_n768_sys2026: abs test_D5 ny32:1, ny64:1, ny128:1; x_first_R5 ny32:None, ny64:None, ny128:None; y_delayed_R5 ny32:None, ny64:None, ny128:None; gain(x_first) {32: None, 64: None, 128: None}
- k1_s0_n768_sys2027: abs test_D5 ny32:1, ny64:1, ny128:1; x_first_R5 ny32:None, ny64:None, ny128:None; y_delayed_R5 ny32:None, ny64:None, ny128:None; gain(x_first) {32: None, 64: None, 128: None}
- k1_s0_n768_sys2028: abs test_D5 ny32:1, ny64:1, ny128:1; x_first_R5 ny32:None, ny64:None, ny128:None; y_delayed_R5 ny32:None, ny64:None, ny128:None; gain(x_first) {32: None, 64: None, 128: None}
- k1_s0.01_n192_sys2026: abs test_D5 ny32:None, ny64:None, ny128:None; x_first_R5 ny32:None, ny64:None, ny128:None; y_delayed_R5 ny32:None, ny64:None, ny128:None; gain(x_first) {32: 1, 64: 1, 128: 1}
- k1_s0.01_n192_sys2027: abs test_D5 ny32:None, ny64:None, ny128:None; x_first_R5 ny32:None, ny64:None, ny128:None; y_delayed_R5 ny32:None, ny64:None, ny128:None; gain(x_first) {32: None, 64: 1, 128: None}
- k1_s0.01_n192_sys2028: abs test_D5 ny32:None, ny64:None, ny128:None; x_first_R5 ny32:None, ny64:None, ny128:None; y_delayed_R5 ny32:None, ny64:None, ny128:None; gain(x_first) {32: None, 64: 1, 128: None}
- k1_s0.01_n768_sys2026: abs test_D5 ny32:2, ny64:3, ny128:3; x_first_R5 ny32:None, ny64:None, ny128:None; y_delayed_R5 ny32:None, ny64:None, ny128:None; gain(x_first) {32: 8, 64: 16, 128: 12}
- k1_s0.01_n768_sys2027: abs test_D5 ny32:2, ny64:2, ny128:3; x_first_R5 ny32:None, ny64:None, ny128:None; y_delayed_R5 ny32:None, ny64:None, ny128:None; gain(x_first) {32: 8, 64: 8, 128: 16}
- k1_s0.01_n768_sys2028: abs test_D5 ny32:2, ny64:2, ny128:3; x_first_R5 ny32:None, ny64:None, ny128:None; y_delayed_R5 ny32:None, ny64:None, ny128:None; gain(x_first) {32: None, 64: 8, 128: 8}
- k10_s0_n192_sys2026: abs test_D5 ny32:0, ny64:0, ny128:0; x_first_R5 ny32:0, ny64:0, ny128:0; y_delayed_R5 ny32:0, ny64:0, ny128:0; gain(x_first) {32: None, 64: None, 128: None}
- k10_s0_n192_sys2027: abs test_D5 ny32:0, ny64:0, ny128:0; x_first_R5 ny32:0, ny64:0, ny128:0; y_delayed_R5 ny32:0, ny64:0, ny128:0; gain(x_first) {32: None, 64: None, 128: None}
- k10_s0_n192_sys2028: abs test_D5 ny32:0, ny64:0, ny128:0; x_first_R5 ny32:0, ny64:0, ny128:0; y_delayed_R5 ny32:0, ny64:0, ny128:0; gain(x_first) {32: None, 64: None, 128: None}
- k10_s0_n768_sys2026: abs test_D5 ny32:0, ny64:0, ny128:0; x_first_R5 ny32:0, ny64:0, ny128:0; y_delayed_R5 ny32:0, ny64:0, ny128:0; gain(x_first) {32: None, 64: None, 128: None}
- k10_s0_n768_sys2027: abs test_D5 ny32:0, ny64:0, ny128:0; x_first_R5 ny32:0, ny64:0, ny128:0; y_delayed_R5 ny32:0, ny64:0, ny128:0; gain(x_first) {32: None, 64: None, 128: None}
- k10_s0_n768_sys2028: abs test_D5 ny32:0, ny64:0, ny128:0; x_first_R5 ny32:0, ny64:0, ny128:0; y_delayed_R5 ny32:0, ny64:0, ny128:0; gain(x_first) {32: None, 64: None, 128: None}
- k10_s0.01_n192_sys2026: abs test_D5 ny32:1, ny64:1, ny128:1; x_first_R5 ny32:0, ny64:0, ny128:None; y_delayed_R5 ny32:0, ny64:0, ny128:0; gain(x_first) {32: None, 64: None, 128: None}
- k10_s0.01_n192_sys2027: abs test_D5 ny32:2, ny64:1, ny128:2; x_first_R5 ny32:None, ny64:0, ny128:None; y_delayed_R5 ny32:0, ny64:0, ny128:0; gain(x_first) {32: None, 64: None, 128: None}
- k10_s0.01_n192_sys2028: abs test_D5 ny32:1, ny64:2, ny128:2; x_first_R5 ny32:0, ny64:None, ny128:0; y_delayed_R5 ny32:0, ny64:0, ny128:0; gain(x_first) {32: None, 64: None, 128: None}
- k10_s0.01_n768_sys2026: abs test_D5 ny32:0, ny64:0, ny128:0; x_first_R5 ny32:0, ny64:0, ny128:0; y_delayed_R5 ny32:0, ny64:0, ny128:0; gain(x_first) {32: None, 64: None, 128: None}
- k10_s0.01_n768_sys2027: abs test_D5 ny32:0, ny64:0, ny128:0; x_first_R5 ny32:0, ny64:0, ny128:0; y_delayed_R5 ny32:0, ny64:0, ny128:0; gain(x_first) {32: None, 64: None, 128: None}
- k10_s0.01_n768_sys2028: abs test_D5 ny32:0, ny64:0, ny128:0; x_first_R5 ny32:0, ny64:0, ny128:0; y_delayed_R5 ny32:0, ny64:0, ny128:0; gain(x_first) {32: None, 64: None, 128: None}

## S2 gate line (summary.md, verbatim)

G1 True, G2 False, G3 False (excluded True), replay_gap False, response_fail True

S2 G3 detail (result.json S2_literal.gates.G3_detail):

- k10_g1_s0: 240.006 [86.467, 666.184] binding nomem
- k10_g1_s0.01: 6.658 [4.156, 10.665] binding nomem

## S3 (summary.md, verbatim)


- system 2027: G1 True, G2 False, G3 False (excluded True), replay_gap False, response_fail True; G3 k10_g1_s0_sys2027 39.528 [26.345, 59.308]; k10_g1_s0.01_sys2027 4.384 [2.762, 6.958]
- system 2028: G1 True, G2 False, G3 False (excluded True), replay_gap False, response_fail True; G3 k10_g1_s0_sys2028 43.906 [29.873, 64.533]; k10_g1_s0.01_sys2028 5.054 [2.900, 8.808]

## S4 process noise: x_first and y_delayed (summary.md, verbatim)

### x_first@1

| cell | nomem | linext | rf | mem1 | mem4 | mem8 | mori0 | mori4 | plain4 | plainfull | mem4 vs Markov set (binding) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| k1_g1_s0 | 0.709 | 11.5 | 0.687 | 0.723 | 0.866 | 0.903 | 0.206 | 0.261 | 6.94e-16 | 7.57e-16 | 1.261 [1.122, 1.425] (rf) |
| k1_g1_s0.01 | 0.708 | 11.5 | 0.687 | 0.724 | 0.86 | 0.898 | 0.205 | 0.26 | 0.0178 | 0.0178 | 1.251 [1.108, 1.422] (rf) |
| k10_g1_s0 | 0.561 | 13.4 | 0.568 | 0.633 | 0.804 | 0.837 | 0.0446 | 0.0551 | 8.21e-16 | 8.98e-16 | 1.432 [1.222, 1.761] (nomem) |
| k10_g1_s0.01 | 0.557 | 13.3 | 0.567 | 0.632 | 0.794 | 0.833 | 0.05 | 0.0597 | 0.0236 | 0.0236 | 1.426 [1.215, 1.746] (nomem) |
| k100_g1_s0 | 0.581 | 13.7 | 0.527 | 0.606 | 0.785 | 0.827 | 0.00532 | 0.00547 | 9.93e-16 | 9.77e-16 | 1.489 [1.271, 1.744] (rf) |
| k100_g1_s0.01 | 0.576 | 13.7 | 0.528 | 0.607 | 0.782 | 0.824 | 0.0254 | 0.0255 | 0.0245 | 0.0245 | 1.481 [1.281, 1.711] (rf) |

### y_delayed@1

| cell | nomem | linext | rf | mem1 | mem4 | mem8 | mori0 | mori4 | plain4 | plainfull | mem4 vs Markov set (binding) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| k1_g1_s0 | 1.65 | 3.23 | 1.97 | 1.65 | 1.74 | 1.55 | 2.94 | 2.66 | 3.47 | 3.4 | 1.056 [0.963, 1.159] (nomem) |
| k1_g1_s0.01 | 1.65 | 3.68 | 1.99 | 1.65 | 1.74 | 1.55 | 2.92 | 2.65 | 3.45 | 3.38 | 1.055 [0.969, 1.148] (nomem) |
| k10_g1_s0 | 0.554 | 0.206 | 0.495 | 0.578 | 0.635 | 0.938 | 0.033 | 0.0153 | 0.0221 | 0.0207 | 3.084 [2.569, 3.702] (linext) |
| k10_g1_s0.01 | 0.554 | 0.403 | 0.497 | 0.579 | 0.64 | 0.935 | 0.0438 | 0.0305 | 0.0347 | 0.0337 | 1.588 [1.365, 1.847] (linext) |
| k100_g1_s0 | 0.593 | 0.335 | 0.493 | 0.595 | 0.628 | 0.994 | 0.00028 | 1.03e-15 | 2.2e-09 | 2.16e-09 | 1.877 [1.714, 2.054] (linext) |
| k100_g1_s0.01 | 0.599 | 0.455 | 0.49 | 0.602 | 0.633 | 0.992 | 0.0254 | 0.0253 | 0.0252 | 0.0252 | 1.389 [1.141, 1.692] (linext) |

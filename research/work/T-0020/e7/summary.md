# H05-P0 summary

Primary arm est_doc: **challenged** (pre-registered rule, DESIGN.md § 6).

| arm | status | kappas with S-cells | S-cells (main) | N2 qualified / exec share / refusal | N3 qualified / exec share / refusal | negatives ok | S_fixed cells (descriptive) |
|---|---|---|---|---|---|---|---|
| exact_doc | challenged | [10.0, 100.0] | 11 | 383 / 0.796 / 0.204 | 560 / 0.000 / 1.000 | False | 3 at kappa [10.0] |
| exact_doc_cur | challenged | [100.0] | 1 | 383 / 0.530 / 0.470 | 560 / 0.000 / 1.000 | False | 0 at kappa [] |
| exact_open | challenged | [10.0, 100.0] | 17 | 383 / 1.000 / 0.000 | 560 / 0.000 / 1.000 | False | 8 at kappa [10.0, 100.0] |
| est_doc | challenged | [] | 0 | 383 / 0.000 / 1.000 | 560 / 0.098 / 0.902 | True | 0 at kappa [] |
| est_doc_cur | challenged | [] | 0 | 383 / 0.000 / 1.000 | 560 / 0.080 / 0.920 | True | 0 at kappa [] |
| est_open | challenged | [10.0, 100.0] | 3 | 383 / 0.000 / 1.000 | 560 / 0.109 / 0.891 | False | 3 at kappa [10.0, 100.0] |

Context arms (main grid, cells with a net time gain by the same metric): mzero: 37 cells at kappa [10.0, 100.0], lr1.5: 115 cells at kappa [10.0, 100.0, 1000.0, 10000.0], lr2: 128 cells at kappa [10.0, 100.0, 1000.0, 10000.0], anderson: 114 cells at kappa [10.0, 100.0, 1000.0, 10000.0]

Rejection reasons (instances) per set and arm:

- iso exact_doc: no_real_mode_in_window 1920, uncontrollable 240
- iso exact_doc_cur: no_real_mode_in_window 1920, uncontrollable 240
- iso exact_open: no_real_mode_in_window 1920, uncontrollable 240
- iso est_doc: pred_1step 1038, no_real_mode_in_window 513, residual_correlated 320, bootstrap 153, probe_validation 79, amplitude_se 32, degenerate 13, amplitude_sign_adjacent 10, uncontrollable 2
- iso est_doc_cur: pred_1step 1038, no_real_mode_in_window 513, residual_correlated 320, bootstrap 153, probe_validation 79, amplitude_se 32, degenerate 13, amplitude_sign_adjacent 10, uncontrollable 2
- iso est_open: pred_1step 1038, no_real_mode_in_window 513, residual_correlated 320, bootstrap 153, probe_validation 79, amplitude_se 32, degenerate 13, amplitude_sign_adjacent 10, uncontrollable 2
- main exact_doc: executed 4448, uncontrollable 2520, no_real_mode_in_window 1560, pred_drop 87, transient 25
- main exact_doc_cur: executed 3281, uncontrollable 2520, no_real_mode_in_window 1560, pred_drop 1279
- main exact_open: executed 4560, uncontrollable 2520, no_real_mode_in_window 1560
- main est_doc: pred_1step 4797, no_real_mode_in_window 1849, bootstrap 807, executed 400, amplitude_sign_adjacent 239, amplitude_se 228, pred_10step 98, uncontrollable 97, residual_correlated 47, probe_validation 43, transient 20, degenerate 15
- main est_doc_cur: pred_1step 4797, no_real_mode_in_window 1849, bootstrap 807, executed 400, amplitude_sign_adjacent 239, amplitude_se 228, pred_10step 98, uncontrollable 97, residual_correlated 47, probe_validation 43, pred_drop 20, degenerate 15
- main est_open: pred_1step 4797, no_real_mode_in_window 1849, bootstrap 807, executed 473, amplitude_sign_adjacent 239, amplitude_se 228, pred_10step 98, residual_correlated 47, uncontrollable 44, probe_validation 43, degenerate 15
- n2 exact_doc: executed 391, pred_drop 190, no_real_mode_in_window 120, transient 19
- n2 exact_doc_cur: pred_drop 387, executed 211, no_real_mode_in_window 120, transient 2
- n2 exact_open: executed 600, no_real_mode_in_window 120
- n2 est_doc: pred_1step 719, no_real_mode_in_window 1
- n2 est_doc_cur: pred_1step 719, no_real_mode_in_window 1
- n2 est_open: pred_1step 719, no_real_mode_in_window 1
- n3 exact_doc: uncontrollable 560, no_real_mode_in_window 400
- n3 exact_doc_cur: uncontrollable 560, no_real_mode_in_window 400
- n3 exact_open: uncontrollable 560, no_real_mode_in_window 400
- n3 est_doc: pred_1step 404, no_real_mode_in_window 246, bootstrap 100, executed 70, residual_correlated 62, uncontrollable 36, amplitude_sign_adjacent 17, amplitude_se 11, pred_drop 8, probe_validation 5, degenerate 1
- n3 est_doc_cur: pred_1step 404, no_real_mode_in_window 246, bootstrap 100, residual_correlated 62, executed 59, uncontrollable 36, pred_drop 19, amplitude_sign_adjacent 17, amplitude_se 11, probe_validation 5, degenerate 1
- n3 est_open: pred_1step 404, no_real_mode_in_window 246, bootstrap 100, executed 79, residual_correlated 62, uncontrollable 35, amplitude_sign_adjacent 17, amplitude_se 11, probe_validation 5, degenerate 1

S-cells (main):

- loguniform_d128_k100_b0.9_e0.2_s0.001 exact_doc: open 20, acted 20, resolved 20, drop 0.99, net mean 2.05 med 1.5, pos 0.75, vs rand 2
- loguniform_d128_k100_b0.9_e0.2_s0.001 exact_open: open 20, acted 20, resolved 20, drop 1.00, net mean 2.05 med 1.5, pos 0.75, vs rand 2.6
- loguniform_d128_k100_b0.9_e0.2_s0.01 exact_doc: open 20, acted 20, resolved 20, drop 0.99, net mean 2.55 med 1.5, pos 0.80, vs rand 3.25
- loguniform_d128_k100_b0.9_e0.2_s0.01 exact_open: open 20, acted 20, resolved 20, drop 0.99, net mean 2.55 med 1.5, pos 0.80, vs rand 3.35
- loguniform_d16_k100_b0.9_e0.2_s0 exact_doc: open 14, acted 13, resolved 13, drop 0.99, net mean 9.64 med 3, pos 0.85, vs rand 13.1
- loguniform_d16_k100_b0.9_e0.2_s0 exact_open: open 14, acted 14, resolved 14, drop 1.00, net mean 18.7 med 4, pos 0.86, vs rand 19.6
- loguniform_d16_k100_b0.9_e0.2_s0.001 exact_doc: open 12, acted 11, resolved 11, drop 0.99, net mean 18.2 med 11.5, pos 0.82, vs rand 16.4
- loguniform_d16_k100_b0.9_e0.2_s0.001 exact_open: open 12, acted 12, resolved 12, drop 1.00, net mean 31.1 med 17, pos 0.83, vs rand 39.7
- loguniform_d16_k10_b0.9_e0.05_s0 exact_doc: open 17, acted 11, resolved 11, drop 0.61, net mean 17.5 med 11, pos 1.00, vs rand 18.4
- loguniform_d16_k10_b0.9_e0.05_s0 exact_open: open 17, acted 17, resolved 17, drop 0.99, net mean 43.6 med 42, pos 1.00, vs rand 50.4
- loguniform_d16_k10_b0.9_e0.05_s0.001 exact_doc: open 15, acted 9, resolved 9, drop 0.96, net mean 8.8 med 2, pos 1.00, vs rand 14.1
- loguniform_d16_k10_b0.9_e0.05_s0.001 exact_open: open 15, acted 15, resolved 15, drop 0.99, net mean 40.2 med 17, pos 1.00, vs rand 42.9
- loguniform_d16_k10_b0.9_e0.05_s0.01 exact_doc: open 16, acted 11, resolved 11, drop 0.74, net mean 17.2 med 7, pos 0.82, vs rand 19.2
- loguniform_d16_k10_b0.9_e0.05_s0.01 exact_open: open 16, acted 16, resolved 16, drop 0.99, net mean 39.2 med 35, pos 0.81, vs rand 45
- loguniform_d2_k100_b0.99_e0.2_s0 exact_doc: open 16, acted 16, resolved 16, drop 0.99, net mean 26 med 10, pos 0.75, vs rand 22.6
- loguniform_d2_k100_b0.99_e0.2_s0 exact_doc_cur: open 16, acted 16, resolved 16, drop 0.99, net mean 26 med 10, pos 0.75, vs rand 25.3
- loguniform_d2_k100_b0.99_e0.2_s0 exact_open: open 16, acted 16, resolved 16, drop 1.00, net mean 26.1 med 10, pos 0.75, vs rand 31.6
- loguniform_d2_k100_b0.9_e0.5_s0 exact_open: open 8, acted 8, resolved 8, drop 1.00, net mean 122 med 100, pos 1.00, vs rand 136
- loguniform_d2_k100_b0.9_e0.5_s0 est_open: open 8, acted 8, resolved 8, drop 0.62, net mean 84.2 med 78.5, pos 1.00, vs rand 123
- loguniform_d2_k100_b0.9_e0.5_s0.001 exact_open: open 9, acted 9, resolved 9, drop 1.00, net mean 215 med 204, pos 1.00, vs rand 240
- loguniform_d2_k100_b0.9_e0.5_s0.01 exact_open: open 6, acted 6, resolved 6, drop 0.99, net mean 201 med 212, pos 1.00, vs rand 202
- loguniform_d2_k10_b0.9_e0.05_s0 exact_open: open 15, acted 15, resolved 15, drop 0.99, net mean 175 med 144, pos 1.00, vs rand 165
- loguniform_d2_k10_b0.9_e0.05_s0 est_open: open 15, acted 15, resolved 13, drop 0.62, net mean 107 med 118, pos 1.00, vs rand 126
- loguniform_d2_k10_b0.9_e0.05_s0.001 exact_open: open 16, acted 16, resolved 16, drop 0.99, net mean 151 med 122, pos 1.00, vs rand 136
- loguniform_d2_k10_b0.9_e0.05_s0.001 est_open: open 16, acted 12, resolved 12, drop 0.62, net mean 66.7 med 76, pos 1.00, vs rand 87.1
- loguniform_d2_k10_b0.9_e0.05_s0.01 exact_open: open 18, acted 18, resolved 18, drop 0.99, net mean 163 med 152, pos 1.00, vs rand 124
- loguniform_d64_k10_b0.9_e0.05_s0 exact_doc: open 18, acted 18, resolved 18, drop 0.96, net mean 8.44 med 4, pos 0.89, vs rand 11.6
- loguniform_d64_k10_b0.9_e0.05_s0 exact_open: open 18, acted 18, resolved 18, drop 0.99, net mean 8.67 med 4.5, pos 0.89, vs rand 12.4
- loguniform_d64_k10_b0.9_e0.05_s0.001 exact_doc: open 18, acted 18, resolved 18, drop 0.96, net mean 11.4 med 4, pos 0.83, vs rand 14.4
- loguniform_d64_k10_b0.9_e0.05_s0.001 exact_open: open 18, acted 18, resolved 18, drop 0.99, net mean 12.1 med 4, pos 0.83, vs rand 14.7
- loguniform_d64_k10_b0.9_e0.05_s0.01 exact_doc: open 20, acted 20, resolved 20, drop 0.95, net mean 8.5 med 5.5, pos 0.90, vs rand 10.3
- loguniform_d64_k10_b0.9_e0.05_s0.01 exact_open: open 20, acted 20, resolved 20, drop 0.99, net mean 9 med 5.5, pos 0.90, vs rand 12.7
- loguniform_d2_k100_b0.9_e0.5_s0.1 exact_open: open 8, acted 8, resolved 8, drop 0.82, net mean 156 med 132, pos 0.75, vs rand 30.6
- loguniform_d2_k10_b0.9_e0.05_s0.1 exact_open: open 13, acted 13, resolved 13, drop 0.96, net mean 184 med 103, pos 0.92, vs rand 162
- loguniform_d2_k10_b0.9_e0.05_s0.3 exact_open: open 11, acted 11, resolved 11, drop 0.89, net mean 198 med 133, pos 0.82, vs rand 169
- loguniform_d2_k10_b0.9_e0.05_s1 exact_open: open 10, acted 10, resolved 10, drop 0.89, net mean 103 med 114, pos 0.80, vs rand 156

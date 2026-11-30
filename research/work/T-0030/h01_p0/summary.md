# H01-P0 (H-0002) summary

status: **challenged**; reasons: ['STEP: effective step size explains more than half of the gain']
lambda*: 1000.0; commits: {'dev': 'ad64d6c0697b4ac8b035a29788d1e95871e95841', 'eval': 'ad64d6c0697b4ac8b035a29788d1e95871e95841'}; dirty: {'dev': False, 'eval': False}

ratios are SD / comparator (geometric mean over 20 eval seeds; < 1 = SD better), 95 % t-interval

- G0 identities: True (fails 0, nonfinite 0)
- G1 drift 0, forced discount vs S (CEL): C_lo 1.141 [1.130, 1.153], C_hi 1.399 [1.382, 1.417]; advantage cells [] -> pass
- G2 SD vs S over P: CEL 0.930 [0.924, 0.936], FE_r 0.384 [0.344, 0.429] -> True
- G3 SD vs U over P: CEL 0.817 [0.807, 0.828], FE_r 0.369 [0.338, 0.404] -> True
- G4 skew, cond minus global SD/S log gain: 0.1091 [0.1033, 0.1149] (margin 0.0513) -> False; global 1.027 [1.013, 1.041], cond 1.145 [1.128, 1.162]
- STEP: q 0.0293 [0.0144, 0.0442], phi 0.902 [0.738, 1.124] -> yes; Hp phi -0.335
- NOGAIN False, DOMINATED False

## P cells, SD vs S

| cell | CEL | class | FE_r | class |
|---|---|---|---|---|
| w0.002_s0_burst4_global | 1.094 [1.076, 1.114] | harm | 1.125 [1.021, 1.240] | harm |
| w0.002_s0_burst16_global | 0.962 [0.935, 0.989] | imprecise | 0.791 [0.651, 0.960] | advantage |
| w0.002_s0_burst64_global | 0.905 [0.884, 0.927] | advantage | 0.018 [0.009, 0.038] | advantage |
| w0.002_s0.1_burst4_global | 1.007 [1.004, 1.010] | harm | 1.029 [1.017, 1.041] | harm |
| w0.002_s0.1_burst16_global | 0.932 [0.918, 0.946] | advantage | 0.986 [0.960, 1.012] | no_benefit |
| w0.002_s0.1_burst64_global | 0.794 [0.782, 0.807] | advantage | 0.707 [0.685, 0.730] | advantage |
| w0.01_s0_burst4_global | 1.097 [1.035, 1.163] | harm | 0.874 [0.732, 1.043] | imprecise |
| w0.01_s0_burst16_global | 0.876 [0.856, 0.897] | advantage | 0.244 [0.182, 0.329] | advantage |
| w0.01_s0_burst64_global | 0.855 [0.846, 0.865] | advantage | 0.009 [0.005, 0.017] | advantage |
| w0.01_s0.1_burst4_global | 1.138 [1.103, 1.174] | harm | 1.017 [0.962, 1.075] | no_benefit |
| w0.01_s0.1_burst16_global | 0.810 [0.802, 0.819] | advantage | 0.680 [0.652, 0.708] | advantage |
| w0.01_s0.1_burst64_global | 0.774 [0.769, 0.780] | advantage | 0.672 [0.641, 0.704] | advantage |

## Secondary

- S1 uniform drift SD vs S (CEL): 1.150 [1.147, 1.153]
- S1 burst4: 1.083 [1.077, 1.089]
- S1 burst16: 0.893 [0.886, 0.901]
- S1 burst64: 0.831 [0.825, 0.837]
- S1 omega 0.002: 0.945 [0.934, 0.955]
- S1 omega 0.01: 0.915 [0.904, 0.926]
- S2 shares on SD-advantage cells: {'cells': ['w0.002_s0_burst64_global', 'w0.002_s0.1_burst16_global', 'w0.002_s0.1_burst64_global', 'w0.01_s0_burst16_global', 'w0.01_s0_burst64_global', 'w0.01_s0.1_burst16_global', 'w0.01_s0.1_burst64_global'], 'H': {'q': 0.07041797381610379, 'q_lo': 0.06666486624078262, 'q_hi': 0.07417108139142496, 'phi': 0.9267250006466734, 'phi_lo': 0.9091003057891968, 'phi_hi': 0.9476802518454005}, 'Hp': {'q': -0.07427332903437125, 'q_lo': -0.07761662994381371, 'q_hi': -0.0709300281249288, 'phi': 0.049911980384551795, 'phi_lo': 0.03959036791443914, 'phi_hi': 0.05977195190684668}}
- S6 D_vs_F_cel: 1.056 [1.048, 1.064]
- S6 D_vs_F_fe_r: 0.944 [0.923, 0.966]
- S6 F_vs_S_cel: 1.138 [1.122, 1.153]
- S6 F_vs_S_fe_r: 1.040 [0.964, 1.123]
- S6 SD_vs_F_cel: 0.817 [0.807, 0.828]
- S6 SD_vs_F_fe_r: 0.369 [0.338, 0.404]
- S6 H_vs_S_cel: 0.936 [0.922, 0.951]
- S6 H_vs_S_fe_r: 0.377 [0.336, 0.422]
- S6 Hp_vs_S_cel: 1.025 [1.001, 1.049]
- S6 Hp_vs_S_fe_r: 1.030 [0.994, 1.067]
- S6 SD_vs_H_cel: 0.993 [0.978, 1.008]
- S6 SD_vs_H_fe_r: 1.019 [0.997, 1.041]
- S7 SD vs S fe_all: 0.972 [0.963, 0.982]
- S7 SD vs S mse_mc: 0.966 [0.957, 0.976]
- S5 dev lambda curve: {'3': -6.571898374425831, '10': -6.5861988053199445, '30': -6.607518845676746, '100': -6.616206048183327, '300': -6.617440507816995, '1000': -6.629038918533255}
- edge selections: 0 []
- tuning failures: []

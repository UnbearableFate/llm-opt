# E-0011 (H08-P0) summary

verdict: **supported**  (check_code reasons: {'U_fail': False, 'nonfinite_B': False, 'A_reference_diverged': False})

- U Kalman unit: pass=True {'U1_consistency': True, 'U2_riccati': True, 'U3_open_loop': True}
- indicator: lam=0.0001, CV AUC=0.939, base rate=0.678
- G1 H_omega0.0001: pass AUC=0.990 PR-AUC=0.995 cell MAE=0.082 fail rate=0.728 n=21000
- G1 H_omega0.003: pass AUC=0.953 PR-AUC=0.962 cell MAE=0.137 fail rate=0.640 n=21000
- G1 H_d512: pass AUC=0.969 PR-AUC=0.980 cell MAE=0.119 fail rate=0.656 n=2560
- G1 H_d1024: pass AUC=1.000 PR-AUC=1.000 cell MAE=0.117 fail rate=0.625 n=256
- G1: **pass**; G2: **pass** (of 8 bracketed curves: consistent 8, inconsistent 0, uninformative 0; screen bracket reproduced 1.0)
- layer A: {'setting_A': False, 'setting_A_sharp_families': 0, 'setting_A_families': 3, 'setting_B': False, 'setting_B_sharp_families': 0}
  - A rr0.0625: dev {'fss': 0.036719885342366046, 'logistic': 0.0337961956193607, 'spline': 0.03549082482843934} best smooth logistic CI [0.0029236897230053454, 0.0029236897230053454] wins=False beta_d=-0.077 beta_T=0.3624914176936058 widths={64: 0.08706542581770355, 128: 0.08706542581770355, 256: 0.08706542581770355, 512: 0.08706542581770355} clusters=20 sharp=False
  - A rr0.2500: dev {'fss': 0.14826592380991752, 'logistic': 0.1501601209681554, 'spline': 0.14815432125734393} best smooth spline CI [-0.0038407594468169333, 0.0037157155271396783] wins=False beta_d=-0.025 beta_T=0.4427963017302232 widths={64: 0.08871927913445923, 128: 0.08907532402673049, 256: 0.08793803447605225, 512: 0.09092575232513982} clusters=20 sharp=False
  - A rr1.0000: dev {'fss': 0.3172218919604532, 'logistic': 0.34518333941596546, 'spline': 0.3557978455701991} best smooth logistic CI [-0.06264669768720565, 0.00026980802911111555] wins=False beta_d=-0.048 beta_T=0.2978166046742662 widths={64: 0.09501377869170449, 128: 0.08985258678879604, 256: 0.09016190435641387, 512: 0.0945299792060044, 1024: 0.08879056768348353} clusters=30 sharp=False
  - B sigma0: dev {'fss': 2.000001000058178e-06, 'logistic': 7.93292153345925e-05, 'spline': 5.784709113445978e-06} best smooth spline CI [-4.163178924726581e-06, -3.2788946794369186e-06] wins=True beta_d=-0.576 beta_T=None widths={64: 0.11194774251403392, 128: 0.12389394655946082, 256: 0.11190679279248693, 512: 0.11013808684546435, 1024: 0.14083492250532473} clusters=10 sharp=False
  - B sigma0.01: dev {'fss': 4.309088621399599, 'logistic': 1.0299554431036835e-05, 'spline': 2.000001000058178e-06} best smooth spline CI [4.22545102215146, 4.371666282157361] wins=False beta_d=-9.250 beta_T=None widths={64: 0.10818217443989361, 128: 0.10884964905354945, 256: 0.10852357710384891, 512: 0.10878699116303715, 1024: 0.10839254973295988} clusters=10 sharp=False

## allocation (reported)

- s0_uniform: {'fail': 0.7642857142857142, 'cos': 0.7729732719065112, 'loss_ratio': 49.09991381488864, 'n_changes': 0.0, 'n_rejected': 0.0, 'n_requests': 0.0}
- s0_random: {'fail': 0.6071428571428571, 'cos': 0.7751607090708074, 'loss_ratio': 50.63053145881925, 'n_changes': 92.5, 'n_rejected': 0.0, 'n_requests': 0.0}
- s0_residual: {'fail': 0.7642857142857142, 'cos': 0.7729732719065112, 'loss_ratio': 49.09991381488864, 'n_changes': 0.0, 'n_rejected': 140.0, 'n_requests': 140.0}
- s0_indicator: {'fail': 0.7642857142857142, 'cos': 0.7729732719065112, 'loss_ratio': 49.09991381488864, 'n_changes': 0.0, 'n_rejected': 140.0, 'n_requests': 140.0}
- s0_indicator_minus_uniform_fail: {'mean': 0.0, 'se': 0.0, 'n': 10}
- s0_indicator_minus_random_fail: {'mean': 0.15714285714285708, 'se': 0.00871571677034435, 'n': 10}
- s0_indicator_minus_residual_fail: {'mean': 0.0, 'se': 0.0, 'n': 10}
- s0.01_uniform: {'fail': 1.0, 'cos': 0.6720777038522627, 'loss_ratio': 4.125863409268012, 'n_changes': 0.0, 'n_rejected': 0.0, 'n_requests': 0.0}
- s0.01_random: {'fail': 0.9014285714285716, 'cos': 0.6731333213117511, 'loss_ratio': 4.194768890658706, 'n_changes': 92.5, 'n_rejected': 0.0, 'n_requests': 0.0}
- s0.01_residual: {'fail': 1.0, 'cos': 0.6720777038522627, 'loss_ratio': 4.125863409268012, 'n_changes': 0.0, 'n_rejected': 140.0, 'n_requests': 140.0}
- s0.01_indicator: {'fail': 1.0, 'cos': 0.6720777038522627, 'loss_ratio': 4.125863409268012, 'n_changes': 0.0, 'n_rejected': 140.0, 'n_requests': 140.0}
- s0.01_indicator_minus_uniform_fail: {'mean': 0.0, 'se': 0.0, 'n': 10}
- s0.01_indicator_minus_random_fail: {'mean': 0.09857142857142855, 'se': 0.006370994362028412, 'n': 10}
- s0.01_indicator_minus_residual_fail: {'mean': 0.0, 'se': 0.0, 'n': 10}

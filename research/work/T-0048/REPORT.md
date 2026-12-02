# T-0048 · E-0017@3 report (H02-P1 calibration on Miyabi GH200)

Calibration complete. The revision 2 GPU gate and revision 3 calibration ran on Miyabi GH200.

## 1. Gate: gpu_tests at revision 2 (ATT-0372-1, RUN-0372)

- Sealed commit: d498c0fc54582bbf215fa286c7786bf15010bc68 (E-0017@2). Revision 1 (531c52ae69e8, ATT-0368-1) failed this gate;
  its files stay under `e0017/` (GATE_FAILURE.md). Revision 2 files: `e0017/r2/`.
- Environment: env `0c24bf4b58d2-cu130` (lock 0c24bf4b58d2), GPU NVIDIA GH200 120GB, torch 2.12.1+cu130, CUDA 13.0, Python 3.13.13;
  node mg0026.
- PBS job 4360958.opbs, queue debug-g, submitted 14:01:12 JST, started 14:10:32 (queue wait about 9 min), walltime used 00:00:59
  (0.0164 GPU·h, U-0033), exit 0.
- Command (driver): `python -m pytest -q -rs -p no:cacheprovider --basetemp=<out>/gpu_tests/pytest tests/methods/h02_refresh -k cuda`.
- Counts: **17 passed, 1 skipped, 165 deselected, 0 failed, 0 errors** (18 selected of 183), returncode 0. These are exactly the
  expected counts of the brief. Skip reason: `tests/methods/h02_refresh/test_h02_equivalence.py:52`, FP64 parameters are covered on CPU
  (the FP64-on-CUDA case, by design).
- Job log line (`e0017/r2/gpu_tests.ATT-0372-1.log`): `CC=/usr/bin/gcc (11.4.1) CXX=/usr/bin/g++ (11.4.1)`.
- Registration note: the arm has `seeds: []`, so `rl run register` flags ATT-0372-1 as "deviates" (docs/bug-report/015); the imported
  result RES-0357 is `usable=False (2 missing_locally)` because the manifest's artifact paths are Miyabi paths (files fetched to
  `e0017/r2/gpu_tests/`). The gate is not evidence.
- Submission: `qsub` over `ssh miyabi-g` (no MCP job tools; RQ-0008), environment variables as the brief.

## 2. Revision 3 calibration and resume

Sealed commit `2c5a77e1e16b96fb8590635ee2502c4af6b8bc37` (E-0017@3). Resume authorized on 2026-12-02.
The two pre-pause jobs used the same frozen environment and compiler as the gate. PBS history confirmed a
start time and exit status 0 for each. The result manifests matched the sealed arm, seed, commit, split and
configuration. Each import was usable with all three declared artifacts verified locally.

| Arm | PBS job | Attempt | Queue | Queue wait | Wall time used | GPU·h | Result |
|---|---|---|---|---:|---:|---:|---|
| `lr_3e-4` | 4361647.opbs | ATT-0381-1 | debug-g | 01:47:51 | 00:02:44 | 0.04556 (U-0037) | RES-0362 |
| `timing_F_K8` | 4361649.opbs | ATT-0382-1 | debug-g | 00:36:39 | 00:00:52 | 0.01444 (U-0038) | RES-0363 |

First batch after resume (all submitted through `ssh miyabi-g` and `qsub` per RQ-0008).
Wall-time requests are 1.5 times the scheduler-reported durations above.

| Arm | PBS job | Attempt | Queue | Wall time requested |
|---|---|---|---|---:|
| `lr_3e-3` | 4364289.opbs | ATT-0389-1 | debug-g | 00:04:06 |
| `lr_3e-2` | 4364292.opbs | ATT-0390-1 | debug-g | 00:04:06 |
| `timing_F_K64` | 4364294.opbs | ATT-0391-1 | debug-g | 00:01:18 |
| `timing_every` | 4364295.opbs | ATT-0392-1 | debug-g | 00:01:18 |

After `timing_F_K64` completed and freed a slot, `timing_qr_full_K16` was submitted to
`debug-g` as 4364372.opbs (ATT-0393-1, 00:01:18 requested). This completed submission of
the fixed round-1 and timing arms. Further LR arms follow the sealed `next-arms` rule
after all round-1 LR results are available.

| Arm | PBS job | Queue wait | Wall time used | GPU·h | Result |
|---|---|---:|---:|---:|---|
| `lr_3e-3` | 4364289.opbs | 00:05:56 | 00:02:53 | 0.04806 (U-0040) | RES-0365 |
| `timing_F_K64` | 4364294.opbs | 00:07:05 | 00:00:45 | 0.01250 (U-0039) | RES-0364 |
| `timing_every` | 4364295.opbs | 00:08:22 | 00:01:16 | 0.02111 (U-0041) | RES-0366 |
| `lr_3e-2` | 4364292.opbs | 00:12:41 | 00:02:50 | 0.04722 (U-0043) | RES-0368 |
| `timing_qr_full_K16` | 4364372.opbs | 00:02:52 | 00:01:51 | 0.03083 (U-0042) | RES-0367 (PBS log only) |

PBS killed the first QR timing attempt for exceeding its 00:01:18 request. The application wrote no
result files. The brief's single retry for `RUN-0393` was submitted as 4364397.opbs (ATT-0393-2,
`debug-g`, 00:01:57 requested).

After all three round-1 LR results were imported, the frozen environment on Miyabi ran `calib next-arms`
and returned `lr_1e-3 lr_1e-2`. Both were submitted with the seed, configuration and commit sealed for E-0017@3.

| Arm | PBS job | Attempt | Queue | Wall time requested |
|---|---|---|---|---:|
| `lr_1e-3` | 4364402.opbs | ATT-0394-1 | debug-g | 00:04:06 |
| `lr_1e-2` | 4364409.opbs | ATT-0395-1 | debug-g | 00:04:06 |

| Arm | PBS job | Queue wait | Wall time used | GPU·h | Result |
|---|---|---:|---:|---:|---|
| `timing_qr_full_K16` retry | 4364397.opbs | 00:01:01 | 00:02:04 | 0.03444 (U-0044) | RES-0369 |
| `lr_1e-3` | 4364402.opbs | 00:00:56 | 00:02:49 | 0.04694 (U-0045) | RES-0370 |
| `lr_1e-2` | 4364409.opbs | 00:01:15 | 00:02:46 | 0.04611 (U-0046) | RES-0371 |

Total PBS usage was 00:22:26 (0.37389 GH200 GPU·h), including both GPU gate jobs and the failed QR timing attempt.
The withdrawn preparation ATT-0375-1 had no PBS allocation. All nine completed revision 3 results were usable.
The QR timeout was the only retry in revision 3.

## 3. LR screen, timing and stage costs

The tables and decision below are from the sealed driver's [summary](e0017/summary.md).
The revision 2 GPU gate is documented in section 1. The final `calib next-arms` returned no further LR arm.

| lr | status | dev NLL by step | final | train last100 | max spike | update RMS |
|---|---|---|---|---|---|---|
| 0.0003 | complete | 0: 10.4623, 305: 5.4912, 610: 4.9421, 916: 4.6924, 1221: 4.5233 | 4.523272740111059 | 4.456236510276795 | 0.3276228904724121 | attention 0.113, mlp 0.169 |
| 0.001 | complete | 0: 10.4623, 305: 5.3580, 610: 4.8230, 916: 4.4374, 1221: 4.2534 | 4.253371890710325 | 4.186285865306854 | 0.3050217628479004 | attention 0.117, mlp 0.154 |
| 0.003 | complete | 0: 10.4623, 305: 5.3650, 610: 4.8748, 916: 4.4909, 1221: 4.3223 | 4.322281740149673 | 4.2605912446975704 | 0.2916073799133301 | attention 0.109, mlp 0.116 |
| 0.01 | complete | 0: 10.4623, 305: 5.8475, 610: 5.6366, 916: 5.4487, 1221: 5.3245 | 5.324517627638214 | 5.245253181457519 | 0.30605196952819824 | attention 0.0798, mlp 0.0557 |
| 0.03 | complete | 0: 10.4623, 305: 6.4081, 610: 6.2555, 916: 6.1845, 1221: 6.1706 | 6.170586656064403 | 6.098072228431701 | 0.3905482292175293 | attention 0.0432, mlp 0.0235 |

choice: {'chosen': 0.001, 'best': 0.001, 'best_nll': 4.253371890710325, 'bracketed': True, 'at_edge': False, 'complete': True, 'within_tie': [0.001]}
next LR arms by the rule: []

| mode | tokens/s | step s | s/event | s/repair step | peak MB |
|---|---|---|---|---|---|
| F_K8 | 145470 | 0.1126 | 0.1410814031982422 | None | 11851 |
| F_K64 | 179204 | 0.0914 | 0.13413122049967446 | None | 11851 |
| every | 67703 | 0.2420 | 0.1374244423675537 | None | 11851 |
| qr_full_K16 | 36080 | 0.4541 | 0.13962854131062827 | 0.37541138360855414 | 11852 |

stage costs (GH200 h): {"base_step_s": 0.08936268703739234, "seconds_per_event": 0.13760631184895833, "every_step_s": 0.2419970298849512, "qr_step_s": 0.45410199199512136, "gpu_hours": {"C_prefix": 0.17485131511912416, "D_sweep": 1.0712566572969453, "E_bands": 4.7229795014396725, "F_seeds": 0.998893258006106, "total": 6.967980731861848}, "note": "compute only; evaluation, start-up and queue overheads not included"}

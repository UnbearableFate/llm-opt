# T-0048 · E-0017@2 report (H02-P1 calibration on Miyabi GH200)

Status: in progress. Section 1 is written before any LR or timing arm, as the brief requires. The rest follows at the end.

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

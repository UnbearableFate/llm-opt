# T-0048 · E-0017 gpu_tests gate failed (ATT-0368-1)

Facts only. Sealed commit 531c52ae69e8, Miyabi-G GH200 (node mg0036), env 0c24bf4b58d2-cu130 (torch 2.12.1+cu130, CUDA 13.0),
PBS job 4359969.opbs on debug-g: queued 12:33:31 JST, started 13:34:49, walltime used 00:00:37 (0.0103 GPU·h), exit 1.
Command (driver): `python -m pytest -q -rs -p no:cacheprovider --basetemp=<out>/gpu_tests/pytest tests/methods/h02_refresh -k cuda`.

Counts: 6 failed, 11 passed, 1 skipped, 165 deselected, 0 errors (18 selected). Skip: test_h02_equivalence.py:52, FP64 on CUDA
(by design, as on the L4). The manifest note quoted 158 deselected (176 collected) at f120492; at 531c52a a local CPU
`pytest --collect-only tests/methods/h02_refresh` collects 183 = 18 selected + 165 deselected, the same as the job.

Failures (log: research/work/T-0048/e0017/gpu_tests/pytest.log):
1. `test_h02_blend_repair.py::test_s_blend_equals_the_hand_computation_for_j_1_to_5[cuda]` (line 46): 1 of 48 elements outside
   rtol 2e-5 / atol 2e-6; greatest absolute difference 2.36e-6 at index (0, 7). A tolerance miss, not a crash.
2. `test_h02_resume.py::test_resume_in_the_middle_equals_the_continuous_run_bitwise[cuda-X]` for X in s_blend, p_window, j_window,
   qr_full, qr_basis (5 cases): `OptimizerStepError` wrapping `torch._inductor.exc.InductorError: CppCompileError`, raised from
   `shampoo.py:249 ema_update` (`torch.compile(impl)`). Inductor called
   `/work/opt/local/aarch64/cores/nvidia/25.9/.../compilers/bin/nvc++` with GCC flags; nvc++ answered
   `Unknown switch: -fno-trapping-math, -funsafe-math-optimizations, -fno-math-errno, -fno-unsafe-math-optimizations,
   -ffp-contract=off, -Wno-unknown-pragmas`.
   On the node, `module load nvidia/25.9 nv-hpcx/25.9` (ops/miyabi_h02_p1_common.sh) sets `CXX`/`CC` to nvc++/nvc (the login node
   shows the same). The common script sets neither; the bb-muon Miyabi scripts export `CC=/usr/bin/gcc CXX=/usr/bin/g++`.
   Not tested on Miyabi: that setting CXX/CC would clear these five (no GPU time spent on it).

Consequence for the arms: every LR and timing arm runs the same `ema_update` (compile_momentum is True in the sealed config), so the
same compile would be hit there. The gate rule (manifest stop_when, BRIEF) is: stop all, fix locally, new design commit.
No LR or timing arm was submitted. Registration note: ATT-0368-1 shows a "deviates" flag only because the arm has `seeds: []`
(docs/bug-report/015).

# T-0006 done check

`uv run --frozen pytest -q tests/moe tests/runtime` = 107 tests in tests/moe + 110 in tests/runtime (CPU, gloo 2-rank, and
the L4 GPU smoke when CUDA is present; no skips on this machine). The pass is recorded by `rl task test T-0006` at the
delivered commit (the record carries the commit and the command); a first full run before review (204 tests) also passed.
tests/moe covers the seven items of the task book (unique roles, global counts for 1/2/4 microbatches and W=2 incl. an
empty microbatch, mode protection, reference parity with tfg logits / `update_biases` / clipping / `train_step`, hash
routing, W=1 vs W=2 FP64 <= 1e-12 over 5 steps, `save_pretrained` round trip) plus the aux-loss objective, shadow / reject /
resume, hash-routed evaluation (W=1 vs W=2 vs a single batch), the data adapter and the recipe configs.

## Vendored tfg

The reference-recipe tests run the original tfg model from `vendor/muon-moe-routing` (pinned commit 7c5c66a, a git
submodule). They do **not** skip when it is missing: without `git submodule update --init vendor/muon-moe-routing`
they fail with that instruction (`physopt.models.reference_moe.tfg()`). `rl task test` runs the submodule init first.
A first delivery (7ef1caf) failed 38 tests in a clean checkout without the init; an interim commit that made them skip
was dropped again, because a skip could hide a real failure in the acceptance run.

# T-0006 done check

`uv run --frozen pytest -q tests/moe tests/runtime` = 107 tests in tests/moe + 110 in tests/runtime (CPU, gloo 2-rank, and
the L4 GPU smoke when CUDA is present; no skips on this machine). The pass is recorded by `rl task test T-0006` at the
delivered commit (the record carries the commit and the command); a first full run before review (204 tests) also passed.
tests/moe covers the seven items of the task book (unique roles, global counts for 1/2/4 microbatches and W=2 incl. an
empty microbatch, mode protection, reference parity with tfg logits / `update_biases` / clipping / `train_step`, hash
routing, W=1 vs W=2 FP64 <= 1e-12 over 5 steps, `save_pretrained` round trip) plus the aux-loss objective, shadow / reject /
resume, hash-routed evaluation (W=1 vs W=2 vs a single batch), the data adapter and the recipe configs.

## Clean checkout (read this)

rl's acceptance run uses a clean checkout **without** `git submodule update --init`, so `vendor/muon-moe-routing` is
empty there. The first delivery (7ef1caf) therefore failed 38 tests in that checkout, all of them reference-recipe tests
that run the original tfg model. They now skip, visibly and with the reason (`pytest -ra`), when the vendor work tree is
absent (`moe_helpers.requires_vendor`); everything that does not need tfg (common recipe, routing counts, hash routing and
its evaluation, W=1 vs W=2, aux loss, shadow / resume, data adapter synthetic part, configs) still runs there.

- Clean clone of the delivered branch, `pytest -q tests/moe`: 70 passed, 38 skipped.
- Worktree with the submodule initialised (the pinned commit 7c5c66a): 108 passed, 0 skipped, including bit-exact
  parity of logits / `update_biases` / per-optimizer clipping / `train_step` with the vendored tfg. This is where the
  reference recipe was verified; **a done check in a checkout without the submodule does not exercise it.** To make the
  acceptance run cover it, initialise the submodule in that checkout (`git submodule update --init vendor/muon-moe-routing`).

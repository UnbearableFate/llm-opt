# Prep brief · data v2 (larger train splits, identical held-out splits), local build + Miyabi copy

For: the researcher of the data-v2 prep task under T-0038. Decision: RQ-0004 answered by the user (2026-12-02), recorded
as D-0043. v2 is for every P1 from now on (R1, R2, R4 and later); the coordinator tells the other scientists.
Background: research/work/T-0003/data-v1-report.md (how v1 was built; § "需要使用者知道的" item 1 names this enlargement);
`src/physopt/data/README.md`; `src/physopt/configs/data/v1.json`.

## What

1. Build v2 with the existing pipeline, nothing else changed: same FineWeb-Edu revision and parquet file, same two
   codeparrot-clean files, same tokenizer files, filters, near-dup rule, split rule (`|split-v1` salt), seeds,
   sequence lengths and packing. Only the train targets change:
   ```
   uv run --frozen physopt data build --manifest src/physopt/configs/data/v2.json --version v2 \
       --target text.train=500000000 --target code.train=100000000
   ```
   (data root as for v1: `PHYSOPT_DATA_ROOT` unset → `/home/yu/workspace/llm-opt-data`, so the output is
   `/home/yu/workspace/llm-opt-data/v2`). If a source runs out before a quota (the build says so), do not add files or
   lower a target: block the task and report how many tokens each source gives.
2. **Held-out identity (the user's condition):** for text dev, text test, text probe, code dev and code test, every
   output file of v2 must be byte-identical to v1: the same `bytes` and `sha256` in `v2.json` as in `v1.json`, and
   the files on disk equal (`cmp`). Also equal: per-split `n_docs`, `n_groups`, `n_tokens`, sequence counts. Write a
   small checker (e.g. `src/physopt/data/compare_heldout.py` with a test, or a script under `research/work/<task>/`)
   that compares the two manifests split by split and exits non-zero on any difference; if anything differs, block
   the task with the differences (do not change the pipeline to force it).
3. Verify: `uv run --frozen physopt data verify --manifest src/physopt/configs/data/v2.json --deep`.
4. Commit `src/physopt/configs/data/v2.json` (the data itself never goes into git) and the checker. Do not change
   v1.json, the pipeline or any config that uses v1 (switching configs to v2 is done by each experiment's owner).
5. Copy to Miyabi: the v2 files of `text/train`, `text/dev`, `text/probe`, `code/train`, `code/dev`, the tokenizer
   files and `manifest.json` (not the final-test files: they stay local, as for v1) to
   `/work/xg24i002/x10041/llm-opt/data/<fingerprint12>/v2/` where `<fingerprint12>` is the first 12 hex digits of
   v2's manifest fingerprint (v1 sits under `data/4285c08cfa03/v1/`). Use the pi-env-mcp `upload` tool (host
   `miyabi-g`) or an equivalent ssh/rsync copy; no GitHub, no other external service. On the Miyabi login node only
   check sizes and `sha256sum` of the copied files against `v2.json` (light I/O; no Python training or tests there).
   Record the check output.

## Report (`research/work/<task>/data-v2-report.md`)

Commit of `v2.json`, fingerprint, the build command and its wall/CPU time, per domain and split: documents, groups,
tokens, sequences at 1024 and 2048, tail tokens dropped; scanned/filtered/duplicate counts; the held-out comparison
(each file: equal yes/no); disk size locally and on Miyabi; the Miyabi path and the sha256 check; the repeated
exposure a 200M-token run of 16 × 1024 sequences per update would have on v2 text train (expected: none).

Temporary files under `/home/yu/workspace/llm-opt-runs/tmp/<task>/` (never /tmp); remove them at the end.

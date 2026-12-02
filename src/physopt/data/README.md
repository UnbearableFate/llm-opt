# physopt.data — fixed-token data stream v1

Text domain A (`domain_id=0`): FineWeb-Edu `sample/10BT/000_00000.parquet`. Code domain B
(`domain_id=1`): codeparrot-clean json.gz files 1–2. Tokenizer: TinyLlama tokenizer files only
(vocab 32000, `<unk>`=0, `<s>`=1, `</s>`=EOS=2; no BOS is added, EOS follows every document).
Everything is pinned in `src/physopt/configs/data/v1.json` (Hub commit SHAs, file sizes/SHA256,
filters, near-dup parameters, seeds, per-split counts, output checksums). Data lives under
`$PHYSOPT_DATA_ROOT/v1` (default `/home/yu/workspace/llm-opt-data/v1`), never in git.

## Use (the plan.md §4 interface)

```python
from physopt.data import SequenceDataset, SequenceSource, MixedSequenceSource, fetch, to_torch

ds = SequenceDataset.open(domain="text", split="train", seq_len=1024)  # memmap, manifest = v1.json
src = SequenceSource(ds, seed=1234, global_batch=16)  # G sequences per global step
batch = src.next_batch()  # Batch(step, sample_ids[G]); also src.batch_at(t) (pure function of t)
mb = fetch(src, batch, rank=r, world_size=W, microbatch=j, num_microbatches=M)  # numpy dict
mb = to_torch(
    mb
)  # input_ids/targets int64 [b,L], loss_mask float32 [b,L], domain_id/group_id/sample_id int64 [b]
state = src.state_dict()  # JSON-serialisable: epoch, position, seed, manifest_fingerprint, ...
src.load_state_dict(state)  # next batch is exactly the one an uninterrupted run would give
```

* Sequence `i` is `w = tokens[i*L : i*L+L+1]`; `input_ids = w[:-1]`, `targets = w[1:]` (the only causal
  shift), `loss_mask = 1`. Packed across documents; the unused tail is dropped (counts in the manifest).
* Global batch `t` = `perm_e[t*G : (t+1)*G]` of the concatenated per-epoch permutations
  (`PCG64(SeedSequence([seed, epoch]))`); a batch straddling an epoch end continues into the next permutation.
* `Batch.slice(rank, W, microbatch, M)` / `microbatch_slice`: rank-major contiguous blocks inside the global
  batch (rank r owns `[r*G/W, (r+1)*G/W)`, microbatch j the j-th equal block of that). `G` must be divisible
  by `W*M`. The global batch itself never depends on `W` or `M`.
* `sample_id = split<<56 | domain<<48 | L<<32 | i` (`encode_sample_id/decode_sample_id`); `group_id` is the stable
  int63 hash of the group of the sequence's first token (`SequenceDataset.spanned_groups(i)` lists all groups a
  packed sequence touches); `Batch.batch_id` is a stable int63 digest of the batch's sample ids.
* `MixedSequenceSource([(ds_a, qa), (ds_b, qb)], seed, global_batch)`: fixed per-domain quota per batch,
  interleaved (A,B,A,B,... for equal halves), independent cursors, resumable.
* Evaluation: `iter_eval_batches(dev_ds, K, batch_size)` / `ds.eval_ids(K)` — first K sequences, unshuffled.
* Splits: `train`, `dev` (hash buckets 0–49), `test` (50–99, **closed**: `SequenceDataset.open(split="test")`
  raises `FinalTestAccessError` unless `allow_final_test=True`, which appends a `final_test_access` event to
  `$PHYSOPT_DATA_ROOT/events.jsonl` and to sinks registered with `add_event_sink`), and `probe`
  (text only; 1 % of training groups by a seeded hash, held out of training).
* Protocol for synthetic sources (T-0004): `global_batch`, `reader` (`.read(sample_ids) -> dict`), `batch_at(t)`,
  `next_batch()`, `state_dict()`, `load_state_dict()` — see `SequenceSourceProtocol`.

## CLI

```
physopt data build  [--manifest M] [--version v1] [--target text.train=100000000 ...] [--force] [--update]
physopt data verify [--manifest M] [--deep] [--sources]
physopt data info   [--manifest M]
```

`build` with a non-existent manifest pins today's Hub SHAs and writes it; with an existing manifest it
rebuilds from the pinned spec and **fails without replacing anything** if any output checksum differs from
the recorded one (`--update` accepts the new outputs and rewrites the manifest; the manifest file is staged
next to its target and replaced together with the data directory, with rollback of both on failure, and its
writability is checked before any work starts). Builds are staged in a
private directory under the data root, serialised per version by a lock, and installed only at the end
(`--force` is needed to replace an existing version; the previous directory survives until the swap is
done). A version is a single plain name (`[A-Za-z0-9][A-Za-z0-9._-]*`; not `hf_cache`, `events.jsonl` or
names ending `.lock/.building/.staging/.old`).
`--target` (new manifest only) rescales a split; the quota rule is `tokens >= target + max(seq_lens)`.
`verify` hashes every file in the manifest (final-test files are only hashed); `--deep` adds structural
checks and re-applies the split rule to every stored group; `--sources` re-checks the cached downloads.

## Conventions worth knowing

* Text: NFC + strip, exact duplicates by SHA256 of the normalised content (= `group_id`). Code: `group_id =
  repo_name`; near-duplicate files unite their repositories (union-find; merged `group_id` = smallest repo
  name); no file is removed for near-duplication. "Near-duplicate" = exact Jaccard ≥ 0.85 of the 5-gram
  regex-token shingle sets. MinHash (datasketch, 128 perm) + LSH (32 bands × 4 rows) only *propose* pairs and
  every proposal is confirmed exactly; before publication every pair of selected documents is also compared
  exactly (size-filtered, complete) and any qualifying pair in different groups unites them and selection is
  redone, so the published splits contain no eligible pair across groups (`scan.audit_*` in the manifest).
  codeparrot-clean has no exact duplicates left, the rule is still applied.
* Final-test access: the `final_test_access` event is recorded *before* any test token file is opened, and the
  access fails (`EventRecordError`) if no recorder (sink or `events.jsonl`) accepted it.
* `load_state_dict` validates every component and the step/cursor coherence before changing anything; a
  rejected state leaves the source untouched.
* Control strings (`</s>`, `<s>`, `<unk>`) inside documents are tokenised as ordinary text (the added-token
  table is dropped in memory), so ids 0–2 never occur inside a document; EOS is only the document separator.
* Docs per split are taken in source order until the token quota is met, then shuffled by seed and packed.

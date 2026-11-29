"""Checks on the real v1 build under $PHYSOPT_DATA_ROOT (skipped when it is not there).

The final test split is only hashed (by ``verify``); its tokens are never read here.
"""

import json
import re

import numpy as np
import pytest

from physopt.data import SequenceDataset, SequenceSource, fetch, iter_eval_batches
from physopt.data.manifest import data_root, default_manifest_path, fingerprint, load_manifest
from physopt.data.tokenizer import EXPECTED_VOCAB, load_encoder
from physopt.data.verify import verify

pytestmark = pytest.mark.skipif(
    not (data_root() / "v1" / "manifest.json").exists(),
    reason="real v1 data not built under $PHYSOPT_DATA_ROOT (run `physopt data build`)",
)


@pytest.fixture(scope="module")
def manifest():
    return load_manifest(default_manifest_path())


def open_ds(manifest, domain, split, L=1024):
    return SequenceDataset.open(domain=domain, split=split, seq_len=L, manifest=manifest)


def test_manifest_is_pinned_and_self_consistent(manifest):
    spec = manifest["spec"]
    sha40 = re.compile(r"^[0-9a-f]{40}$")
    assert sha40.match(spec["tokenizer"]["revision"])
    for d in spec["domains"].values():
        assert sha40.match(d["dataset"]["revision"])
        assert d["dataset"]["files"] and all(len(f["sha256"]) == 64 for f in d["dataset"]["files"])
    assert manifest["build_info"]["fingerprint"] == fingerprint(manifest)
    assert spec["split"]["salt"] == "|split-v1" and spec["split"]["buckets"] == 10000
    tok = spec["tokenizer"]
    assert (tok["vocab_size"], tok["unk_id"], tok["bos_id"], tok["eos_id"]) == (32000, 0, 1, 2)


def test_v1_scale_targets_are_met(manifest):
    t = {
        d: {s: v["sequences"]["1024"]["predict_tokens"] for s, v in dd["splits"].items()}
        for d, dd in manifest["result"]["domains"].items()
    }
    assert t["text"]["train"] >= 25_000_000 and t["code"]["train"] >= 5_000_000
    for d in ("text", "code"):
        assert t[d]["dev"] >= 1_000_000 and t[d]["test"] >= 1_000_000
    assert t["text"]["probe"] >= 128_000 - 1024  # probe target is 128k tokens incl. reserve rule
    assert manifest["result"]["domains"]["text"]["splits"]["probe"]["n_tokens"] >= 128_000


def test_all_checksums_and_structure(manifest):
    assert verify(default_manifest_path(), deep=True, log=lambda s: None) == []


def test_tokenizer_copy_matches_pin_and_keeps_control_strings_as_text(manifest):
    from tokenizers import Tokenizer

    tok_dir = data_root() / "v1" / "tokenizer"
    enc = load_encoder(tok_dir)
    assert enc.vocab_size == EXPECTED_VOCAB == 32000 and (enc.bos_id, enc.eos_id) == (1, 2)
    plain = ["Hello world, this is a test.\n\nDef f(x): return x", "numbers 12345 and ünïcode ✓"]
    ref = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    for text, ids in zip(plain, enc.encode_batch(plain), strict=True):
        assert ids.tolist() == ref.encode(text, add_special_tokens=False).ids
    (ids,) = enc.encode_batch(["<div>a</s> b <s> c <unk></div>"])
    assert int(ids.min()) >= 3, "literal control strings must not become control ids"


def test_real_dev_sequences_shift_and_decode(manifest):
    enc_dir = data_root() / "v1" / "tokenizer"
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(enc_dir / "tokenizer.json"))
    for domain, probe_word in (("text", None), ("code", None)):
        ds = open_ds(manifest, domain, "dev")
        info = manifest["result"]["domains"][domain]["splits"]["dev"]
        assert ds.n_sequences == info["sequences"]["1024"]["n_sequences"]
        s = ds[7]
        raw = np.asarray(ds.tokens[7 * 1024 : 7 * 1024 + 1025], dtype=np.int64)
        assert np.array_equal(s["input_ids"], raw[:-1]) and np.array_equal(s["targets"], raw[1:])
        assert s["input_ids"].shape == (1024,) and np.all(s["loss_mask"] == 1)
        assert int(s["domain_id"]) == {"text": 0, "code": 1}[domain]
        assert len(tok.decode(s["input_ids"].tolist())) > 500


def test_real_probe_and_train_do_not_share_groups(manifest):
    base = data_root() / "v1" / "text"
    g = {
        s: set(json.loads((base / f"{s}.groups.json").read_text()))
        for s in ("train", "dev", "probe")
    }
    assert not g["probe"] & g["train"] and not g["probe"] & g["dev"] and not g["train"] & g["dev"]


def test_real_source_resumes_exactly(manifest):
    ds = open_ds(manifest, "text", "train")
    a = SequenceSource(ds, seed=1234, global_batch=16)
    ref = [a.next_batch().sample_ids for _ in range(6)]
    b = SequenceSource(ds, seed=1234, global_batch=16)
    for _ in range(3):
        b.next_batch()
    c = SequenceSource(ds, seed=1234, global_batch=16)
    c.load_state_dict(json.loads(json.dumps(b.state_dict())))
    assert all(np.array_equal(x, c.next_batch().sample_ids) for x in ref[3:])
    batch = a.batch_at(2)
    got = fetch(a, batch, rank=1, world_size=4, microbatch=1, num_microbatches=2)
    assert got["input_ids"].shape == (2, 1024)
    assert np.array_equal(got["sample_id"], batch.slice(1, 4, 1, 2))


def test_real_eval_reads_first_k_of_dev(manifest):
    ds = open_ds(manifest, "text", "dev")
    first = next(iter_eval_batches(ds, 10, 4))
    assert np.array_equal(first["sample_id"], ds.eval_ids(4))

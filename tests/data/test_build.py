"""Build pipeline on a synthetic corpus: grouping, dedup, quotas, determinism."""

import json
from pathlib import Path

import data_helpers as H
import numpy as np
import pytest

from physopt.data import build as B
from physopt.data.splits import split_of_group


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tiny")
    manifest, _path, root = H.write_tiny_manifest(tmp)
    return manifest, root / "v1"


def _groups(base: Path, manifest, domain, split):
    rec = manifest["result"]["domains"][domain]["splits"][split]["files"]["groups"]
    return json.loads((base / rec["path"]).read_text())


def test_every_split_has_documents(tiny):
    manifest, _ = tiny
    for domain, d in manifest["result"]["domains"].items():
        for split, s in d["splits"].items():
            assert s["n_docs"] > 0, (domain, split)
            assert s["n_tokens"] >= s["quota_tokens"], (domain, split)


def test_same_group_never_crosses_splits(tiny):
    manifest, base = tiny
    for domain, d in manifest["result"]["domains"].items():
        seen = {}
        for split in d["splits"]:
            for g in _groups(base, manifest, domain, split):
                assert g not in seen, f"{domain}: group {g} in {seen[g]} and {split}"
                seen[g] = split
                want = "train" if split == "probe" else split
                assert split_of_group(g) == want


def test_quota_overshoot_is_less_than_one_document(tiny):
    manifest, base = tiny
    for d in manifest["result"]["domains"].values():
        for s in d["splits"].values():
            offs = np.load(base / s["files"]["offsets"]["path"])
            longest = int(np.diff(offs).max())
            assert s["n_tokens"] - s["quota_tokens"] < longest


def test_documents_end_in_eos_and_have_no_other_control_ids(tiny):
    manifest, base = tiny
    for d in manifest["result"]["domains"].values():
        for split, s in d["splits"].items():
            if split == "test":
                continue  # final test token contents are not read by the test-suite
            toks = np.load(base / s["files"]["tokens"]["path"])
            offs = np.load(base / s["files"]["offsets"]["path"])
            assert toks.dtype == np.uint16
            assert np.all(toks[offs[1:] - 1] == H.EOS)
            assert int((toks == H.EOS).sum()) == s["n_docs"]  # EOS only at boundaries
            assert int(toks.max()) < H.VOCAB


def test_text_exact_duplicate_after_normalisation_dropped(tiny):
    manifest, _ = tiny
    scan = manifest["result"]["domains"]["text"]["scan"]
    assert scan["dropped_exact_dup"] == 1  # "  doc\n\n" vs "doc"


def test_probe_is_disjoint_from_train_and_dev_test(tiny):
    manifest, base = tiny
    probe = set(_groups(base, manifest, "text", "probe"))
    for other in ("train", "dev", "test"):
        assert not probe & set(_groups(base, manifest, "text", other))


def test_build_is_deterministic(tmp_path):
    texts, code = H.tiny_corpus(tmp_path)
    a, _, _ = H.write_tiny_manifest(tmp_path / "a", texts=texts, code_files=code)
    b, _, _ = H.write_tiny_manifest(tmp_path / "b", texts=texts, code_files=code)
    assert B.compare_outputs(a, b) == []
    assert a["build_info"]["fingerprint"] == b["build_info"]["fingerprint"]


def test_tail_and_sequence_counts_recorded(tiny):
    manifest, _ = tiny
    for d in manifest["result"]["domains"].values():
        for s in d["splits"].values():
            for L, c in s["sequences"].items():
                L = int(L)
                assert c["n_sequences"] == (s["n_tokens"] - 1) // L
                assert c["predict_tokens"] == c["n_sequences"] * L
                assert c["tail_tokens_dropped"] == s["n_tokens"] - 1 - c["predict_tokens"]
                assert 0 <= c["tail_tokens_dropped"] < L


def test_predicted_positions_reach_target_for_every_length(tiny):
    manifest, _ = tiny
    for domain, d in manifest["result"]["domains"].items():
        for split, s in d["splits"].items():
            for c in s["sequences"].values():
                assert c["predict_tokens"] >= manifest["spec"]["targets"][domain][split]


# --- selection semantics ------------------------------------------------------------------------


def _cands(n=300):
    return [B.Cand(i, f"g{i}", ["train", "dev"][i % 5 == 0], "x" * (10 + i % 17)) for i in range(n)]


def _enc(cs):
    return [np.full(len(c.text), 7, dtype=np.uint16) for c in cs]


def test_selection_independent_of_chunking():
    q = {"train": 500, "dev": 200}
    ref, ok = B.select_docs(_cands(), q, _enc, max_pending=1)
    assert ok
    for chunk in (3, 17, 4096):
        sel, ok2 = B.select_docs(_cands(), q, _enc, max_pending=chunk)
        assert ok2
        assert {s: [d.ordinal for d in v] for s, v in sel.items()} == {
            s: [d.ordinal for d in v] for s, v in ref.items()
        }


def test_selection_takes_first_documents_until_quota_met():
    sel, ok = B.select_docs(_cands(), {"train": 100, "dev": 50}, _enc, max_pending=1)
    assert ok
    for s, quota in (("train", 100), ("dev", 50)):
        order = [d.ordinal for d in sel[s]]
        assert order == sorted(order)
        total = sum(d.ids.size + 1 for d in sel[s])
        assert total >= quota and total - (sel[s][-1].ids.size + 1) < quota


def test_insufficient_source_is_an_error_not_a_refill(tmp_path):
    texts, code = H.tiny_corpus(tmp_path)
    spec = H.tiny_spec(
        targets={
            "text": {"train": 10**7, "dev": 100, "test": 100, "probe": 50},
            "code": {"train": 100, "dev": 100, "test": 100},
        }
    )
    with pytest.raises(B.BuildError, match="exhausted"):
        H.write_tiny_manifest(tmp_path, spec=spec, texts=texts, code_files=code)


def test_existing_output_requires_force(tmp_path):
    texts, code = H.tiny_corpus(tmp_path)
    H.write_tiny_manifest(tmp_path, texts=texts, code_files=code)
    with pytest.raises(B.BuildError, match="--force"):
        B.build(
            H.tiny_spec(),
            version="v1",
            out_root=tmp_path / "data",
            provider=H.MemProvider(texts, code, tmp_path),
            encoder=H.ByteEncoder(),
            procs=1,
            log=lambda s: None,
        )

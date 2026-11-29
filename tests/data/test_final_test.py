"""The final test split is closed unless explicitly opened, and every opening is recorded."""

import json

import data_helpers as H
import pytest

from physopt.data import FinalTestAccessError, SequenceDataset, add_event_sink, remove_event_sink


def test_default_refuses_before_touching_any_file():
    # neither the manifest nor the data root exists: the refusal must come before any file access
    for domain in ("text", "code"):
        with pytest.raises(FinalTestAccessError):
            SequenceDataset.open(
                domain=domain,
                split="test",
                seq_len=1024,
                manifest="/nonexistent.json",
                data_root_dir="/nonexistent",
            )


def test_explicit_opt_in_is_recorded_as_event(tmp_path):
    manifest, _, root = H.write_tiny_manifest(tmp_path)
    seen = []
    add_event_sink(seen.append)
    try:
        ds = SequenceDataset.open(
            domain="text",
            split="test",
            seq_len=8,
            manifest=manifest,
            data_root_dir=root,
            allow_final_test=True,
        )
    finally:
        remove_event_sink(seen.append)
    assert ds.split == "test" and ds.n_sequences > 0
    assert len(seen) == 1 and seen[0]["event"] == "final_test_access"
    assert seen[0]["domain_id"] == 0 and seen[0]["seq_len"] == 8
    log = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
    assert [e["event"] for e in log] == ["final_test_access"]
    assert log[0]["manifest_fingerprint"] == ds.fingerprint


def test_other_splits_open_without_event(tmp_path):
    manifest, _, root = H.write_tiny_manifest(tmp_path)
    seen = []
    add_event_sink(seen.append)
    try:
        for split in ("train", "dev", "probe"):
            SequenceDataset.open(
                domain="text", split=split, seq_len=8, manifest=manifest, data_root_dir=root
            )
    finally:
        remove_event_sink(seen.append)
    assert seen == [] and not (root / "events.jsonl").exists()


def test_allow_flag_does_not_leak_between_calls(tmp_path):
    manifest, _, root = H.write_tiny_manifest(tmp_path)
    SequenceDataset.open(
        domain="code",
        split="test",
        seq_len=8,
        manifest=manifest,
        data_root_dir=root,
        allow_final_test=True,
    )
    with pytest.raises(FinalTestAccessError):
        SequenceDataset.open(
            domain="code", split="test", seq_len=8, manifest=manifest, data_root_dir=root
        )


def test_direct_construction_cannot_bypass_the_guard():
    import numpy as np

    args = (np.arange(50, dtype=np.uint16), np.array([0, 50]), np.zeros(1, np.int32), ["g"])
    with pytest.raises(FinalTestAccessError):
        SequenceDataset(*args, split="test", domain_id=0, seq_len=8, fingerprint="fp")

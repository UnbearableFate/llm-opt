"""``physopt data verify``: detects missing, corrupted and inconsistent data."""

import json
import shutil

import data_helpers as H

from physopt.cli import main
from physopt.data.manifest import load_manifest, save_manifest
from physopt.data.verify import verify


def fresh(tmp_path):
    manifest, path, root = H.write_tiny_manifest(tmp_path)
    return manifest, path, root


def test_clean_build_verifies_including_deep(tmp_path):
    _, path, root = fresh(tmp_path)
    assert verify(path, root, log=lambda s: None) == []
    assert verify(path, root, deep=True, log=lambda s: None) == []


def test_cli_exit_codes(tmp_path, capsys):
    _, path, root = fresh(tmp_path)
    assert (
        main(["data", "verify", "--manifest", str(path), "--data-root", str(root), "--deep"]) == 0
    )
    assert "verify: OK" in capsys.readouterr().out
    victim = root / "v1" / "text" / "dev.tokens.npy"
    raw = bytearray(victim.read_bytes())
    raw[-1] ^= 1
    victim.write_bytes(bytes(raw))
    assert main(["data", "verify", "--manifest", str(path), "--data-root", str(root)]) == 1
    assert "FAIL text/dev/tokens: sha256 mismatch" in capsys.readouterr().err


def test_missing_file_reported(tmp_path):
    _, path, root = fresh(tmp_path)
    (root / "v1" / "code" / "train.offsets.npy").unlink()
    problems = verify(path, root, log=lambda s: None)
    assert any("code/train/offsets: missing" in p for p in problems)


def test_final_test_files_are_checked_too(tmp_path):
    _, path, root = fresh(tmp_path)
    p = root / "v1" / "text" / "test.tokens.npy"
    p.write_bytes(p.read_bytes()[:-2])
    assert any("text/test/tokens" in x for x in verify(path, root, log=lambda s: None))


def test_manifest_edit_detected_by_fingerprint(tmp_path):
    _, path, root = fresh(tmp_path)
    m = load_manifest(path)
    m["result"]["domains"]["text"]["splits"]["dev"]["n_docs"] += 1
    save_manifest(m, path)
    assert any("fingerprint" in x for x in verify(path, root, log=lambda s: None))


def test_missing_data_directory(tmp_path):
    _, path, root = fresh(tmp_path)
    shutil.rmtree(root / "v1")
    assert any("does not exist" in x for x in verify(path, root, log=lambda s: None))


def test_deep_flags_split_rule_violation(tmp_path):
    # move a train group name into dev's group list: checksums would catch the edit, so rewrite
    # the manifest too; --deep must still notice that the split rule is violated.
    manifest, path, root = fresh(tmp_path)
    info = manifest["result"]["domains"]["code"]["splits"]
    gpath = root / "v1" / info["dev"]["files"]["groups"]["path"]
    groups = json.loads(gpath.read_text())
    groups[0] = "not-a-dev-group-7"
    gpath.write_text(json.dumps(groups))
    from physopt.data.manifest import sha256_file

    rec = info["dev"]["files"]["groups"]
    rec["bytes"], rec["sha256"] = gpath.stat().st_size, sha256_file(gpath)
    from physopt.data.manifest import fingerprint

    manifest["build_info"]["fingerprint"] = fingerprint(manifest)
    save_manifest(manifest, path)
    save_manifest(manifest, root / "v1" / "manifest.json")
    problems = verify(path, root, deep=True, log=lambda s: None)
    assert any("violate the split rule" in p for p in problems)

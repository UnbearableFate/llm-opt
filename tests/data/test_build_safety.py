"""Build/installation safety (review RV-0002 F3-F5): version names, no publish on mismatch,
private staging, per-version lock, overwrite re-check at publication."""

import json
from pathlib import Path

import data_helpers as H
import numpy as np
import pytest

from physopt.cli import main
from physopt.data import build as B
from physopt.data.manifest import (
    fingerprint,
    load_manifest,
    save_manifest,
    validate_version,
    version_dir,
)
from physopt.data.verify import verify


def leftovers(root: Path) -> list[str]:
    """Builder temp directories that should never outlive a build (lock files may stay)."""
    return [p.name for p in root.iterdir() if ".staging-" in p.name or ".old-" in p.name]


def tree_digest(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): H.sha(p.read_bytes())
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


class ShiftEncoder(H.ByteEncoder):
    """Same lengths, different token values: a rebuild that silently changes the data."""

    def encode_batch(self, texts):
        return [
            ((i.astype(np.int64) + 1 - 3) % (H.VOCAB - 3) + 3).astype(np.uint16)
            for i in super().encode_batch(texts)
        ]


def rebuild(tmp_path, root, manifest, *, encoder=None, force=True, expect=None, version="v1"):
    texts, code = H.tiny_corpus(tmp_path)
    return B.build(
        manifest["spec"],
        version=version,
        out_root=root,
        provider=H.MemProvider(texts, code, tmp_path),
        encoder=encoder or H.ByteEncoder(),
        procs=1,
        force=force,
        expect=expect,
        log=lambda s: None,
    )


# --- F3: version names ------------------------------------------------------------------------


@pytest.mark.parametrize("v", ["v1", "v1b", "v2.1-rc", "T0003_x"])
def test_valid_versions(v):
    assert validate_version(v) == v


@pytest.mark.parametrize(
    "v",
    ["", ".", "..", "../x", "a/b", "/abs", ".hidden", "hf_cache", "events.jsonl", "v1.building",
     "v1.lock", "v1.staging", "v1.old", "a b", "a..b", "x" * 80, None, 3],
)  # fmt: skip
def test_invalid_versions(v):
    with pytest.raises(ValueError):
        validate_version(v)
    with pytest.raises(ValueError):
        version_dir({"version": v}, "/tmp")


@pytest.mark.parametrize("v", [".", "..", "hf_cache", "a/b", "v1.building"])
def test_build_refuses_unsafe_version_before_touching_anything(tmp_path, v):
    manifest, _, root = H.write_tiny_manifest(tmp_path)
    (root / "hf_cache").mkdir()
    (root / "hf_cache" / "keep").write_text("x")
    before = tree_digest(root)
    with pytest.raises(ValueError, match="invalid data version"):
        rebuild(tmp_path, root, manifest, version=v, force=True)
    assert tree_digest(root) == before  # nothing deleted, nothing staged
    assert not leftovers(root)


def test_verify_reports_a_manifest_with_an_unsafe_version(tmp_path):
    manifest, path, root = H.write_tiny_manifest(tmp_path)
    manifest["version"] = "../escape"
    save_manifest(manifest, path)
    assert any("invalid data version" in p for p in verify(path, root, log=lambda s: None))


def test_cli_rejects_unsafe_version_before_resolving_or_downloading(tmp_path, monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("provider must not be created for an invalid version")

    monkeypatch.setattr("physopt.data.sources.HFProvider", boom)
    with pytest.raises(SystemExit, match="invalid data version"):
        main(
            [
                "data",
                "build",
                "--manifest",
                str(tmp_path / "m.json"),
                "--data-root",
                str(tmp_path),
                "--version",
                "..",
            ]
        )


# --- F4: a mismatching rebuild must not replace anything ---------------------------------------


def test_mismatching_rebuild_leaves_installed_data_untouched(tmp_path):
    manifest, path, root = H.write_tiny_manifest(tmp_path)
    before = tree_digest(root)
    with pytest.raises(B.OutputMismatch) as e:
        rebuild(tmp_path, root, manifest, encoder=ShiftEncoder(), expect=manifest)
    assert any("tokens" in d for d in e.value.diffs)
    assert tree_digest(root) == before
    assert verify(path, root, deep=True, log=lambda s: None) == []
    assert not leftovers(root), "staging left behind"


def test_matching_rebuild_is_installed(tmp_path):
    manifest, path, root = H.write_tiny_manifest(tmp_path)
    again = rebuild(tmp_path, root, manifest, expect=manifest)
    assert B.compare_outputs(manifest, again) == []
    assert verify(path, root, deep=True, log=lambda s: None) == []


def test_compare_outputs_is_symmetric_and_covers_tokenizer(tmp_path):
    manifest, _, _ = H.write_tiny_manifest(tmp_path)
    other = json.loads(json.dumps(manifest))
    del other["result"]["domains"]["text"]["splits"]["probe"]
    other["result"]["tokenizer_files"]["tokenizer.json"]["sha256"] = "0" * 64
    diff = B.compare_outputs(manifest, other)
    assert B.compare_outputs(other, manifest) == diff
    assert "tokenizer/tokenizer.json" in diff and any(d.startswith("text/probe/") for d in diff)


# CLI paths with an in-memory provider (no network)


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    manifest, path, root = H.write_tiny_manifest(tmp_path)
    texts, code = H.tiny_corpus(tmp_path)
    state = {"texts": texts}

    class Provider(H.MemProvider):
        def __init__(self, *_a, **_k):
            super().__init__(state["texts"], code, tmp_path)

    monkeypatch.setattr("physopt.data.sources.HFProvider", Provider)
    monkeypatch.setattr("physopt.data.build.load_encoder", lambda _d: H.ByteEncoder())
    args = ["data", "build", "--manifest", str(path), "--data-root", str(root), "--procs", "1"]
    return state, manifest, path, root, args


def test_cli_rebuild_identical(cli_env, capsys):
    _, _, path, root, args = cli_env
    assert main([*args, "--force"]) == 0
    assert "identical to the recorded manifest" in capsys.readouterr().out
    assert verify(path, root, log=lambda s: None) == []


def test_cli_rebuild_mismatch_fails_and_preserves_everything(cli_env, capsys):
    state, _, path, root, args = cli_env
    state["texts"] = [*H.texts_for("train", 1, start=999_999), *state["texts"]]  # changes train
    before, manifest_before = tree_digest(root), path.read_bytes()
    assert main([*args, "--force"]) == 1
    err = capsys.readouterr().err
    assert "left untouched" in err and "--update" in err
    assert tree_digest(root) == before and path.read_bytes() == manifest_before
    assert not leftovers(root)


def test_cli_update_accepts_new_outputs_and_rewrites_manifest(cli_env):
    state, old, path, root, args = cli_env
    state["texts"] = [*H.texts_for("train", 1, start=999_999), *state["texts"]]
    assert main([*args, "--force", "--update"]) == 0
    new = load_manifest(path)
    assert fingerprint(new) != fingerprint(old)
    assert verify(path, root, deep=True, log=lambda s: None) == []


def test_cli_existing_data_needs_force(cli_env, capsys):
    *_, args = cli_env
    with pytest.raises(B.BuildError, match="--force"):
        main(args)


# --- F5: staging, lock, overwrite authorisation ------------------------------------------------


def test_staging_is_private_and_foreign_directories_survive(tmp_path):
    root = tmp_path / "data"
    (root / "v1.building").mkdir(parents=True)
    (root / "v1.building" / "mine.txt").write_text("someone else's")
    H.write_tiny_manifest(tmp_path)  # builds into tmp_path/data
    assert (root / "v1.building" / "mine.txt").read_text() == "someone else's"
    assert (root / "v1" / "manifest.json").exists()
    assert not leftovers(root)


def test_two_builds_of_one_version_cannot_overlap(tmp_path):
    manifest, _, root = H.write_tiny_manifest(tmp_path)
    before = tree_digest(root)
    with B._version_lock(root, "v1"), pytest.raises(B.BuildError, match="another build"):
        rebuild(tmp_path, root, manifest, force=True)
    assert tree_digest(root) == before
    rebuild(tmp_path, root, manifest, force=True)  # the lock is released afterwards


def test_concurrent_staging_directories_do_not_collide(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    import tempfile

    names = {Path(tempfile.mkdtemp(prefix=".v1.staging-", dir=root)).name for _ in range(5)}
    assert len(names) == 5


def test_overwrite_is_rechecked_at_publication(tmp_path, monkeypatch):
    texts, code = H.tiny_corpus(tmp_path)
    root = tmp_path / "data"
    real = B._build_into

    def slow_build(staging, *a, **k):
        out = real(staging, *a, **k)
        (root / "v1").mkdir()  # someone else installs v1 while we were building
        (root / "v1" / "theirs.txt").write_text("precious")
        return out

    monkeypatch.setattr(B, "_build_into", slow_build)
    with pytest.raises(B.BuildError, match="--force"):
        B.build(
            H.tiny_spec(),
            version="v1",
            out_root=root,
            provider=H.MemProvider(texts, code, tmp_path),
            encoder=H.ByteEncoder(),
            procs=1,
            log=lambda s: None,
        )
    assert (root / "v1" / "theirs.txt").read_text() == "precious"
    assert not leftovers(root)


def test_failed_swap_restores_the_previous_version(tmp_path, monkeypatch):
    manifest, path, root = H.write_tiny_manifest(tmp_path)
    before = tree_digest(root)
    orig_rename = Path.rename

    def flaky(self, target):
        if ".staging-" in self.name:
            raise OSError("disk says no")
        return orig_rename(self, target)

    monkeypatch.setattr(Path, "rename", flaky)
    with pytest.raises(OSError, match="disk says no"):
        rebuild(tmp_path, root, manifest, force=True)
    monkeypatch.undo()
    assert tree_digest(root) == before
    assert verify(path, root, log=lambda s: None) == []


def test_lock_files_are_per_version(tmp_path):
    root = tmp_path / "d"
    root.mkdir()
    with B._version_lock(root, "v1"), B._version_lock(root, "v2"):
        pass  # different versions never block each other


# --- review RV-0002 F7: the fresh-manifest CLI path (incl. --target scaling) must work -----------


class Encoder32k(H.ByteEncoder):
    vocab_size = 32000  # what the pinned spec asserts; ids stay < 1000


@pytest.fixture
def fresh_env(tmp_path, monkeypatch):
    seed = B.DEFAULT_SEED
    texts = []
    for split, n in (("train", 70), ("dev", 20), ("test", 20), ("probe", 12)):
        texts += H.texts_for(
            split, n, words=60, seed=seed
        )  # >= 200 chars: passes the default filter
    _, code = H.tiny_corpus(tmp_path)
    code_files = {f"file-{i:012d}.json.gz": (code["f1"] if i == 1 else []) for i in range(1, 5)}

    monkeypatch.setattr(
        "physopt.data.sources.HFProvider",
        lambda *_a, **_k: H.FakeHubProvider(texts, code_files, tmp_path),
    )
    monkeypatch.setattr("physopt.data.build.load_encoder", lambda _d: Encoder32k())
    root = tmp_path / "root"
    targets = ["text.train=600", "text.dev=120", "text.test=120", "text.probe=60",
               "code.train=600", "code.dev=120", "code.test=120"]  # fmt: skip
    args = ["data", "build", "--data-root", str(root), "--procs", "1"]
    for t in targets:
        args += ["--target", t]
    return tmp_path, root, args


def test_cli_fresh_manifest_with_target_scaling(fresh_env, capsys):
    tmp_path, root, args = fresh_env
    path = tmp_path / "out" / "v2.json"  # parent directory does not exist yet
    assert main([*args, "--manifest", str(path), "--version", "v2"]) == 0
    assert "wrote" in capsys.readouterr().out
    m = load_manifest(path)
    assert m["version"] == "v2" and m["spec"]["targets"]["text"]["train"] == 600
    assert m["spec"]["targets"]["code"]["dev"] == 120
    assert m["spec"]["tokenizer"]["revision"] == "a" * 40
    assert all(d["dataset"]["revision"] == "a" * 40 for d in m["spec"]["domains"].values())
    assert (root / "v2" / "manifest.json").exists()
    assert verify(path, root, deep=True, log=lambda s: None) == []
    assert main(["data", "info", "--manifest", str(path)]) == 0


def test_cli_fresh_manifest_default_targets_are_the_v1_scale(fresh_env):
    from physopt.data.build import DEFAULT_TARGETS

    assert (
        DEFAULT_TARGETS["text"]["train"] == 25_000_000
        and DEFAULT_TARGETS["code"]["train"] == 5_000_000
    )


def test_cli_bad_target_is_a_clean_error(fresh_env):
    tmp_path, _, args = fresh_env[0], fresh_env[1], fresh_env[2]
    with pytest.raises(SystemExit, match="bad --target"):
        main(
            [
                *args,
                "--target",
                "text.nope=5",
                "--manifest",
                str(tmp_path / "m.json"),
                "--version",
                "v2",
            ]
        )


# --- review RV-0002 F8: data directory and manifest are installed together ----------------------

import os


def changed_texts(texts):
    return [*H.texts_for("train", 1, start=999_999), *texts]


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
def test_update_with_unwritable_manifest_fails_before_touching_the_data(cli_env, capsys):
    state, _, path, root, args = cli_env
    state["texts"] = changed_texts(state["texts"])
    path.chmod(0o444)
    before, manifest_before = tree_digest(root), path.read_bytes()
    try:
        assert main([*args, "--force", "--update"]) == 1
    finally:
        path.chmod(0o644)
    assert "not writable" in capsys.readouterr().err
    assert tree_digest(root) == before and path.read_bytes() == manifest_before
    assert not leftovers(root)
    assert verify(path, root, deep=True, log=lambda s: None) == []


def test_manifest_write_failure_rolls_back_the_directory(cli_env, monkeypatch):
    state, _old, path, root, args = cli_env
    state["texts"] = changed_texts(state["texts"])
    before, manifest_before = tree_digest(root), path.read_bytes()
    real_replace = os.replace

    def failing_replace(src, dst, *a, **k):
        if Path(dst) == path:
            raise OSError("disk full")
        return real_replace(src, dst, *a, **k)

    monkeypatch.setattr("physopt.data.build.os.replace", failing_replace)
    with pytest.raises(OSError, match="disk full"):
        main([*args, "--force", "--update"])
    monkeypatch.undo()
    assert tree_digest(root) == before and path.read_bytes() == manifest_before
    assert not leftovers(root)
    assert not [p for p in path.parent.iterdir() if ".tmp-" in p.name], "temporary manifest left"
    assert (
        verify(path, root, deep=True, log=lambda s: None) == []
    )  # old data + old manifest, in step


def test_manifest_write_failure_on_fresh_build_leaves_nothing(fresh_env, monkeypatch):
    tmp_path, root, args = fresh_env
    path = tmp_path / "v2.json"
    real_replace = os.replace
    monkeypatch.setattr(
        "physopt.data.build.os.replace",
        lambda s, d, *a, **k: (
            (_ for _ in ()).throw(OSError("disk full"))
            if Path(d) == path
            else real_replace(s, d, *a, **k)
        ),
    )
    with pytest.raises(OSError, match="disk full"):
        main([*args, "--manifest", str(path), "--version", "v2"])
    assert not path.exists() and not (root / "v2").exists()
    assert not leftovers(root) and not [p for p in tmp_path.iterdir() if ".tmp-" in p.name]


def test_manifest_and_data_change_together_on_success(cli_env):
    state, old, path, root, args = cli_env
    state["texts"] = changed_texts(state["texts"])
    assert main([*args, "--force", "--update"]) == 0
    new = load_manifest(path)
    assert fingerprint(new) != fingerprint(old)
    assert fingerprint(load_manifest(root / "v1" / "manifest.json")) == fingerprint(new)
    assert not [p for p in path.parent.iterdir() if ".tmp-" in p.name]

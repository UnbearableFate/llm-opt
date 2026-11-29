"""``physopt data verify``: check a manifest against the files on disk."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from physopt.data.manifest import data_root, fingerprint, load_manifest, sha256_file, version_dir
from physopt.data.splits import SPLIT_CODES, split_of_group


def _file_records(manifest: dict[str, Any]):
    for name, rec in manifest["result"]["tokenizer_files"].items():
        yield f"tokenizer/{name}", rec
    for domain, d in manifest["result"]["domains"].items():
        for split, s in d["splits"].items():
            for part, rec in s["files"].items():
                yield f"{domain}/{split}/{part}", rec


def verify(
    manifest_path: str | os.PathLike[str],
    data_root_dir: str | os.PathLike[str] | None = None,
    *,
    deep: bool = False,
    sources: bool = False,
    log=print,
) -> list[str]:
    """Return the list of problems found (empty = OK).

    Default: every output file listed in the manifest exists with the recorded size and SHA256
    (the final test files are only hashed, never parsed), and the manifest is self-consistent.
    ``deep`` adds structural checks; ``sources`` also re-checks the cached source downloads.
    """
    problems: list[str] = []
    m = load_manifest(manifest_path)
    fp = fingerprint(m)
    recorded = m.get("build_info", {}).get("fingerprint")
    if recorded != fp:
        problems.append(f"manifest fingerprint {fp} != build_info.fingerprint {recorded}")
    try:
        base = version_dir(m, data_root_dir)
    except ValueError as e:
        return [*problems, str(e)]
    if not base.is_dir():
        return [*problems, f"data directory {base} does not exist"]
    copy = base / "manifest.json"
    if not copy.exists() or fingerprint(load_manifest(copy)) != fp:
        problems.append(f"{copy}: missing or differs from {manifest_path}")

    n_checked = 0
    for label, rec in _file_records(m):
        path = base / rec["path"]
        if not path.is_file():
            problems.append(f"{label}: missing {path}")
            continue
        if path.stat().st_size != rec["bytes"]:
            problems.append(f"{label}: size {path.stat().st_size} != {rec['bytes']}")
            continue
        if sha256_file(path) != rec["sha256"]:
            problems.append(f"{label}: sha256 mismatch")
            continue
        n_checked += 1
    log(f"checksums ok: {n_checked} files under {base}")

    if deep:
        problems += _deep(m, base)
    if sources:
        problems += _sources(m, data_root_dir)
    return problems


def _deep(m: dict[str, Any], base: Path) -> list[str]:
    problems = []
    vocab = m["spec"]["tokenizer"]["vocab_size"]
    eos = m["spec"]["tokenizer"]["eos_id"]
    for domain, d in m["result"]["domains"].items():
        group_sets: dict[str, set[str]] = {}
        for split, s in d["splits"].items():
            f = {k: base / v["path"] for k, v in s["files"].items()}
            offsets = np.load(f["offsets"], allow_pickle=False)
            gidx = np.load(f["group_idx"], allow_pickle=False)
            groups = json.loads(f["groups"].read_text(encoding="utf-8"))
            tag = f"{domain}/{split}"
            tokens = np.load(f["tokens"], mmap_mode="r", allow_pickle=False)  # header only
            if tokens.dtype != np.uint16 or tokens.shape != (s["n_tokens"],):
                problems.append(f"{tag}: tokens dtype/shape {tokens.dtype}{tokens.shape}")
            if (
                offsets.shape != (s["n_docs"] + 1,)
                or int(offsets[-1]) != s["n_tokens"]
                or offsets[0] != 0
            ):
                problems.append(f"{tag}: offsets inconsistent with n_docs/n_tokens")
            if len(groups) != s["n_groups"] or gidx.shape != (s["n_docs"],):
                problems.append(f"{tag}: group index inconsistent with manifest counts")
            elif gidx.size and (gidx.min() < 0 or gidx.max() >= len(groups)):
                problems.append(f"{tag}: group_idx out of range")
            if s["n_tokens"] < s["quota_tokens"]:
                problems.append(f"{tag}: {s['n_tokens']} tokens < quota {s['quota_tokens']}")
            # the split rule must hold for every group actually stored
            want = "train" if split in ("train", "probe") else split
            bad = [g for g in groups if split_of_group(g) != want]
            if bad:
                problems.append(
                    f"{tag}: {len(bad)} group(s) violate the split rule, e.g. {bad[0]!r}"
                )
            group_sets[split] = set(groups)
            if split != "test":  # final test token contents are never read here
                if tokens.size and int(tokens.max()) >= vocab:
                    problems.append(f"{tag}: token id >= vocab {vocab}")
                if not np.all(tokens[offsets[1:] - 1] == eos):
                    problems.append(f"{tag}: a document does not end with EOS")
        names = list(group_sets)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                both = group_sets[a] & group_sets[b]
                if both:
                    problems.append(f"{domain}: {len(both)} group(s) shared by {a} and {b}")
        assert set(group_sets) <= set(SPLIT_CODES)
    return problems


def _sources(m: dict[str, Any], data_root_dir) -> list[str]:
    from physopt.data.sources import HFProvider

    provider = HFProvider(data_root(data_root_dir) / "hf_cache")
    problems = []
    try:
        provider.tokenizer_dir(m["spec"]["tokenizer"])
        for d in m["spec"]["domains"].values():
            ds = d["dataset"]
            for entry in ds["files"]:
                provider.fetch_checked(ds["repo"], "dataset", entry, ds["revision"])
    except Exception as e:  # noqa: BLE001 - report, don't crash
        problems.append(f"sources: {e}")
    return problems

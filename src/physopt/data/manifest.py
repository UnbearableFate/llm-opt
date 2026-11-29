"""Manifest (de)serialisation, fingerprints and checksums."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

SCHEMA = 1
DEFAULT_DATA_ROOT = "/home/yu/workspace/llm-opt-data"
# Keys that determine the data. ``build_info`` (timings, host) is deliberately outside.
FINGERPRINT_KEYS = ("schema", "version", "spec", "result")


def data_root(override: str | os.PathLike[str] | None = None) -> Path:
    """``$PHYSOPT_DATA_ROOT`` (default ``/home/yu/workspace/llm-opt-data``)."""
    if override is not None:
        return Path(override)
    return Path(os.environ.get("PHYSOPT_DATA_ROOT", DEFAULT_DATA_ROOT))


def default_manifest_path(version: str = "v1") -> Path:
    return Path(__file__).resolve().parent.parent / "configs" / "data" / f"{version}.json"


def load_manifest(path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    p = Path(path) if path is not None else default_manifest_path()
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def dumps_manifest(manifest: dict[str, Any]) -> str:
    return json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def save_manifest(manifest: dict[str, Any], path: str | os.PathLike[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(dumps_manifest(manifest))


def fingerprint(manifest: dict[str, Any]) -> str:
    """SHA256 of the canonical JSON of everything that determines the data."""
    core = {k: manifest[k] for k in FINGERPRINT_KEYS if k in manifest}
    blob = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def sha256_file(path: str | os.PathLike[str], chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


_VERSION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_RESERVED = {"hf_cache", "events.jsonl"}
_RESERVED_SUFFIXES = (".lock", ".building", ".staging", ".old")


def validate_version(version: Any) -> str:
    """A version is one plain child name of the data root: no separators, no dot-names, nothing
    that collides with the cache, the event log or the builder's staging/lock files."""
    if (
        not isinstance(version, str)
        or not _VERSION_RE.fullmatch(version)
        or ".." in version
        or version in _RESERVED
        or version.endswith(_RESERVED_SUFFIXES)
    ):
        raise ValueError(f"invalid data version name {version!r}")
    return version


def version_dir(manifest: dict[str, Any], root: str | os.PathLike[str] | None = None) -> Path:
    return data_root(root) / validate_version(manifest["version"])

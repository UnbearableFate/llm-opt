"""Independent counts of packed development targets, by v2 deduplication group."""

import json
from collections import Counter

import numpy as np

from physopt.data.manifest import default_manifest_path, load_manifest, sha256_file, version_dir


def development_group_counts(rows=None):
    if rows is None:
        rows = {"text": 980, "code": 978}
    manifest = load_manifest(default_manifest_path("v2"))
    base = version_dir(manifest)
    expected = {}
    for domain, n in rows.items():
        split = manifest["result"]["domains"][domain]["splits"]["dev"]
        files = {}
        for key in ("offsets", "group_idx", "groups"):
            entry = split["files"][key]
            path = base / entry["path"]
            if sha256_file(path) != entry["sha256"]:
                raise ValueError(f"{domain}/{key}: v2 checksum mismatch")
            files[key] = path
        offsets = np.load(files["offsets"], allow_pickle=False)
        group_ids = np.load(files["group_idx"], allow_pickle=False)
        names = json.loads(files["groups"].read_text())
        # Intersect each document with the half-open interval of shifted target positions.
        clipped = np.clip(offsets, 1, n * 1024 + 1)
        counts = Counter()
        for group_id, size in zip(group_ids, np.diff(clipped), strict=True):
            if size > 0:
                counts[names[group_id]] += int(size)
        if sum(counts.values()) != n * 1024:
            raise ValueError(f"{domain}: v2 target coverage")
        expected[domain] = dict(counts)
    return expected

"""Check that all five v2 held-out splits match v1 in the manifests and on disk."""

from __future__ import annotations

import argparse
import subprocess

from physopt.data.manifest import load_manifest, version_dir

HELDOUT = (("text", "dev"), ("text", "test"), ("text", "probe"), ("code", "dev"), ("code", "test"))
SPLIT_FIELDS = ("n_docs", "n_groups", "n_tokens", "quota_tokens", "sequences")
FILE_FIELDS = ("path", "bytes", "sha256")


def differences(old, new, fields):
    return [
        f"{field}: {old[field]!r} != {new[field]!r}" for field in fields if old[field] != new[field]
    ]


def report(label, problems):
    if problems:
        print(f"{label}: DIFF ({' | '.join(problems)})")
    else:
        print(f"{label}: identical")
    return bool(problems)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v1_manifest")
    parser.add_argument("v2_manifest")
    parser.add_argument("--data-root", help="override PHYSOPT_DATA_ROOT for both versions")
    args = parser.parse_args()

    old, new = load_manifest(args.v1_manifest), load_manifest(args.v2_manifest)
    if (old["version"], new["version"]) != ("v1", "v2"):
        parser.error("expected a v1 manifest followed by a v2 manifest")
    old_root, new_root = version_dir(old, args.data_root), version_dir(new, args.data_root)
    failed = False
    for domain, split in HELDOUT:
        label = f"{domain}/{split}"
        old_split = old["result"]["domains"][domain]["splits"][split]
        new_split = new["result"]["domains"][domain]["splits"][split]
        failed |= report(f"{label} counts", differences(old_split, new_split, SPLIT_FIELDS))

        old_files, new_files = old_split["files"], new_split["files"]
        for part in sorted(old_files.keys() | new_files.keys()):
            if part not in old_files or part not in new_files:
                missing = "first" if part not in old_files else "second"
                failed |= report(f"{label}/{part}", [f"missing in {missing} manifest"])
                continue
            a, b = old_files[part], new_files[part]
            problems = differences(a, b, FILE_FIELDS)
            comparison = subprocess.run(
                ["cmp", "-s", "--", old_root / a["path"], new_root / b["path"]], check=False
            )
            if comparison.returncode == 1:
                problems.append("file bytes differ")
            elif comparison.returncode != 0:
                problems.append(f"cmp could not compare the files (exit {comparison.returncode})")
            failed |= report(f"{label}/{part}", problems)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())

"""``physopt data build|verify|info``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from physopt.data.manifest import data_root, default_manifest_path


def add_parser(sub: argparse._SubParsersAction) -> None:
    data = sub.add_parser("data", help="Fixed-token data stream (build / verify / info).")
    dsub = data.add_subparsers(dest="data_command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--manifest", default=str(default_manifest_path()), help="manifest JSON")
        p.add_argument("--data-root", default=None, help="default: $PHYSOPT_DATA_ROOT")

    b = dsub.add_parser("build", help="Build the data (and the manifest if it does not exist).")
    common(b)
    b.add_argument("--version", default="v1", help="output directory name for a new manifest")
    b.add_argument("--force", action="store_true", help="replace an existing data directory")
    b.add_argument("--procs", type=int, default=None, help="MinHash worker processes")
    b.add_argument(
        "--target",
        action="append",
        default=[],
        metavar="DOMAIN.SPLIT=TOKENS",
        help="new manifest only, e.g. text.train=100000000 (repeatable)",
    )
    b.add_argument(
        "--update",
        action="store_true",
        help="existing manifest: accept outputs that differ from the recorded checksums and "
        "rewrite the manifest (default: differing outputs are an error and nothing is replaced)",
    )

    v = dsub.add_parser("verify", help="Check every file listed in the manifest.")
    common(v)
    v.add_argument("--deep", action="store_true", help="also check structure and the split rule")
    v.add_argument("--sources", action="store_true", help="also re-check cached source downloads")

    i = dsub.add_parser("info", help="Print the per-split counts of a manifest.")
    common(i)


def run(args: argparse.Namespace) -> int:
    return {"build": _build, "verify": _verify, "info": _info}[args.data_command](args)


def _verify(args: argparse.Namespace) -> int:
    from physopt.data.verify import verify

    problems = verify(args.manifest, args.data_root, deep=args.deep, sources=args.sources)
    for p in problems:
        print(f"FAIL {p}", file=sys.stderr)
    print("verify: FAILED" if problems else "verify: OK")
    return 1 if problems else 0


def _info(args: argparse.Namespace) -> int:
    from physopt.data.manifest import fingerprint, load_manifest

    m = load_manifest(args.manifest)
    print(f"version {m['version']}  fingerprint {fingerprint(m)}")
    for domain, d in m["result"]["domains"].items():
        for split, s in d["splits"].items():
            seqs = ", ".join(f"L={L}: {v['n_sequences']} seq" for L, v in s["sequences"].items())
            print(
                f"{domain:5s} {split:6s} docs={s['n_docs']:>7d} groups={s['n_groups']:>7d} "
                f"tokens={s['n_tokens']:>10d}  {seqs}"
            )
    bi = m.get("build_info", {})
    print(f"build: {bi.get('seconds_total')} s, {bi.get('disk_bytes')} bytes on disk")
    return 0


def _parse_targets(items: list[str]) -> dict[str, dict[str, int]]:
    from physopt.data.build import DEFAULT_TARGETS

    targets = {d: dict(v) for d, v in DEFAULT_TARGETS.items()}
    for item in items:
        key, _, val = item.partition("=")
        domain, _, split = key.partition(".")
        if domain not in targets or split not in targets[domain] or not val.isdigit():
            raise SystemExit(f"bad --target {item!r}; expected DOMAIN.SPLIT=TOKENS")
        targets[domain][split] = int(val)
    return targets


def _build(args: argparse.Namespace) -> int:
    from physopt.data import build as B
    from physopt.data.manifest import load_manifest, validate_version
    from physopt.data.sources import HFProvider

    path = Path(args.manifest)
    existing = load_manifest(path) if path.exists() else None
    if existing is not None and args.target:
        raise SystemExit("--target only applies to a new manifest; choose another --manifest")
    # validate the output name before anything is downloaded, staged or replaced
    try:
        version = validate_version(existing["version"] if existing is not None else args.version)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    root = data_root(args.data_root)
    root.mkdir(parents=True, exist_ok=True)
    provider = HFProvider(root / "hf_cache")
    if existing is not None:
        spec = existing["spec"]
    else:
        spec = B.resolve_default_spec(provider, targets=_parse_targets(args.target))
    try:
        B.build(
            spec,
            version=version,
            out_root=root,
            provider=provider,
            procs=args.procs,
            force=args.force,
            expect=existing if not args.update else None,
            # the manifest is installed together with the data directory (all or nothing)
            manifest_path=path if (existing is None or args.update) else None,
        )
    except B.OutputMismatch as e:
        print(f"FAIL {e}; the installed data and the manifest were left untouched", file=sys.stderr)
        for d in e.diffs[:20]:
            print(f"  differs: {d}", file=sys.stderr)
        print(
            "(rerun with --update to accept the new outputs and rewrite the manifest)",
            file=sys.stderr,
        )
        return 1
    except PermissionError as e:
        print(f"FAIL {e}; nothing was built or replaced", file=sys.stderr)
        return 1
    if existing is None or args.update:
        print(f"wrote {path}")
    else:
        print("rebuilt outputs are identical to the recorded manifest")
    return 0

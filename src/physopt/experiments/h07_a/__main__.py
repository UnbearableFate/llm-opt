"""Run a sealed H07-A configuration or its synthetic semantic fixture."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path


def _encode(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def _save(path: Path, document: dict) -> str:
    digest = hashlib.sha256()
    encoder = json.JSONEncoder(
        allow_nan=False, sort_keys=True, separators=(",", ":"), default=_encode
    )
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            for chunk in encoder.iterencode(document):
                encoded = chunk.encode("utf-8")
                stream.write(encoded)
                digest.update(encoded)
            stream.write(b"\n")
            digest.update(b"\n")
        os.link(temp, path)
    finally:
        if temp is not None:
            temp.unlink()
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fixture_parser = commands.add_parser("fixture", help="run synthetic semantic instances")
    run_parser = commands.add_parser("run", help="run the supplied sealed instance list and knobs")
    run_parser.add_argument("--config", type=Path, required=True)
    for command in (fixture_parser, run_parser):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("provide a new output file in an existing directory")

    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from .study import config, fixture, run

    cpu, wall = time.process_time(), time.perf_counter()
    cfg = fixture() if args.command == "fixture" else config(json.loads(args.config.read_text()))
    document = run(cfg)
    digest = _save(args.output, document)
    counts = document["counts"]
    probes = sum(n for key, n in counts.items() if key.endswith("_probe_losses"))
    print(
        f"{cfg.stage}: systems={len(cfg.instances)} strata={len(document['summary'])} "
        f"gradients={counts['gradient_calls']} probe_losses={probes} sha256={digest}"
    )
    print(
        f"cpu_seconds={time.process_time() - cpu:.4f} wall_seconds={time.perf_counter() - wall:.4f}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()

"""Record the pinned runtime and resolve every sealed case before starting the run."""
import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import yaml

from physopt.experiments.n9_extensions.__main__ import parser


def record(output, cap_seconds):
    arm, = yaml.safe_load((output / "arms.yaml").read_text())["arms"]
    cli = parser()
    resolved = {}
    for case in arm["config"]["cases"]:
        path = output / "cases" / (case["name"] + ".json")
        args = cli.parse_args([case["command"], *case["args"], "--out", str(path)])
        resolved[case["name"]] = vars(args) | {"out": str(args.out)}

    provenance = {
        "arm": arm["name"],
        "seed": arm["seeds"][0],
        "split": arm["split"],
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "worktree": str(Path.cwd()),
        "lock_sha256": hashlib.sha256((output / "uv.lock").read_bytes()).hexdigest(),
        "interpreter": sys.executable,
        "interpreter_realpath": str(Path(sys.executable).resolve()),
        "python": sys.version,
        "packages": {name: version(name) for name in ("numpy", "scipy", "PyYAML")},
        "host": platform.node(),
        "kernel": platform.release(),
        "architecture": platform.machine(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "timeout_seconds": cap_seconds,
        "environment": {
            key: os.environ[key]
            for key in (
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "CUDA_VISIBLE_DEVICES",
            )
        },
    }
    for name, data in (("provenance", provenance), ("resolved-inputs", resolved)):
        (output / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    record(Path(sys.argv[1]), int(sys.argv[2]))

"""Execute the preregistered E-0022 scalar_grid arm."""
import argparse
from pathlib import Path

import yaml

from .__main__ import main as grid_cli

MANIFEST = Path(__file__).resolve().parents[2] / "configs/n1_scalar/arms.yaml"


def run(output: Path) -> int:
    (arm,) = yaml.safe_load(MANIFEST.read_text())["arms"]
    config = arm["config"]
    (seed,) = arm["seeds"]
    return grid_cli([
        "grid",
        "--points-per-sd", str(config["points_per_sd"]),
        "--tol", str(config["tol"]),
        "--max-iterations", str(config["max_iterations"]),
        "--sample-pairs", str(config["sample_pairs"]),
        "--sample-seed", str(seed),
        "--out", str(output),
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    raise SystemExit(run(parser.parse_args().output))

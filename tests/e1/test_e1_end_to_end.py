"""Short real-data CPU run: 4 steps vs 2 + resume 2 are bitwise identical (the E-1 path)."""

import os
import subprocess
import sys
from pathlib import Path

from physopt.experiments.compare import compare_states
from physopt.experiments.e1_m1 import evidence_check, final_checkpoint, next_batch_ids

REPO = Path(__file__).resolve().parents[2]
CFG = "src/physopt/configs/e1/cpu_tiny32k.yaml"
SETS = ["--set", "protocol.steps=4"]


def physopt(*args, cwd=REPO):
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    subprocess.run([sys.executable, "-m", "physopt.cli", *args], cwd=cwd, env=env, check=True)


def new_dir(root, before):
    (d,) = [p for p in root.iterdir() if p not in before]
    return d


def test_short_resume_is_bitwise(tmp_path):
    common = ["run", "--config", CFG, *SETS, "--runs-root", str(tmp_path)]
    common += ["--ledger", str(tmp_path / "ledger.jsonl")]
    physopt(*common)
    (cont,) = [p for p in tmp_path.iterdir() if p.is_dir()]
    seen = set(tmp_path.iterdir())
    physopt(*common, "--stop-after-steps", "2")
    first = new_dir(tmp_path, seen)
    seen = set(tmp_path.iterdir())
    physopt(*common, "--resume", str(first))
    resumed = new_dir(tmp_path, seen)

    rep = compare_states(final_checkpoint(cont), final_checkpoint(resumed))
    assert rep["identical"], {k: rep[k] for k in ("n_differing", "max_abs", "scalars")}
    assert next_batch_ids(final_checkpoint(cont), "cpu_tiny32k.yaml") == next_batch_ids(
        final_checkpoint(resumed), "cpu_tiny32k.yaml"
    )
    assert evidence_check(cont, resumed=False, first=1, last=4)["ok"]
    assert evidence_check(first, resumed=False, first=1, last=2)["ok"]
    assert evidence_check(resumed, resumed=True, first=3, last=4)["ok"]

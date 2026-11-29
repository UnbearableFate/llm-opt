"""Short real-data CPU run: 4 steps vs 2 + resume 2 are bitwise identical (the E-1 path)."""

import os
import subprocess
import sys
from pathlib import Path

from physopt.experiments.compare import compare_states
from physopt.experiments.e1_m1 import (
    cursor_steps,
    evidence_check,
    expected_batch_ids,
    final_checkpoint,
    next_batch_ids,
)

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
    # the checkout may be dirty or lack the vendor submodule while developing: those two provenance
    # items are checked by the real E-1 arms (C0 and the evidence pack), not here
    for run_dir, resumed_, a, b, stopped in (
        (cont, False, 1, 4, False),
        (first, False, 1, 2, True),
        (resumed, True, 3, 4, False),
    ):
        ev = evidence_check(run_dir, resumed=resumed_, first=a, last=b, stopped=stopped)
        man = {k: v for k, v in ev["manifest"].items() if k not in ("code_clean", "vendor_pinned")}
        assert all(man.values()), man
        assert ev["metrics_steps_complete"] and ev["metrics_fields_ok"], ev
        assert (
            ev["resume_verification_event"]
            and ev["complete_checkpoint"]
            and not ev["missing_files"]
        )
    ids = next_batch_ids(final_checkpoint(resumed), "cpu_tiny32k.yaml")
    assert ids[0] == expected_batch_ids("cpu_tiny32k.yaml", 4)
    assert cursor_steps(final_checkpoint(resumed)) == {0: 4}
    assert cursor_steps(final_checkpoint(first)) == {0: 2}

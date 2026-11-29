"""``physopt doctor --out`` writes the JSON the plan asks for; a null field carries a reason."""

import json
import subprocess
from pathlib import Path

from physopt.cli import main

VENDOR_COMMIT = "7c5c66a7bbb36efcd8f036b931fc2018c8cc1f7d"
EO_COMMIT = "78d0548380adb01fcb62455dff0586c5b7a4a32e"


def test_vendor_pin_recorded_in_repo():
    """The superproject records the submodule at the pinned commit (holds without submodule init)."""
    root = Path(__file__).resolve().parents[2]
    line = subprocess.run(
        ["git", "ls-tree", "HEAD", "vendor/muon-moe-routing"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert line[:2] == ["160000", "commit"] and line[2] == VENDOR_COMMIT, line


def test_doctor_report(tmp_path):
    out = tmp_path / "sub" / "doctor.json"
    assert main(["doctor", "--out", str(out)]) == 0
    r = json.loads(out.read_text())

    required = [
        "hostname",
        "cpu.arch",
        "cpu.cores",
        "memory_total_bytes",
        "python",
        "torch.version",
        "torch.cuda_version",
        "torch.cudnn_version",
        "torch.nccl_version",
        "torch.distributed_backends",
        "gpu.driver_version",
        "gpu.devices",
        "emerging_optimizers.commit",
        "repo.commit",
        "repo.dirty",
        "repo.vendor_head",
        "packages.transformers",
        "packages.datasets",
        "packages.tokenizers",
    ]
    for path in required:
        node = r
        for key in path.split("."):
            assert key in node, path
            node = node[key]
        assert node is not None or path in r["unavailable"], f"{path} is null without a reason"

    assert r["torch"]["version"].startswith("2.12.1")
    assert r["emerging_optimizers"]["commit"] == EO_COMMIT
    # A checkout without `git submodule update --init` (e.g. rl's clean done-check checkout) has
    # no vendor work tree: the doctor must then say null + reason, never the parent repo's HEAD.
    if r["repo"]["vendor_head"] is None:
        assert "repo.vendor_head" in r["unavailable"]
    else:
        assert r["repo"]["vendor_head"] == VENDOR_COMMIT
    assert r["torch"]["distributed_backends"]["gloo"] is True

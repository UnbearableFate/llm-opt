"""The same 2-rank training started by torchrun and by Open MPI's mpirun gives the same result."""

import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
WORKER = HERE / "launch_worker.py"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def torchrun_cmd(port: int) -> list[str]:
    exe = Path(sys.executable).parent / "torchrun"
    base = [str(exe)] if exe.exists() else [sys.executable, "-m", "torch.distributed.run"]
    return [
        *base,
        "--nproc-per-node",
        "2",
        "--master-addr",
        "127.0.0.1",
        "--master-port",
        str(port),
    ]


def mpirun_cmd(port: int) -> list[str]:
    return [
        shutil.which("mpirun"), "--bind-to", "none", "--oversubscribe", "-np", "2",
        "-x", "MASTER_ADDR=127.0.0.1", "-x", f"MASTER_PORT={port}",
        "-x", "OMP_NUM_THREADS", "-x", "MKL_NUM_THREADS",
    ]  # fmt: skip


def launch(cmd: list[str], script_args: list[str], timeout: float = 240) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OMPI_", "PMIX_"))}
    env.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    proc = subprocess.run(
        cmd + script_args, check=False, env=env, capture_output=True, text=True, timeout=timeout
    )
    assert proc.returncode == 0, (
        f"{cmd[0]} failed ({proc.returncode}):\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}"
    )


def run_worker(cmd, out: Path) -> dict:
    launch(
        cmd,
        [sys.executable, str(WORKER), str(out)] if "mpirun" in cmd[0] else [str(WORKER), str(out)],
    )
    return json.loads(out.read_text())


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    d = tmp_path_factory.mktemp("launch")
    out = {"torchrun": run_worker(torchrun_cmd(free_port()), d / "torchrun.json")}
    if shutil.which("mpirun"):
        out["mpirun"] = run_worker(mpirun_cmd(free_port()), d / "mpirun.json")
    return out


def test_torchrun_runs_a_two_rank_ddp_training(results):
    r = results["torchrun"]
    assert r["describe"]["launcher"] == "torchrun" and r["describe"]["world_size"] == 2
    assert r["describe"]["backend"] == "gloo" and r["describe"]["device"] == "cpu"
    assert r["ddp"] and r["mesh"] == ["dp"] and r["ranks_agree"]
    assert r["digests"]["clock"]["successful_steps"] == 10


@pytest.mark.skipif(
    not shutil.which("mpirun"), reason="mpirun not installed: MPI launch NOT tested"
)
def test_mpirun_runs_a_two_rank_ddp_training(results):
    r = results["mpirun"]
    assert r["describe"]["launcher"] == "mpirun" and r["describe"]["world_size"] == 2
    assert r["describe"]["backend"] == "gloo"
    assert r["ddp"] and r["mesh"] == ["dp"] and r["ranks_agree"]


@pytest.mark.skipif(
    not shutil.which("mpirun"), reason="mpirun not installed: MPI launch NOT tested"
)
def test_torchrun_and_mpirun_agree(results):
    a, b = results["torchrun"], results["mpirun"]
    assert a["losses"] == b["losses"], "loss history differs between launchers"
    assert a["digests"] == b["digests"], (
        "final parameters / optimizer state differ between launchers"
    )


def test_cli_smoke_under_torchrun_with_two_ranks(tmp_path):
    """`physopt smoke` end to end on 2 ranks: DDP, checkpoint with rank files, resume, evidence."""
    cfg = Path(__file__).parents[2] / "src/physopt/configs/smoke_tiny_cpu.yaml"
    out = tmp_path / "runs"
    launch(
        torchrun_cmd(free_port()),
        [
            "-m",
            "physopt.cli",
            "smoke",
            "--config",
            str(cfg),
            "--runs-root",
            str(out),
            "--set",
            "runtime.backend=ddp",
        ],
    )
    runs = [p for p in out.iterdir() if p.is_dir()]
    assert len(runs) == 2
    # the leg that resumed (run directories sort by a random suffix within one second)
    second = next(p for p in runs if json.loads((p / "manifest.json").read_text())["resumed_from"])
    for name in ("manifest.json", "metrics.jsonl", "events.jsonl", "cost.json", "summary.md"):
        assert (second / name).is_file(), name
    ckpt = next((second / "checkpoints").iterdir())
    assert (ckpt / "rank-0000" / "state.pt").is_file() and (
        ckpt / "rank-0001" / "state.pt"
    ).is_file()
    manifest = json.loads((ckpt / "manifest.json").read_text())
    assert manifest["world_size"] == 2 and manifest["clock"]["successful_steps"] == 8
    events = [json.loads(x) for x in (second / "events.jsonl").read_text().splitlines()]
    assert any(e["event"] == "resume_verification" and e["ok"] for e in events)

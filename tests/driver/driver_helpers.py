"""Helpers of the driver tests: run ``physopt`` as a subprocess (one process, or torchrun with W ranks) and read
the evidence it leaves behind."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

from physopt.experiments.compare import compare_states
from physopt.runtime.checkpoint import find_latest, load_rank_state, read_manifest

REPO = Path(__file__).resolve().parents[2]
E2 = "src/physopt/configs/e2_ready"


def cfg(name: str) -> str:
    return f"{E2}/{name}.yaml"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def command(world: int, args: list[str]) -> list[str]:
    if world == 1:
        return [sys.executable, "-m", "physopt.cli", *args]
    exe = Path(sys.executable).parent / "torchrun"
    base = [str(exe)] if exe.exists() else [sys.executable, "-m", "torch.distributed.run"]
    return [
        *base,
        "--nproc-per-node",
        str(world),
        "--master-addr",
        "127.0.0.1",
        "--master-port",
        str(_free_port()),
        "-m",
        "physopt.cli",
        *args,
    ]


def physopt(world: int, *args: str, timeout: float = 900) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OMPI_", "PMIX_"))}
    env.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    proc = subprocess.run(
        command(world, list(args)),
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    assert proc.returncode == 0, (
        f"physopt {' '.join(args)} (W={world}) failed ({proc.returncode}):\n"
        f"{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}"
    )
    return proc


def run_dirs(root: Path) -> set[Path]:
    return {p for p in root.iterdir() if p.is_dir()} if root.exists() else set()


def run_arm(
    root: Path,
    config: str,
    *,
    world: int = 1,
    sets: tuple[str, ...] = (),
    extra: tuple[str, ...] = (),
    timeout: float = 900,
) -> Path:
    """``physopt run`` once; returns the run directory it created."""
    before = run_dirs(root)
    args = ["run", "--config", config, "--runs-root", str(root), "--ledger", str(root / "l.jsonl")]
    all_sets = list(sets) + (["runtime.backend=ddp"] if world > 1 else [])
    for s in all_sets:
        args += ["--set", s]
    physopt(world, *args, *extra, timeout=timeout)
    (new,) = run_dirs(root) - before
    return new


def continuous_and_resumed(
    root: Path, config: str, *, world: int = 1, sets: tuple[str, ...] = ()
) -> tuple[Path, Path, Path]:
    """4 steps in one run; 2 steps + stop, then resume to 4 in a fresh process. Returns (cont, first, resumed)."""
    four = (*sets, "protocol.steps=4")
    cont = run_arm(root, config, world=world, sets=four)
    first = run_arm(root, config, world=world, sets=four, extra=("--stop-after-steps", "2"))
    resumed = run_arm(root, config, world=world, sets=four, extra=("--resume", str(first)))
    return cont, first, resumed


def final_checkpoint(run_dir: Path) -> Path:
    ck = find_latest(run_dir / "checkpoints")
    assert ck is not None, f"no complete checkpoint in {run_dir}"
    return ck


def manifest(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "manifest.json").read_text())


def metrics(run_dir: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (run_dir / "metrics.jsonl").read_text().splitlines() if x]


def events(run_dir: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (run_dir / "events.jsonl").read_text().splitlines() if x]


def assert_bitwise_equal_states(a: Path, b: Path) -> dict[str, Any]:
    """Parameters, buffers, optimizer state (replicated and owner-private), module state, clocks, RNG and cursors
    are identical; the rank-private module state (last telemetry) too."""
    ca, cb = final_checkpoint(a), final_checkpoint(b)
    rep = compare_states(ca, cb)
    assert rep["identical"], {k: rep[k] for k in ("n_differing", "max_abs", "scalars", "only_in_a")}
    ma, mb = read_manifest(ca), read_manifest(cb)
    assert ma["world_size"] == mb["world_size"]
    for rank in range(ma["world_size"]):
        ra, rb = load_rank_state(ca, rank), load_rank_state(cb, rank)
        assert ra["modules"] == rb["modules"], f"rank {rank}: module private state differs"
    return rep


def inject_nan_gradient(monkeypatch, step: int) -> None:
    """Make the ``step``-th executed training step see a NaN gradient (after backward, before the finiteness
    check) in every Runner that ``assemble.build_runner`` builds from now on."""
    from physopt.experiments import assemble

    original = assemble.build_runner

    def wrapped(*args, **kwargs):
        asm = original(*args, **kwargs)
        seen = {"n": 0}

        def inject(runner, ctx):
            seen["n"] += 1
            if seen["n"] == step:
                grad = next(p for p in runner.adapter.params if p.grad is not None).grad
                grad.view(-1)[0] = float("nan")

        asm.runner.add_post_backward_hook(inject)
        return asm

    monkeypatch.setattr(assemble, "build_runner", wrapped)

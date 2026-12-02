"""Shared fixtures for the runtime tests (all CPU unless marked otherwise)."""

import os

# Fixed small thread count: fast on the tiny models and reproducible across processes. Set before
# torch is imported anywhere; spawned workers and torchrun/mpirun children inherit it.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import pytest
import torch

torch.set_num_threads(2)


@pytest.fixture(autouse=True)
def isolated_runs_root(tmp_path, monkeypatch):
    """Nothing in these tests may touch the real runs root or ledger."""
    monkeypatch.setenv("PHYSOPT_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.delenv("PHYSOPT_LEDGER", raising=False)
    return tmp_path / "runs"

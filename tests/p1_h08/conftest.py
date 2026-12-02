"""Fixtures for the H08-P1 optimizer tests (CPU always; the CUDA test runs when a GPU exists)."""

import os

# Fixed small thread count: fast on the tiny models and reproducible across processes. Set before
# torch is imported anywhere.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
# read by cuBLAS at its first use: the CUDA tests (deterministic matmuls) need it before any CUDA work
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pytest
import torch

torch.set_num_threads(2)


@pytest.fixture(autouse=True)
def isolated_runs_root(tmp_path, monkeypatch):
    """Nothing in these tests may touch the real runs root or ledger."""
    monkeypatch.setenv("PHYSOPT_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.delenv("PHYSOPT_LEDGER", raising=False)
    return tmp_path / "runs"

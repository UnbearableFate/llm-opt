"""Fixtures of the H02-P1 tests. (Shared names live in ``h02_helpers``: a ``from conftest import``
would collide with the other ``conftest.py`` files when several test directories run together.)"""

import pytest
import torch


@pytest.fixture(autouse=True, scope="module")
def few_threads():
    """A fixed small thread count for the tiny models, restored afterwards (the session may also run
    other test directories)."""
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


@pytest.fixture(autouse=True)
def isolated_runs_root(tmp_path, monkeypatch):
    """Nothing in these tests may touch the real runs root or ledger."""
    monkeypatch.setenv("PHYSOPT_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.delenv("PHYSOPT_LEDGER", raising=False)
    return tmp_path / "runs"

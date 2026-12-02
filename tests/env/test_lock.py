"""uv.lock content: torch wheels for both platforms, EO pinned to v0.5.0, forbidden deps absent."""

import tomllib
from pathlib import Path

import pytest

LOCK = Path(__file__).resolve().parents[2] / "uv.lock"
EO_COMMIT = "78d0548380adb01fcb62455dff0586c5b7a4a32e"  # v0.5.0
FORBIDDEN = ("accelerate", "deepspeed", "megatron", "nemo-automodel")


@pytest.fixture(scope="module")
def packages():
    data = tomllib.loads(LOCK.read_text())
    return {p["name"]: p for p in data["package"]}


def test_torch_two_platforms(packages):
    torch_pkg = packages["torch"]
    assert torch_pkg["version"] == "2.12.1+cu130"
    assert "download.pytorch.org/whl/cu130" in torch_pkg["source"]["registry"]
    wheels = [w["url"].rsplit("/", 1)[-1] for w in torch_pkg["wheels"]]
    for arch in ("x86_64", "aarch64"):
        assert any("cp313" in w and f"manylinux_2_28_{arch}" in w for w in wheels), (arch, wheels)


def test_eo_pinned_commit(packages):
    eo = packages["emerging-optimizers"]
    assert eo["version"] == "0.5.0"
    git = eo["source"]["git"]
    assert "NVIDIA-NeMo/Emerging-Optimizers" in git
    assert git.endswith(f"#{EO_COMMIT}") and f"rev={EO_COMMIT}" in git


def test_no_forbidden_packages(packages):
    present = [n for n in packages if any(n == f or n.startswith(f + "-") for f in FORBIDDEN)]
    assert not present, present

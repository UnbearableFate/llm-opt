"""E-1 configs: valid, budgets filled, LR horizon = the 100-step token count."""

from pathlib import Path

import pytest

from physopt.experiments.runspec import load_runspec
from physopt.models.dense import count_dense_params

CONFIGS = Path(__file__).resolve().parents[2] / "src/physopt/configs/e1"
NAMES = ["l4_dense42m", "l4_dense42m_det", "cpu_tiny32k", "cpu_tiny32k_w2"]


@pytest.mark.parametrize("name", NAMES)
def test_config_is_valid_and_complete(name):
    spec = load_runspec(CONFIGS / f"{name}.yaml")
    d = spec.data
    assert d.kind == "fixed_tokens" and d.domain == "text" and d.split == "train"
    assert spec.protocol.steps == 100
    assert spec.target_main_tokens == 100 * d.global_batch_sequences * d.sequence_length
    assert spec.resources.max_main_tokens == spec.target_main_tokens
    assert spec.optimizer.clip_policy == "global" and spec.optimizer.clip_norm == 1.0


def test_l4_arm_is_the_p1_shape():
    spec = load_runspec(CONFIGS / "l4_dense42m.yaml")
    assert spec.model.name == "dense_42m" and count_dense_params("dense_42m") == 41_689_600
    assert spec.data.sequence_length == 1024
    assert spec.data.global_batch_sequences * spec.data.sequence_length == 16_384
    assert spec.runtime.device == "cuda" and spec.runtime.deterministic is False
    assert load_runspec(CONFIGS / "l4_dense42m_det.yaml").runtime.deterministic is True


def test_w2_differs_only_in_backend_and_tag():
    a = load_runspec(CONFIGS / "cpu_tiny32k.yaml").to_dict()
    b = load_runspec(CONFIGS / "cpu_tiny32k_w2.yaml").to_dict()
    diff = {(s, k) for s in a if isinstance(a[s], dict) for k in a[s] if a[s][k] != b[s].get(k)}
    assert diff == {("runtime", "backend"), ("experiment", "tag")}

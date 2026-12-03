from pathlib import Path

import pytest
import yaml

from physopt.data.manifest import sha256_file
from physopt.experiments.h06_dev_groups import development_group_counts
from physopt.experiments.h06_rebuild import configuration
from physopt.experiments.h06_rebuild_scores import (
    ARMS,
    INHERITED_SCORES,
    TREATMENTS,
    joint,
    read_scores,
)


def test_manifest_matches_the_formal_job():
    doc = yaml.safe_load(Path(__file__).with_name("arms.yaml").read_text())
    (arm,) = doc["arms"]
    assert arm["seeds"] == [0] and arm["split"] == "dev"
    assert arm["config"] == configuration("formal")
    assert doc["limits"]["pbs_seconds"] == arm["config"]["max_wall_seconds"]


def test_joint_control_reproduces_full_inherited_pair():
    path = Path("/home/yu/workspace/llm-opt/research/artifacts/ATT-0456-1/output/raw/scores.jsonl")
    assert sha256_file(path) == INHERITED_SCORES["formal"]
    counts = development_group_counts(configuration("formal")["dev_rows"])
    inherited = read_scores(path, ARMS, (1525, 1557, 1781), counts)
    replicas = {
        (step, f"{arm}-{kind}", domain): row
        for (step, arm, domain), row in inherited.items()
        for kind in TREATMENTS
    }
    report = joint(inherited, replicas, counts, (1557, 1781), 1525)
    assert report["inherited_reproduced"]
    for kind in TREATMENTS:
        late = report["steps"]["256"]["q08"][kind]
        assert late["I"]["point"] == pytest.approx(0.03211167118076812, abs=1e-12, rel=0)
        assert late["I"]["interval"] == pytest.approx(
            [0.028894226386142387, 0.03624815351684026], abs=1e-12, rel=0
        )
        assert late["G_over_I"]["interval"] == [1.0, 1.0]

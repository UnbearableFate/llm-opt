"""Every configuration E-2 runs expands and validates (with the step overrides it is run with), and the
manifest names exactly the arms, cases and run order of the code."""

from pathlib import Path

import pytest
import yaml

from physopt.experiments import e2_m2 as E

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "src/physopt/configs/e2/arms.yaml"


def _all_runs():
    for name in E.OPTIMIZERS:
        for dev in ("cpu", "cuda"):
            cfg, sets = E._sa_case(dev, name)
            yield f"stock_adapter/{dev}/{name}", cfg, E.steps_sets(cfg, sets, E.SA_STEPS)
    for k, (cfg, sets) in E.GROUP_CASES.items():
        yield f"grouping/{k}", cfg, sets
    for k, (cfg, sets, _tol) in E.OWNER_CASES.items():
        yield f"owner/{k}", cfg, E.steps_sets(cfg, sets, E.OWNER_STEPS)
    for k, (cfg, sets) in E.OWNER_RESUME_CASES.items():
        yield f"owner_resume/{k}", cfg, E.steps_sets(cfg, sets, E.OWNER_STEPS)
    for k, (cfg, sets, variants) in E.ROUTE_CASES.items():
        for ranks, mb in variants:
            s = [*sets, f"runtime.microbatch_size={mb}", "protocol.checkpoint_every=1"]
            yield f"routing/{k}/w{ranks}_mb{mb}", cfg, E.steps_sets(cfg, s, E.ROUTE_STEPS)
    for k, (cfg, sets, _rule, _tight) in E.CLIP_CASES.items():
        yield f"clip/{k}", cfg, E.steps_sets(cfg, sets, E.CLIP_STEPS)
    cfg, sets, variants = E.EXPERT_CASE
    for ranks, mb in variants:
        s = [*sets, f"runtime.microbatch_size={mb}", "protocol.checkpoint_every=1"]
        yield f"expert_refresh/w{ranks}_mb{mb}", cfg, E.steps_sets(cfg, s, E.EXPERT_STEPS)
    for k, (cfg, sets) in E.L4_RESUME_ARMS.items():
        s = [*sets, f"protocol.checkpoint_every={E.RESUME_SPLIT}"]
        yield k, cfg, E.steps_sets(cfg, s, E.RESUME_STEPS)
        yield (
            f"{k}/default_kernels",
            cfg,
            E.steps_sets(cfg, [*s, "runtime.deterministic=false"], E.RESUME_STEPS),
        )
    for k, (cfg, sets) in E.L4_RUNS.items():
        yield f"l4_runs/{k}", cfg, E.steps_sets(cfg, sets, E.L4_STEPS)


RUNS = list(_all_runs())


@pytest.mark.parametrize(("label", "cfg", "sets"), RUNS, ids=[r[0] for r in RUNS])
def test_every_run_validates(label, cfg, sets):
    spec = E.load_spec(cfg, sets)  # raises RunSpecError on any problem
    assert spec.digest()
    if "steps" in " ".join(sets):
        tps = E.tokens_per_step(cfg, sets)
        assert spec.target_main_tokens == spec.protocol.steps * tps
        assert spec.resources.max_main_tokens == spec.target_main_tokens


def test_steps_sets_set_horizon_and_budget():
    cfg = E.ready("cpu_dense_tiny32k_adamw_torch")
    spec = E.load_spec(cfg, E.steps_sets(cfg, [], 10))
    assert (spec.protocol.steps, spec.target_main_tokens) == (10, 10 * 128 * 8)


def test_shampoo_overrides_replace_the_matrix_config():
    cfg, sets = E._sa_case("cuda", "kl_shampoo_eo_stock")
    spec = E.load_spec(cfg, sets)
    assert spec.optimizer.name == "kl_shampoo_eo_stock"
    assert set(spec.optimizer.matrix) == {
        "lr",
        "momentum",
        "shampoo_beta",
        "eps",
        "weight_decay",
        "p_root_inv",
        "scale_mode",
    }
    assert spec.model.name == "dense_42m"


def test_l4_runs_cover_the_planned_grid():
    grid = {
        (m, o)
        for m in ("dense42m", "dense110m", "m67_hash", "m67_top2")
        for o in ("adamw_torch", "muon_eo_stock", "soap_eo_stock")
    }
    for m, o in grid:
        assert f"{m}_{o}" in E.L4_RUNS
    assert {"ref_kaggle_t4_adamw", "ref_kaggle_t4_muon_eo_stock"} <= set(E.L4_RUNS)


def test_manifest_matches_the_code():
    man = yaml.safe_load(MANIFEST.read_text())
    assert man["experiment"] == "E-0009" and man["hypothesis"] == "H-0001"
    assert man["run_order"] == E.RUN_ORDER
    assert [a["name"] for a in man["arms"]] == E.RUN_ORDER
    by = {a["name"]: a for a in man["arms"]}
    assert sorted(by["stock_adapter_cpu"]["config"]["optimizers"]) == sorted(E.OPTIMIZERS)
    assert sorted(by["grouping"]["config"]["cases"]) == sorted(E.GROUP_CASES)
    assert sorted(by["owner_w2"]["config"]["cases"]) == sorted(E.OWNER_CASES)
    assert sorted(by["owner_resume_w2"]["config"]["cases"]) == sorted(E.OWNER_RESUME_CASES)
    assert sorted(by["routing_counts"]["config"]["cases"]) == sorted(E.ROUTE_CASES)
    assert sorted(by["clipping"]["config"]["cases"]) == sorted(E.CLIP_CASES)
    assert by["clipping"]["config"]["tight_unit"] == {k: v[3] for k, v in E.CLIP_CASES.items()}
    assert by["routing_counts"]["config"]["variants"] == {
        k: [f"w{r}_mb{m}" for r, m in v[2]] for k, v in E.ROUTE_CASES.items()
    }
    for arm, (cfg, _) in E.L4_RESUME_ARMS.items():
        c = by[arm]["config"]
        assert c["file"] == cfg and (c["steps"], c["split"]) == (E.RESUME_STEPS, E.RESUME_SPLIT)
        assert c["checkpoint_every"] == E.RESUME_SPLIT
        assert c["inprocess"] == {"steps": E.RESUME_STEPS, "split": E.RESUME_SPLIT}
    assert sorted(by["l4_runs"]["config"]["runs"]) == sorted(E.L4_RUNS)
    ex = by["expert_refresh_cpu"]["config"]
    assert ex["file"] == E.EXPERT_CASE[0] and not E.EXPERT_CASE[1]
    assert (ex["steps"], ex["checkpoint_every"]) == (E.EXPERT_STEPS, 1)
    assert ex["variants"] == [f"w{r}_mb{m}" for r, m in E.EXPERT_CASE[2]]
    crit = set(man["criteria"]) - {"pass"}
    assert crit == {
        "C0_one_clean_commit",
        "C1_contract_tests",
        "C2_stock_equals_adapter",
        "C3_unique_grouping",
        "C4_recipes_apart",
        "C5_owner_w2_equals_w1",
        "C6_owner_resume_w2",
        "C7_routing_counts",
        "C8_clipping_rules",
        "C9_l4_resume",
        "C10_l4_runs",
        "C11_expert_refresh_rule",
    }

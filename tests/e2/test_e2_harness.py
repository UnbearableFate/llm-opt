"""The E-2 harnesses on CPU, shortened: they measure what they claim (with negative controls), and the
subprocess arms produce results their criteria accept."""

from pathlib import Path

import pytest
import torch

from physopt.experiments import e2_m2 as E


@pytest.fixture(autouse=True)
def _private_ledger(tmp_path, monkeypatch):
    # runs started by the harness must not write into the real RunLedger
    monkeypatch.setenv("PHYSOPT_LEDGER", str(tmp_path / "ledger.jsonl"))


@pytest.mark.parametrize("name", ["adamw_torch", "muon_eo_stock", "kl_soap_v3_eo_stock"])
def test_stock_vs_adapter_is_bitwise_on_cpu(name):
    cfg, sets = E._sa_case("cpu", name)
    r = E.stock_vs_adapter(cfg, sets, 3)
    assert r["initial_weights_equal"]
    for s in r["per_step"]:
        assert s["accepted"]
        assert s["adapter_vs_stock"]["bitwise"], s
        assert s["stock_vs_floor"]["bitwise"], s
        assert s["adapter_vs_stock"]["n"] > r["n_params"]  # optimizer state compared too


def test_stock_vs_adapter_detects_a_wrong_stock_lr(monkeypatch):
    """Negative control: a stock side whose matrix LR is off by 1e-6 (relative) is reported as different."""
    real = E.stock_optimizers

    def off(spec, adapter):
        out = real(spec, adapter)
        return [(o, s * (1 + 1e-6) if i == 0 else s) for i, (o, s) in enumerate(out)]

    monkeypatch.setattr(E, "stock_optimizers", off)
    cfg, sets = E._sa_case("cpu", "muon_eo_stock")
    r = E.stock_vs_adapter(cfg, sets, 3)
    assert not all(s["adapter_vs_stock"]["bitwise"] for s in r["per_step"])
    assert all(
        s["stock_vs_floor"]["bitwise"] for s in r["per_step"]
    )  # both stock copies share the error


@pytest.mark.parametrize(
    "case",
    [
        "dense_42m/muon_eo_stock",
        "m67_hash/soap_eo_stock",
        "ref_kaggle_t4/adamw",
        "ref_kaggle_t4/muon_eo_stock:muon_experts",
    ],
)
def test_grouping_is_unique_and_matches_the_independent_rule(case):
    cfg, sets = E.GROUP_CASES[case]
    r = E.grouping_check(cfg, sets)
    assert E._grouping_ok(r), r


def test_grouping_rule_disagrees_with_a_different_partition():
    """Negative control: the reference expectation follows the partition; a composite built for
    muon_except_router does not match the expectation of muon_experts."""
    cfg, _ = E.GROUP_CASES["ref_kaggle_t4/muon_eo_stock:muon_except_router"]
    spec = E.load_spec(cfg, [])
    other = E.load_spec(cfg, ["reference.partition=muon_experts"])
    from physopt.experiments import assemble

    adapter = assemble.build_adapter(spec, seed=0, device="cpu")
    assert E.expected_matrix_names(spec, adapter) != E.expected_matrix_names(other, adapter)


def test_hidden_matrix_rule_excludes_routers_tables_and_norms():
    cfg, _ = E.GROUP_CASES["m67_hash/muon_eo_stock"]
    spec = E.load_spec(cfg, [])
    from physopt.experiments import assemble

    adapter = assemble.build_adapter(spec, seed=0, device="cpu")
    names = E.expected_matrix_names(spec, adapter)
    assert names and not [n for n in names if "router" in n or "embed" in n or "norm" in n]
    assert any(".experts." in n for n in names)


@pytest.mark.parametrize("case", ["common_hash_muon_eo_stock", "reference_muon_matrix_unit_tight"])
def test_clip_check_on_short_runs(case, monkeypatch):
    monkeypatch.setattr(E, "CLIP_STEPS", 4)
    cfg, sets, rule = E.CLIP_CASES[case]
    r = E.clip_check(cfg, sets, rule, 4)
    ok = E._clip_ok(r)
    assert ok["formula_every_step"] and ok["all_params_covered"] and ok["all_steps_accepted"], (
        ok,
        r["per_step"][:2],
    )
    if rule != "global":
        assert ok["hook_units_match"] and ok["coefficients_differ_between_units"]


def test_clip_check_detects_a_wrong_threshold(monkeypatch):
    """Negative control: if the hook clipped the matrix unit at another threshold than the one stated,
    the post-clip gradients disagree with the expectation."""
    from physopt.models import reference_moe

    real_init = reference_moe.ReferenceClipHook.__init__

    def tampered(self, adapter, units):
        units = [
            reference_moe.ClipUnit(u.name, u.params, u.clip_norm * 0.5) if u.name == "matrix" else u
            for u in units
        ]
        real_init(self, adapter, units)

    monkeypatch.setattr(reference_moe.ReferenceClipHook, "__init__", tampered)
    cfg, sets, rule = E.CLIP_CASES["reference_muon_matrix_unit_tight"]
    r = E.clip_check(cfg, sets, rule, 2)
    ok = E._clip_ok({**r, "per_step": r["per_step"]})
    assert not ok["formula_every_step"] or not ok["hook_units_match"]


def test_recipe_probes():
    com = E.recipe_probe(E.ready("cpu_moe_tiny32k_hash_adamw_torch"))
    ref = E.recipe_probe(E.ready("cpu_ref_tiny_adamw"))
    assert com["ok"] and ref["ok"], (com, ref)
    assert com["vendor_modules"] == []
    assert "tfg" in ref["vendor_modules"]
    assert com["identity"]["recipe"] == "common_hypotheses"
    assert ref["identity"]["recipe"] == "reference_reproduction"
    assert E.vendor_head() == E.VENDOR_COMMIT


def test_soap_refresh_counts_follow_the_steps(tmp_path):
    cfg = E.ready("cpu_dense_tiny32k_soap_eo_stock")
    log = tmp_path / "log.txt"
    d = E.train(cfg, 1, tmp_path / "runs", log, E.steps_sets(cfg, [], 3))
    counts = E.soap_refresh_counts(E.e1.final_checkpoint(d))
    assert counts and set(counts.values()) == {3}
    assert all(".mlp." in n or ".self_attn." in n for n in counts)


def _small(monkeypatch, **consts):
    for k, v in consts.items():
        monkeypatch.setattr(E, k, v)


def test_owner_arm_end_to_end(tmp_path, monkeypatch):
    _small(
        monkeypatch,
        OWNER_STEPS=3,
        OWNER_CASES={
            "dense_shampoo_eo_stock_fp64": E.OWNER_CASES["dense_shampoo_eo_stock_fp64"],
            "moe_hash_adamw_torch_fp64": E.OWNER_CASES["moe_hash_adamw_torch_fp64"],
        },
    )
    res = E.run_arm("owner_w2", tmp_path / "out", tmp_path / "runs")
    for k, c in res["cases"].items():
        assert E._owner_ok(c), (k, c)
    assert res["cases"]["moe_hash_adamw_torch_fp64"]["exposure_max_abs"] == 0.0
    assert res["cases"]["dense_shampoo_eo_stock_fp64"]["owner_ranks"] == [0, 1]


def test_owner_resume_arm_end_to_end(tmp_path, monkeypatch):
    _small(
        monkeypatch,
        OWNER_STEPS=4,
        OWNER_SPLIT=2,
        OWNER_RESUME_CASES={
            "moe_hash_muon_eo_stock": E.OWNER_RESUME_CASES["moe_hash_muon_eo_stock"]
        },
    )
    res = E.run_arm("owner_resume_w2", tmp_path / "out", tmp_path / "runs")
    c = res["cases"]["moe_hash_muon_eo_stock"]
    assert E._owner_resume_ok(c), c


def test_routing_arm_end_to_end(tmp_path, monkeypatch):
    cfg, sets, _ = E.ROUTE_CASES["hash"]
    _small(monkeypatch, ROUTE_STEPS=3, ROUTE_CASES={"hash": (cfg, sets, [(1, 8), (2, 2)])})
    res = E.run_arm("routing_counts", tmp_path / "out", tmp_path / "runs")
    c = res["cases"]["hash"]
    assert E._routing_ok(c), c


def test_result_files_are_written(tmp_path, monkeypatch):
    _small(
        monkeypatch,
        CLIP_STEPS=2,
        CLIP_CASES={"common_hash_adamw_torch": E.CLIP_CASES["common_hash_adamw_torch"]},
    )
    E.run_arm("clipping", tmp_path / "out", tmp_path / "runs")
    assert (tmp_path / "out" / "clipping" / "result.json").is_file()
    s = E.summarize(tmp_path / "out")
    assert s["criteria"]["pass"] is False  # most arms missing
    assert Path(tmp_path / "out" / "summary.md").is_file()


def test_assemble_matches_the_driver_initialisation():
    """The in-process assembly gives the same initial weights as a fresh build with the spec's seed."""
    from physopt.experiments import assemble

    cfg = E.ready("cpu_dense_tiny32k_muon_eo_stock")
    spec, _env, adapter, _asm = E.assemble_spec(cfg, [])
    other = assemble.build_adapter(spec, seed=spec.experiment.seed, device="cpu")
    assert all(torch.equal(a, b) for a, b in zip(adapter.params, other.params, strict=True))


@pytest.mark.parametrize(
    "name", ["cpu_dense_tiny32k_soap_eo_stock", "cpu_moe_tiny32k_hash_adamw_torch"]
)
def test_inprocess_resume_is_bitwise_on_cpu(name, tmp_path):
    r = E.inprocess_resume(E.ready(name), [], 2, tmp_path / "work")
    assert r["first_k_accepted"] and r["verification_ok"], r
    assert r["losses_equal"] and len(r["losses_restored"]) == 2, r
    assert r["compare"]["identical"] and r["module_private_state_equal"], r


def test_inprocess_resume_detects_a_lost_optimizer_state(tmp_path, monkeypatch):
    """Negative control: if the restore dropped the optimizer state, the in-process check sees it."""
    from physopt.runtime import checkpoint

    real = checkpoint.load_checkpoint

    def lossy(runner, path, *a, **kw):
        out = real(runner, path, *a, **kw)
        for p in runner.optimizer.parts:
            p.opt.state.clear()
        return out

    monkeypatch.setattr(checkpoint, "load_checkpoint", lossy)
    r = E.inprocess_resume(E.ready("cpu_dense_tiny32k_soap_eo_stock"), [], 2, tmp_path / "work")
    assert not r["compare"]["identical"]

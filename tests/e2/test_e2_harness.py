"""The E-2 harnesses on CPU, shortened: they measure what they claim (with negative controls), and the
subprocess arms produce results their criteria accept."""

import json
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


def test_stock_classes_are_the_upstream_classes_and_a_wrong_mapping_fails():
    """The stock side takes the adapter's EO_CLASSES (only eo_adapter.py imports EO) but checks each class
    against the upstream module that defines it: a mapping to another EO class, or a subclass, is refused."""
    from physopt.optim import eo_adapter

    got = E._stock_classes()
    assert set(got) == set(E.STOCK_PROVENANCE)
    for name, cls in got.items():
        assert E.stock_provenance(cls)["class"] == ".".join(E.STOCK_PROVENANCE[name])
        assert "emerging_optimizers" in str(E.stock_provenance(cls)["file"])
    swapped = {**eo_adapter.EO_CLASSES, "soap_eo_stock": eo_adapter.EO_CLASSES["shampoo_eo_stock"]}
    with pytest.raises(RuntimeError, match="soap_eo_stock"):
        E._stock_classes(swapped)
    sub = type("SOAP", (eo_adapter.EO_CLASSES["soap_eo_stock"],), {})
    sub.__module__ = "emerging_optimizers.legacy_soap.soap"  # a look-alike subclass
    with pytest.raises(RuntimeError, match="soap_eo_stock"):
        E._stock_classes({**eo_adapter.EO_CLASSES, "soap_eo_stock": sub})


def test_stock_vs_adapter_records_the_stock_class():
    cfg, sets = E._sa_case("cpu", "kl_soap_v3_eo_stock")
    r = E.stock_vs_adapter(cfg, sets, 1)
    assert r["stock_classes"] == ["emerging_optimizers.shampoo.soap_v3.KlSoapV3"]
    assert E._sa_ok({**r, "per_step": r["per_step"] * E.SA_STEPS}, "cpu")["stock_class_upstream"]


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
    cfg, sets, rule, tight = E.CLIP_CASES[case]
    r = E.clip_check(cfg, sets, rule, 4)
    ok = E._clip_ok({**r, "tight_unit": tight})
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
    cfg, sets, rule, tight = E.CLIP_CASES["reference_muon_matrix_unit_tight"]
    r = E.clip_check(cfg, sets, rule, 2)
    ok = E._clip_ok({**r, "tight_unit": tight})
    assert not ok["formula_every_step"] or not ok["hook_units_match"]


def test_recipe_probes():
    com = E.recipe_probe(E.ready("cpu_moe_tiny32k_hash_adamw_torch"))
    com2 = E.recipe_probe(E.ready("cpu_moe_tiny32k_top2_adamw_torch"))
    ref = E.recipe_probe(E.ready("cpu_ref_tiny_adamw"))
    rc = {
        "common": com,
        "common_top2": com2,
        "reference": ref,
        "repo": str(E.REPO.resolve()),
        "vendor_dir": str(E.VENDOR_DIR.resolve()),
        "vendor_head": E.vendor_head(),
        "vendor_clean": E.vendor_clean(),
    }
    ok = E._recipes_ok(rc)
    assert all(ok.values()), (ok, com, ref)
    assert com["tfg_modules"] == {} and com["vendor_files"] == []
    assert "tfg" in ref["tfg_modules"]


def test_recipe_probe_detects_a_shadowed_tfg(tmp_path, monkeypatch):
    """Negative control (RV-0026 F4): a copy of tfg earlier on PYTHONPATH is reported as loaded from outside the
    vendor checkout, and C4 fails, although the vendor HEAD is at the pin."""
    import shutil

    src = next(E.VENDOR_DIR.glob("**/tfg/__init__.py")).parent
    shutil.copytree(src, tmp_path / "shadow" / "tfg")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "shadow"))
    ref = E.recipe_probe(E.ready("cpu_ref_tiny_adamw"))
    assert ref["ok"], ref
    outside = [
        f for f in ref["tfg_modules"].values() if not f.startswith(str(E.VENDOR_DIR.resolve()))
    ]
    if not outside:
        pytest.skip("the vendor path precedes PYTHONPATH here: nothing was shadowed")
    rc = {
        "common": {
            "ok": True,
            "identity": {"recipe": "common_hypotheses"},
            "vendor_root": ref["vendor_root"],
            "physopt_file": ref["physopt_file"],
            "vendor_head": E.VENDOR_COMMIT,
            "vendor_clean": True,
            "tfg_modules": {},
            "vendor_files": [],
        },
        "reference": ref,
        "repo": str(E.REPO.resolve()),
        "vendor_dir": str(E.VENDOR_DIR.resolve()),
        "vendor_head": E.vendor_head(),
        "vendor_clean": True,
    }
    rc["common_top2"] = rc["common"]
    assert not E._recipes_ok(rc)["reference_loads_tfg_from_vendor"]


def test_soap_refresh_counts_follow_the_steps(tmp_path):
    cfg = E.ready("cpu_dense_tiny32k_soap_eo_stock")
    log = tmp_path / "log.txt"
    d = E.train(cfg, 1, tmp_path / "runs", log, E.steps_sets(cfg, [], 3))
    counts = E.soap_refresh_counts(E.e1.final_checkpoint(d))
    expected = E.expected_soap_matrices(E.load_spec(cfg, []))
    assert E.soap_counts_ok(counts, expected, 3)
    assert not E.soap_counts_ok({expected[0]: 3}, expected, 3)  # one surviving matrix is not enough
    assert not E.soap_counts_ok({}, [], 3)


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
    variants = [(1, 8), (2, 2)]
    _small(monkeypatch, ROUTE_STEPS=3, ROUTE_CASES={"hash": (cfg, sets, variants)})
    res = E.run_arm("routing_counts", tmp_path / "out", tmp_path / "runs")
    c = res["cases"]["hash"]
    assert E._routing_ok(c, variants), c
    assert not E._routing_ok(c, [*variants, (1, 2)])  # a variant of the case without results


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
    r = E.inprocess_resume(E.ready(name), [], 4, 2, tmp_path / "work")
    assert r["first_accepted"] and r["verification_ok"], r
    assert r["losses_equal"] and len(r["losses_restored"]) == 2, r
    assert r["compare"]["identical"] and r["module_private_state_equal"], r
    assert (r["steps"], r["split"]) == (4, 2)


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
    r = E.inprocess_resume(E.ready("cpu_dense_tiny32k_soap_eo_stock"), [], 4, 2, tmp_path / "work")
    assert not r["compare"]["identical"]


def _short_run(tmp_path, cfg, steps=3, sets=()):
    tmp_path.mkdir(parents=True, exist_ok=True)
    d = E.train(
        cfg, 1, tmp_path / "runs", tmp_path / "log.txt", E.steps_sets(cfg, list(sets), steps)
    )
    return d, E.e1.final_checkpoint(d)


def test_reload_state_holds_the_full_state_and_detects_a_loss(tmp_path, monkeypatch):
    cfg = E.ready("cpu_moe_tiny32k_top2_soap_eo_stock")
    s = E.steps_sets(cfg, [], 3)
    _, ck = _short_run(tmp_path, cfg)
    r = E.reload_state(cfg, s, ck, tmp_path / "reload")
    assert r["verification_ok"] and r["compare"]["identical"] and r["module_private_state_equal"], r

    from physopt.runtime import checkpoint

    real = checkpoint.load_checkpoint

    def lossy(runner, path, *a, **kw):  # a restore that forgets one optimizer part's state
        out = real(runner, path, *a, **kw)
        runner.optimizer.parts[-1].opt.state.clear()
        return out

    monkeypatch.setattr(checkpoint, "load_checkpoint", lossy)
    bad = E.reload_state(cfg, s, ck, tmp_path / "reload2")
    assert not bad["compare"]["identical"]


def test_resume_structure_sees_a_removed_private_entry(tmp_path):
    """Negative control (RV-0026 F1): one SOAP Q_L entry removed from a copy of the manifest, every replicated
    tensor unchanged: the private layout differs, and C9 fails through that item."""
    import shutil

    cfg = E.ready("cpu_dense_tiny32k_soap_eo_stock")
    _, ck = _short_run(tmp_path, cfg)
    assert E.resume_structure(ck, ck)["private"]["0"]["layout_equal"]
    copy = tmp_path / "copy"
    shutil.copytree(ck, copy)
    m = json.loads((copy / "manifest.json").read_text())
    tensors = m["rank_state"]["0"]["optimizer"]["tensors"]
    tensors.pop(next(k for k in tensors if k.endswith("/Q_L")))
    (copy / "manifest.json").write_text(json.dumps(m))
    rs = E.resume_structure(ck, copy)
    assert rs["replicated_layout_equal"]
    assert not rs["private"]["0"]["layout_equal"]


def test_resume_structure_reports_private_values(tmp_path):
    cfg = E.ready("cpu_dense_tiny32k_soap_eo_stock")
    _, a = _short_run(tmp_path / "a", cfg, steps=2)
    _, b = _short_run(tmp_path / "b", cfg, steps=3)
    rs = E.resume_structure(a, b)
    e = rs["private"]["0"]
    assert e["layout_equal"] and not e["scalars_equal"]  # step counters 2 vs 3
    assert e["max_abs"] > 0 and e["finite"]


def _metrics(tmp_path, rows):
    d = tmp_path / "run"
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return d


def _row(step, n, k, layers, n_check=None, sums=None):
    want = float(k * (n if n_check is None else n_check))
    return {
        "step": step,
        "accepted": True,
        "n_tokens": n,
        "routing_check": {
            "ok": True,
            "k": k,
            "n_tokens": n if n_check is None else n_check,
            "k_times_n": want,
            "layer_sums": [want] * layers if sums is None else sums,
        },
    }


def test_routing_rows_are_bound_to_the_case(tmp_path):
    """RV-0026 F6: a self-consistent row with the wrong k, N or layer count fails; fractions are not truncated."""
    e = {"k": 2, "layers": 4, "experts": 8}
    good = _metrics(tmp_path / "g", [_row(1, 1024, 2, 4), _row(2, 1000, 2, 4)])
    assert E.routing_rows_ok(good, 1, 2, e)["all_ok"]
    for label, row in {
        "self-validating k=1, N=1": _row(1, 1024, 1, 1, n_check=1, sums=[1.0]),
        "check N not the row's N": _row(1, 1024, 2, 4, n_check=512),
        "a layer missing": _row(1, 1024, 2, 3),
        "fractional sum": _row(1, 1024, 2, 4, sums=[2048.5, 2048.0, 2048.0, 2048.0]),
    }.items():
        bad = _metrics(tmp_path / label.replace(" ", "_"), [row])
        assert not E.routing_rows_ok(bad, 1, 1, e)["all_ok"], label
    assert not E.routing_rows_ok(good, 1, 3, e)["steps_complete"]


def test_compare_tensors_rejects_nonfinite_and_signed_zero():
    """RV-0026 F8: NaN against a finite value is a non-finite difference, never max abs 0; +0.0 vs -0.0 is not
    bitwise."""
    acc = {
        "n": 0,
        "max_abs": 0.0,
        "mismatch": [],
        "structure_ok": True,
        "differing": {},
        "nonfinite": [],
    }
    E._compare_tensors(
        {"a": torch.tensor([1.0, float("nan")]), "z": torch.tensor([0.0]), "same": torch.ones(3)},
        {"a": torch.tensor([1.0, 2.0]), "z": torch.tensor([-0.0]), "same": torch.ones(3)},
        acc,
    )
    assert acc["nonfinite"] == ["a"]
    assert acc["differing"]["a"] == float("inf")
    assert "z" in acc["differing"] and "same" not in acc["differing"]


def test_clip_unit_errors_never_skip_a_nan():
    """RV-0026 F13: a NaN post-clip gradient makes the unit non-finite with an infinite error."""
    pre = [torch.ones(3), torch.ones(2)]
    good = E.clip_unit_errors(pre, [torch.ones(3) * 0.5, torch.ones(2) * 0.5], [0, 1], 0.5)
    assert good["finite"] and good["post_rel_err"] == 0.0
    bad = E.clip_unit_errors(
        pre, [torch.ones(3) * 0.5, torch.tensor([0.5, float("nan")])], [0, 1], 0.5
    )
    assert not bad["finite"] and bad["post_rel_err"] == float("inf")
    gone = E.clip_unit_errors(pre, [torch.ones(3) * 0.5, None], [0, 1], 0.5)
    assert not gone["finite"]


def test_gpu_sampler_distinguishes_failure_from_an_empty_gpu(monkeypatch):
    import os
    import subprocess

    class R:
        def __init__(self, rc, out):
            self.returncode, self.stdout = rc, out

    def run_with(rc, out):
        monkeypatch.setattr(subprocess, "run", lambda *a, **k: R(rc, out))
        g = E.GpuSampler(interval=0.01)
        g.sample()
        return g.stop("test")

    assert run_with(0, "")["contended"] is False
    assert run_with(9, "")["contended"] is None  # a failed query is unknown, not free
    assert run_with(0, f"{os.getpid()}, python, 100\n")["contended"] is False  # our own process
    assert run_with(0, "1, other, 100\n")["contended"] is True  # pid 1 is not ours


def test_l4_resume_arm_end_to_end_on_cpu(tmp_path, monkeypatch):
    """The L4 resume arm, shortened and on CPU configs (evidence packs expect a GPU run and are left out): every
    other C9 item holds, including the cold reload and the in-process resume at the arm's split."""
    _small(
        monkeypatch,
        RESUME_STEPS=4,
        RESUME_SPLIT=2,
        TIMING_SKIP=0,
        L4_RESUME_ARMS={
            "l4_resume_dense_soap_det": (
                E.ready("cpu_dense_tiny32k_soap_eo_stock"),
                ["runtime.deterministic=true"],
            ),
            "l4_resume_m67_hash_muon_det": (
                E.ready("cpu_moe_tiny32k_hash_muon_eo_stock"),
                ["runtime.deterministic=true"],
            ),
        },
    )
    for arm in E.L4_RESUME_ARMS:
        r = E.run_arm(arm, tmp_path / "out", tmp_path / "runs")
        ok = E._l4_resume_ok(r)
        ok.pop("evidence_packs")
        assert all(ok.values()), (arm, {k: v for k, v in ok.items() if not v})
        assert r["gpu"]["window"]


def test_l4_runs_arm_end_to_end_on_cpu(tmp_path, monkeypatch):
    _small(
        monkeypatch,
        L4_STEPS=3,
        TIMING_SKIP=0,
        L4_RUNS={"m67_top2_soap_eo_stock": (E.ready("cpu_moe_tiny32k_top2_soap_eo_stock"), [])},
    )
    res = E.run_arm("l4_runs", tmp_path / "out", tmp_path / "runs")
    r = res["runs"]["m67_top2_soap_eo_stock"]
    ok = E._l4_run_ok(r)
    assert ok["count_check_every_step"] and ok["soap_refresh_events"], (ok, r["routing_rows"])
    assert "contended" in r["gpu"]


def test_expert_refresh_arm_end_to_end_on_cpu_and_its_negative_control(tmp_path, monkeypatch):
    """The arm as run (20 steps, 1 process and 2 ranks): idle experts occur on the tiny learned top-2 model, each
    expert projection's SOAP counter follows its expert's tokens step by step, and C11 accepts the result.
    Negative control: counters that advance on every step regardless of tokens are caught step by step."""
    res = E.run_arm("expert_refresh_cpu", tmp_path / "out", tmp_path / "runs")
    ok = E._expert_refresh_ok(res)
    assert all(ok.values()), ok
    w1 = res["variants"]["w1_mb2"]
    assert w1["per_step"]["idle_expert_steps"] > 0 and w1["per_step"]["n_mismatches"] == 0

    real = E.soap_refresh_counts

    def always(
        ck, problems=None
    ):  # a counter that ignores routing: every matrix advanced at every step
        step = int(Path(ck).name.split("-")[1])
        return {k: step for k in real(ck, problems)}

    monkeypatch.setattr(E, "soap_refresh_counts", always)
    bad = E.expert_refresh_steps(
        Path(w1["run"]), E.EXPERT_STEPS, res["moe_layers"], res["routing_expect"]["experts"]
    )
    assert bad["n_mismatches"] == 3 * w1["per_step"]["idle_expert_steps"], bad["n_mismatches"]
    assert all(m["got"] == 1 and m["want"] == 0 for m in bad["mismatches"])


def test_contract_collection_ignores_pytest_addopts(tmp_path, monkeypatch):
    """RV-0028 F1: PYTEST_ADDOPTS='-k ...' deselects almost the whole selection in an inherited environment; the
    arm's collection (and run) drop every PYTEST_* variable, so the full design-commit count is collected with
    both rev-1 regressions."""
    import os
    import subprocess
    import sys

    monkeypatch.setenv("PYTEST_ADDOPTS", "-k test_registered_names")
    inherited = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"]
        + E.CONTRACT_TESTS,
        check=False,
        cwd=E.REPO,
        capture_output=True,
        text=True,
        env=dict(os.environ),
    )
    partial = [x for x in inherited.stdout.splitlines() if "::" in x and not x.startswith(" ")]
    assert 0 < len(partial) < E.CONTRACT_TEST_COUNT  # the control: the variable does deselect
    assert "PYTEST_ADDOPTS" not in E.pytest_env()
    nodes = E.collect_contract_tests(tmp_path / "log.txt")
    assert len(nodes) == E.CONTRACT_TEST_COUNT, len(nodes)
    assert all(t in nodes for t in E.REQUIRED_CONTRACT_TESTS)


def _fake_checkpoint(monkeypatch, ranks):
    """physopt.runtime.checkpoint readers replaced by rank states given as {rank: (Q_L names, scalars)}."""
    import torch

    from physopt.runtime import checkpoint

    monkeypatch.setattr(
        checkpoint, "read_manifest", lambda ck: {"rank_state": {str(r): {} for r in ranks}}
    )

    def load(ck, r):
        names, scalars = ranks[r]
        return {
            "optimizer": {
                "tensors": {f"opt/{n}/Q_L": torch.zeros(1) for n in names},
                "scalars": scalars,
            }
        }

    monkeypatch.setattr(checkpoint, "load_rank_state", load)


def test_soap_refresh_counts_is_strict(monkeypatch):
    """RV-0028 F6: a non-integral counter is never truncated, a matrix with SOAP state on two ranks is never
    overwritten, a missing counter is not skipped silently; each is a recorded problem (or raises)."""
    import torch

    ok = {0: (["a"], {"a": {"step": 10}}), 1: (["b"], {"b": {"step": torch.tensor(10.0)}})}
    _fake_checkpoint(monkeypatch, ok)
    probs: list[str] = []
    assert E.soap_refresh_counts(Path("step-000010"), probs) == {"a": 10, "b": 10} and probs == []
    for ranks, needle in (
        ({0: (["a"], {"a": {"step": 10.5}})}, "integral"),
        ({0: (["a"], {"a": {"step": True}})}, "integral"),
        ({0: (["a"], {})}, "integral"),
        ({0: (["a"], {"a": {"step": 10}}), 1: (["a"], {"a": {"step": 0}})}, "ranks 0 and 1"),
    ):
        _fake_checkpoint(monkeypatch, ranks)
        probs = []
        E.soap_refresh_counts(Path("step-000010"), probs)
        assert len(probs) == 1 and needle in probs[0], probs
        with pytest.raises(RuntimeError, match=needle):
            E.soap_refresh_counts(Path("step-000010"))


def test_expert_activity_counts_idle_experts_and_requires_every_step(tmp_path):
    expect = {"k": 2, "layers": 2, "experts": 8}

    def write(rows):
        d = tmp_path / f"r{len(list(tmp_path.iterdir()))}"
        d.mkdir()
        (d / "events.jsonl").write_text(
            "\n".join(json.dumps(r) for r in [{"event": "recipe_identity", "step": 0}, *rows])
            + "\n"
        )
        return d

    def row(step, a1, a3):
        return {
            "event": "moe_routing",
            "step": step,
            "metrics": {"moe/L1/experts_active": a1, "moe/L3/experts_active": a3, "moe/L1/x": 1.0},
        }

    a = E.expert_activity(
        write([row(1, 8.0, 8.0), row(2, 6.0, 8.0), row(3, 8.0, 7.0)]), 1, 3, expect
    )
    assert a["complete"] and a["idle_expert_steps"] == {"L1": 2, "L3": 1}
    assert a["steps_with_idle_expert"] == {"L1": [2], "L3": [3]}
    assert not E.expert_activity(write([row(1, 8.0, 8.0), row(3, 8.0, 8.0)]), 1, 3, expect)[
        "complete"
    ]
    one_layer = {"event": "moe_routing", "step": 2, "metrics": {"moe/L1/experts_active": 8.0}}
    assert not E.expert_activity(write([row(1, 8.0, 8.0), one_layer]), 1, 2, expect)["complete"]
    assert not E.expert_activity(write([row(1, 7.5, 8.0)]), 1, 1, expect)["complete"]
    assert not E.expert_activity(write([row(1, 9.0, 8.0)]), 1, 1, expect)["complete"]


def _two_saves(tmp_path, cfg, between):
    """A real Runner: 2 steps, save A; ``between(runner)``; save B."""
    from physopt.runtime.checkpoint import save_checkpoint

    _, _, _adapter, asm = E.assemble_spec(cfg, E.steps_sets(cfg, [], 4))
    for _ in range(2):
        asm.runner.train_step()
    save_checkpoint(asm.runner, tmp_path / "a")
    between(asm.runner)
    save_checkpoint(asm.runner, tmp_path / "b")
    return tmp_path / "a", tmp_path / "b"


def test_a_nan_from_the_last_update_is_caught(tmp_path):
    """Negative control (RV-0026 F14): one model.norm.weight entry set to NaN between two genuine saves. The
    finiteness check reads every tensor back and fails; the model rel-L2 is infinite, not 0."""
    from physopt.experiments.compare import compare_states

    def poison(runner):
        with torch.no_grad():
            runner.adapter.parameter("model.norm.weight")[0] = float("nan")

    a, b = _two_saves(tmp_path, E.ready("cpu_moe_tiny32k_hash_adamw_torch"), poison)
    assert E.checkpoint_finite(a)["finite"]
    fb = E.checkpoint_finite(b)
    assert not fb["finite"] and "model/model.norm.weight" in fb["nonfinite"]
    assert E._model_rel_l2(compare_states(a, b)["items"]) == float("inf")
    # the same NaN on both sides is bitwise equal for compare_states; the finiteness check still fails
    assert compare_states(b, b)["identical"]


def test_resume_structure_sees_cleared_module_counters(tmp_path):
    """Negative control (RV-0026 F15): clearing RoutingStatsModule.last_check between two saves leaves every
    tensor identical; the rank-private module counters differ."""

    def clear(runner):
        mod = next(m for m in runner.modules if getattr(m, "name", "") == "moe_routing")
        mod.last_check = None

    a, b = _two_saves(tmp_path, E.ready("cpu_moe_tiny32k_hash_adamw_torch"), clear)
    rs = E.resume_structure(a, b)
    e = rs["private"]["0"]
    assert rs["replicated_layout_equal"] and e["layout_equal"]
    assert not e["module_counters_equal"] and not e["module_state_equal"]


def test_recipe_probe_detects_a_copied_checkout_on_pythonpath(tmp_path, monkeypatch):
    """Negative control (RV-0027 F1): physopt and tfg imported from a copy without Git metadata (PYTHONPATH). The
    probes agree with each other on the copy's vendor root, but it is not the root the arm checked, physopt does not
    come from the repository, and the probe's own Git check at that root fails: C4 fails."""
    import shutil

    copy = tmp_path / "copy"
    shutil.copytree(E.REPO / "src" / "physopt", copy / "src" / "physopt")
    tfg_src = next(E.VENDOR_DIR.glob("code/tfg/__init__.py")).parent
    shutil.copytree(tfg_src, copy / "vendor" / "muon-moe-routing" / "code" / "tfg")
    monkeypatch.setenv("PYTHONPATH", str(copy / "src"))
    probes = {
        "common": E.recipe_probe(E.ready("cpu_moe_tiny32k_hash_adamw_torch")),
        "common_top2": E.recipe_probe(E.ready("cpu_moe_tiny32k_top2_adamw_torch")),
        "reference": E.recipe_probe(E.ready("cpu_ref_tiny_adamw")),
    }
    assert all(p["ok"] for p in probes.values()), probes
    root = probes["reference"]["vendor_root"]
    assert root.startswith(str(copy.resolve()))
    assert all(f.startswith(root) for f in probes["reference"]["tfg_modules"].values())
    rc = {
        **probes,
        "repo": str(E.REPO.resolve()),
        "vendor_dir": str(E.VENDOR_DIR.resolve()),
        "vendor_head": E.vendor_head(),
        "vendor_clean": E.vendor_clean(),
    }
    ok = E._recipes_ok(rc)
    assert not ok["reference_loads_tfg_from_vendor"] and not ok["vendor_at_pin"], ok


def test_module_state_same_sees_a_type_change(tmp_path):
    """Negative control (RV-0027 F3): last_check.ok True vs 1 between two genuine saves: Python == calls them
    equal, the exact comparison does not."""
    from physopt.runtime.checkpoint import load_rank_state

    def retype(runner):
        mod = next(m for m in runner.modules if getattr(m, "name", "") == "moe_routing")
        mod.last_check = {**mod.last_check, "ok": 1}

    a, b = _two_saves(tmp_path, E.ready("cpu_moe_tiny32k_hash_adamw_torch"), retype)
    assert load_rank_state(a, 0)["modules"] == load_rank_state(b, 0)["modules"]
    assert not E.module_state_same(a, b)
    assert not E.resume_structure(a, b)["private"]["0"]["module_counters_equal"]

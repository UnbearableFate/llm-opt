"""The E-2 criteria on synthetic results: a complete passing set passes, and each defect fails the
criterion it belongs to (and only makes ``pass`` false)."""

import copy

import pytest

from physopt.experiments import e2_m2 as E

SHA = {"sha": "a" * 40, "dirty": False}


def _ev(ok=True):
    return {"ok": ok}


def _sa_steps(bitwise=True, floor=0.0, adapter=0.0):
    return [
        {
            "step": i + 1,
            "accepted": True,
            "loss": 10.0,
            "adapter_vs_stock": {
                "bitwise": bitwise,
                "max_abs": adapter,
                "n": 60,
                "n_state_entries": 20,
                "mismatch": [],
                "structure_ok": True,
            },
            "stock_vs_floor": {
                "bitwise": floor == 0.0,
                "max_abs": floor,
                "n": 60,
                "structure_ok": True,
            },
        }
        for i in range(E.SA_STEPS)
    ]


def _sa_case():
    return {"initial_weights_equal": True, "n_params": 20, "per_step": _sa_steps()}


def _group_case(opt="muon_eo_stock"):
    return {
        "optimizer": opt,
        "duplicated": [],
        "missing": [],
        "extra": [],
        "numel_groups": 100,
        "numel_model": 100,
        "total_parameters": 100,
        "matrix_equals_expected": True,
        "decay_rule_violations": [],
        "n_matrix": 0 if opt in ("adamw", "adamw_torch") else 10,
    }


def _owner_case(name):
    return {
        "tolerance": 1e-10,
        "world_sizes": [1, 2],
        "shapes_dtypes_equal": True,
        "model_rel_l2_max": 1e-15,
        "loss_steps": [list(range(1, E.OWNER_STEPS + 1))] * 2,
        "loss_rel_diff_max": 1e-15,
        "owner_ranks": [0, 1],
        "private_state_on_rank": {"0": True, "1": True},
        "is_matrix_optimizer": "adamw_torch" not in name,
        "exposure_max_abs": 0.0 if "moe" in name else None,
        "evidence": [_ev(), _ev()],
    }


def _exact():
    return {
        k: True
        for k in (
            "same_tensor_keys",
            "dtypes_equal",
            "clock_equal",
            "optimizer_scalars_equal",
            "optimizer_hyper_equal",
            "schedule_equal",
            "rng_equal",
            "data_cursor_equal",
        )
    }


def _cmp(identical=True, max_abs=0.0):
    s = {
        "clock_equal": True,
        "optimizer_scalars_equal": True,
        "optimizer_hyper_equal": True,
        "schedule_equal": True,
    }
    return {
        "identical": identical,
        "only_in_a": [],
        "only_in_b": [],
        "dtype_all_equal": True,
        "scalars": s,
        "ranks": {"0": {"rng_equal": True, "data_cursor_equal": True}},
        "by_part": {"model": {"max_abs": max_abs}, "optimizer": {"max_abs": max_abs}},
    }


def _owner_resume_case():
    return {
        "compare": _cmp(),
        "exact": _exact(),
        "module_private_state_equal": True,
        "next_ids_equal": True,
        "next_ids_absolute_ok": True,
        "split_steps": E.OWNER_SPLIT,
        "cursor_steps": {
            "continuous": {"0": 10, "1": 10},
            "first": {"0": 5, "1": 5},
            "resumed": {"0": 10, "1": 10},
        },
        "evidence": [_ev(), _ev(), _ev()],
    }


def _routing_case(variants):
    return {
        "tables_equal_every_step": [True] * E.ROUTE_STEPS,
        "increments_equal_k_times_n": {v: True for v in variants},
        "routing_rows": {v: {"steps_complete": True, "all_ok": True} for v in variants},
        "evidence": {v: _ev() for v in variants},
    }


def _unit(norm, thr):
    coef = min(1.0, thr / (norm + 1e-6))
    return {
        "norm": norm,
        "norm_fp64": norm,
        "fp32_vs_fp64_rel": 1e-4,
        "coef": coef,
        "binds": coef < 1.0,
        "post_rel_err": 1e-7,
        "unchanged_when_not_binding": True if coef == 1.0 else None,
        "logged_norm": norm,
        "logged_coef": coef,
        "logged_norm_rel_err": 0.0,
    }


def _clip_case(rule):
    if rule == "global":
        steps = [
            {"step": i + 1, "accepted": True, "global": _unit(0.5 + 0.2 * i, 1.0)}
            for i in range(E.CLIP_STEPS)
        ]
        return {
            "rule": rule,
            "units": {"global": {}},
            "hook_units_match": None,
            "all_params_covered": True,
            "per_step": steps,
        }
    steps = [
        {"step": i + 1, "accepted": True, "adamw": _unit(0.56, 0.3), "matrix": _unit(0.34, 1.0)}
        for i in range(E.CLIP_STEPS)
    ]
    return {
        "rule": rule,
        "units": {"adamw": {}, "matrix": {}},
        "hook_units_match": True,
        "all_params_covered": True,
        "per_step": steps,
    }


def _l4_resume(soap):
    counts = (
        {"continuous": [100], "first": [50], "resumed": [100]}
        if soap
        else {"continuous": [], "first": [], "resumed": []}
    )
    r = {
        "commit": SHA,
        "pairs": [{"a": 0, "b": 1, **_cmp()}],
        "pairs_default_mode": [{"a": 0, "b": 1, **_cmp(identical=False, max_abs=0.3)}],
        "compare": _cmp(),
        "first_resumed_loss": {"continuous": 7.25, "resumed": 7.25},
        "inprocess_resume": {
            "first_k_accepted": True,
            "verification_ok": True,
            "losses_equal": True,
            "compare": _cmp(),
            "module_private_state_equal": True,
        },
        "next_ids_equal": True,
        "next_ids_absolute_ok": True,
        "split_steps": 50,
        "cursor_steps": {"continuous": {"0": 100}, "first": {"0": 50}, "resumed": {"0": 100}},
        "soap_refresh_counts": counts,
        "evidence": [_ev()] * 6,
        "is_moe": not soap,
    }
    if not soap:
        r["routing_rows"] = [{"steps_complete": True, "all_ok": True}] * 2
    return r


def _l4_run(name):
    opt = next(
        o for o in ("adamw_torch", "muon_eo_stock", "soap_eo_stock", "adamw") if name.endswith(o)
    )
    r = {
        "optimizer": opt,
        "evidence": _ev(),
        "loss": {"finite": True, "decreased": True},
        "throughput": {
            "tokens_per_second": 5e4,
            "median_step_seconds": 0.3,
            "peak_allocated_bytes": 2**30,
            "peak_reserved_bytes": 2**30,
        },
        "segments_mean_seconds": {},
        "gpu_apps_before": [],
        "gpu_apps_after": [],
    }
    if "m67" in name or "ref" in name:
        r["routing_rows"] = {"steps_complete": True, "all_ok": True}
    if opt == "soap_eo_stock":
        r["soap_refresh_counts"] = [E.L4_STEPS]
        r["n_soap_matrices"] = 56
    if "ref" in name:
        r["bias_updates"] = [E.L4_STEPS]
        r["clip_metrics_every_step"] = True
    return r


def good():
    res = {name: {"commit": dict(SHA)} for name in E.ARMS}
    res["cpu_contracts"]["pytest"] = {
        "tests": 700,
        "failures": 0,
        "errors": 0,
        "skipped": 0,
        "returncode": 0,
    }
    for arm in ("stock_adapter_cpu", "stock_adapter_l4"):
        res[arm]["cases"] = {k: _sa_case() for k in E.OPTIMIZERS}
    res["grouping"]["cases"] = {
        k: _group_case(k.split("/")[1].split(":")[0]) for k in E.GROUP_CASES
    }
    res["recipes"].update(
        common={"ok": True, "identity": {"recipe": "common_hypotheses"}, "vendor_modules": []},
        common_top2={"ok": True, "identity": {"recipe": "common_hypotheses"}, "vendor_modules": []},
        reference={
            "ok": True,
            "identity": {"recipe": "reference_reproduction"},
            "vendor_modules": ["tfg", "tfg.model"],
        },
        vendor_head=E.VENDOR_COMMIT,
    )
    res["owner_w2"]["cases"] = {k: _owner_case(k) for k in E.OWNER_CASES}
    res["owner_resume_w2"]["cases"] = {k: _owner_resume_case() for k in E.OWNER_RESUME_CASES}
    res["routing_counts"]["cases"] = {
        k: _routing_case([f"w{r}_mb{m}" for r, m in v[2]]) for k, v in E.ROUTE_CASES.items()
    }
    res["clipping"]["cases"] = {k: _clip_case(v[2]) for k, v in E.CLIP_CASES.items()}
    res["l4_resume_dense_soap_det"].update(_l4_resume(True))
    res["l4_resume_m67_hash_muon_det"].update(_l4_resume(False))
    res["l4_runs"]["runs"] = {k: _l4_run(k) for k in E.L4_RUNS}
    return res


def test_good_results_pass():
    c = E.criteria(good())
    failing = {k: v for k, v in c.items() if k.startswith("C") and not v["pass"]}
    assert not failing, failing
    assert c["pass"]


def _fails_only(res, criterion):
    c = E.criteria(res)
    assert not c["pass"]
    bad = sorted(k for k, v in c.items() if k.startswith("C") and not v["pass"])
    assert bad == [criterion], bad


def _mut(fn):
    r = good()
    fn(r)
    return r


CASES = {
    "dirty tree": (lambda r: r["grouping"]["commit"].update(dirty=True), "C0_one_clean_commit"),
    "two commits": (
        lambda r: r["recipes"].update(commit={"sha": "b" * 40, "dirty": False}),
        "C0_one_clean_commit",
    ),
    "a skipped contract test": (
        lambda r: r["cpu_contracts"]["pytest"].update(skipped=1),
        "C1_contract_tests",
    ),
    "cpu stock differs at one step": (
        lambda r: r["stock_adapter_cpu"]["cases"]["soap_eo_stock"]["per_step"][7][
            "adapter_vs_stock"
        ].update(bitwise=False, max_abs=1e-9),
        "C2_stock_equals_adapter",
    ),
    "l4 adapter beyond 2x floor": (
        lambda r: r["stock_adapter_l4"]["cases"]["muon_eo_stock"].update(
            per_step=_sa_steps(bitwise=False, floor=1e-6, adapter=3e-6)
        ),
        "C2_stock_equals_adapter",
    ),
    "l4 adapter differs while floor bitwise": (
        lambda r: r["stock_adapter_l4"]["cases"]["muon_eo_stock"].update(
            per_step=_sa_steps(bitwise=False, floor=0.0, adapter=0.0)
        ),
        "C2_stock_equals_adapter",
    ),
    "state not compared": (
        lambda r: [
            s["adapter_vs_stock"].update(n=20)
            for s in r["stock_adapter_cpu"]["cases"]["muon_eo_stock"]["per_step"]
        ],
        "C2_stock_equals_adapter",
    ),
    "a stock case missing": (
        lambda r: r["stock_adapter_l4"]["cases"].pop("kl_soap_v3_eo_stock"),
        "C2_stock_equals_adapter",
    ),
    "duplicated parameter": (
        lambda r: r["grouping"]["cases"]["m67_hash/muon_eo_stock"].update(
            duplicated=["model.embed_tokens.weight"]
        ),
        "C3_unique_grouping",
    ),
    "matrix set differs from rule": (
        lambda r: r["grouping"]["cases"]["ref_kaggle_t4/muon_eo_stock:muon_experts"].update(
            matrix_equals_expected=False
        ),
        "C3_unique_grouping",
    ),
    "parameter count differs": (
        lambda r: r["grouping"]["cases"]["dense_110m/soap_eo_stock"].update(total_parameters=99),
        "C3_unique_grouping",
    ),
    "common recipe loads vendor code": (
        lambda r: r["recipes"]["common"].update(vendor_modules=["tfg"]),
        "C4_recipes_apart",
    ),
    "vendor not at pin": (lambda r: r["recipes"].update(vendor_head="0" * 40), "C4_recipes_apart"),
    "owner beyond tolerance": (
        lambda r: r["owner_w2"]["cases"]["dense_soap_eo_stock_fp64"].update(model_rel_l2_max=1e-8),
        "C5_owner_w2_equals_w1",
    ),
    "matrix owned by one rank": (
        lambda r: r["owner_w2"]["cases"]["dense_shampoo_eo_stock_fp64"].update(owner_ranks=[0]),
        "C5_owner_w2_equals_w1",
    ),
    "expert counts differ across W": (
        lambda r: r["owner_w2"]["cases"]["moe_top2_soap_eo_stock_fp64"].update(
            exposure_max_abs=1.0
        ),
        "C5_owner_w2_equals_w1",
    ),
    "w2 resume not identical": (
        lambda r: r["owner_resume_w2"]["cases"]["moe_hash_muon_eo_stock"].update(
            compare=_cmp(identical=False)
        ),
        "C6_owner_resume_w2",
    ),
    "w2 resume cursor wrong": (
        lambda r: r["owner_resume_w2"]["cases"]["dense_soap_eo_stock"]["cursor_steps"][
            "resumed"
        ].update({"1": 9}),
        "C6_owner_resume_w2",
    ),
    "count table differs at one step": (
        lambda r: r["routing_counts"]["cases"]["hash"]["tables_equal_every_step"].__setitem__(
            3, False
        ),
        "C7_routing_counts",
    ),
    "count check failed": (
        lambda r: r["routing_counts"]["cases"]["top2_fp64"]["routing_rows"]["w2_mb2"].update(
            all_ok=False
        ),
        "C7_routing_counts",
    ),
    "clip formula broken": (
        lambda r: r["clipping"]["cases"]["reference_muon_matrix_unit_tight"]["per_step"][2][
            "adamw"
        ].update(post_rel_err=1e-3),
        "C8_clipping_rules",
    ),
    "global clip never binds": (
        lambda r: r["clipping"]["cases"].update(
            common_hash_adamw_torch={
                **_clip_case("global"),
                "per_step": [
                    {"step": i + 1, "accepted": True, "global": _unit(0.5, 1.0)}
                    for i in range(E.CLIP_STEPS)
                ],
            }
        ),
        "C8_clipping_rules",
    ),
    "per-unit rule looks global": (
        lambda r: [
            s.update(matrix=_unit(0.56, 0.3))
            for s in r["clipping"]["cases"]["reference_muon_adamw_unit_tight"]["per_step"]
        ],
        "C8_clipping_rules",
    ),
    "fp64 norm far off": (
        lambda r: r["clipping"]["cases"]["common_hash_muon_eo_stock"]["per_step"][0][
            "global"
        ].update(fp32_vs_fp64_rel=1e-2),
        "C8_clipping_rules",
    ),
    "l4 resume beyond the process noise floor": (
        lambda r: r["l4_resume_dense_soap_det"].update(compare=_cmp(identical=False, max_abs=0.7)),
        "C9_l4_resume",
    ),
    "in-process resume not bitwise": (
        lambda r: r["l4_resume_m67_hash_muon_det"]["inprocess_resume"].update(
            compare=_cmp(identical=False, max_abs=1e-9)
        ),
        "C9_l4_resume",
    ),
    "first resumed loss differs": (
        lambda r: r["l4_resume_dense_soap_det"]["first_resumed_loss"].update(resumed=7.2500001),
        "C9_l4_resume",
    ),
    "deterministic repeats differ": (
        lambda r: r["l4_resume_m67_hash_muon_det"].update(
            pairs=[{"a": 0, "b": 1, **_cmp(identical=False, max_abs=1e-6)}]
        ),
        "C9_l4_resume",
    ),
    "soap refresh does not cross the split": (
        lambda r: r["l4_resume_dense_soap_det"]["soap_refresh_counts"].update(first=[100]),
        "C9_l4_resume",
    ),
    "soap refresh count wrong": (
        lambda r: r["l4_runs"]["runs"]["dense110m_soap_eo_stock"].update(soap_refresh_counts=[199]),
        "C10_l4_runs",
    ),
    "loss did not decrease": (
        lambda r: r["l4_runs"]["runs"]["m67_top2_muon_eo_stock"].update(
            loss={"finite": True, "decreased": False}
        ),
        "C10_l4_runs",
    ),
    "count check failed on L4": (
        lambda r: r["l4_runs"]["runs"]["m67_hash_soap_eo_stock"].update(
            routing_rows={"steps_complete": True, "all_ok": False}
        ),
        "C10_l4_runs",
    ),
    "bias update count wrong": (
        lambda r: r["l4_runs"]["runs"]["ref_kaggle_t4_adamw"].update(bias_updates=[199]),
        "C10_l4_runs",
    ),
    "an l4 run missing": (
        lambda r: r["l4_runs"]["runs"].pop("dense42m_adamw_torch"),
        "C10_l4_runs",
    ),
}


@pytest.mark.parametrize("label", list(CASES))
def test_each_defect_fails_its_criterion(label):
    fn, criterion = CASES[label]
    _fails_only(_mut(fn), criterion)


def test_missing_arm_fails_c0_and_its_criterion():
    r = good()
    r.pop("recipes")
    c = E.criteria(r)
    assert not c["C0_one_clean_commit"]["pass"] and not c["C4_recipes_apart"]["pass"]


def test_l4_resume_within_process_noise_passes():
    r = good()
    r["l4_resume_dense_soap_det"]["compare"] = _cmp(identical=False, max_abs=0.5)  # <= 2 x 0.3
    assert E.criteria(r)["C9_l4_resume"]["pass"]


def test_l4_floor_nonzero_allows_matching_noise():
    r = good()
    r["stock_adapter_l4"]["cases"]["soap_eo_stock"]["per_step"] = _sa_steps(
        bitwise=False, floor=1e-6, adapter=1.5e-6
    )
    assert E.criteria(r)["C2_stock_equals_adapter"]["pass"]


def test_timing_is_reported_not_judged():
    r = good()
    r["l4_runs"]["runs"]["dense42m_adamw_torch"]["gpu_apps_before"] = ["123, python, 500 MiB"]
    r["l4_runs"]["runs"]["dense42m_adamw_torch"]["throughput"]["tokens_per_second"] = 1.0
    assert E.criteria(r)["pass"]
    rep = E.report(r)
    assert rep["timing"]["dense42m_adamw_torch"]["gpu_contended"] is True


def test_criteria_do_not_mutate_results():
    r = good()
    before = copy.deepcopy(r)
    E.criteria(r)
    assert r == before

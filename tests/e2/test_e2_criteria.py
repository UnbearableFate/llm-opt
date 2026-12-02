"""The E-2 criteria on synthetic results: a complete passing set passes, and each defect fails the
criterion it belongs to (and only makes ``pass`` false)."""

import copy

import pytest

from physopt.experiments import e2_m2 as E

SHA = {"sha": "a" * 40, "dirty": False}
REPO = str(E.REPO.resolve())
VDIR = str(E.VENDOR_DIR.resolve())
PROBE = {
    "vendor_root": VDIR,
    "physopt_file": f"{REPO}/src/physopt/__init__.py",
    "vendor_head": E.VENDOR_COMMIT,
    "vendor_clean": True,
}
HASH = {"k": 2, "layers": 4, "experts": 8}
TINY = {"k": 2, "layers": 1, "experts": 8}
REF = {"k": 4, "layers": 5, "experts": 16}
SOAP_DENSE = [f"model.layers.{i}.mlp.down_proj.weight" for i in range(3)]
M67_LAYERS = [1, 3, 5, 7]
SOAP_MOE_OTHER = ["model.layers.0.mlp.down_proj.weight", "model.layers.1.self_attn.q_proj.weight"]


def _xname(layer, e, proj="up_proj"):
    return f"model.layers.{layer}.mlp.experts.{e}.{proj}.weight"


SOAP_MOE = SOAP_MOE_OTHER + [
    _xname(lay, e, p)
    for lay in M67_LAYERS
    for e in range(8)
    for p in ("gate_proj", "up_proj", "down_proj")
]


def _moe_soap(idle=None):
    """Counters and routing telemetry of a common-MoE SOAP run: idle = {(layer, expert): idle steps}."""
    idle = dict(idle or {})
    counts = {n: E.L4_STEPS for n in SOAP_MOE}
    for (lay, e), k in idle.items():
        for p in ("gate_proj", "up_proj", "down_proj"):
            counts[_xname(lay, e, p)] = E.L4_STEPS - k
    per_layer = {f"L{lay}": sum(k for (x, _), k in idle.items() if x == lay) for lay in M67_LAYERS}
    activity = {
        "first": 1,
        "last": E.L4_STEPS,
        "complete": True,
        "idle_expert_steps": per_layer,
        "steps_with_idle_expert": {k: [5] for k, v in per_layer.items() if v},
    }
    return counts, activity


def _expert_variant(ranks=1, mb=2):
    return {
        "run": "/x",
        "ranks": ranks,
        "topology": {
            "run_world_size": ranks,
            "checkpoint_world_size": ranks,
            "checkpoint_rank_states": ranks,
            "microbatch_size": mb,
        },
        "per_step": {
            "steps": E.EXPERT_STEPS,
            "table_shape_ok": True,
            "matrices": sorted(SOAP_MOE),
            "idle_expert_steps": 13,
            "active_expert_steps": 307,
            "mismatches": [],
            "n_mismatches": 0,
            "counter_problems": [],
            "n_counter_problems": 0,
        },
        "routing_rows": _rows(1, E.EXPERT_STEPS),
        "final_checkpoint_finite": _fin(),
        "evidence": _ev(),
    }


def _ev(ok=True):
    return {"ok": ok}


def _fin(ok=True):
    return {"finite": ok, "n_checked": 40, "nonfinite": [] if ok else ["model/model.norm.weight"]}


def _side(differing=None, bitwise=None, finite=True):
    differing = dict(differing or {})
    return {
        "bitwise": (not differing and finite) if bitwise is None else bitwise,
        "max_abs": max(differing.values(), default=0.0),
        "n": 60,
        "n_state_entries": 20,
        "mismatch": [],
        "structure_ok": True,
        "finite": finite,
        "nonfinite": [] if finite else ["param/x"],
        "differing": differing,
    }


def _sa_steps(adapter=None, floor=None):
    return [
        {
            "step": i + 1,
            "accepted": True,
            "loss": 10.0,
            "adapter_vs_stock": _side(adapter),
            "stock_vs_floor": _side(floor),
        }
        for i in range(E.SA_STEPS)
    ]


def _sa_case(opt="adamw_torch", dev="cpu"):
    want = E.STOCK_PROVENANCE.get(opt)
    cfg, sets = E._sa_case(dev, opt)
    return {
        "config": cfg,
        "sets": E.steps_sets(cfg, sets, E.SA_STEPS),
        "device": "cpu" if dev == "cpu" else "cuda:0",
        "steps": E.SA_STEPS,
        "optimizer": opt,
        "stock_classes": [".".join(want)] if want else [],
        "initial_weights_equal": True,
        "n_params": 20,
        "per_step": _sa_steps(),
    }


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
    moe = "moe" in name
    key = "module/moe_routing/exposure"
    return {
        "tolerance": 1e-10,
        "world_sizes": [1, 2],
        "keys_equal": True,
        "n_model_tensors": 30,
        "shapes_dtypes_equal": True,
        "model_rel_l2_max": 1e-15,
        "loss_steps": [list(range(1, E.OWNER_STEPS + 1))] * 2,
        "loss_rel_diff_max": 1e-15,
        "owner_ranks": [0, 1],
        "private_state_on_rank": {"0": True, "1": True},
        "is_matrix_optimizer": "adamw_torch" not in name,
        "routing_expect": TINY if moe else None,
        "exposure_keys": [[key], [key]] if moe else [[], []],
        "exposure_shapes": [[[1, 8]], [[1, 8]]] if moe else [[], []],
        "exposure_max_abs": 0.0 if moe else None,
        "finite": [_fin(), _fin()],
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
        "optimizer_class_equal": True,
        "optimizer_composite_equal": True,
        "optimizer_structure_equal": True,
        "optimizer_private_equal": identical,
        "schedule_equal": True,
    }
    return {
        "identical": identical,
        "only_in_a": [],
        "only_in_b": [],
        "max_abs": max_abs,
        "dtype_all_equal": True,
        "scalars": s,
        "ranks": {"0": {"rng_equal": True, "data_cursor_equal": True}},
        "by_part": {"model": {"max_abs": max_abs}, "optimizer": {"max_abs": max_abs}},
    }


def _owner_resume_case():
    return {
        "compare": _cmp(),
        "exact": _exact(),
        "finite": [_fin(), _fin()],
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


def _rows(first, last):
    return {"first": first, "last": last, "steps_complete": True, "all_ok": True, "bad_steps": []}


def _routing_case(variants):
    return {
        "runs": {v: f"/runs/{v}" for v in variants},
        "routing_expect": TINY,
        "tables_equal_every_step": [True] * E.ROUTE_STEPS,
        "increments_equal_k_times_n": {v: True for v in variants},
        "routing_rows": {v: _rows(1, E.ROUTE_STEPS) for v in variants},
        "evidence": {v: _ev() for v in variants},
    }


def _unit(norm, thr):
    coef = min(1.0, thr / (norm + 1e-6))
    return {
        "n_with_grad": 10,
        "norm": norm,
        "norm_fp64": norm,
        "fp32_vs_fp64_rel": 1e-4,
        "coef": coef,
        "binds": coef < 1.0,
        "finite": True,
        "post_rel_err": 1e-7,
        "unchanged_when_not_binding": True if coef == 1.0 else None,
        "logged_norm": norm,
        "logged_coef": coef,
        "logged_norm_rel_err": 0.0,
    }


def _clip_case(rule, tight):
    if rule == "global":
        steps = [
            {
                "step": i + 1,
                "accepted": True,
                "presence_match": True,
                "global": _unit(0.5 + 0.2 * i, 1.0),
            }
            for i in range(E.CLIP_STEPS)
        ]
        return {
            "rule": rule,
            "tight_unit": tight,
            "units": {"global": {}},
            "hook_units_match": None,
            "all_params_covered": True,
            "per_step": steps,
        }
    if tight == "adamw" and rule == "per_unit":
        a, m = (0.56, 0.3), (0.34, 1.0)
    else:
        a, m = (0.56, 1.0), (0.34, 0.2)
    steps = [
        {
            "step": i + 1,
            "accepted": True,
            "presence_match": True,
            "adamw": _unit(*a),
            "matrix": _unit(*m),
        }
        for i in range(E.CLIP_STEPS)
    ]
    return {
        "rule": rule,
        "tight_unit": tight,
        "units": {"adamw": {}, "matrix": {}},
        "hook_units_match": True,
        "all_params_covered": True,
        "per_step": steps,
    }


def _private(n=4, max_abs=0.0):
    return {
        "present_in_both": True,
        "n_private_tensors": n,
        "layout_equal": True,
        "scalars_equal": True,
        "structure_equal": True,
        "module_layout_equal": True,
        "module_counters_equal": True,
        "module_state_equal": True,
        "max_abs": max_abs,
        "finite": True,
    }


def _l4_resume(soap):
    names = SOAP_DENSE if soap else []
    counts = {
        "continuous": {n: 100 for n in names},
        "first": {n: 50 for n in names},
        "resumed": {n: 100 for n in names},
    }
    r = {
        "commit": SHA,
        "optimizer": "soap_eo_stock" if soap else "muon_eo_stock",
        "routing_expect": None if soap else HASH,
        "soap_expected": names,
        "pairs": [{"a": 0, "b": 1, **_cmp(), "module_private_state_equal": True}],
        "finite": {k: _fin() for k in E.FINITE_CHECKPOINTS},
        "pairs_default_mode": [{"a": 0, "b": 1, **_cmp(identical=False, max_abs=0.3)}],
        "split_vs_continuous_at_split": _cmp(),
        "split_module_state_equal": True,
        "reload": {
            "verification_ok": True,
            "compare": _cmp(),
            "module_private_state_equal": True,
            "reloaded": "/runs/attempt/reload/reloaded",
        },
        "reload_vs_continuous_at_split": _cmp(),
        "first_resumed_loss": {"continuous": 7.25, "resumed": 7.25},
        "inprocess_resume": {
            "steps": E.RESUME_STEPS,
            "split": E.RESUME_SPLIT,
            "first_accepted": True,
            "verification_ok": True,
            "losses_equal": True,
            "compare": _cmp(),
            "module_private_state_equal": True,
        },
        # after the split, across processes: values may drift (reported); structure exact
        "compare": _cmp(identical=False, max_abs=5e-3) if soap else _cmp(),
        "resume_structure": {
            "replicated_layout_equal": True,
            "private": {"0": _private(max_abs=4e-3 if soap else 0.0)},
        },
        "resumed_losses_finite": True,
        "next_ids_equal": True,
        "next_ids_absolute_ok": True,
        "split_steps": 50,
        "cursor_steps": {"continuous": {"0": 100}, "first": {"0": 50}, "resumed": {"0": 100}},
        "soap_refresh_counts": counts,
        "soap_counter_problems": [],
        "evidence": [_ev()] * 6,
    }
    if not soap:
        r["routing_rows"] = {
            "continuous_0": _rows(1, 100),
            "continuous_1": _rows(1, 100),
            "default_0": _rows(1, 100),
            "default_1": _rows(1, 100),
            "first_half": _rows(1, 50),
            "resumed": _rows(51, 100),
        }
    return r


def _l4_run(name):
    plan = E.l4_run_plan(name)
    opt = plan["optimizer"]
    expect = HASH if "m67" in name else REF if "ref" in name else None
    r = {
        "config": plan["config"],
        "model": plan["model"],
        "optimizer": opt,
        "routing_expect": expect,
        "evidence": _ev(),
        "final_checkpoint_finite": _fin(),
        "loss": {"finite": True, "decreased": True},
        "throughput": {
            "tokens_per_second": 5e4,
            "median_step_seconds": 0.3,
            "peak_allocated_bytes": 2**30,
            "peak_reserved_bytes": 2**30,
        },
        "median_step_seconds": 0.3,
        "segments_mean_seconds": {},
        "gpu": {
            "window": "the whole run (launch to exit)",
            "interval_seconds": 2.0,
            "n_samples": 30,
            "n_failed_queries": 0,
            "foreign_processes": [],
            "contended": False,
        },
    }
    if expect is not None:
        r["routing_rows"] = _rows(1, E.L4_STEPS)
    r["moe_layers"] = M67_LAYERS if "m67" in name else None
    if "m67" in name:
        r["expert_activity"] = _moe_soap()[1]
    if opt == "soap_eo_stock" and "m67" in name:
        # learned top-2: two experts idle on some steps (their counters short by exactly that)
        idle = {(1, 2): 3, (7, 5): 28} if "top2" in name else {}
        r["soap_expected"] = SOAP_MOE
        r["soap_refresh_counts"], r["expert_activity"] = _moe_soap(idle)
    elif opt == "soap_eo_stock":
        r["soap_expected"] = SOAP_DENSE
        r["soap_refresh_counts"] = {n: E.L4_STEPS for n in SOAP_DENSE}
    if opt == "soap_eo_stock":
        r["soap_counter_problems"] = []
    if "ref" in name:
        r["bias_updates"] = [E.L4_STEPS]
        r["clip_metrics_every_step"] = True
    return r


def good():
    res = {name: {"commit": dict(SHA)} for name in E.ARMS}
    res["cpu_contracts"]["collected"] = {
        "n": E.CONTRACT_TEST_COUNT,
        "required_present": {t: True for t in E.REQUIRED_CONTRACT_TESTS},
    }
    res["cpu_contracts"]["pytest"] = {
        "tests": E.CONTRACT_TEST_COUNT,
        "failures": 0,
        "errors": 0,
        "skipped": 0,
        "returncode": 0,
    }
    for arm, dev in (("stock_adapter_cpu", "cpu"), ("stock_adapter_l4", "cuda")):
        res[arm]["cases"] = {k: _sa_case(k, dev) for k in E.OPTIMIZERS}
    res["grouping"]["cases"] = {
        k: _group_case(k.split("/")[1].split(":")[0]) for k in E.GROUP_CASES
    }
    common = {"ok": True, "identity": {"recipe": "common_hypotheses"}, **PROBE, "tfg_modules": {}}
    res["recipes"].update(
        common={**common, "vendor_files": []},
        common_top2={**common, "vendor_files": []},
        reference={
            "ok": True,
            "identity": {"recipe": "reference_reproduction"},
            **PROBE,
            "tfg_modules": {
                "tfg": f"{VDIR}/code/tfg/__init__.py",
                "tfg.model": f"{VDIR}/code/tfg/model.py",
            },
            "vendor_files": [f"{VDIR}/code/tfg/__init__.py", f"{VDIR}/code/tfg/model.py"],
        },
        repo=REPO,
        vendor_dir=VDIR,
        vendor_head=E.VENDOR_COMMIT,
        vendor_clean=True,
    )
    res["owner_w2"]["cases"] = {k: _owner_case(k) for k in E.OWNER_CASES}
    res["owner_resume_w2"]["cases"] = {k: _owner_resume_case() for k in E.OWNER_RESUME_CASES}
    res["routing_counts"]["cases"] = {
        k: _routing_case([f"w{r}_mb{m}" for r, m in v[2]]) for k, v in E.ROUTE_CASES.items()
    }
    res["clipping"]["cases"] = {k: _clip_case(v[2], v[3]) for k, v in E.CLIP_CASES.items()}
    res["l4_resume_dense_soap_det"].update(_l4_resume(True))
    res["l4_resume_m67_hash_muon_det"].update(_l4_resume(False))
    res["l4_runs"]["runs"] = {k: _l4_run(k) for k in E.L4_RUNS}
    res["expert_refresh_cpu"].update(
        routing_expect={"k": 2, "layers": 2, "experts": 8},
        moe_layers=[1, 3],
        soap_expected=sorted(SOAP_MOE),
        variants={f"w{r}_mb{m}": _expert_variant(r, m) for r, m in E.EXPERT_CASE[2]},
    )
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


def _resume(r, arm="l4_resume_dense_soap_det"):
    return r[arm]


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
    # C1 (RV-0028 F1): the whole selection collected and run
    "contract tests partially collected and run": (
        lambda r: (
            r["cpu_contracts"]["collected"].update(n=2),
            r["cpu_contracts"]["pytest"].update(tests=2),
        ),
        "C1_contract_tests",
    ),
    "contract run executed fewer than collected": (
        lambda r: r["cpu_contracts"]["pytest"].update(tests=E.CONTRACT_TEST_COUNT - 1),
        "C1_contract_tests",
    ),
    "a rev-1 regression not collected": (
        lambda r: r["cpu_contracts"]["collected"]["required_present"].update(
            {E.REQUIRED_CONTRACT_TESTS[1]: False}
        ),
        "C1_contract_tests",
    ),
    "collection not recorded": (
        lambda r: r["cpu_contracts"].pop("collected"),
        "C1_contract_tests",
    ),
    # C2 (RV-0028 F2): the case is the planned one for its key
    "adamw result under the soap key": (
        lambda r: r["stock_adapter_cpu"]["cases"].update(soap_eo_stock=_sa_case("adamw_torch")),
        "C2_stock_equals_adapter",
    ),
    "muon result relabelled as soap": (
        lambda r: r["stock_adapter_l4"]["cases"].update(
            soap_eo_stock={
                **_sa_case("muon_eo_stock", "cuda"),
                "optimizer": "soap_eo_stock",
                "stock_classes": [".".join(E.STOCK_PROVENANCE["soap_eo_stock"])],
            }
        ),
        "C2_stock_equals_adapter",
    ),
    "cpu result in the l4 arm": (
        lambda r: r["stock_adapter_l4"]["cases"].update(
            muon_eo_stock=_sa_case("muon_eo_stock", "cpu")
        ),
        "C2_stock_equals_adapter",
    ),
    "stock run shorter than planned": (
        lambda r: r["stock_adapter_cpu"]["cases"]["kl_soap_v3_eo_stock"].update(steps=3),
        "C2_stock_equals_adapter",
    ),
    "stock run with a later conflicting override": (
        lambda r: r["stock_adapter_cpu"]["cases"]["muon_eo_stock"]["sets"].append(
            "optimizer.matrix.lr=0"
        ),
        "C2_stock_equals_adapter",
    ),
    "stock run with another horizon": (
        lambda r: r["stock_adapter_l4"]["cases"]["soap_eo_stock"].update(
            sets=E.steps_sets(*E._sa_case("cuda", "soap_eo_stock"), 3)
        ),
        "C2_stock_equals_adapter",
    ),
    "stock run with an override dropped": (
        lambda r: r["stock_adapter_l4"]["cases"]["shampoo_eo_stock"].update(sets=["x=1"]),
        "C2_stock_equals_adapter",
    ),
    # C2: the stock side must construct the upstream class itself (E-0009@2)
    "stock side built another EO class": (
        lambda r: r["stock_adapter_cpu"]["cases"]["soap_eo_stock"].update(
            stock_classes=["emerging_optimizers.shampoo.shampoo.Shampoo"]
        ),
        "C2_stock_equals_adapter",
    ),
    "stock class not recorded": (
        lambda r: r["stock_adapter_l4"]["cases"]["muon_eo_stock"].pop("stock_classes"),
        "C2_stock_equals_adapter",
    ),
    # C2 (RV-0026 F8)
    "cpu stock differs at one step": (
        lambda r: r["stock_adapter_cpu"]["cases"]["soap_eo_stock"]["per_step"][7].update(
            adapter_vs_stock=_side({"param/w": 1e-9})
        ),
        "C2_stock_equals_adapter",
    ),
    "cpu +0 vs -0 is a difference": (
        lambda r: r["stock_adapter_cpu"]["cases"]["muon_eo_stock"]["per_step"][3].update(
            adapter_vs_stock=_side({"state/w/momentum_buffer": 0.0})
        ),
        "C2_stock_equals_adapter",
    ),
    "l4 adapter beyond 2x floor of the same tensor": (
        lambda r: r["stock_adapter_l4"]["cases"]["muon_eo_stock"].update(
            per_step=_sa_steps(adapter={"param/w": 3e-6}, floor={"param/w": 1e-6})
        ),
        "C2_stock_equals_adapter",
    ),
    "l4 adapter differs where the floor is bitwise": (
        lambda r: r["stock_adapter_l4"]["cases"]["muon_eo_stock"].update(
            per_step=_sa_steps(adapter={"param/w": 1e-9})
        ),
        "C2_stock_equals_adapter",
    ),
    "l4 noise in one tensor does not license an error in another": (
        lambda r: r["stock_adapter_l4"]["cases"]["soap_eo_stock"].update(
            per_step=_sa_steps(adapter={"param/b": 1e-7}, floor={"param/a": 1e-3})
        ),
        "C2_stock_equals_adapter",
    ),
    "l4 nonfinite against finite": (
        lambda r: r["stock_adapter_l4"]["cases"]["kl_shampoo_eo_stock"]["per_step"][0].update(
            adapter_vs_stock=_side(bitwise=False, finite=False)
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
    # C4 (F4)
    "common recipe loads tfg": (
        lambda r: r["recipes"]["common"].update(
            tfg_modules={"tfg": f"{VDIR}/code/tfg/__init__.py"}
        ),
        "C4_recipes_apart",
    ),
    "common recipe loads a vendor file": (
        lambda r: r["recipes"]["common_top2"].update(vendor_files=[f"{VDIR}/code/x.py"]),
        "C4_recipes_apart",
    ),
    "reference tfg shadowed from outside vendor": (
        lambda r: r["recipes"]["reference"]["tfg_modules"].update(
            {"tfg.model": "/tmp/shadow/tfg/model.py"}
        ),
        "C4_recipes_apart",
    ),
    "top-2 common identity wrong": (
        lambda r: r["recipes"]["common_top2"].update(identity={"recipe": "reference_reproduction"}),
        "C4_recipes_apart",
    ),
    "vendor not at pin": (lambda r: r["recipes"].update(vendor_head="0" * 40), "C4_recipes_apart"),
    "vendor checkout modified": (
        lambda r: r["recipes"].update(vendor_clean=False),
        "C4_recipes_apart",
    ),
    # C5 (F7)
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
    "a W2 model tensor missing": (
        lambda r: r["owner_w2"]["cases"]["dense_adamw_torch_fp64"].update(keys_equal=False),
        "C5_owner_w2_equals_w1",
    ),
    "moe exposure table missing": (
        lambda r: r["owner_w2"]["cases"]["moe_hash_adamw_torch_fp64"].update(
            exposure_keys=[[], []], exposure_shapes=[[], []], exposure_max_abs=None
        ),
        "C5_owner_w2_equals_w1",
    ),
    "moe exposure table wrong shape": (
        lambda r: r["owner_w2"]["cases"]["moe_hash_muon_eo_stock_fp32_highest"].update(
            exposure_shapes=[[[1, 4]], [[1, 4]]]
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
    # C7 (F6)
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
    "a routing variant omitted": (
        lambda r: [
            r["routing_counts"]["cases"]["hash"][k].pop("w1_mb2")
            for k in ("runs", "increments_equal_k_times_n", "routing_rows", "evidence")
        ],
        "C7_routing_counts",
    ),
    "routing rows over the wrong range": (
        lambda r: r["routing_counts"]["cases"]["hash"]["routing_rows"].update(w2_mb2=_rows(1, 5)),
        "C7_routing_counts",
    ),
    # C8 (F13)
    "clip formula broken": (
        lambda r: r["clipping"]["cases"]["reference_muon_matrix_unit_tight"]["per_step"][2][
            "adamw"
        ].update(post_rel_err=1e-3),
        "C8_clipping_rules",
    ),
    "nonfinite post-clip gradient on the last step": (
        lambda r: r["clipping"]["cases"]["reference_muon_matrix_unit_tight"]["per_step"][-1][
            "matrix"
        ].update(finite=False),
        "C8_clipping_rules",
    ),
    "a gradient appeared or vanished at the clip": (
        lambda r: r["clipping"]["cases"]["common_hash_adamw_torch"]["per_step"][4].update(
            presence_match=False
        ),
        "C8_clipping_rules",
    ),
    "tight matrix unit never binds": (
        lambda r: [
            s.update(matrix=_unit(0.15, 0.2))
            for s in r["clipping"]["cases"]["reference_muon_matrix_unit_tight"]["per_step"]
        ],
        "C8_clipping_rules",
    ),
    "global clip never binds": (
        lambda r: r["clipping"]["cases"].update(
            common_hash_adamw_torch={
                **_clip_case("global", "global"),
                "per_step": [
                    {
                        "step": i + 1,
                        "accepted": True,
                        "presence_match": True,
                        "global": _unit(0.5, 1.0),
                    }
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
    # C9 (F1, F2, F3, F5)
    "resumed private optimizer tensor missing": (
        lambda r: _resume(r)["resume_structure"]["private"]["0"].update(layout_equal=False),
        "C9_l4_resume",
    ),
    "resumed private scalars differ": (
        lambda r: _resume(r)["resume_structure"]["private"]["0"].update(scalars_equal=False),
        "C9_l4_resume",
    ),
    "resumed replicated layout differs": (
        lambda r: _resume(r)["resume_structure"].update(replicated_layout_equal=False),
        "C9_l4_resume",
    ),
    "resumed values not finite": (
        lambda r: _resume(r)["resume_structure"]["private"]["0"].update(finite=False),
        "C9_l4_resume",
    ),
    "split state is not the trajectory state": (
        lambda r: _resume(r).update(split_vs_continuous_at_split=_cmp(identical=False)),
        "C9_l4_resume",
    ),
    "cold reload loses state": (
        lambda r: _resume(r)["reload"].update(compare=_cmp(identical=False)),
        "C9_l4_resume",
    ),
    "cold reload differs from the trajectory": (
        lambda r: _resume(r, "l4_resume_m67_hash_muon_det").update(
            reload_vs_continuous_at_split=_cmp(identical=False)
        ),
        "C9_l4_resume",
    ),
    "in-process resume not bitwise": (
        lambda r: _resume(r, "l4_resume_m67_hash_muon_det")["inprocess_resume"].update(
            compare=_cmp(identical=False, max_abs=1e-9)
        ),
        "C9_l4_resume",
    ),
    "in-process resume at another split": (
        lambda r: _resume(r)["inprocess_resume"].update(split=5),
        "C9_l4_resume",
    ),
    "first resumed loss differs": (
        lambda r: _resume(r)["first_resumed_loss"].update(resumed=7.2500001),
        "C9_l4_resume",
    ),
    "deterministic repeats differ": (
        lambda r: _resume(r, "l4_resume_m67_hash_muon_det").update(
            pairs=[
                {
                    "a": 0,
                    "b": 1,
                    **_cmp(identical=False, max_abs=1e-6),
                    "module_private_state_equal": True,
                }
            ]
        ),
        "C9_l4_resume",
    ),
    # F15
    "repeats differ only in rank-private module state": (
        lambda r: _resume(r, "l4_resume_m67_hash_muon_det")["pairs"][0].update(
            module_private_state_equal=False
        ),
        "C9_l4_resume",
    ),
    "resumed module counters differ": (
        lambda r: _resume(r, "l4_resume_m67_hash_muon_det")["resume_structure"]["private"][
            "0"
        ].update(module_counters_equal=False, module_state_equal=False),
        "C9_l4_resume",
    ),
    "resumed module keys differ": (
        lambda r: _resume(r, "l4_resume_m67_hash_muon_det")["resume_structure"]["private"][
            "0"
        ].update(module_layout_equal=False, module_state_equal=False),
        "C9_l4_resume",
    ),
    # F14
    "NaN written by the last update of the resumed run": (
        lambda r: _resume(r)["finite"].update(resumed=_fin(False)),
        "C9_l4_resume",
    ),
    "a resume checkpoint not checked for finiteness": (
        lambda r: _resume(r)["finite"].pop("inprocess_restored"),
        "C9_l4_resume",
    ),
    "NaN in a W2 checkpoint": (
        lambda r: r["owner_w2"]["cases"]["moe_hash_adamw_torch_fp64"]["finite"].__setitem__(
            1, _fin(False)
        ),
        "C5_owner_w2_equals_w1",
    ),
    "NaN in both W2 resume checkpoints": (
        lambda r: r["owner_resume_w2"]["cases"]["dense_soap_eo_stock"].update(
            finite=[_fin(False), _fin(False)]
        ),
        "C6_owner_resume_w2",
    ),
    "NaN in an L4 run's final checkpoint": (
        lambda r: r["l4_runs"]["runs"]["dense42m_soap_eo_stock"].update(
            final_checkpoint_finite=_fin(False)
        ),
        "C10_l4_runs",
    ),
    # F16
    "probes from different checkouts": (
        lambda r: r["recipes"]["common"].update(vendor_root="/elsewhere/vendor/muon-moe-routing"),
        "C4_recipes_apart",
    ),
    # RV-0027 F1
    "probes used another vendor root than the arm checked": (
        lambda r: (
            [
                x.update(vendor_root="/copy/vendor/muon-moe-routing")
                for x in (
                    r["recipes"]["common"],
                    r["recipes"]["common_top2"],
                    r["recipes"]["reference"],
                )
            ]
            + [
                r["recipes"]["reference"].update(
                    tfg_modules={"tfg": "/copy/vendor/muon-moe-routing/code/tfg/__init__.py"}
                )
            ]
        ),
        "C4_recipes_apart",
    ),
    "probe imported physopt from outside the repository": (
        lambda r: r["recipes"]["reference"].update(physopt_file="/copy/src/physopt/__init__.py"),
        "C4_recipes_apart",
    ),
    "probe's vendor root has no git checkout at the pin": (
        lambda r: r["recipes"]["reference"].update(vendor_head=None, vendor_clean=False),
        "C4_recipes_apart",
    ),
    # RV-0027 F2
    "W2 loss undefined at a later step": (
        lambda r: r["owner_w2"]["cases"]["dense_muon_eo_stock_fp32_highest"].update(
            loss_rel_diff_max=float("inf")
        ),
        "C5_owner_w2_equals_w1",
    ),
    # RV-0027 F4
    "reference clip telemetry unusable": (
        lambda r: r["l4_runs"]["runs"]["ref_kaggle_t4_muon_eo_stock"].update(
            clip_metrics_every_step=False
        ),
        "C10_l4_runs",
    ),
    "vendor root is not a vendor checkout": (
        lambda r: [
            x.update(vendor_root="/tmp/shadow")
            for x in (
                r["recipes"]["common"],
                r["recipes"]["common_top2"],
                r["recipes"]["reference"],
            )
        ],
        "C4_recipes_apart",
    ),
    "soap refresh does not cross the split": (
        lambda r: _resume(r)["soap_refresh_counts"].update(first={n: 100 for n in SOAP_DENSE}),
        "C9_l4_resume",
    ),
    "soap counters empty": (
        lambda r: _resume(r).update(
            soap_refresh_counts={"continuous": {}, "first": {}, "resumed": {}}
        ),
        "C9_l4_resume",
    ),
    "soap counter of one matrix missing": (
        lambda r: _resume(r)["soap_refresh_counts"]["resumed"].pop(SOAP_DENSE[0]),
        "C9_l4_resume",
    ),
    "resumed routing rows wrong": (
        lambda r: _resume(r, "l4_resume_m67_hash_muon_det")["routing_rows"]["resumed"].update(
            all_ok=False
        ),
        "C9_l4_resume",
    ),
    "resumed routing rows missing": (
        lambda r: _resume(r, "l4_resume_m67_hash_muon_det")["routing_rows"].pop("resumed"),
        "C9_l4_resume",
    ),
    "default-kernel routing rows wrong": (
        lambda r: _resume(r, "l4_resume_m67_hash_muon_det")["routing_rows"]["default_1"].update(
            steps_complete=False
        ),
        "C9_l4_resume",
    ),
    # C10, learned routing (E-0009@2): counters follow the idle experts of the routing telemetry
    "top2 expert counter short without idle telemetry": (
        lambda r: r["l4_runs"]["runs"]["m67_top2_soap_eo_stock"]["expert_activity"][
            "idle_expert_steps"
        ].update(L1=0),
        "C10_l4_runs",
    ),
    "top2 idle telemetry without a short counter": (
        lambda r: r["l4_runs"]["runs"]["m67_top2_soap_eo_stock"]["expert_activity"][
            "idle_expert_steps"
        ].update(L3=4),
        "C10_l4_runs",
    ),
    "shortfall moved to another layer": (
        lambda r: r["l4_runs"]["runs"]["m67_top2_soap_eo_stock"]["soap_refresh_counts"].update(
            {_xname(3, 2, p): E.L4_STEPS - 3 for p in ("gate_proj", "up_proj", "down_proj")}
            | {_xname(1, 2, p): E.L4_STEPS for p in ("gate_proj", "up_proj", "down_proj")}
        ),
        "C10_l4_runs",
    ),
    "projections of one expert disagree": (
        lambda r: r["l4_runs"]["runs"]["m67_top2_soap_eo_stock"]["soap_refresh_counts"].update(
            {_xname(7, 5, "down_proj"): E.L4_STEPS - 27}
        ),
        "C10_l4_runs",
    ),
    "non-expert matrix short on a MoE run": (
        lambda r: r["l4_runs"]["runs"]["m67_top2_soap_eo_stock"]["soap_refresh_counts"].update(
            {SOAP_MOE_OTHER[1]: E.L4_STEPS - 1}
        ),
        "C10_l4_runs",
    ),
    "hash expert short with no idle step": (
        lambda r: r["l4_runs"]["runs"]["m67_hash_soap_eo_stock"]["soap_refresh_counts"].update(
            {_xname(5, 0, p): E.L4_STEPS - 1 for p in ("gate_proj", "up_proj", "down_proj")}
        ),
        "C10_l4_runs",
    ),
    "an expert with fewer than two refresh events": (
        lambda r: r["l4_runs"]["runs"].update(
            m67_top2_soap_eo_stock={
                **r["l4_runs"]["runs"]["m67_top2_soap_eo_stock"],
                **dict(
                    zip(
                        ("soap_refresh_counts", "expert_activity"),
                        _moe_soap({(1, 2): E.L4_STEPS - 1}),
                        strict=True,
                    )
                ),
            }
        ),
        "C10_l4_runs",
    ),
    "routing telemetry incomplete": (
        lambda r: r["l4_runs"]["runs"]["m67_top2_soap_eo_stock"]["expert_activity"].update(
            complete=False
        ),
        "C10_l4_runs",
    ),
    "routing telemetry missing": (
        lambda r: r["l4_runs"]["runs"]["m67_top2_soap_eo_stock"].pop("expert_activity"),
        "C10_l4_runs",
    ),
    "moe layers not recorded": (
        lambda r: r["l4_runs"]["runs"]["m67_hash_soap_eo_stock"].update(moe_layers=None),
        "C10_l4_runs",
    ),
    "moe expert matrix missing from counters": (
        lambda r: r["l4_runs"]["runs"]["m67_hash_soap_eo_stock"]["soap_refresh_counts"].pop(
            _xname(3, 7, "gate_proj")
        ),
        "C10_l4_runs",
    ),
    # C10 (RV-0028 F3): the record is the planned run, with the measurements its plan requires
    "top2 adamw record under the top2 soap key": (
        lambda r: r["l4_runs"]["runs"].update(
            m67_top2_soap_eo_stock=_l4_run("m67_top2_adamw_torch")
        ),
        "C10_l4_runs",
    ),
    "reference record without bias updates": (
        lambda r: r["l4_runs"]["runs"]["ref_kaggle_t4_muon_eo_stock"].pop("bias_updates"),
        "C10_l4_runs",
    ),
    "reference record without clip telemetry": (
        lambda r: r["l4_runs"]["runs"]["ref_kaggle_t4_adamw"].pop("clip_metrics_every_step"),
        "C10_l4_runs",
    ),
    "dense record under a moe key": (
        lambda r: r["l4_runs"]["runs"].update(
            m67_hash_muon_eo_stock=_l4_run("dense42m_muon_eo_stock")
        ),
        "C10_l4_runs",
    ),
    "moe run without routing telemetry": (
        lambda r: r["l4_runs"]["runs"]["m67_hash_adamw_torch"].pop("expert_activity"),
        "C10_l4_runs",
    ),
    "moe run without routing rows and expectation": (
        lambda r: r["l4_runs"]["runs"]["m67_top2_muon_eo_stock"].update(
            routing_expect=None, routing_rows=None
        ),
        "C10_l4_runs",
    ),
    # C10 / C9 / C11 (RV-0028 F6): strict counter extraction
    "l4 soap counter problem": (
        lambda r: r["l4_runs"]["runs"]["dense42m_soap_eo_stock"].update(
            soap_counter_problems=["x: rank 0 step 10.5 not an integral counter"]
        ),
        "C10_l4_runs",
    ),
    "l4 soap counter problems not recorded": (
        lambda r: r["l4_runs"]["runs"]["m67_hash_soap_eo_stock"].pop("soap_counter_problems"),
        "C10_l4_runs",
    ),
    "resume soap counter problem": (
        lambda r: _resume(r).update(soap_counter_problems=["x: SOAP state on ranks 0 and 1"]),
        "C9_l4_resume",
    ),
    "expert refresh counter problem": (
        lambda r: r["expert_refresh_cpu"]["variants"]["w2_mb2"]["per_step"].update(
            n_counter_problems=1
        ),
        "C11_expert_refresh_rule",
    ),
    # C11 (RV-0028 F4): each variant's topology is the planned one
    "w1 result in the w2 slot": (
        lambda r: r["expert_refresh_cpu"]["variants"].update(w2_mb2=_expert_variant(1, 2)),
        "C11_expert_refresh_rule",
    ),
    "w2 run with a one-rank checkpoint": (
        lambda r: r["expert_refresh_cpu"]["variants"]["w2_mb2"]["topology"].update(
            checkpoint_rank_states=1
        ),
        "C11_expert_refresh_rule",
    ),
    "expert refresh microbatch not as planned": (
        lambda r: r["expert_refresh_cpu"]["variants"]["w1_mb2"]["topology"].update(
            microbatch_size=8
        ),
        "C11_expert_refresh_rule",
    ),
    "expert refresh topology not recorded": (
        lambda r: r["expert_refresh_cpu"]["variants"]["w1_mb2"].pop("topology"),
        "C11_expert_refresh_rule",
    ),
    # C11: the per-step, per-expert rule on CPU
    "expert counter advanced on an idle step": (
        lambda r: r["expert_refresh_cpu"]["variants"]["w2_mb2"]["per_step"].update(
            n_mismatches=1, mismatches=[{"step": 9, "name": _xname(3, 1), "got": 1, "want": 0}]
        ),
        "C11_expert_refresh_rule",
    ),
    "no idle expert seen": (
        lambda r: r["expert_refresh_cpu"]["variants"]["w1_mb2"]["per_step"].update(
            idle_expert_steps=0
        ),
        "C11_expert_refresh_rule",
    ),
    "expert refresh variant missing": (
        lambda r: r["expert_refresh_cpu"]["variants"].pop("w2_mb2"),
        "C11_expert_refresh_rule",
    ),
    "expert refresh matrix set differs": (
        lambda r: r["expert_refresh_cpu"]["variants"]["w1_mb2"]["per_step"].update(
            matrices=sorted(SOAP_MOE)[1:]
        ),
        "C11_expert_refresh_rule",
    ),
    "expert refresh run short": (
        lambda r: r["expert_refresh_cpu"]["variants"]["w1_mb2"]["per_step"].update(steps=10),
        "C11_expert_refresh_rule",
    ),
    "expert table shape wrong": (
        lambda r: r["expert_refresh_cpu"]["variants"]["w2_mb2"]["per_step"].update(
            table_shape_ok=False
        ),
        "C11_expert_refresh_rule",
    ),
    "expert refresh count check failed": (
        lambda r: r["expert_refresh_cpu"]["variants"]["w2_mb2"]["routing_rows"].update(
            all_ok=False
        ),
        "C11_expert_refresh_rule",
    ),
    "expert refresh checkpoint not finite": (
        lambda r: r["expert_refresh_cpu"]["variants"]["w1_mb2"].update(
            final_checkpoint_finite=_fin(False)
        ),
        "C11_expert_refresh_rule",
    ),
    "expert refresh evidence incomplete": (
        lambda r: r["expert_refresh_cpu"]["variants"]["w1_mb2"].update(evidence=_ev(False)),
        "C11_expert_refresh_rule",
    ),
    "expert refresh layers not from the size table": (
        lambda r: r["expert_refresh_cpu"].update(moe_layers=[1]),
        "C11_expert_refresh_rule",
    ),
    # C10 (F3, F6)
    "soap refresh count wrong": (
        lambda r: r["l4_runs"]["runs"]["dense110m_soap_eo_stock"].update(
            soap_refresh_counts={n: 199 for n in SOAP_DENSE}
        ),
        "C10_l4_runs",
    ),
    "one surviving soap matrix": (
        lambda r: r["l4_runs"]["runs"]["m67_hash_soap_eo_stock"].update(
            soap_refresh_counts={SOAP_MOE[0]: E.L4_STEPS}
        ),
        "C10_l4_runs",
    ),
    "loss did not decrease": (
        lambda r: r["l4_runs"]["runs"]["m67_top2_muon_eo_stock"].update(
            loss={"finite": True, "decreased": False}
        ),
        "C10_l4_runs",
    ),
    "count check failed on L4": (
        lambda r: r["l4_runs"]["runs"]["m67_hash_soap_eo_stock"]["routing_rows"].update(
            all_ok=False
        ),
        "C10_l4_runs",
    ),
    "count rows missing on an MoE run": (
        lambda r: r["l4_runs"]["runs"]["ref_kaggle_t4_muon_eo_stock"].pop("routing_rows"),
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


def test_missing_expert_refresh_arm_fails_c0_and_c11():
    r = good()
    r.pop("expert_refresh_cpu")
    c = E.criteria(r)
    assert not c["C0_one_clean_commit"]["pass"] and not c["C11_expert_refresh_rule"]["pass"]


def test_learned_routing_shortfall_is_reported_per_run():
    rep = E.report(good())["idle_experts"]
    assert rep["m67_top2_soap_eo_stock"]["idle_expert_steps"] == {
        "L1": 3,
        "L3": 0,
        "L5": 0,
        "L7": 28,
    }
    assert rep["m67_top2_soap_eo_stock"]["last_step_with_idle_expert"] == 5
    assert rep["m67_hash_adamw_torch"]["last_step_with_idle_expert"] is None


def test_l4_resume_drift_after_the_split_is_reported_not_judged():
    """Values after the split may drift across processes (FP32 1-ulp, amplified); exact restore is what is
    judged."""
    r = good()
    r["l4_resume_dense_soap_det"]["compare"] = _cmp(identical=False, max_abs=0.9)
    r["l4_resume_dense_soap_det"]["resume_structure"]["private"]["0"]["max_abs"] = 0.8
    # floating module telemetry may drift too, as long as keys and exact counters match
    r["l4_resume_m67_hash_muon_det"]["resume_structure"]["private"]["0"]["module_state_equal"] = (
        False
    )
    assert E.criteria(r)["C9_l4_resume"]["pass"]


def test_recipes_judge_the_same_after_relocation():
    """RV-0026 F16: archived recipe results re-summarized from another checkout judge by the vendor root the
    probe recorded, not by the summarizer's checkout."""
    r = good()
    repo = "/archive/llm-opt"
    other = f"{repo}/vendor/muon-moe-routing"
    rc = r["recipes"]
    rc.update(repo=repo, vendor_dir=other)
    for x in (rc["common"], rc["common_top2"], rc["reference"]):
        x["vendor_root"] = other
        x["physopt_file"] = f"{repo}/src/physopt/__init__.py"
    rc["reference"]["tfg_modules"] = {
        "tfg": f"{other}/code/tfg/__init__.py",
        "tfg.model": f"{other}/code/tfg/model.py",
    }
    assert E.criteria(r)["C4_recipes_apart"]["pass"]
    rc["reference"]["tfg_modules"]["tfg.model"] = (
        f"{VDIR}/code/tfg/model.py"  # not under the recorded root
    )
    assert not E.criteria(r)["C4_recipes_apart"]["pass"]


def test_l4_floor_nonzero_allows_matching_noise():
    r = good()
    r["stock_adapter_l4"]["cases"]["soap_eo_stock"]["per_step"] = _sa_steps(
        adapter={"param/w": 1.5e-6}, floor={"param/w": 1e-6}
    )
    assert E.criteria(r)["C2_stock_equals_adapter"]["pass"]


def test_timing_is_reported_not_judged():
    r = good()
    run = r["l4_runs"]["runs"]["dense42m_adamw_torch"]
    run["gpu"].update(foreign_processes=["123 python"], contended=True)
    run["throughput"]["tokens_per_second"] = 1.0
    r["l4_runs"]["runs"]["dense42m_muon_eo_stock"]["gpu"].update(n_failed_queries=3, contended=None)
    assert E.criteria(r)["pass"]
    rep = E.report(r)
    assert rep["timing"]["dense42m_adamw_torch"]["gpu_contended"] is True
    assert rep["timing"]["dense42m_muon_eo_stock"]["gpu_contended"] is None  # unknown, not "free"
    assert "lifetime_peak_allocated_gib" in rep["timing"]["dense42m_adamw_torch"]


def test_criteria_do_not_mutate_results():
    r = good()
    before = copy.deepcopy(r)
    E.criteria(r)
    assert r == before


def test_loss_rel_diff_never_hides_a_later_nan():
    """RV-0027 F2: a NaN at the last step, after finite steps, gives an infinite difference."""
    a = {1: 10.0, 2: 9.0, 3: 8.0}
    assert E.loss_rel_diff_max(a, dict(a)) == 0.0
    assert E.loss_rel_diff_max(a, {1: 10.0, 2: 9.0, 3: float("nan")}) == float("inf")
    assert E.loss_rel_diff_max({**a, 3: float("nan")}, a) == float("inf")
    assert E.loss_rel_diff_max(a, {1: 10.0, 2: 9.0}) == float("inf")


def test_same_keeps_types_and_bits():
    """RV-0027 F3: exact module-state comparison keeps types (True vs 1) and float bits."""
    assert E._same({"ok": True, "s": [1.0, 2.0]}, {"ok": True, "s": [1.0, 2.0]})
    assert not E._same({"ok": True}, {"ok": 1})
    assert not E._same([1], [1.0])
    assert not E._same(0.0, -0.0)
    nan = float("nan")
    assert E._same(nan, nan)


def test_clip_telemetry_requires_usable_numbers():
    """RV-0027 F4: present keys are not enough; every unit needs a finite norm >= 0 and a coefficient in (0, 1]."""

    def rows(**over):
        t = {"clip/adamw/grad_norm": 0.5, "clip/adamw/coef": 1.0, "clip/matrix/grad_norm": 2.0}
        t["clip/matrix/coef"] = 0.5
        t.update(over)
        return [{"step": i + 1, "accepted": True, "routing": dict(t)} for i in range(3)]

    units = ["adamw", "matrix"]
    assert E.clip_telemetry_ok(rows(), units, 3)
    assert not E.clip_telemetry_ok(rows(**{"clip/matrix/coef": None}), units, 3)
    assert not E.clip_telemetry_ok(rows(**{"clip/adamw/grad_norm": None}), units, 3)
    assert not E.clip_telemetry_ok(rows(**{"clip/adamw/grad_norm": float("nan")}), units, 3)
    assert not E.clip_telemetry_ok(rows(**{"clip/matrix/coef": 0.0}), units, 3)
    assert not E.clip_telemetry_ok(rows(**{"clip/matrix/coef": True}), units, 3)
    r = rows()
    del r[2]["routing"]["clip/adamw/coef"]
    assert not E.clip_telemetry_ok(r, units, 3)
    assert not E.clip_telemetry_ok(rows(), units, 4)


def test_median_step_seconds_is_the_conventional_median(tmp_path):
    """RV-0027 F5: 180 steps, 90 of 1 s and 90 of 3 s: the median is 2 s (not the upper median 3 s)."""
    import json

    rows = [
        {"step": i + 1, "accepted": True, "times": {"fwd": 1.0 if i % 2 else 3.0}}
        for i in range(200)
    ]
    (tmp_path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    # steps 21-200: 90 one-second and 90 three-second steps
    assert E.median_step_seconds(tmp_path, 20) == 2.0

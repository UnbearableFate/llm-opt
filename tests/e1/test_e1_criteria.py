"""The pre-registered E-1 decision rule on synthetic results."""

import copy

from physopt.experiments.e1_m1 import GPU_TOLERANCE_FACTOR, criteria


def cmp(identical=True, parts=None):
    parts = parts or {"model": 0.0, "optimizer": 0.0}
    return {
        "identical": identical,
        "only_in_a": [],
        "only_in_b": [],
        "dtype_all_equal": True,
        "by_part": {
            p: {"max_abs": v, "max_rel": v, "differing": int(v > 0)} for p, v in parts.items()
        },
        "scalars": {
            "clock_equal": True,
            "optimizer_scalars_equal": True,
            "optimizer_hyper_equal": True,
            "schedule_equal": True,
        },
        "ranks": {"0": {"rng_equal": True, "data_cursor_equal": True}},
    }


def resume_arm(c):
    return {
        "commit": {"sha": "abc", "dirty": False},
        "compare": c,
        "next_batch_ids_equal": True,
        "next_batch_ids_absolute_ok": True,
        "cursor_steps_ok": True,
        "split_checkpoint_steps": 50,
        "loss_first_last": [10.4, 7.0],
        "evidence": [{"ok": True}],
    }


def repeat_arm(diffs):
    pairs = [{"identical": d == 0.0, **cmp(d == 0.0, {"model": d, "optimizer": d})} for d in diffs]
    return {"pairs": pairs, "evidence": [{"ok": True}], "commit": {"sha": "abc", "dirty": False}}


COMMIT = {"sha": "abc", "dirty": False}


def good():
    r = {
        "cpu_contracts": {
            "pytest": {"tests": 10, "failures": 0, "errors": 0, "skipped": 0, "returncode": 0}
        },
        "cpu_resume_w1": resume_arm(cmp()),
        "cpu_resume_w2": resume_arm(cmp()),
        "l4_repeat": repeat_arm([1e-4, 2e-4, 1.5e-4]),
        "l4_resume": resume_arm(cmp(False, {"model": 3e-4, "optimizer": 1e-4})),
        "l4_repeat_det": repeat_arm([0.0]),
        "l4_resume_det": resume_arm(cmp()),
    }
    for v in r.values():
        v["commit"] = dict(COMMIT)
    return r


def test_all_good_passes():
    assert criteria(good())["pass"]


def test_skipped_contract_test_fails():
    r = good()
    r["cpu_contracts"]["pytest"]["skipped"] = 1
    assert not criteria(r)["pass"]


def test_cpu_resume_must_be_bitwise():
    r = good()
    r["cpu_resume_w2"] = resume_arm(cmp(False, {"model": 1e-15, "optimizer": 0.0}))
    assert not criteria(r)["pass"]


def test_gpu_tolerance_is_a_multiple_of_the_repeat_noise():
    r = good()
    lim = GPU_TOLERANCE_FACTOR * 2e-4
    r["l4_resume"] = resume_arm(cmp(False, {"model": lim * 1.01, "optimizer": 0.0}))
    assert not criteria(r)["pass"]
    r["l4_resume"] = resume_arm(cmp(False, {"model": lim, "optimizer": 0.0}))
    assert criteria(r)["pass"]


def test_bitwise_repeats_require_bitwise_resume():
    r = good()
    r["l4_resume_det"] = resume_arm(cmp(False, {"model": 1e-12, "optimizer": 0.0}))
    assert not criteria(r)["pass"]


def test_exact_items_are_exact_even_on_gpu():
    for key in (
        "clock_equal",
        "optimizer_scalars_equal",
        "optimizer_hyper_equal",
        "schedule_equal",
    ):
        r = good()
        c = copy.deepcopy(r["l4_resume"]["compare"])
        c["scalars"][key] = False
        r["l4_resume"] = resume_arm(c)
        assert not criteria(r)["pass"], key
    r = good()
    r["l4_resume"]["next_batch_ids_equal"] = False
    assert not criteria(r)["pass"]
    r = good()
    r["l4_resume"]["compare"]["ranks"]["0"]["rng_equal"] = False
    assert not criteria(r)["pass"]


def test_missing_evidence_fails():
    r = good()
    r["l4_repeat"]["evidence"] = [{"ok": False}]
    assert not criteria(r)["pass"]


def test_no_training_progress_fails():
    r = good()
    r["cpu_resume_w1"]["loss_first_last"] = [10.4, 10.5]
    assert not criteria(r)["pass"]


def test_cursor_must_be_absolutely_right():
    # two runs of the same (wrong) code agree with each other, but not with a fresh data stream
    for key in ("next_batch_ids_absolute_ok", "cursor_steps_ok"):
        for arm in ("cpu_resume_w1", "cpu_resume_w2", "l4_resume", "l4_resume_det"):
            r = good()
            r[arm][key] = False
            assert not criteria(r)["pass"], (arm, key)


def test_one_clean_commit_for_all_arms():
    r = good()
    r["l4_resume"]["commit"] = {"sha": "def", "dirty": False}
    assert not criteria(r)["pass"]
    r = good()
    r["cpu_contracts"]["commit"] = {"sha": "abc", "dirty": True}
    assert not criteria(r)["pass"]

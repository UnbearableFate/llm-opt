"""Blocks partition matrices exactly; the stored preconditioner changes only at events (bitwise);
event flags, ages and event counts of the optimizer are the schedule module's; step 0 is the same in
every arm; an event decomposes the *current* factors; R_t on a tiny case; failures are defined."""

import h02_helpers as H
import pytest
import torch
from h02_helpers import DEVICES

from physopt.methods.h02_refresh.schedules import EventSchedule, ScheduleSpec
from physopt.methods.h02_refresh.shampoo import (
    RefreshError,
    ScheduledShampoo,
    block_grid,
    chunks,
    eigh_descending,
    matmul_highest,
    root_inverse_from_eigens,
    summarise_r,
)

STORED = ("QL", "QR", "lamL", "lamR", "PL", "PR")


# ---- blocks ----------------------------------------------------------------------------------
def test_chunks_follow_the_1376_rule():
    assert chunks(1376, 1024) == [(0, 1024), (1024, 1376)]
    assert chunks(512, 1024) == [(0, 512)] and chunks(1024, 1024) == [(0, 1024)]
    assert chunks(7, 3) == [(0, 3), (3, 6), (6, 7)]


@pytest.mark.parametrize(
    "shape,bs",
    [((1376, 512), 1024), ((512, 1376), 1024), ((24, 40), 16), ((5, 5), 2), ((9, 4), 100)],
)
def test_blocks_partition_every_matrix_exactly(shape, bs):
    grid = block_grid(shape, bs)
    cover = torch.zeros(shape, dtype=torch.int32)
    for r0, r1, c0, c1 in grid:
        assert 0 <= r0 < r1 <= shape[0] and 0 <= c0 < c1 <= shape[1]
        assert r1 - r0 <= bs and c1 - c0 <= bs
        cover[r0:r1, c0:c1] += 1
    assert (cover == 1).all()  # every element in exactly one block


def test_a_single_block_when_block_size_covers_both_dimensions():
    assert block_grid((1376, 512), 1376) == [(0, 1376, 0, 512)]
    assert len(block_grid((1376, 512), 1024)) == 2
    assert len(block_grid((1376, 1376), 1024)) == 4
    p = H.make_params([(32, 16)])
    opt = ScheduledShampoo(p, **H.cfg(block_size=32))
    H.run(opt, p, 1, [(32, 16)])
    st = opt.state[p[0]]
    assert [t.shape for t in st["L"]] == [(32, 32)] and [t.shape for t in st["R"]] == [(16, 16)]
    opt2 = ScheduledShampoo(H.make_params([(32, 16)]), **H.cfg(block_size=16))
    q = opt2.param_groups[0]["params"]
    H.run(opt2, q, 1, [(32, 16)])
    assert [t.shape for t in opt2.state[q[0]]["L"]] == [(16, 16)] * 2


# ---- between events nothing is replaced -------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("arm,K", [("F", 5), ("P", 8), ("J", 8), ("S", 8)])
def test_stored_preconditioner_is_unchanged_between_events_bitwise(device, arm, K):
    shapes = [(16, 16), (24, 12)]
    p = H.make_params(shapes, device=device)
    opt = ScheduledShampoo(p, **H.cfg(arm=arm, K=K, window=64, block_size=16, schedule_seed=5))
    sched = EventSchedule(ScheduleSpec(arm, K, None, 64, 4, 5))
    prev = None
    changed_at_event = 0
    for t in range(40):
        H.feed(p, t, shapes)
        opt.step()
        snap = {k: v for k, v in H.flat_state(opt).items() if k.split("/", 2)[1] in STORED}
        if prev is not None:
            if sched.is_event(t):
                assert any(not H.same(snap[k], prev[k]) for k in snap if "/P" in k)
                changed_at_event += 1
            else:
                assert H.diff_keys(snap, prev) == [], (t, H.diff_keys(snap, prev)[:3])
        prev = snap
    assert changed_at_event >= 4


def test_event_decomposes_the_current_factors_which_contain_the_current_gradient():
    shapes = [(12, 20)]
    p = H.make_params(shapes)
    opt = ScheduledShampoo(p, **H.cfg(arm="F", K=3, block_size=8))
    for t in range(7):
        H.feed(p, t, shapes)
        opt.step()
        if t % 3 == 0:  # an event step: P is the root inverse of the L / R this very step produced
            st = opt.state[p[0]]
            for i in range(len(st["L"])):
                for side, pk in (("L", "PL"), ("R", "PR")):
                    lam, vec, _ = eigh_descending(st[side][i])
                    want = root_inverse_from_eigens(lam, vec, 4, 1e-8)
                    assert torch.equal(st[pk][i], want)


# ---- optimizer bookkeeping equals the schedule module ------------------------------------------
@pytest.mark.parametrize(
    "arm,K,seed",
    [
        ("F", 4, 0),
        ("P", 4, 0),
        ("J", 4, 3),
        ("S", 8, 0),
        ("Pbal", 4, 0),
        ("every", 1, 0),
        ("F", 10, 0),
    ],
)
def test_ages_events_and_counts_match_the_schedule_module(arm, K, seed):
    shapes = [(8, 8), (8, 16)]
    p = H.make_params(shapes)
    opt = ScheduledShampoo(p, **H.cfg(arm=arm, K=K, window=32, schedule_seed=seed, block_size=8))
    sched = EventSchedule(ScheduleSpec(arm, K, None, 32, 4, seed))
    n = 75
    ages, flags = sched.ages(n), [sched.is_event(t) for t in range(n)]
    seen_events = 0
    for t in range(n):
        H.feed(p, t, shapes)
        opt.step()
        rep = opt.last_step
        assert rep["sched_step"] == t and rep["event"] == flags[t] and rep["age"] == ages[t]
        seen_events += int(flags[t])
        assert rep["n_events"] == seen_events == (sched.events(t + 1).size)
        assert rep["step"] == t + 1
    assert opt.counters.event_steps == int(sum(flags)) == len(sched.events(n))
    assert opt.counters.steps == n


def test_report_flow_events_are_always_reported_other_steps_every_nth():
    p = H.make_params([(8, 8)])
    opt = ScheduledShampoo(p, **H.cfg(arm="F", K=4))
    assert opt.pop_report() is None
    opt.configure_diagnostics(every=3)
    got = []
    for t in range(12):
        H.feed(p, t, [(8, 8)])
        opt.step()
        r = opt.pop_report()
        got.append(None if r is None else (r["sched_step"], r["event"]))
    # events (schedule steps 0, 4, 8) plus every 3rd completed step (3, 6, 9, 12 completed = schedule steps 2, 5, 8, 11)
    assert [g[0] for g in got if g] == [0, 2, 4, 5, 8, 11]


# ---- the first update is the same in every arm --------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
def test_first_update_is_identical_across_arms_and_repairs(device):
    shapes = H.SHAPES
    arms = [
        {"arm": "F", "K": 8},
        {"arm": "P", "K": 8, "window": 64},
        {"arm": "J", "K": 8, "window": 64, "schedule_seed": 9},
        {"arm": "S", "K": 8},
        {"arm": "Pbal", "K": 8, "window": 64},
        {"arm": "every", "K": 1},
        {"arm": "F", "K": 8, "repair": "qr_full"},
        {"arm": "F", "K": 8, "repair": "qr_basis"},
    ]
    results = []
    for kw in arms:
        p = H.make_params(shapes, device=device)
        opt = ScheduledShampoo(p, **H.cfg(**kw))
        H.run(opt, p, 1, shapes)
        results.append([x.detach().clone() for x in p])
    for r in results[1:]:
        assert all(torch.equal(x, y) for x, y in zip(results[0], r))
    assert not torch.equal(results[0][0], H.make_params(shapes, device=device)[0])  # it did update


# ---- R_t ----------------------------------------------------------------------------------------
def test_r_t_formula_on_a_tiny_case():
    shape, bs = (4, 6), 4  # blocks: (4 x 4), (4 x 2)
    p = H.make_params([shape])
    opt = ScheduledShampoo(p, **H.cfg(arm="F", K=3, block_size=bs))
    opt.attach_names({id(p[0]): ("layers.0.q_proj", "attn_q")})
    old = None
    for t in range(4):
        H.feed(p, t, [shape])
        if t == 3:  # an event with an old preconditioner
            old = {k: [x.clone() for x in opt.state[p[0]][k]] for k in ("PL", "PR")}
        opt.step()
    st = opt.state[p[0]]
    rep = opt.last_step["r_t"]
    m, new = st["exp_avg"], st
    rs, dsq, osq = [], 0.0, 0.0
    for i, (r0, r1, c0, c1) in enumerate(block_grid(shape, bs)):
        mb = m[r0:r1, c0:c1].double()
        d_old = old["PL"][i].double() @ mb @ old["PR"][i].double()
        d_new = new["PL"][i].double() @ mb @ new["PR"][i].double()
        a, b = float((d_new - d_old).norm()), float(d_old.norm())
        rs.append(a / (b + 1e-12))
        dsq, osq = dsq + a * a, osq + b * b
    assert rep["n_blocks"] == 2
    assert rep["max"] == pytest.approx(max(rs), rel=1e-4)
    assert rep["median"] == pytest.approx(sum(rs) / 2, rel=1e-4)  # median of two
    assert rep["by_param"]["layers.0.q_proj"] == pytest.approx(
        dsq**0.5 / (osq**0.5 + 1e-12), rel=1e-4
    )
    assert rep["by_role"]["attention"]["max"] == pytest.approx(max(rs), rel=1e-4)
    assert opt.last_step["event"] and opt.last_step["age"] == 0


def test_r_t_is_absent_at_the_first_event_and_off_when_disabled():
    p = H.make_params([(8, 8)])
    opt = ScheduledShampoo(p, **H.cfg(arm="F", K=2))
    H.run(opt, p, 1, [(8, 8)])
    assert "r_t" not in opt.last_step  # nothing to compare with yet
    H.run(opt, p, 1, [(8, 8)], start=1)
    assert "r_t" not in opt.last_step  # not an event
    H.run(opt, p, 1, [(8, 8)], start=2)
    assert opt.last_step["r_t"]["max"] > 0
    opt.configure_diagnostics(r_t=False)
    H.run(opt, p, 2, [(8, 8)], start=3)
    assert "r_t" not in opt.last_step


def test_summarise_r_aggregation():
    blocks = [
        ("a", "attention", 0, 4.0, 16.0),
        ("a", "attention", 1, 9.0, 36.0),
        ("b", "mlp", 0, 1.0, 1.0),
    ]
    out = summarise_r(blocks)
    assert out["max"] == pytest.approx(1.0) and out["n_blocks"] == 3
    assert out["by_param"]["a"] == pytest.approx((13**0.5) / (52**0.5))
    assert out["by_role"]["mlp"]["median"] == pytest.approx(1.0)


# ---- update RMS, timing, counters ---------------------------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
def test_update_rms_timing_and_counters(device):
    shapes = [(16, 16), (24, 12)]
    p = H.make_params(shapes, device=device)
    opt = ScheduledShampoo(p, **H.cfg(arm="F", K=3, block_size=16))
    opt.attach_names(
        {id(p[0]): ("layers.0.q_proj", "attn_q"), id(p[1]): ("layers.0.up_proj", "mlp_up")}
    )
    opt.configure_diagnostics(timing=True, update_rms=True)
    H.run(opt, p, 7, shapes)
    rep = opt.last_step
    assert set(rep["update_rms"]) == {"attention", "mlp"} and all(
        v > 0 for v in rep["update_rms"].values()
    )
    assert set(rep["times"]) >= {"factor", "apply"} and all(v >= 0 for v in rep["times"].values())
    c = opt.cost_counters()
    assert c["steps"] == 7 and c["event_steps"] == 3  # steps 0, 3, 6
    assert c["eigh_matrices"] == 3 * (2 + 4)  # per event: L and R of (1 + 2) blocks... two params
    assert c["eigh_seconds"] > 0 and c["factor_seconds"] > 0 and c["apply_seconds"] > 0
    assert c["qr_matrices"] == 0 and c["eigh_fallbacks"] == 0


# ---- failures -----------------------------------------------------------------------------------
@pytest.mark.parametrize("stage_repair", ["none", "qr_full"])
def test_nonfinite_factor_raises_a_defined_error_before_any_parameter_is_written(stage_repair):
    shapes = [(8, 8), (8, 8)]
    p = H.make_params(shapes)
    opt = ScheduledShampoo(p, **H.cfg(arm="F", K=3, repair=stage_repair))
    opt.attach_names({id(p[0]): ("a", "attn_q"), id(p[1]): ("b", "attn_k")})
    H.run(opt, p, 2, shapes)  # steps 0 (event), 1
    before = [x.detach().clone() for x in p]
    st = opt.state[p[1]]
    steps_before = (st["step"], st["sched_step"])
    st["L"][0][0, 0] = float("nan")
    H.feed(p, 2, shapes)  # step 2 is not an event; with qr_full the repair sees the NaN
    if stage_repair == "none":
        opt.step()  # no event, nothing decomposed: the NaN only reaches the update
        return
    with pytest.raises(RefreshError) as err:
        opt.step()
    assert err.value.stage == "qr" and err.value.param == "b"
    assert all(torch.equal(x, y) for x, y in zip(p, before))  # no parameter was written
    assert (st["step"], st["sched_step"]) == steps_before  # the counters did not advance


def test_nonfinite_at_an_event_raises_refresh_error():
    shapes = [(8, 8)]
    p = H.make_params(shapes)
    opt = ScheduledShampoo(p, **H.cfg(arm="F", K=3))
    H.run(opt, p, 3, shapes)  # steps 0, 1, 2
    before = p[0].detach().clone()
    opt.state[p[0]]["R"][0][1, 1] = float("inf")  # the next step (3) is an event
    H.feed(p, 3, shapes)
    with pytest.raises(RefreshError) as err:
        opt.step()
    assert err.value.stage == "eigh" and "step" in str(err.value) and torch.equal(p[0], before)


def test_matmul_precision_is_highest_inside_and_restored_after():
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        with matmul_highest():
            assert torch.get_float32_matmul_precision() == "highest"
        assert torch.get_float32_matmul_precision() == "high"
        p = H.make_params([(8, 8)])
        opt = ScheduledShampoo(p, **H.cfg())
        H.run(opt, p, 2, [(8, 8)])
        assert torch.get_float32_matmul_precision() == "high"  # the step restored it
    finally:
        torch.set_float32_matmul_precision(prev)

"""The offline shadow observer: shadows against online lowrank(r) runs, the reference, per-step
features, measurement-only, files, the window table."""

import json
from pathlib import Path

import h08_helpers as T
import numpy as np
import pytest
import torch

from physopt.optim import OptimizerStepError
from physopt.optim import h08_history as H
from physopt.optim import h08_windows as W
from physopt.optim.h08_observer import CountSketch, ObserverError

RANKS = (4, 8, 16, 32)


def run_stream(matrix, steps, *, dtype=torch.float32, lr=T.REF_LR, requests=None, stream=None):
    adapter, comp, opt = T.build(matrix, dtype=dtype)
    for t in range(steps):
        if requests and t in requests:
            comp.request_history(*requests[t])
        T.feed(adapter, comp, t, lr=lr, **(stream or {}))
    return adapter, comp, opt


def obs_of(opt, name=T.FULL0):
    return opt.state[opt._by_name[name]]["obs"]


def flushed(comp, tmp_path, steps, name="run"):
    d = tmp_path / name
    comp.flush_observer(d, steps)
    return W.load_observer([d])


# ---------------------------------------------------------------------------------------------
def test_shadow_cosine_is_one_when_the_rank_is_the_smaller_side(tmp_path):
    _, comp, _ = run_stream(
        T.extras(observer=T.observer_config(ranks=(8, 32))), 17, dtype=torch.float64
    )
    o = flushed(comp, tmp_path, 17)
    full = o.ranks.index(32)
    assert np.all(o.fields["cos"][:, :, full] > 1 - 1e-10)
    assert np.all(o.fields["relerr"][:, :, full] < 1e-9)
    assert np.all(o.fields["resid"][:, :, full] < 1e-9)
    small = o.ranks.index(8)
    assert np.all(
        o.fields["cos"][1:, :, small] < 1 - 1e-6
    )  # a real compression does differ (update 0 has no history)


@pytest.mark.parametrize("rank", [4, 8, 16])
def test_shadow_equals_an_online_lowrank_run_on_the_same_gradient_stream(rank):
    """The offline/online consistency the window labels rely on: same gradients, same seeds, the shadow's
    basis and momentum are the online run's, update after update, across refreshes (K = 4)."""
    on_adapter, on_comp, on_opt = T.build(
        T.extras({T.DOWN0: ("lowrank", rank), T.DOWN1: ("full", 0)})
    )
    ob_adapter, ob_comp, ob_opt = T.build(T.extras(observer=T.observer_config(ranks=RANKS)))
    for t in range(22):
        T.feed(on_adapter, on_comp, t)
        T.feed(ob_adapter, ob_comp, t)
        online = on_opt.state[on_adapter.parameter(T.FULL0)]
        shadow = obs_of(ob_opt)["shadows"][rank]
        assert torch.equal(online["U"], shadow["U"]), t
        assert torch.equal(online["M"], shadow["M"]), t
    # and the other matrix's shadows are its own, with its own parameter index
    other = on_opt.state[on_adapter.parameter(T.FULL1)]
    assert "U" not in other
    assert not torch.equal(
        obs_of(ob_opt, T.FULL0)["shadows"][rank]["U"], obs_of(ob_opt, T.FULL1)["shadows"][rank]["U"]
    )


def test_a_shadow_is_not_a_prefix_of_a_larger_basis():
    _, _, opt = run_stream(T.extras(observer=T.observer_config(ranks=(4, 8))), 5)
    sh = obs_of(opt)["shadows"]
    assert not torch.allclose(sh[8]["U"][:, :4], sh[4]["U"], atol=1e-3)


def test_run_columns_of_a_compressed_run_equal_its_shadow_of_that_rank(tmp_path):
    matrix = T.extras(
        {T.DOWN0: ("lowrank", 8), T.DOWN1: ("lowrank", 16)}, observer=T.observer_config(ranks=RANKS)
    )
    _, comp, _ = run_stream(matrix, 18)
    o = W.load_observer([_flush(comp, tmp_path, 18)])
    f = o.fields
    for j, rank in enumerate((8, 16)):
        k = o.ranks.index(rank)
        assert np.array_equal(f["run_cos"][:, j], f["cos"][:, j, k])
        assert np.array_equal(f["run_relerr"][:, j], f["relerr"][:, j, k])
        assert np.array_equal(f["run_resid"][:, j], f["resid"][:, j, k])
        assert np.all(f["run_mode"][:, j] == 1) and np.all(f["run_rank"][:, j] == rank)
    # the shared reference is the run's own gradient flow: a lowrank run differs from it
    assert f["run_cos"][5:, 0].min() < 1.0


def _flush(comp, tmp_path, steps, name="run"):
    d = tmp_path / name
    comp.flush_observer(d, steps)
    return d


def test_reference_follows_the_same_gradient_flow_as_a_full_momentum_run():
    full_a, full_comp, full_opt = T.build(T.extras())
    cmp_a, cmp_comp, cmp_opt = T.build(
        T.extras(
            {T.DOWN0: ("lowrank", 8), T.DOWN1: ("mlorc", 8)}, observer=T.observer_config(ranks=(4,))
        )
    )
    for t in range(15):
        T.feed(full_a, full_comp, t)
        T.feed(cmp_a, cmp_comp, t)
        for name in (T.FULL0, T.FULL1):
            ref = obs_of(cmp_opt, name)["ref"]
            assert torch.equal(ref, full_opt.state[full_a.parameter(name)]["M"]), (t, name)


def test_a_full_momentum_run_stores_no_reference_of_its_own():
    _, _, opt = run_stream(T.extras(observer=T.observer_config(ranks=(4, 8))), 6)
    obs = obs_of(opt)
    assert "ref" not in obs and set(obs["shadows"]) == {4, 8}


def test_the_observer_never_reaches_the_update():
    for history in (
        None,
        {T.DOWN0: ("lowrank", 8), T.DOWN1: ("mlorc", 8)},
        {T.DOWN0: ("none", 0), T.DOWN1: ("lowrank", 16)},
    ):
        on, _, on_opt = run_stream(T.extras(history, observer=T.observer_config(ranks=RANKS)), 14)
        off, _, off_opt = run_stream(T.extras(history), 14)
        for n, p in on.named_parameters():
            assert torch.equal(p, off.parameter(n)), (history, n)
        for name in (T.FULL0, T.FULL1):
            a = {k: v for k, v in on_opt.state[on.parameter(name)].items() if k != "obs"}
            b = off_opt.state[off.parameter(name)]
            assert a.keys() == b.keys()
            assert all(
                torch.equal(a[k], b[k]) if isinstance(a[k], torch.Tensor) else a[k] == b[k]
                for k in a
            )


def test_observer_off_adds_nothing():
    adapter, comp, opt = T.build(T.extras())
    T.feed(adapter, comp, 0)
    assert opt.observer is None and "obs" not in opt.state[adapter.parameter(T.FULL0)]
    assert "observer" not in comp.metrics()["h08_rowcol"]
    assert comp.flush_observer("/nonexistent/never-written", 1) == []


def test_observer_bytes_are_reported_separately_from_the_optimizer_state():
    adapter, comp, _opt = T.build(T.extras(observer=T.observer_config(ranks=(4, 8))))
    plain, pcomp, _popt = T.build(T.extras())
    for t in range(3):
        T.feed(adapter, comp, t)
        T.feed(plain, pcomp, t)
    m, n = 32, 64
    met = comp.metrics()["h08_rowcol"]
    # shadows U (m x r) and M (r x n) for r in {4, 8}, the previous sketch (16)
    per_matrix = 4 * (sum(r * (m + n) for r in (4, 8)) + 16)
    assert met["observer"]["state_bytes"] == 2 * per_matrix
    assert met["state_bytes_total"] == pcomp.metrics()["h08_rowcol"]["state_bytes_total"]
    assert met["observer"]["sketch_matrix_bytes"] == 4 * 16 * (m * n)
    # a compressed run also holds the dense reference
    c, ccomp, _ = T.build(
        T.extras(
            {T.DOWN0: ("lowrank", 4), T.DOWN1: ("full", 0)}, observer=T.observer_config(ranks=(4,))
        )
    )
    for t in range(2):
        T.feed(c, ccomp, t)
    assert ccomp.metrics()["h08_rowcol"]["observer"]["state_bytes"] == 4 * (
        4 * (m + n) + 16
    ) + 4 * m * n + 4 * (4 * (m + n) + 16)


# ---------------------------------------------------------------------------------------------
# what is recorded
# ---------------------------------------------------------------------------------------------
def precond_from_state(opt, name, t):
    """P_t from the optimizer's own R, C after update t - 1 (so t = n + 1 here)."""
    st = opt.state[opt._by_name[name]]
    bias = 1 - 0.95**t
    rh, ch = st["R"] / bias, st["C"] / bias
    return 1.0 / ((torch.outer(rh, ch) / (rh.mean() + 1e-30)).sqrt() + 1e-8)


def test_per_step_features_against_independent_computation(tmp_path):
    """cos / relerr / residual / norms / lost history / pre-refresh residual of every shadow, recomputed
    from the stream, the optimizer's own P_t and an independent running full momentum (FP64)."""
    K = 4
    adapter, comp, opt = T.build(
        T.extras(K=K, observer=T.observer_config(ranks=(4, 16))), dtype=torch.float64
    )
    adapter.parameter(T.FULL0)
    ref = torch.zeros(32, 64, dtype=torch.float64)
    expect = {r: {} for r in (4, 16)}
    prev_sketch = None
    cs = CountSketch(32 * 64, 16, 2026, device=torch.device("cpu"), dtype=torch.float64)
    for t in range(2 * K + 3):
        g = T.grad_stream(adapter, t)[T.FULL0]
        before = (
            {r: obs_of(opt)["shadows"].get(r) for r in (4, 16)} if t else {r: None for r in (4, 16)}
        )
        before = {
            r: (None if b is None else {k: v.clone() for k, v in b.items()})
            for r, b in before.items()
        }
        T.feed(adapter, comp, t)
        pre = precond_from_state(opt, T.FULL0, t + 1)
        v_ref = 0.1 * g + 0.9 * ref
        a = pre * v_ref
        sh = obs_of(opt)["shadows"]
        for r in (4, 16):
            u = sh[r]["U"]
            if t % K == 0:  # refresh: transport (or the first projection), then V
                old = before[r]
                m_t = u.T @ ref if old is None else (u.T @ old["U"]) @ old["M"]
                lost = (
                    (ref - u @ (u.T @ ref)).norm()
                    if old is None
                    else (old["U"] @ old["M"] - u @ (u.T @ old["U"] @ old["M"])).norm()
                )
                pre_res = (
                    float("nan")
                    if old is None
                    else float((g - old["U"] @ (old["U"].T @ g)).norm() / g.norm())
                )
            else:
                m_t, lost, pre_res = before[r]["M"], float("nan"), float("nan")
                assert torch.equal(u, before[r]["U"])
            v_r = 0.1 * g + 0.9 * (u @ m_t)
            b = pre * v_r
            expect[r][t] = {
                "cos": float((a * b).sum() / (a.norm() * b.norm())),
                "relerr": float((b - a).norm() / a.norm()),
                "resid": float((g - u @ (u.T @ g)).norm() / g.norm()),
                "resid_pre": pre_res,
                "lost": float(lost),
            }
        sk = cs(g)
        expect["dsk"] = expect.get("dsk", {})
        expect["dsk"][t] = (
            float("nan")
            if prev_sketch is None
            else float(1 - (sk @ prev_sketch) / (sk.norm() * prev_sketch.norm()))
        )
        expect["gnorm"] = expect.get("gnorm", {})
        expect["gnorm"][t] = float(g.norm())
        expect.setdefault("pv_ref", {})[t] = float(a.norm())
        prev_sketch = sk
        ref = v_ref
    o = flushed(comp, tmp_path, 2 * K + 3)
    for j, r in enumerate((4, 16)):
        k = o.ranks.index(r)
        for key in ("cos", "relerr", "resid", "resid_pre", "lost"):
            got = o.fields[key][:, 0, k]
            want = np.array([expect[r][t][key] for t in range(2 * K + 3)])
            assert np.allclose(got, want, rtol=1e-9, atol=1e-11, equal_nan=True), (r, key)
    for key in ("dsk", "gnorm", "pv_ref"):
        want = np.array([expect[key][t] for t in range(2 * K + 3)])
        assert np.allclose(o.fields[key][:, 0], want, rtol=1e-9, atol=1e-11, equal_nan=True), key
    # NaN exactly where nothing was measured: the pre-refresh residual needs an old basis
    pre = o.fields["resid_pre"][:, 0, 0]
    assert np.isnan(pre[0]) and not np.isnan(pre[K]) and np.isnan(pre[K + 1])
    assert np.isnan(o.fields["dsk"][0, 0]) and not np.isnan(o.fields["dsk"][1, 0])
    ms = o.fields["refresh_ms"][:, 0, 0]
    assert np.all(ms[::K] >= 0) and np.all(np.isnan(ms[1::K]))


def test_countsketch_is_a_fixed_signed_hash_and_the_direction_change_is_one_minus_cosine():
    n = 40 * 24
    cs = CountSketch(n, 16, 2026, device=torch.device("cpu"), dtype=torch.float32)
    cs2 = CountSketch(n, 16, 2026, device=torch.device("cpu"), dtype=torch.float32)
    other = CountSketch(n, 16, 2027, device=torch.device("cpu"), dtype=torch.float32)
    x = torch.randn(40, 24, generator=torch.Generator().manual_seed(1))
    assert torch.equal(cs(x), cs2(x)) and not torch.equal(cs(x), other(x))
    assert cs(x).shape == (16,)
    # every element lands in exactly one bucket with sign +-1
    assert torch.all((cs.mat != 0).sum(dim=0) == 1) and set(cs.mat.unique().tolist()) == {
        -1.0,
        0.0,
        1.0,
    }
    y = torch.randn(40, 24, generator=torch.Generator().manual_seed(2))
    assert torch.allclose(cs(x + 2 * y), cs(x) + 2 * cs(y), atol=1e-5)
    e = torch.zeros(40, 24)
    e[3, 5] = 1.0
    assert cs(e).abs().sum() == 1.0 and cs(e).abs().max() == 1.0
    # an unchanged gradient direction has change 0, the opposite one 2
    assert float(1 - H.cosine(cs(x), cs(3 * x))) == pytest.approx(0.0, abs=1e-6)
    assert float(1 - H.cosine(cs(x), cs(-x))) == pytest.approx(2.0, abs=1e-6)


def test_the_observer_must_start_at_a_refresh_step_or_from_a_checkpoint_that_holds_it():
    adapter, comp, _opt = T.build(T.extras(K=4))
    for t in range(6):
        T.feed(adapter, comp, t)
    state = comp.state_dict()
    adapter2, comp2, _opt2 = T.build(T.extras(K=4, observer=T.observer_config(ranks=(4,))))
    comp2.load_state_dict(state)
    with pytest.raises(OptimizerStepError, match="must start at a refresh step") as err:
        T.feed(adapter2, comp2, 6)
    assert isinstance(err.value.__cause__, ObserverError)


@pytest.mark.parametrize("from_zero", [False, True])
def test_shadows_started_from_a_full_checkpoint_project_the_reference_or_start_empty(
    from_zero, tmp_path
):
    K = 4
    adapter, comp, opt = T.build(T.extras(K=K, seed=3), dtype=torch.float64)
    for t in range(8):
        T.feed(adapter, comp, t)
    state = comp.state_dict()
    m_pre = opt.state[adapter.parameter(T.FULL0)]["M"].clone()
    adapter2, comp2, opt2 = T.build(
        T.extras(K=K, seed=3, observer=T.observer_config(ranks=(8,), from_zero=from_zero)),
        dtype=torch.float64,
    )
    with torch.no_grad():
        for n, p in adapter2.named_parameters():
            p.copy_(adapter.parameter(n))
    comp2.load_state_dict(state)
    g8 = T.grad_stream(adapter2, 8)[T.FULL0]
    T.feed(adapter2, comp2, 8)  # update 8 is a refresh step: the shadows are born here
    idx = adapter2.names().index(T.FULL0)
    u = H.range_basis(g8, 8, H.refresh_seed(3, idx, 2), 8)
    hist = torch.zeros_like(m_pre) if from_zero else u @ (u.T @ m_pre)
    v = 0.1 * g8 + 0.9 * hist
    sh = obs_of(opt2)["shadows"][8]
    assert torch.allclose(sh["U"], u) and torch.allclose(sh["M"], u.T @ v, rtol=1e-12, atol=1e-14)
    o = flushed(comp2, tmp_path, 9)
    assert o.steps.tolist() == [8]
    assert o.fields["lost"][0, 0, 0] == pytest.approx(
        float((m_pre - u @ (u.T @ m_pre)).norm()), rel=1e-9
    )


def test_files_chunks_and_metadata(tmp_path):
    adapter, comp, _opt = T.build(T.extras(observer=T.observer_config(ranks=(4, 8))))
    d = tmp_path / "run"
    for t in range(5):
        T.feed(adapter, comp, t)
    files = comp.flush_observer(d, 5)
    assert [Path(f).name for f in files] == ["obs-000000-000004.npz"]
    for t in range(5, 9):
        T.feed(adapter, comp, t)
    comp.flush_observer(d, 9)
    assert sorted(p.name for p in (d / "observer").iterdir()) == [
        "meta.json",
        "obs-000000-000004.npz",
        "obs-000005-000008.npz",
    ]
    meta = json.loads((d / "observer" / "meta.json").read_text())
    assert meta["matrices"] == [T.FULL0, T.FULL1] and meta["ranks"] == [4, 8]
    assert [(c["first"], c["last"], c["rows"]) for c in meta["chunks"]] == [(0, 4, 5), (5, 8, 4)]
    assert (
        meta["observer_seconds"] > 0 and meta["refresh_interval"] == 4 and meta["sketch_dim"] == 16
    )
    o = W.load_observer([d])
    assert len(o) == 9 and o.steps.tolist() == list(range(9))
    assert o.fields["cos"].shape == (9, 2, 2) and o.fields["sketch"].shape == (9, 2, 16)
    assert o.fields["cos"].dtype == np.float32 and o.fields["run_mode"].dtype == np.int8
    # nothing buffered is written twice and the buffer is empty after a flush
    assert comp.flush_observer(d, 9) == []
    assert comp.metrics()["h08_rowcol"]["observer"]["rows_buffered"] == 0
    # rows of updates that were never committed are dropped, not written
    for t in range(9, 12):
        T.feed(adapter, comp, t)
    comp.flush_observer(d, 10)
    assert W.load_observer([d]).steps.tolist() == list(range(10))


def test_trial_steps_that_are_rolled_back_leave_no_rows(tmp_path):
    runner = T.make_runner(T.extras(observer=T.observer_config(ranks=(4, 8))))
    T.train(runner, 6)
    before = T.digests(runner)
    with runner.shadow():
        runner.train_step()
        runner.train_step()
    after = T.digests(runner)
    # only the shadow-step counter keeps what happened; the observer state is rolled back with the rest
    assert after.pop("clock")["shadow_steps"] == 2 and before.pop("clock")["shadow_steps"] == 0
    assert after == before
    T.train(runner, 4)
    runner.optimizer.flush_observer(tmp_path / "run", runner.clock.successful_steps)
    o = W.load_observer([tmp_path / "run"])
    assert o.steps.tolist() == list(range(10))
    # the rows equal those of a run that never took the trial steps
    plain = T.make_runner(T.extras(observer=T.observer_config(ranks=(4, 8))))
    T.train(plain, 10)
    plain.optimizer.flush_observer(tmp_path / "plain", 10)
    p = W.load_observer([tmp_path / "plain"])
    for key in ("cos", "resid", "gnorm", "dsk", "sketch"):
        assert np.array_equal(o.fields[key], p.fields[key], equal_nan=True), key


# ---------------------------------------------------------------------------------------------
# window table
# ---------------------------------------------------------------------------------------------
def synthetic(T_=1100, M=2, ranks=(8, 16), seed=0, start=0):
    rng = np.random.default_rng(seed)
    R = len(ranks)
    f = {
        "cos": rng.uniform(0.5, 1.0, (T_, M, R)),
        "relerr": rng.uniform(0.0, 0.8, (T_, M, R)),
        "resid": rng.uniform(0.0, 1.0, (T_, M, R)),
        "gnorm": rng.uniform(0.5, 2.0, (T_, M)),
        "dsk": rng.uniform(0.0, 2.0, (T_, M)),
    }
    names = [f"m{j}" for j in range(M)]
    return W.Observation(
        np.arange(start, start + T_), names, list(ranks), {n: [512, 1376] for n in names}, 128, f
    )


def test_window_table_follows_the_definitions():
    o = synthetic()
    tab = W.window_table(o)
    t0s = [512, 640, 768, 896, 972 - 972 % 128]  # 512 .. 896 (a window of 128 needs t0 <= 972)
    t0s = [t for t in t0s if t + 128 <= 1100]
    assert sorted(set(tab["t0"].tolist())) == [512, 640, 768, 896]
    assert len(tab["t0"]) == 2 * 2 * 4 and tab["matrix"].tolist()[:4] == [0, 0, 0, 0]
    f = o.fields
    for row in range(len(tab["t0"])):
        j, rank, t0 = int(tab["matrix"][row]), int(tab["rank"][row]), int(tab["t0"][row])
        k = o.ranks.index(rank)
        assert tab["e_now"][row] == f["resid"][t0 - 1, j, k]
        assert tab["e_4"][row] == pytest.approx(
            np.mean([f["resid"][t0 - 1 - i * 128, j, k] for i in range(4)])
        )
        assert tab["dsk"][row] == pytest.approx(f["dsk"][t0 - 128 : t0, j].mean())
        assert tab["log2rho"][row] == pytest.approx(np.log2(rank / 512))
        assert tab["gnorm"][row] == f["gnorm"][t0 - 1, j]
        assert tab["cos_w"][row] == pytest.approx(f["cos"][t0 : t0 + 128, j, k].mean())
        assert tab["rel_w"][row] == pytest.approx(f["relerr"][t0 : t0 + 128, j, k].mean())
    assert "fail" not in tab  # the threshold is not fixed here
    tab = W.window_table(o, threshold=0.8)
    assert np.array_equal(tab["fail"], (tab["cos_w"] < 0.8).astype(np.int8))


def test_window_table_needs_a_full_window_and_history():
    with pytest.raises(W.WindowError):
        W.window_table(synthetic(T_=600))
    tab = W.window_table(synthetic(T_=640 + 128 - 1))  # one update short of the window of t0 = 640
    assert sorted(set(tab["t0"].tolist())) == [512]
    tab = W.window_table(
        synthetic(T_=1000, start=300)
    )  # starts at update 300: e_4 needs t0 >= 685 -> 768
    assert min(tab["t0"]) == 768


def test_window_table_from_real_observer_files(tmp_path):
    adapter, comp, _opt = T.build(T.extras(K=2, observer=T.observer_config(ranks=(4, 8))))
    for t in range(40):
        T.feed(adapter, comp, t)
    comp.flush_observer(tmp_path / "run", 40)
    o = W.load_observer([tmp_path / "run"])
    tab = W.window_table(o, first=8, interval=4, window=4)
    assert tab["t0"].min() == 16 and tab["t0"].max() == 36
    assert np.isfinite(tab["cos_w"]).all() and np.isfinite(tab["e_4"]).all()


def test_runs_resumed_from_a_checkpoint_are_stitched_by_update(tmp_path):
    adapter, comp, _opt = T.build(T.extras(observer=T.observer_config(ranks=(4,))))
    for t in range(12):
        T.feed(adapter, comp, t)
        if t == 7:
            comp.flush_observer(tmp_path / "a", 8)
    comp.flush_observer(tmp_path / "a", 12)  # the interrupted run also wrote 8..11
    # a resumed run writes 8.. again in its own directory: the later directory wins
    adapter2, comp2, _ = T.build(T.extras(observer=T.observer_config(ranks=(4,))))
    for t in range(12):
        T.feed(adapter2, comp2, t)
    comp2.flush_observer(tmp_path / "b", 12)
    o = W.load_observer([tmp_path / "a", tmp_path / "b"])
    assert o.steps.tolist() == list(range(12))
    # a hole is an error
    comp3 = T.build(T.extras(observer=T.observer_config(ranks=(4,))))
    for t in range(3):
        T.feed(comp3[0], comp3[1], t)
    comp3[1].flush_observer(tmp_path / "c", 3)
    comp4 = T.build(T.extras(observer=T.observer_config(ranks=(4,))))
    for t in range(5):
        T.feed(comp4[0], comp4[1], t)
    comp4[1].flush_observer(tmp_path / "d", 5)
    # d holds 0..4; c holds 0..2: stitched fine. Remove the middle chunk of a copy to make a gap.
    gap = tmp_path / "gap"
    (gap / "observer").mkdir(parents=True)
    meta = json.loads((tmp_path / "d" / "observer" / "meta.json").read_text())
    meta["chunks"] = [{"file": "obs-000000-000004.npz", "first": 0, "last": 4, "rows": 5}]
    (gap / "observer" / "meta.json").write_text(json.dumps(meta))
    z = dict(np.load(tmp_path / "d" / "observer" / "obs-000000-000004.npz"))
    keep = np.array([0, 1, 3, 4])
    np.savez(gap / "observer" / "obs-000000-000004.npz", **{k: v[keep] for k, v in z.items()})
    with pytest.raises(W.WindowError, match="not contiguous"):
        W.load_observer([gap])

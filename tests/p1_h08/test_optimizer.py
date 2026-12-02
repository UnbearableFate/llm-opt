"""The h08_rowcol update: § 2.1 against a direct reference, factored P by hand, history modes,
refresh / transport, rank changes, byte accounting, configuration checks."""

import copy

import h08_helpers as T
import pytest
import torch

from physopt.optim import h08_history as H
from physopt.optim import h08_rowcol, registry
from physopt.optim.build import build_optimizer
from physopt.runtime.dist import DistEnv

BETA1, BETA2, EPS, EPS1, WD = 0.9, 0.95, 1e-8, 1e-30, 0.1


# ---------------------------------------------------------------------------------------------
# a direct reference of § 2.1 (FP64, written out per element where it is cheap to read)
# ---------------------------------------------------------------------------------------------
def reference(params0, grads, lr, *, hist="full", selected=(), wd_matrix=WD):
    """``hist`` is the history of the ``selected`` names: full | none. Returns the final parameters."""
    w = {n: p.detach().double().clone() for n, p in params0.items()}
    m = {n: torch.zeros_like(p) for n, p in w.items()}
    r = {n: torch.zeros(p.shape[0], dtype=torch.float64) for n, p in w.items() if p.ndim == 2}
    c = {n: torch.zeros(p.shape[1], dtype=torch.float64) for n, p in w.items() if p.ndim == 2}
    v = {n: torch.zeros_like(p) for n, p in w.items() if p.ndim == 1}
    for t, step in enumerate(grads, start=1):
        for n, p in w.items():
            g = step[n].double()
            bias = 1 - BETA2**t
            if p.ndim == 2:
                r[n] = BETA2 * r[n] + (1 - BETA2) * (g**2).mean(dim=1)
                c[n] = BETA2 * c[n] + (1 - BETA2) * (g**2).mean(dim=0)
                rh, ch = r[n] / bias, c[n] / bias
                vt = rh[:, None] * ch[None, :] / (rh.mean() + EPS1)
            else:
                v[n] = BETA2 * v[n] + (1 - BETA2) * g**2
                vt = v[n] / bias
            pre = 1.0 / (vt.sqrt() + EPS)
            if n in selected and hist == "none":
                vel = (1 - BETA1) * g
            else:
                vel = (1 - BETA1) * g + BETA1 * m[n]
                m[n] = vel
            wd = wd_matrix if p.ndim == 2 else 0.0
            w[n] = w[n] - lr * pre * vel - lr * wd * w[n]
    return w


def run_optimizer(matrix, steps, *, dtype=torch.float32, lr=1e-3, stream=None, requests=None):
    adapter, comp, opt = T.build(matrix, dtype=dtype)
    init = {n: p.detach().clone() for n, p in adapter.named_parameters()}
    seq = []
    for t in range(steps):
        if requests and t in requests:
            comp.request_history(*requests[t])
        g = T.grad_stream(adapter, t, **(stream or {}))
        seq.append(g)
        for n, grad in g.items():
            adapter.parameter(n).grad = grad
        comp.set_lr(lr)
        comp.step()
    return adapter, comp, opt, init, seq


# ---------------------------------------------------------------------------------------------
def test_full_mode_matches_the_direct_reference_on_a_tiny_model():
    adapter, _comp, _opt, init, seq = run_optimizer(T.extras(), 12)
    ref = reference(init, seq, 1e-3)
    for n, p in adapter.named_parameters():
        assert torch.allclose(p.double(), ref[n], rtol=2e-5, atol=2e-6), n
    # every parameter moved, vectors included
    assert all(not torch.equal(p, init[n]) for n, p in adapter.named_parameters())


def test_full_mode_in_fp64_agrees_to_rounding():
    adapter, _comp, _opt, init, seq = run_optimizer(T.extras(), 9, dtype=torch.float64)
    ref = reference(init, seq, 1e-3)
    for n, p in adapter.named_parameters():
        assert torch.allclose(p, ref[n], rtol=1e-12, atol=1e-13), n


def test_none_history_matches_the_reference_without_history():
    hist = {T.DOWN0: ("none", 0), T.DOWN1: ("none", 0)}
    adapter, _comp, opt, init, seq = run_optimizer(T.extras(hist), 10, dtype=torch.float64)
    ref = reference(init, seq, 1e-3, hist="none", selected=(T.FULL0, T.FULL1))
    for n, p in adapter.named_parameters():
        assert torch.allclose(p, ref[n], rtol=1e-12, atol=1e-13), n
    st = opt.state[adapter.parameter(T.FULL0)]
    assert {"M", "U", "Uf", "S", "Vh"}.isdisjoint(st)  # no history tensors at all
    assert opt.state_bytes(T.FULL0) == H.formula_bytes("none", 32, 64, 0, 8)  # FP64 state


def test_identity_basis_reproduces_full_momentum():
    """lowrank with r = m: U is an orthogonal 32 x 32 matrix, U Uᵀ = I, so the update is the
    full-momentum one (to rounding), across several refreshes."""
    hist = {T.DOWN0: ("lowrank", 32), T.DOWN1: ("lowrank", 32)}
    a, _, _, _init, _seq = run_optimizer(T.extras(hist), 13, dtype=torch.float64)
    b, _, _, _, _ = run_optimizer(T.extras(), 13, dtype=torch.float64)
    for n, p in a.named_parameters():
        assert torch.allclose(p, b.parameter(n), rtol=1e-10, atol=1e-12), n


def test_factored_preconditioner_matches_a_hand_computation():
    """A 2 x 3 matrix, β2 = 0.5, two steps; P read back from the first step (V = (1-β1) G, wd = 0)."""
    g1 = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    g2 = [[-2.0, 0.5, 1.0], [3.0, -1.0, 2.0]]
    beta2, eps, eps1 = 0.5, 1e-8, 1e-30
    rows, cols = [0.0, 0.0], [0.0, 0.0, 0.0]
    hand = []
    for t, g in enumerate((g1, g2), start=1):
        for i in range(2):
            rows[i] = beta2 * rows[i] + (1 - beta2) * sum(x * x for x in g[i]) / 3
        for j in range(3):
            cols[j] = beta2 * cols[j] + (1 - beta2) * sum(g[i][j] ** 2 for i in range(2)) / 2
        bias = 1 - beta2**t
        rh, ch = [x / bias for x in rows], [x / bias for x in cols]
        mean_r = sum(rh) / 2
        hand.append(
            [
                [1.0 / ((rh[i] * ch[j] / (mean_r + eps1)) ** 0.5 + eps) for j in range(3)]
                for i in range(2)
            ]
        )
    w = torch.nn.Parameter(torch.zeros(2, 3, dtype=torch.float64))
    cfg = h08_rowcol.merge_config(
        {"lr": 1.0, "betas": (0.9, beta2), "eps": eps, "weight_decay": 0.0}, T.extras({}, K=4)
    )
    opt = h08_rowcol.H08RowCol(
        [{"params": [w], "weight_decay": 0.0}],
        cfg,
        names={id(w): "w"},
        indices={id(w): 0},
        history={},
    )
    momentum = torch.zeros(2, 3, dtype=torch.float64)
    for t, g in enumerate((g1, g2)):
        before = w.detach().clone()
        w.grad = torch.tensor(g, dtype=torch.float64)
        opt.step()
        momentum = 0.1 * w.grad + 0.9 * momentum
        delta = (before - w.detach()) / momentum  # = P at this step (lr = 1)
        assert torch.allclose(delta, torch.tensor(hand[t], dtype=torch.float64), rtol=1e-12)


def test_vector_preconditioner_is_the_full_second_moment():
    w = torch.nn.Parameter(torch.zeros(4, dtype=torch.float64))
    cfg = h08_rowcol.merge_config(
        {"lr": 1.0, "betas": (0.9, 0.5), "eps": 1e-8, "weight_decay": 0.0}, T.extras({}, K=4)
    )
    opt = h08_rowcol.H08RowCol(
        [{"params": [w], "weight_decay": 0.0}],
        cfg,
        names={id(w): "b"},
        indices={id(w): 0},
        history={},
    )
    v = torch.zeros(4, dtype=torch.float64)
    momentum = torch.zeros(4, dtype=torch.float64)
    for t, g in enumerate(([1.0, -2.0, 0.5, 3.0], [0.2, 0.4, -0.6, 1.0]), start=1):
        before = w.detach().clone()
        w.grad = torch.tensor(g, dtype=torch.float64)
        opt.step()
        v = 0.5 * v + 0.5 * w.grad**2
        assert torch.allclose(opt.state[w]["v"], v)
        expect_p = 1.0 / ((v / (1 - 0.5**t)).sqrt() + 1e-8)
        # momentum without bias correction: V_t = 0.1 G_t + 0.9 M_{t-1}
        momentum = 0.1 * w.grad + 0.9 * momentum
        assert torch.allclose(before - w.detach(), expect_p * momentum, rtol=1e-12)


def test_decoupled_weight_decay_follows_the_groups():
    adapter, _comp, opt, _init, _seq = run_optimizer(T.extras(), 3, dtype=torch.float64)
    wds = {g["group_name"]: g["weight_decay"] for g in opt.param_groups}
    assert wds == {"decay": WD, "no_decay": 0.0}
    norms = [n for n, p in adapter.named_parameters() if p.ndim == 1]
    assert norms and all(p.ndim == 1 for p in opt.param_groups[1]["params"])


# ---------------------------------------------------------------------------------------------
# refresh, transport, requests
# ---------------------------------------------------------------------------------------------
def lowrank_history(rank, other=("full", 0)):
    return {T.DOWN0: ("lowrank", rank), T.DOWN1: other}


def test_refresh_builds_an_orthonormal_basis_of_exactly_r_columns_at_multiples_of_k():
    adapter, comp, opt = T.build(T.extras(lowrank_history(8), K=4))
    p = adapter.parameter(T.FULL0)
    seen = {}
    for t in range(10):
        T.feed(adapter, comp, t)
        st = opt.state[p]
        seen[t] = (st["U"].clone(), st["refreshes"])
        assert st["U"].shape == (32, 8) and st["M"].shape == (8, 64)
        assert torch.allclose(st["U"].mT @ st["U"], torch.eye(8), atol=1e-5)
    # the basis changes exactly after updates 0, 4 and 8 and stays in between
    assert torch.equal(seen[1][0], seen[0][0]) and torch.equal(seen[3][0], seen[0][0])
    assert not torch.equal(seen[4][0], seen[3][0]) and torch.equal(seen[7][0], seen[4][0])
    assert not torch.equal(seen[8][0], seen[7][0])
    assert [seen[t][1] for t in (0, 3, 4, 7, 8, 9)] == [1, 1, 2, 2, 3, 3]


def test_basis_is_reproducible_from_the_seeds_and_the_gradient():
    adapter, comp, opt = T.build(T.extras(lowrank_history(8), K=4, seed=5))
    p = adapter.parameter(T.FULL1)
    idx = adapter.names().index(T.FULL0)
    g0 = T.grad_stream(adapter, 0)[T.FULL0]
    T.feed(adapter, comp, 0)
    expect = H.range_basis(g0, 8, H.refresh_seed(5, idx, 0), 8)
    assert torch.equal(opt.state[adapter.parameter(T.FULL0)]["U"], expect)
    del p


def test_transport_at_a_refresh_follows_the_formula():
    adapter, comp, opt = T.build(T.extras(lowrank_history(8), K=4, seed=5), dtype=torch.float64)
    p = adapter.parameter(T.FULL0)
    idx = adapter.names().index(T.FULL0)
    for t in range(4):
        T.feed(adapter, comp, t)
    u_old, m_old = opt.state[p]["U"].clone(), opt.state[p]["M"].clone()
    g4 = T.grad_stream(adapter, 4)[T.FULL0]
    T.feed(adapter, comp, 4)  # a refresh step
    u_new = H.range_basis(g4, 8, H.refresh_seed(5, idx, 1), 8)
    moved = (u_new.T @ u_old) @ m_old  # M <- U_newᵀ U_old M
    v = 0.1 * g4 + 0.9 * (u_new @ moved)  # then the step's V with the new basis
    assert torch.allclose(opt.state[p]["U"], u_new)
    assert torch.allclose(opt.state[p]["M"], u_new.T @ v, rtol=1e-12, atol=1e-14)
    ev = [e for e in comp.drain_events() if e["step"] == 4 and e["name"] == T.FULL0]
    assert len(ev) == 1
    h = u_old @ m_old
    lost = torch.linalg.matrix_norm(h - u_new @ (u_new.T @ h))
    assert ev[0]["lost_history_norm"] == pytest.approx(float(lost), rel=1e-9)
    assert ev[0]["from"] == ["lowrank", 8] and ev[0]["to"] == ["lowrank", 8]
    assert ev[0]["refresh_ms"] >= 0 and ev[0]["workspace_bytes"] > 0


@pytest.mark.parametrize("new_rank", [4, 16, 32])
def test_rank_change_takes_effect_at_the_next_refresh(new_rank):
    adapter, comp, opt = T.build(T.extras(lowrank_history(8), K=4, seed=5), dtype=torch.float64)
    p = adapter.parameter(T.FULL0)
    idx = adapter.names().index(T.FULL0)
    for t in range(5):
        T.feed(adapter, comp, t)
    comp.request_history(T.FULL0, "lowrank", new_rank)  # between refreshes (next one: update 8)
    assert opt.mode_of(T.FULL0) == ("lowrank", 8) and opt.pending_of(T.FULL0) == (
        "lowrank",
        new_rank,
    )
    for t in (5, 6, 7):
        T.feed(adapter, comp, t)
        assert opt.state[p]["U"].shape[1] == 8  # nothing changes before the refresh
    u_old, m_old = opt.state[p]["U"].clone(), opt.state[p]["M"].clone()
    g8 = T.grad_stream(adapter, 8)[T.FULL0]
    T.feed(adapter, comp, 8)
    assert opt.mode_of(T.FULL0) == ("lowrank", new_rank) and opt.pending_of(T.FULL0) is None
    u_new = H.range_basis(g8, new_rank, H.refresh_seed(5, idx, 2), 8)
    assert opt.state[p]["U"].shape == (32, new_rank) and opt.state[p]["M"].shape == (new_rank, 64)
    moved = (u_new.T @ u_old) @ m_old
    v = 0.1 * g8 + 0.9 * (u_new @ moved)
    assert torch.allclose(opt.state[p]["M"], u_new.T @ v, rtol=1e-12, atol=1e-14)
    # nothing is restored: with a smaller rank the old history keeps only its projection
    if new_rank < 8:
        assert float(H.lost_history_norm(m_old, u_old, u_new)) > 0
    assert opt.state_bytes(T.FULL0) == H.formula_bytes("lowrank", 32, 64, new_rank, 8)  # FP64


def test_asking_for_what_is_in_force_cancels_a_pending_request():
    adapter, comp, opt = T.build(T.extras(lowrank_history(8)))
    T.feed(adapter, comp, 0)
    comp.request_history(T.FULL0, "lowrank", 16)
    assert opt.pending_of(T.FULL0) == ("lowrank", 16)
    comp.request_history(T.FULL0, "lowrank", 8)
    assert opt.pending_of(T.FULL0) is None
    comp.request_history(T.FULL0, "lowrank", 16)
    comp.request_history(T.FULL0, "lowrank", 4)  # the latest request wins
    assert opt.pending_of(T.FULL0) == ("lowrank", 4)


def test_a_request_is_validated():
    _adapter, comp, _opt = T.build(T.extras(lowrank_history(8)))
    with pytest.raises(h08_rowcol.H08ConfigError, match="not a selected matrix"):
        comp.request_history("model.embed_tokens.weight", "lowrank", 8)
    with pytest.raises(H.HistoryError):
        comp.request_history(T.FULL0, "lowrank", 33)
    with pytest.raises(H.HistoryError):
        comp.request_history(T.FULL0, "full", 8)


def test_full_to_lowrank_is_a_projection_of_the_full_momentum():
    adapter, comp, opt = T.build(T.extras(K=4, seed=5), dtype=torch.float64)
    p = adapter.parameter(T.FULL0)
    idx = adapter.names().index(T.FULL0)
    for t in range(6):
        T.feed(adapter, comp, t)
    m_full = opt.state[p]["M"].clone()
    comp.request_history(T.FULL0, "lowrank", 8)
    for t in (6, 7):
        T.feed(adapter, comp, t)
        assert opt.mode_of(T.FULL0) == ("full", 0)
    m_full = opt.state[p]["M"].clone()
    g8 = T.grad_stream(adapter, 8)[T.FULL0]
    T.feed(adapter, comp, 8)
    u_new = H.range_basis(g8, 8, H.refresh_seed(5, idx, 2), 8)
    v = 0.1 * g8 + 0.9 * (u_new @ (u_new.T @ m_full))  # M <- U_newᵀ M_full (U_old = I)
    assert torch.allclose(opt.state[p]["M"], u_new.T @ v, rtol=1e-12, atol=1e-14)
    assert opt.mode_of(T.FULL0) == ("lowrank", 8) and "U" in opt.state[p]
    ev = next(e for e in comp.drain_events() if e["step"] == 8 and e["name"] == T.FULL0)
    assert ev["from"] == ["full", 0] and ev["to"] == ["lowrank", 8]
    assert ev["lost_history_norm"] == pytest.approx(
        float(H.lost_dense_norm(m_full, u_new)), rel=1e-9
    )


def test_from_zero_starts_the_compressed_state_empty():
    adapter, comp, opt = T.build(T.extras(K=4, seed=5), dtype=torch.float64)
    p = adapter.parameter(T.FULL0)
    idx = adapter.names().index(T.FULL0)
    for t in range(4):
        T.feed(adapter, comp, t)
    comp.request_history(T.FULL0, "lowrank", 8, from_zero=True)
    g4 = T.grad_stream(adapter, 4)[T.FULL0]
    T.feed(adapter, comp, 4)
    u_new = H.range_basis(g4, 8, H.refresh_seed(5, idx, 1), 8)
    assert torch.allclose(opt.state[p]["M"], u_new.T @ (0.1 * g4), rtol=1e-12, atol=1e-14)
    # the configuration's option is the default, a request can override it
    adapter, comp, opt = T.build(T.extras(K=4, seed=5, from_zero=True), dtype=torch.float64)
    for t in range(4):
        T.feed(adapter, comp, t)
    comp.request_history(T.FULL0, "lowrank", 8)
    T.feed(adapter, comp, 4)
    assert torch.allclose(
        opt.state[adapter.parameter(T.FULL0)]["M"], u_new.T @ (0.1 * g4), rtol=1e-12, atol=1e-14
    )


def test_lowrank_to_full_keeps_the_projected_history_and_none_drops_it():
    adapter, comp, opt = T.build(T.extras(lowrank_history(8), K=4, seed=5), dtype=torch.float64)
    p = adapter.parameter(T.FULL0)
    for t in range(4):
        T.feed(adapter, comp, t)
    u, m = opt.state[p]["U"].clone(), opt.state[p]["M"].clone()
    comp.request_history(T.FULL0, "full", 0)
    g4 = T.grad_stream(adapter, 4)[T.FULL0]
    T.feed(adapter, comp, 4)
    assert opt.mode_of(T.FULL0) == ("full", 0)
    assert torch.allclose(opt.state[p]["M"], 0.1 * g4 + 0.9 * (u @ m), rtol=1e-12, atol=1e-14)
    assert opt.state[p]["M"].shape == (32, 64) and "U" not in opt.state[p]
    comp.request_history(T.FULL0, "none", 0)
    for t in range(5, 8):
        T.feed(adapter, comp, t)
    assert opt.mode_of(T.FULL0) == ("full", 0)
    T.feed(adapter, comp, 8)
    assert opt.mode_of(T.FULL0) == ("none", 0) and "M" not in opt.state[p]


def test_tall_matrices_are_oriented_so_the_basis_lives_on_the_short_side():
    w = torch.nn.Parameter(torch.zeros(40, 12, dtype=torch.float64))
    cfg = h08_rowcol.merge_config(
        {"lr": 1e-2, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.0},
        T.extras({"w": ("lowrank", 6)}, K=3),
    )
    opt = h08_rowcol.H08RowCol(
        [{"params": [w], "weight_decay": 0.0}],
        cfg,
        names={id(w): "w"},
        indices={id(w): 0},
        history={"w": ("lowrank", 6)},
    )
    gen = torch.Generator().manual_seed(1)
    for _ in range(5):
        w.grad = torch.randn(40, 12, generator=gen, dtype=torch.float64)
        opt.step()
    st = opt.state[w]
    assert st["U"].shape == (12, 6) and st["M"].shape == (6, 40)
    assert opt.state_bytes("w") == H.formula_bytes("lowrank", 40, 12, 6, 8)
    # r = m on a tall matrix is full momentum again
    w2 = torch.nn.Parameter(torch.zeros(40, 12, dtype=torch.float64))
    w3 = torch.nn.Parameter(torch.zeros(40, 12, dtype=torch.float64))
    outs = []
    for param, hist in ((w2, ("lowrank", 12)), (w3, ("full", 0))):
        cfg = h08_rowcol.merge_config(
            {"lr": 1e-2, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.0},
            T.extras({"w": hist}, K=3),
        )
        o = h08_rowcol.H08RowCol(
            [{"params": [param], "weight_decay": 0.0}],
            cfg,
            names={id(param): "w"},
            indices={id(param): 0},
            history={"w": hist},
        )
        gen = torch.Generator().manual_seed(1)
        for _ in range(7):
            param.grad = torch.randn(40, 12, generator=gen, dtype=torch.float64)
            o.step()
        outs.append(param.detach())
    assert torch.allclose(outs[0], outs[1], rtol=1e-10, atol=1e-12)


def test_pending_request_and_state_survive_a_state_dict_round_trip():
    a_adapter, a_comp, a_opt = T.build(T.extras(lowrank_history(8), K=4, seed=5))
    for t in range(6):
        T.feed(a_adapter, a_comp, t)
    a_comp.request_history(T.FULL0, "lowrank", 16)
    sd = copy.deepcopy(a_comp.state_dict())
    snap = {n: p.detach().clone() for n, p in a_adapter.named_parameters()}
    b_adapter, b_comp, b_opt = T.build(T.extras(lowrank_history(8), K=4, seed=5), model_seed=99)
    with torch.no_grad():
        for n, p in b_adapter.named_parameters():
            p.copy_(snap[n])
    b_comp.load_state_dict(sd)
    assert b_opt.pending_of(T.FULL0) == ("lowrank", 16)
    for t in range(6, 14):
        T.feed(a_adapter, a_comp, t)
        T.feed(b_adapter, b_comp, t)
    for n, p in a_adapter.named_parameters():
        assert torch.equal(p, b_adapter.parameter(n)), n
    assert a_opt.mode_of(T.FULL0) == b_opt.mode_of(T.FULL0) == ("lowrank", 16)


# ---------------------------------------------------------------------------------------------
# MLorc
# ---------------------------------------------------------------------------------------------
def test_mlorc_tracks_the_full_momentum_on_a_low_rank_gradient_stream():
    stream = {"low_rank": 3, "scale": 0.05}
    full, _, _, init, _ = run_optimizer(T.extras(), 10, dtype=torch.float64, stream=stream)
    mlorc, _, opt, _, _ = run_optimizer(
        T.extras({T.DOWN0: ("mlorc", 8), T.DOWN1: ("full", 0)}),
        10,
        dtype=torch.float64,
        stream=stream,
    )
    a, b, w0 = full.parameter(T.FULL0), mlorc.parameter(T.FULL0), init[T.FULL0]
    assert (a - b).norm() / (a - w0).norm() < 0.05
    st = opt.state[mlorc.parameter(T.FULL0)]
    assert st["Uf"].shape == (32, 8) and st["S"].shape == (8,) and st["Vh"].shape == (8, 64)
    # the stored factors reconstruct the full momentum the same run would have, approximately
    assert opt.state_bytes(T.FULL0) == H.formula_bytes("mlorc", 32, 64, 8, 8)


def test_mlorc_with_full_rank_is_full_momentum():
    full, _, _, _, _ = run_optimizer(T.extras(), 9, dtype=torch.float64)
    mlorc, _, _, _, _ = run_optimizer(
        T.extras({T.DOWN0: ("mlorc", 32), T.DOWN1: ("mlorc", 32)}), 9, dtype=torch.float64
    )
    for n, p in full.named_parameters():
        assert torch.allclose(p, mlorc.parameter(n), rtol=1e-9, atol=1e-11), n


def test_switching_into_and_out_of_mlorc():
    adapter, comp, opt = T.build(T.extras(K=4, seed=5), dtype=torch.float64)
    p = adapter.parameter(T.FULL0)
    for t in range(4):
        T.feed(adapter, comp, t)
    m_full = opt.state[p]["M"].clone()
    comp.request_history(T.FULL0, "mlorc", 32)  # full rank: the switch loses nothing
    g4 = T.grad_stream(adapter, 4)[T.FULL0]
    T.feed(adapter, comp, 4)
    assert opt.mode_of(T.FULL0) == ("mlorc", 32)
    v = 0.1 * g4 + 0.9 * m_full
    assert torch.allclose(
        (opt.state[p]["Uf"] * opt.state[p]["S"]) @ opt.state[p]["Vh"], v, rtol=1e-9, atol=1e-11
    )
    comp.request_history(T.FULL0, "lowrank", 8)
    for t in (5, 6, 7):
        T.feed(adapter, comp, t)
    T.feed(adapter, comp, 8)
    assert opt.mode_of(T.FULL0) == ("lowrank", 8) and "Uf" not in opt.state[p]
    assert opt.state[p]["M"].shape == (8, 64)


# ---------------------------------------------------------------------------------------------
# byte accounting
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "mode,rank", [("full", 0), ("lowrank", 4), ("lowrank", 32), ("mlorc", 8), ("none", 0)]
)
def test_state_bytes_equal_the_formulas(mode, rank):
    adapter, comp, opt, _, _ = run_optimizer(
        T.extras({T.DOWN0: (mode, rank), T.DOWN1: ("full", 0)}), 6
    )
    m, n = 32, 64
    expect = {
        "full": 4 * (m * n + m + n),
        "lowrank": 4 * (rank * (m + n) + m + n),
        "mlorc": 4 * (rank * (m + n) + rank + m + n),
        "none": 4 * (m + n),
    }[mode]
    assert opt.state_bytes(T.FULL0) == expect == opt.formula_bytes(T.FULL0)
    met = comp.metrics()["h08_rowcol"]
    assert met["state_bytes_by_selected"][T.FULL0] == expect
    assert met["modes"][T.FULL0] == [mode, rank]
    # the total is the sum over every parameter: matrices 4(mn+m+n), vectors 4 * 2n
    total = 0
    for name, p in adapter.named_parameters():
        total += 4 * (p.numel() + sum(p.shape)) if p.ndim == 2 else 4 * 2 * p.numel()
    other = {
        "full": 0,
        "lowrank": 4 * (m * n + m + n) - expect,
        "mlorc": 4 * (m * n + m + n) - expect,
        "none": 4 * (m * n + m + n) - expect,
    }[mode]
    assert met["state_bytes_total"] == total - other


def test_the_h08_budget_unit_for_the_real_shape():
    # three 512 x 1376 matrices at rank 16: the hard byte cap of the controller (§ 2.2)
    cap = 3 * H.formula_bytes("lowrank", 512, 1376, 16)
    assert cap == 3 * 4 * (16 * (512 + 1376) + 512 + 1376)
    # (8, 8, 32) permutations are feasible under it, rank 64 for one is not
    ranks = lambda *r: sum(H.formula_bytes("lowrank", 512, 1376, x) for x in r)
    assert ranks(8, 8, 32) == cap and ranks(64, 8, 8) > cap


# ---------------------------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------------------------
def plan_problems(matrix):
    return make_plan(matrix).problems()


def make_plan(matrix):
    return T.make_plan(matrix)


def test_registered_under_its_own_name_as_a_replacement_for_adamw():
    assert "h08_rowcol" in registry.names()
    assert registry.is_all_params("h08_rowcol") and not registry.is_matrix("h08_rowcol")
    assert not registry.is_all_params("adamw_torch")
    assert registry.entry("h08_rowcol").origin.startswith("physopt.optim.h08_rowcol")


def test_the_configuration_is_explicit():
    assert plan_problems(T.extras()) == []
    base = T.extras()
    for key in h08_rowcol.CONFIG_KEYS:
        cfg = {k: v for k, v in base.items() if k != key}
        assert any("missing" in p and key in p for p in plan_problems(cfg)), key
    assert any("unknown" in p for p in plan_problems({**base, "lr": 0.1}))
    bad = [
        {"eps1": 0.0},
        {"refresh_interval": 0},
        {"oversampling": -1},
        {"seed": -1},
        {"from_zero": "no"},
        {"history": {T.DOWN0: {"mode": "lowrank", "rank": 0}}},
        {"history": {T.DOWN0: {"mode": "full", "rank": 4}}},
        {"history": {T.DOWN0: {"mode": "magic", "rank": 0}}},
        {"history": {T.DOWN0: {"mode": "full"}}},
        {"observer": {**T.observer_config(), "ranks": []}},
        {"observer": {**T.observer_config(), "ranks": [8, 8]}},
        {"observer": {"enabled": True}},
        {"history": {}, "observer": T.observer_config()},
    ]
    for override in bad:
        assert plan_problems({**base, **override}), override
    # roles need a matrix optimizer; h08_rowcol updates everything itself
    assert plan_problems(base) == []
    assert T.make_plan(base, roles={"mlp_down": "adamw"}).problems()


def test_betas_of_the_spec_are_beta1_and_beta2():
    cfg = h08_rowcol.merge_config(
        {"lr": 1e-3, "betas": (0.8, 0.9), "eps": 1e-6, "weight_decay": 0.2}, T.extras()
    )
    assert (cfg["beta1"], cfg["beta2"], cfg["eps"], cfg["weight_decay"], cfg["lr"]) == (
        0.8,
        0.9,
        1e-6,
        0.2,
        1e-3,
    )
    with pytest.raises(h08_rowcol.H08ConfigError):
        h08_rowcol.merge_config(
            {"lr": 1e-3, "betas": (0.9, 1.0), "eps": 1e-8, "weight_decay": 0.1}, T.extras()
        )


def test_selected_names_resolve_to_exactly_one_parameter():
    names = ["model.embed_tokens.weight", T.FULL0, T.FULL1, "model.layers.0.mlp.up_proj.weight"]
    got = h08_rowcol.resolve_selected(names, {T.DOWN0: {"mode": "full", "rank": 0}})
    assert got == {T.FULL0: ("full", 0)}
    assert h08_rowcol.resolve_selected(names, {T.FULL1: {"mode": "none", "rank": 0}}) == {
        T.FULL1: ("none", 0)
    }
    for bad in (
        {"layers.7.mlp.down_proj.weight": {"mode": "full", "rank": 0}},
        {"mlp.down_proj.weight": {"mode": "full", "rank": 0}},
    ):
        with pytest.raises(h08_rowcol.H08ConfigError, match="needs one"):
            h08_rowcol.resolve_selected(names, bad)
    with pytest.raises(h08_rowcol.H08ConfigError, match="two history keys"):
        h08_rowcol.resolve_selected(
            names, {T.DOWN0: {"mode": "full", "rank": 0}, T.FULL0: {"mode": "none", "rank": 0}}
        )


def test_build_refuses_impossible_selections():
    env = DistEnv()
    from physopt.models.dense import build_dense

    adapter = build_dense(T.TINY, seed=0)
    with pytest.raises(H.HistoryError):  # rank above the smaller side
        build_optimizer(adapter, T.make_plan(T.extras({T.DOWN0: ("lowrank", 33)})), env)
    with pytest.raises(h08_rowcol.H08ConfigError):  # a vector has no history mode
        build_optimizer(
            adapter, T.make_plan(T.extras({"layers.0.input_layernorm.weight": ("full", 0)})), env
        )
    with pytest.raises(h08_rowcol.H08ConfigError):  # matches nothing
        build_optimizer(
            adapter, T.make_plan(T.extras({"layers.9.mlp.down_proj.weight": ("full", 0)})), env
        )
    with pytest.raises(Exception, match="shadow rank"):  # observer rank above the smaller side
        build_optimizer(
            adapter, T.make_plan(T.extras(observer=T.observer_config(ranks=(8, 64)))), env
        )


def test_every_parameter_is_updated_by_the_one_optimizer():
    adapter, comp, opt = T.build(T.extras())
    assert [p.name for p in comp.parts] == ["h08_rowcol"] and len(comp.parts) == 1
    held = {id(p) for g in opt.param_groups for p in g["params"]}
    assert held == {id(p) for p in adapter.params}
    assert comp.describe()["parts"][0]["kind"] == "replicated"


def test_nonfinite_gradients_are_refused_before_any_state_is_written():
    adapter, comp, _opt = T.build(T.extras(lowrank_history(8)))
    T.feed(adapter, comp, 0)
    before = {n: p.detach().clone() for n, p in adapter.named_parameters()}
    state = copy.deepcopy(comp.state_dict())
    for n, g in T.grad_stream(adapter, 1).items():
        adapter.parameter(n).grad = g
    adapter.parameter(T.FULL0).grad[0, 0] = float("nan")
    from physopt.optim import NonFiniteUpdateError

    with pytest.raises(NonFiniteUpdateError):
        comp.step()
    assert all(torch.equal(p, before[n]) for n, p in adapter.named_parameters())
    assert comp.state_dict()["state"].keys() == state["state"].keys()

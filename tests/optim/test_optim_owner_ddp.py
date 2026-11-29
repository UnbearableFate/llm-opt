"""gloo 2-rank owner update + broadcast == single process (same global batch).

Each matrix optimizer is run for 10 steps on the micro Dense model, W=1 (stock path) and W=2 (each
matrix updated by its owner and broadcast). Parameters agree to 1e-12 relative in FP64 and 1e-5 in
FP32 (the only source of difference is the summation order of the gradient all-reduce); a
non-owner holds no state for a matrix it does not own; after the broadcast every rank has
bit-identical parameters and AdamW state.

Muon's Newton-Schulz refuses FP64 input, so Muon has an FP32 case only (its adapter check says so).
"""

import opt_helpers as H
import pytest
import torch
from opt_helpers import run_ranks

from physopt.optim import registry

SECOND_ORDER = [n for n in registry.EO_REGISTRY_NAMES if n != "muon_eo_stock"]
# End-to-end (Runner: backward, DDP all-reduce, clipping, owner update, broadcast), tolerance on the
# relative parameter difference to the single-process run after 10 steps.
#   * FP64 parameters: every class except Muon (Newton-Schulz refuses FP64): 1e-12.
#   * FP32: Muon and Shampoo: 1e-5. SOAP, KL-SOAP and KL-Shampoo are excluded here, see
#     test_fp32_second_order_is_sensitive_to_gradient_rounding: their *single-process* update is
#     O(1)-sensitive to a one-ulp difference in the gradient, so no tolerance on parameters is
#     attainable in FP32 whatever the distributed code does. Those are compared by loss instead,
#     and their owner machinery is checked exactly (identical gradients) below.
CASES = [(n, "float64", 1e-12) for n in SECOND_ORDER] + [
    ("muon_eo_stock", "float32", 1e-5),
    ("shampoo_eo_stock", "float32", 1e-5),
]
FP32_SENSITIVE = ["soap_eo_stock", "kl_soap_v3_eo_stock", "kl_shampoo_eo_stock"]
# Muon's EO default ``fp32_matmul_prec="medium"`` runs Newton-Schulz in BF16: a 1e-7 difference in
# the gradient (all-reduce order) is quantised to 2^-8 steps and shows up as ~1e-3 in the update,
# which is no all-reduce effect but the BF16 path. The equivalence is therefore tested with the
# FP32 path ("highest"); the default stays covered by the stock-vs-adapter test (bitwise).
OVERRIDES = {"muon_eo_stock": {"fp32_matmul_prec": "highest"}}


def _structure_checks(ref, two, tol=None):
    # (a) the broadcast leaves every rank with the same bits: parameters and replicated AdamW state
    d0, d1 = two[0]["digests"], two[1]["digests"]
    params = [k for k in d0 if k.startswith("param/")]
    assert params and all(d0[k] == d1[k] for k in params)
    adamw_state = [k for k in d0 if k.startswith("opt/") and ("embed_tokens" in k or "norm" in k)]
    assert adamw_state and all(d0[k] == d1[k] for k in adamw_state)

    # (c) owners hold the state of exactly their matrices; a non-owner holds none for the others
    table = two[0]["owners"]["table"]
    assert two[0]["owners"] == two[1]["owners"] and set(table.values()) == {0, 1}
    for rank in (0, 1):
        mine = sorted(n for n, r in table.items() if r == rank)
        assert two[rank]["held_matrix_state"] == mine
    assert set(two[0]["held_matrix_state"]).isdisjoint(two[1]["held_matrix_state"])
    assert sorted(two[0]["held_matrix_state"] + two[1]["held_matrix_state"]) == sorted(table)
    assert ref["held_matrix_state"] == sorted(table)  # W=1: the one rank owns everything

    # (d) the broadcast and the wait are booked as their own cost segment
    assert two[0]["times"].get("communication", 0.0) > 0.0
    assert "communication" not in ref["times"]


@pytest.mark.parametrize("name,dtype,tol", CASES, ids=lambda v: str(v))
def test_owner_update_equals_single_process(name, dtype, tol):
    kw = {"name": name, "dtype_name": dtype, "steps": 10, "matrix_overrides": OVERRIDES.get(name)}
    ref = run_ranks(H.job_train, 1, **kw)[0]
    two = run_ranks(H.job_train, 2, **kw)
    _structure_checks(ref, two)
    for rank in (0, 1):  # (b) close to the single-process reference on both ranks
        worst, where = H.rel_diff(two[rank]["params"], ref["params"])
        assert worst <= tol, f"rank {rank}: {where} differs by {worst:.3e} (> {tol})"
    for a, b in zip(two[0]["losses"], ref["losses"], strict=True):
        assert abs(a - b) <= 1e-4 * max(1.0, abs(b))


@pytest.mark.parametrize("name", FP32_SENSITIVE)
def test_fp32_second_order_owner_update_agrees_in_loss_and_structure(name):
    kw = {"name": name, "dtype_name": "float32", "steps": 10}
    ref = run_ranks(H.job_train, 1, **kw)[0]
    two = run_ranks(H.job_train, 2, **kw)
    _structure_checks(ref, two)
    for a, b in zip(two[0]["losses"], ref["losses"], strict=True):
        assert abs(a - b) <= LOSS_TOL, (name, a, b)


LOSS_TOL = (
    2e-2  # measured max |loss diff| over 10 steps: SOAP and KL-SOAP 6.3e-3, KL-Shampoo 1.3e-4
)


@pytest.mark.parametrize(
    "name,dtype",
    [(n, "float32") for n in registry.EO_REGISTRY_NAMES] + [(n, "float64") for n in SECOND_ORDER],
)
def test_owner_machinery_is_exact_with_identical_gradients(name, dtype):
    """No model, no all-reduce: the same reduced gradients on every rank. Owner update + broadcast
    must then reproduce the single-process composite bit for bit, in every dtype and class."""
    ref = run_ranks(H.job_identical_grads, 1, name=name, dtype_name=dtype, steps=8)[0]
    two = run_ranks(H.job_identical_grads, 2, name=name, dtype_name=dtype, steps=8)
    for rank in (0, 1):
        assert two[rank]["digests"] == ref["digests"], (rank, name, dtype)
    table = two[0]["owners"]["table"]
    assert two[0]["held"] == sorted(n for n, r in table.items() if r == 0)
    assert two[1]["held"] == sorted(n for n, r in table.items() if r == 1)
    # consolidated_state_dict(): the gathered owner state IS the single-process state, on every rank
    assert ref["consolidated"] and all(
        two[r]["consolidated"] == ref["consolidated"] for r in (0, 1)
    )


def test_fp32_second_order_is_sensitive_to_gradient_rounding():
    """The premise of the exclusions above, measured without any distributed code: the *stock*
    optimizers, single process, given gradients that differ by rounding-sized noise (relative 6e-8)
    after the LR-0 first step. SOAP / KL-SOAP / KL-Shampoo end up O(0.1 - 1) apart; Shampoo does
    not. (If upstream ever fixes this, the FP32 parameter tolerance can be tightened.)"""

    def run(name: str, noise: float) -> list[torch.Tensor]:
        from physopt.models.dense import build_dense

        cls = H._stock_classes()[name]
        ad = build_dense(H.MICRO, seed=0)
        cfg = {k: (tuple(v) if k == "betas" else v) for k, v in H.MATRIX_CONFIGS[name].items()}
        mats = [p for n, p in ad.named_parameters() if p.ndim == 2 and "embed" not in n]
        opt = cls(mats, **cfg)
        gen, nz = torch.Generator().manual_seed(7), torch.Generator().manual_seed(11)
        for step in range(3):
            for p in mats:
                g = torch.randn(p.shape, generator=gen) * 0.05
                p.grad = g * (1 + noise * torch.randn(p.shape, generator=nz)) if noise else g
            for grp in opt.param_groups:
                grp["lr"] = 3e-3 if step > 0 else 0.0
            opt.step()
        return [p.detach().clone() for p in mats]

    def spread(name: str) -> float:
        a, b = run(name, 0.0), run(name, 6e-8)
        return max(float((x - y).norm() / y.norm()) for x, y in zip(a, b, strict=True))

    for name in FP32_SENSITIVE:
        assert spread(name) > 1e-2, name
    assert spread("shampoo_eo_stock") < 1e-5


def test_waiting_for_a_slow_owner_is_booked_as_communication():
    """Rank 1's update takes 0.8 s longer; rank 0, which waits for the outcome and the broadcasts,
    must show that wait in the communication segment (and not in its optimizer time)."""
    out = run_ranks(H.job_comm_wait, 2, name="muon_eo_stock", delay=0.8)
    assert out[0]["communication"] >= 0.6, out[0]
    assert out[0]["popped"] == out[0]["communication"]
    assert out[0]["total"] >= out[0]["communication"]

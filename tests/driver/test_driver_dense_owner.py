"""Dense tiny32k x every EO registered optimizer through the CLI: W=2 (owner update + broadcast) against W=1.

The two runs may differ only by the all-reduce summation order. FP64 parameters where the optimizer allows it
(Shampoo / SOAP families: FP32 internal arithmetic on FP64 parameters, T-0005 section 7); the EO Muon's
Newton-Schulz accepts FP32 only, so Muon runs in FP32 with ``fp32_matmul_prec: highest`` (the FP32 path) and the
FP32 tolerance of T-0005.
"""

from __future__ import annotations

import driver_helpers as dh
import pytest

from physopt.experiments.compare import compare_states
from physopt.runtime.checkpoint import read_manifest

KL_SHAMPOO = "{lr: 0.01, momentum: 0.9, shampoo_beta: 0.95, eps: 1.0e-8, weight_decay: 0.1, p_root_inv: 4, scale_mode: spectral}"
KL_SOAP = "{lr: 0.003, betas: [0.9, 0.95], shampoo_beta: 0.95, eps: 1.0e-8, weight_decay: 0.1}"

# name -> (config, extra --set, relative tolerance of the parameters)
CASES = {
    "adamw_torch": ("cpu_dense_tiny32k_adamw_torch", ["model.precision=fp64"], 1e-10),
    "shampoo_eo_stock": ("cpu_dense_tiny32k_shampoo_eo_stock", ["model.precision=fp64"], 1e-10),
    "soap_eo_stock": ("cpu_dense_tiny32k_soap_eo_stock", ["model.precision=fp64"], 1e-10),
    "kl_shampoo_eo_stock": (
        "cpu_dense_tiny32k_shampoo_eo_stock",
        [
            "model.precision=fp64",
            "optimizer.name=kl_shampoo_eo_stock",
            f"optimizer.matrix={KL_SHAMPOO}",
        ],
        1e-10,
    ),
    "kl_soap_v3_eo_stock": (
        "cpu_dense_tiny32k_soap_eo_stock",
        [
            "model.precision=fp64",
            "optimizer.name=kl_soap_v3_eo_stock",
            f"optimizer.matrix={KL_SOAP}",
        ],
        1e-10,
    ),
    "muon_eo_stock": (
        "cpu_dense_tiny32k_muon_eo_stock",
        ["model.precision=fp32", "optimizer.matrix.fp32_matmul_prec=highest"],
        1e-5,
    ),
}


@pytest.mark.parametrize("name", list(CASES))
def test_w2_owner_path_equals_w1(name, tmp_path):
    config, sets, tol = CASES[name]
    sets = (*sets, "protocol.steps=4")
    one = dh.run_arm(tmp_path, dh.cfg(config), world=1, sets=sets)
    two = dh.run_arm(tmp_path, dh.cfg(config), world=2, sets=sets)

    m1, m2 = read_manifest(dh.final_checkpoint(one)), read_manifest(dh.final_checkpoint(two))
    assert (m1["world_size"], m2["world_size"]) == (1, 2)
    assert m1["optimizer"]["composite"]["parts"][0]["name"] == name or name == "adamw_torch"
    if name != "adamw_torch":
        assert set(m2["optimizer"]["composite"]["owners"]["table"].values()) == {0, 1}

    rep = compare_states(dh.final_checkpoint(one), dh.final_checkpoint(two))
    model = [i for i in rep["items"] if i["key"].startswith("model/")]
    assert model and all(i["shape_equal"] and i["dtype_equal"] for i in model)
    worst = max(i["rel_l2"] for i in model)
    assert worst <= tol, f"{name}: parameters differ by {worst:.3e} (limit {tol:g})"
    # the logged losses follow the same trajectory
    l1 = [r["loss"] for r in dh.metrics(one)]
    l2 = [r["loss"] for r in dh.metrics(two)]
    assert len(l1) == len(l2) == 4
    assert max(abs(a - b) for a, b in zip(l1, l2, strict=True)) <= 1e-4 * max(abs(x) for x in l1)
    # evidence of the two-rank run: the communication segment exists for a matrix optimizer
    if name != "adamw_torch":
        assert any("communication" in r["times"] for r in dh.metrics(two))

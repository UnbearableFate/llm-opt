"""2-rank resume with owner-private optimizer state: 10 continuous steps == 5 steps + save + a NEW
process that restores and runs 5 more steps, bit for bit (parameters, owner-private matrix state,
AdamW state, counters, RNG, data cursor). A different owner table or world size is refused."""

import json
from pathlib import Path

import opt_helpers as H
import pytest
import torch
from opt_helpers import run_ranks

from physopt.runtime.checkpoint import (
    CheckpointMismatchError,
    load_checkpoint,
    load_rank_state,
    read_manifest,
)


def _same(a: dict, b: dict) -> list[str]:
    assert a.keys() == b.keys()
    return [k for k in a if a[k] != b[k]]


@pytest.mark.parametrize("name", ["muon_eo_stock", "soap_eo_stock", "shampoo_eo_stock"])
def test_2_rank_5_plus_5_equals_10_bitwise(name, tmp_path):
    root = str(tmp_path / "ckpt")
    cont = run_ranks(H.run_steps_save, 2, spawn=True, name=name, root=root, first=5, extra=5)
    resumed = run_ranks(H.resume_run, 2, spawn=True, name=name, root=root, first=5, extra=5)
    for rank in (0, 1):
        assert resumed[rank]["report_ok"]
        assert resumed[rank]["ids_next"] == cont[rank]["ids_next"]
        assert _same(cont[rank]["digests"], resumed[rank]["digests"]) == []
        # the comparison really covered owner-private and replicated state and the RNG
        keys = cont[rank]["digests"]
        assert any("momentum_buffer" in k or "/L" in k for k in keys if k.startswith("opt/"))
        assert any("embed_tokens" in k and "exp_avg" in k for k in keys)
        assert "rng" in keys and "clock" in keys

    # compare_states sees the owner-private state too: the two end states are identical
    from physopt.experiments.compare import compare_states

    cmp = compare_states(Path(root) / "end-continuous", Path(root) / "end-resumed")
    assert cmp["identical"] and cmp["scalars"]["optimizer_private_equal"]
    assert all(r["optimizer_private_equal"] for r in cmp["ranks"].values())

    # layout of what was written
    ckpt = Path(root) / "step-5"
    manifest = read_manifest(ckpt)
    owners = manifest["optimizer"]["composite"]["owners"]
    assert owners["rule"] == "round_robin" and owners["world_size"] == 2
    assert set(owners["table"].values()) == {0, 1}
    dcp_keys = set(manifest["tensors"])
    matrix = list(owners["table"])
    # AdamW state is replicated (DCP); matrix state is NOT in DCP ...
    assert any(k.startswith("opt/model.embed_tokens.weight/") for k in dcp_keys)
    assert not any(k.startswith(f"opt/{n}/") for n in matrix for k in dcp_keys)
    # ... but in each owner's rank file, only for the matrices that rank owns
    for rank in (0, 1):
        priv = load_rank_state(ckpt, rank)["optimizer"]["tensors"]
        held = {k.split("/")[1] for k in priv}
        assert held == {n for n, r in owners["table"].items() if r == rank}
        assert manifest["rank_state"][str(rank)]["optimizer"]["tensors"].keys() == priv.keys()


def test_single_process_resume_is_bitwise_for_every_matrix_optimizer(tmp_path):
    from physopt.optim import registry

    for name in registry.EO_REGISTRY_NAMES:
        root = str(tmp_path / name)
        cont = run_ranks(H.run_steps_save, 1, spawn=True, name=name, root=root, first=3, extra=3)[0]
        res = run_ranks(H.resume_run, 1, spawn=True, name=name, root=root, first=3, extra=3)[0]
        assert res["report_ok"] and _same(cont["digests"], res["digests"]) == [], name


def test_other_owner_table_or_world_size_is_refused(tmp_path):
    root = str(tmp_path / "ckpt")
    run_ranks(H.run_steps_save, 2, spawn=True, name="muon_eo_stock", root=root, first=2)

    other_rule = run_ranks(
        H.job_resume_rejected,
        2,
        name="muon_eo_stock",
        root=root,
        first=2,
        owner_rule="greedy_numel",
    )
    for r in other_rule:
        assert r["rejected"] and "owner assignment table differs" in r["message"]

    # saved with W=2, loaded with W=1 (the owner table was built for 2 ranks)
    one = run_ranks(H.job_resume_rejected, 1, name="muon_eo_stock", root=root, first=2)[0]
    assert one["rejected"]
    assert "world size" in one["message"]

    # saved with W=1, loaded with W=2
    root1 = str(tmp_path / "ckpt1")
    run_ranks(H.run_steps_save, 1, spawn=True, name="muon_eo_stock", root=root1, first=2)
    two = run_ranks(H.job_resume_rejected, 2, name="muon_eo_stock", root=root1, first=2)
    assert all(r["rejected"] and "world size" in r["message"] for r in two)


def test_other_optimizer_name_or_configuration_is_refused(tmp_path):
    root = str(tmp_path / "ckpt")
    run_ranks(H.run_steps_save, 1, spawn=True, name="muon_eo_stock", root=root, first=2)
    from physopt.runtime.dist import DistEnv

    env = DistEnv()
    # a different registered optimizer
    runner = H.make_runner(env, "shampoo_eo_stock")
    with pytest.raises(CheckpointMismatchError, match="registered optimizers"):
        load_checkpoint(runner, f"{root}/step-2")
    # the same optimizer with another constructor argument (num_ns_steps is not a group value)
    cfg = {**H.MATRIX_CONFIGS["muon_eo_stock"], "num_ns_steps": 6}
    runner = H.make_runner(env, "muon_eo_stock", plan=H.make_plan("muon_eo_stock", matrix=cfg))
    with pytest.raises(CheckpointMismatchError, match="num_ns_steps"):
        load_checkpoint(runner, f"{root}/step-2")
    # plain AdamW
    runner = H.make_runner(env, None)
    with pytest.raises(CheckpointMismatchError, match="registered optimizers"):
        load_checkpoint(runner, f"{root}/step-2")


def test_registered_names_and_expanded_configuration_are_in_the_manifest(tmp_path):
    root = str(tmp_path / "ckpt")
    run_ranks(H.run_steps_save, 1, spawn=True, name="soap_eo_stock", root=root, first=1)
    comp = read_manifest(Path(root) / "step-1")["optimizer"]["composite"]
    assert [p["name"] for p in comp["parts"]] == ["soap_eo_stock", "adamw_torch"]
    assert comp["parts"][0]["config"]["betas"] == [0.9, 0.95]  # every argument, explicit
    assert set(comp["parts"][0]["config"]) == set(H.MATRIX_CONFIGS["soap_eo_stock"])
    assert comp["parts"][1]["config"] == json.loads(json.dumps(H.ADAMW_CONFIG))
    assert torch.__version__  # (manifest is plain JSON: nothing pickled)


def test_a_bad_private_digest_on_one_rank_rejects_the_checkpoint_on_every_rank(tmp_path):
    """The verdict of the rank-local verification is shared: rank 1 sees a wrong digest, rank 0
    does not, and both must raise (rank 0 used to return success)."""
    root = str(tmp_path / "ckpt")
    run_ranks(H.run_steps_save, 2, spawn=True, name="muon_eo_stock", root=root, first=2)
    mpath = Path(root) / "step-2" / "manifest.json"
    manifest = json.loads(mpath.read_text())
    table = manifest["rank_state"]["1"]["optimizer"]["tensors"]
    key = min(table)
    table[key]["blake2b"] = "00" * 16
    mpath.write_text(json.dumps(manifest))

    out = run_ranks(H.job_resume_rejected, 2, name="muon_eo_stock", root=root, first=2)
    assert all(r["rejected"] for r in out)  # on BOTH ranks
    for r in out:
        assert "rank 1" in r["message"] and key in r["message"]
        # and the persisted event says the same on both ranks (not rank 0's local ok=true)
        ver = r["verification"]
        assert ver is not None and ver["ok"] is False
        assert any(m.startswith("rank 1:") and key in m for m in ver["mismatches"])


def _final_checkpoint(tmp_path, tag, plan):
    from physopt.runtime.dist import DistEnv

    runner = H.make_runner(DistEnv(), "muon_eo_stock", plan=plan)
    runner.train_step()
    runner.train_step()
    from physopt.runtime.checkpoint import save_checkpoint

    return save_checkpoint(runner, tmp_path / tag)


def test_compare_states_notices_other_optimizer_configuration(tmp_path):
    from physopt.experiments.compare import compare_states

    base = {**H.MATRIX_CONFIGS["muon_eo_stock"]}
    a = _final_checkpoint(tmp_path, "a", H.make_plan("muon_eo_stock", matrix=base))
    same = _final_checkpoint(tmp_path, "same", H.make_plan("muon_eo_stock", matrix=base))
    assert compare_states(a, same)["identical"]

    # a constructor argument that is not a group hyper-parameter: the next updates differ
    ns = _final_checkpoint(
        tmp_path, "ns", H.make_plan("muon_eo_stock", matrix={**base, "num_ns_steps": 6})
    )
    r = compare_states(a, ns)
    assert not r["identical"] and not r["scalars"]["optimizer_composite_equal"]
    # a group hyper-parameter (lr of the matrix group)
    lr = _final_checkpoint(
        tmp_path, "lr", H.make_plan("muon_eo_stock", matrix={**base, "lr": 0.03})
    )
    r = compare_states(a, lr)
    assert not r["identical"] and not r["scalars"]["optimizer_hyper_equal"]


def test_plain_adamw_checkpoints_compare_equal_across_writer_versions(tmp_path):
    """T-0004 manifests have no ``optimizer`` entry in ``rank_state``; this writer omits it too when a
    rank holds no private state, and a record with empty fields means the same thing."""
    import shutil

    from physopt.experiments.compare import compare_states
    from physopt.models.dense import build_dense
    from physopt.runtime.checkpoint import save_checkpoint
    from physopt.runtime.dist import DistEnv
    from physopt.runtime.runner import Runner, RunnerConfig

    env = DistEnv()
    runner = Runner(
        build_dense(H.MICRO, seed=0),
        H.make_source(),
        RunnerConfig(microbatch_size=2, lr=3e-3, target_tokens=10_000),
        env,
    )
    runner.train_step()
    runner.train_step()
    new = save_checkpoint(runner, tmp_path / "new")
    manifest = read_manifest(new)
    assert "optimizer" not in manifest["rank_state"]["0"]  # as written by T-0004

    other = tmp_path / "other"
    shutil.copytree(new, other)
    m = json.loads((other / "manifest.json").read_text())
    m["rank_state"]["0"]["optimizer"] = {"tensors": {}, "scalars": {}, "structure": {}}
    (other / "manifest.json").write_text(json.dumps(m))
    assert compare_states(new, other)["identical"]


class LiteralKeyOpt(torch.optim.Optimizer):
    """State keys that are not identifiers: ``factor%2F0`` and ``a/b``."""

    def __init__(self, params, lr):
        super().__init__(params, {"lr": lr})

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["factor%2F0"] = torch.zeros_like(p)
                    st["a/b"] = torch.zeros_like(p)
                st["factor%2F0"].add_(p.grad)
                st["a/b"].add_(p.grad, alpha=2.0)
                p.add_(st["factor%2F0"], alpha=-g["lr"])


def _literal_runner(seed=0):
    from physopt.models.dense import build_dense
    from physopt.runtime.dist import DistEnv
    from physopt.runtime.runner import Runner, RunnerConfig

    ad = build_dense(H.MICRO, seed=seed)
    opt = LiteralKeyOpt([{"params": ad.params, "lr": 0.01, "group_name": "all"}], lr=0.01)
    cfg = RunnerConfig(microbatch_size=2, lr=0.01, target_tokens=10_000)
    return Runner(ad, H.make_source(), cfg, DistEnv(), optimizer=opt)


def test_state_keys_of_a_checkpoint_without_the_encoding_marker_are_read_literally(
    tmp_path, monkeypatch
):
    """T-0004 wrote flat keys unescaped. A checkpoint without the new ``key_encoding`` marker must
    give back ``factor%2F0`` and ``a/b`` exactly, not their decoded spellings."""
    from physopt.runtime import opt_state
    from physopt.runtime.checkpoint import save_checkpoint

    runner = _literal_runner()
    runner.train_step()
    runner.train_step()
    # new writer: keys are escaped, the marker is in the manifest, the round trip is exact
    new = save_checkpoint(runner, tmp_path / "new")
    assert read_manifest(new)["optimizer"]["key_encoding"] == "percent-v1"
    fresh = _literal_runner(seed=3)
    load_checkpoint(fresh, new)
    state = next(iter(fresh.optimizer.state.values()))
    assert set(state) == {"factor%2F0", "a/b"}

    # old writer, simulated: no escaping and no marker
    monkeypatch.setattr(opt_state, "_q", lambda c: str(c))
    old = save_checkpoint(runner, tmp_path / "old")
    monkeypatch.undo()
    mpath = old / "manifest.json"
    manifest = json.loads(mpath.read_text())
    del manifest["optimizer"]["key_encoding"]
    mpath.write_text(json.dumps(manifest))
    # (manifest.json is not covered by manifest["files"], so this edit does not trip file checks)
    fresh = _literal_runner(seed=5)
    report = load_checkpoint(fresh, old)
    assert report["ok"]
    state = next(iter(fresh.optimizer.state.values()))
    assert set(state) == {"factor%2F0", "a/b"}
    ref = next(iter(runner.optimizer.state.values()))
    assert all(torch.equal(state[k], ref[k]) for k in ref)

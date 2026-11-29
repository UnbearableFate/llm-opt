"""Optimizer state that is not a tensor or a scalar (lists of tensors, nested dicts, tuples, None,
strings) is saved and restored losslessly: through DCP when replicated, through the rank file when
owner-private."""

import copy

import opt_helpers as H
import pytest
import torch

from physopt.models.dense import build_dense
from physopt.optim import CompositeOptimizer, SubOptimizer
from physopt.optim.owners import assign_owners
from physopt.runtime.checkpoint import CheckpointError, load_checkpoint, save_checkpoint
from physopt.runtime.data import SyntheticSource
from physopt.runtime.dist import DistEnv
from physopt.runtime.opt_state import StateTypeError, flatten_entry, unflatten_entry
from physopt.runtime.runner import Runner, RunnerConfig


class NestedStateSGD(torch.optim.Optimizer):
    """SGD whose state holds a list of tensors, a nested dict, a tuple, a string and None."""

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
                    st["history"] = [torch.zeros_like(p), torch.zeros_like(p)]
                    st["nested"] = {"a": torch.zeros(3, dtype=torch.float64), 2: {"deep": [1, 2.5]}}
                    st["pair"] = (torch.zeros(2), "tag", None)
                    st["count"] = 0
                st["history"][0].add_(p.grad)
                st["history"][1].lerp_(p.grad, 0.1)
                st["nested"]["a"] += float(p.grad.abs().mean())
                st["nested"][2]["deep"].append(len(st["nested"][2]["deep"]))
                st["pair"] = (st["pair"][0] + 1, st["pair"][1], None)
                st["count"] += 1
                p.add_(st["history"][1], alpha=-g["lr"])


def test_flatten_unflatten_roundtrip_is_exact():
    entry = {
        "step": 7,
        "buf": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        "hist": [torch.ones(2), torch.zeros(1, dtype=torch.float64)],
        "tree": {"a": (torch.ones(1), None, "s", 1.5), 3: [], "e": {}},
        "t": (),
    }
    tensors, scalars, structure = flatten_entry("opt/p", entry)
    assert scalars == {"step": 7} and set(structure) == {"hist", "tree", "t"}
    assert "opt/p/buf" in tensors and "opt/p/hist/0" in tensors
    back = unflatten_entry("opt/p", scalars, structure, tensors)
    assert set(back) == set(entry)
    assert back["step"] == 7 and torch.equal(back["buf"], entry["buf"])
    assert [t.dtype for t in back["hist"]] == [torch.float32, torch.float64]
    assert isinstance(back["tree"]["a"], tuple) and back["tree"]["a"][1:] == (None, "s", 1.5)
    assert back["tree"][3] == [] and back["tree"]["e"] == {} and back["t"] == ()
    with pytest.raises(StateTypeError):
        flatten_entry("opt/p", {"bad": object()})
    with pytest.raises(StateTypeError):
        flatten_entry("opt/p", {"bad": {1.5: torch.ones(1)}})


def _runner(kind: str, tmp_seed: int = 0) -> Runner:
    env = DistEnv()
    adapter = build_dense(H.MICRO, seed=tmp_seed)
    names = {id(p): n for n, p in adapter.named_parameters()}
    matrix = [p for n, p in adapter.named_parameters() if p.ndim == 2 and "embed" not in n]
    rest = [p for n, p in adapter.named_parameters() if not (p.ndim == 2 and "embed" not in n)]
    mat_names = [names[id(p)] for p in matrix]
    nested = NestedStateSGD(
        [{"params": matrix, "lr": 0.01, "lr_scale": 1.0, "group_name": "matrix"}], lr=0.01
    )
    adam = torch.optim.AdamW(
        [{"params": rest, "lr": 0.003, "lr_scale": 1.0, "weight_decay": 0.1, "group_name": "rest"}],
        lr=0.003,
    )
    parts = [
        SubOptimizer("nested_sgd", kind, nested, {"lr": 0.01}),
        SubOptimizer("adamw_torch", "adamw", adam, {}),
    ]
    owners = assign_owners([(n, 1) for n in mat_names], 1) if kind == "matrix" else None
    comp = CompositeOptimizer(parts, env, param_names=names, owners=owners)
    src = SyntheticSource(
        vocab_size=H.VOCAB,
        sequence_length=H.SEQ,
        global_batch_sequences=4,
        num_sequences=64,
        seed=1,
    )
    cfg = RunnerConfig(microbatch_size=2, lr=0.003, target_tokens=10_000, nonfinite_policy="reject")
    return Runner(adapter, src, cfg, env, optimizer=comp, group_specs=comp.group_specs)


def _snapshot(runner: Runner) -> dict:
    sd = runner.optimizer.state_dict()
    return {i: copy.deepcopy(e) for i, e in sd["state"].items()}


def _deep_equal(a, b, top: bool = False) -> bool:
    """Types, order inside containers, dtypes and values. The order of an entry's *top-level* keys
    is normalised by the checkpoint (documented), so only the key sets are compared there."""
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        if not isinstance(b, dict):
            return False
        same_keys = set(a) == set(b) if top else list(a) == list(b)
        return same_keys and all(_deep_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(map(_deep_equal, a, b))
    return a == b


@pytest.mark.parametrize("kind", ["matrix", "adamw"])  # owner-private vs replicated (DCP)
def test_nested_optimizer_state_survives_a_checkpoint(kind, tmp_path):
    a = _runner(kind)
    for _ in range(3):
        a.train_step()
    save_checkpoint(a, tmp_path / "ck")
    for _ in range(2):
        a.train_step()

    b = _runner(kind, tmp_seed=5)
    report = load_checkpoint(b, tmp_path / "ck")
    assert report["ok"] and not report["mismatches"]
    for _ in range(2):
        b.train_step()
    sa, sb = _snapshot(a), _snapshot(b)
    assert sa.keys() == sb.keys()
    nested_seen = False
    for i in sa:
        assert _deep_equal(sa[i], sb[i], top=True), i
        nested_seen |= "history" in sa[i]
    assert nested_seen
    assert all(torch.equal(p, q) for p, q in zip(a.adapter.params, b.adapter.params, strict=True))


def test_unsupported_state_type_is_an_explicit_error(tmp_path):
    runner = _runner("adamw")
    runner.train_step()
    nested = runner.optimizer.parts[0].opt
    p = nested.param_groups[0]["params"][0]
    nested.state[p]["bad"] = object()
    with pytest.raises(StateTypeError):
        save_checkpoint(runner, tmp_path / "ck")
    assert not (tmp_path / "ck").exists()
    assert issubclass(StateTypeError, TypeError) and CheckpointError  # (names are public)

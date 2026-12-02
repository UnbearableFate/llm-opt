"""The H08-P1 run configurations (``src/physopt/configs/p1_h08``): they load and validate, carry the
horizons and seeds of the mandate, and their selected matrices exist on the real Dense 42M."""

from __future__ import annotations

import math

import pytest

from physopt.experiments.assemble import build_optimizer_for
from physopt.experiments.runspec import CONFIGS_DIR, load_runspec
from physopt.models.dense import build_dense
from physopt.runtime.dist import DistEnv

DIR = CONFIGS_DIR / "p1_h08"
TOKENS_PER_UPDATE = 16 * 1024
SELECTED = [f"layers.{i}.mlp.down_proj.weight" for i in (1, 4, 7)]
RUN_CONFIGS = [
    "base",
    "r5_base",
    "r5_cal",
    "r5_hold",
    "r5_cal_gh200",
    "r5_hold_gh200",
    "screen",
    "lr_check_3e-4",
    "lr_check_1e-3",
]
R5 = ["r5_base", "r5_cal", "r5_hold", "r5_cal_gh200", "r5_hold_gh200"]


def load(name: str):
    return load_runspec(DIR / f"{name}.yaml")


@pytest.mark.parametrize("name", RUN_CONFIGS)
def test_every_config_loads_and_validates(name):
    spec = load(name)
    assert spec.validate() == []
    assert spec.optimizer.name == "h08_rowcol"
    assert spec.experiment.hypothesis == "H-0031"
    assert spec.experiment.stage == "P1"


@pytest.mark.parametrize("name", RUN_CONFIGS)
def test_shape_of_the_update(name):
    spec = load(name)
    assert spec.model.name == "dense_42m"
    assert spec.data.kind == "fixed_tokens"
    assert (spec.data.domain, spec.data.split) == ("text", "train")
    assert spec.data.sequence_length == 1024
    assert spec.data.global_batch_sequences == 16  # 16 x 1,024 = 16,384 target tokens per update
    assert spec.runtime.deterministic is True
    assert spec.runtime.device == "cuda"
    assert spec.optimizer.warmup_fraction == 0.05
    assert spec.optimizer.min_lr_ratio == 0.1
    assert spec.optimizer.clip_policy == "global" and spec.optimizer.clip_norm == 1.0


@pytest.mark.parametrize("name", R5)
def test_r5_horizon_is_a_tenth_of_a_billion_tokens(name):
    spec = load(name)
    assert spec.protocol.target_main_tokens == 100_000_000
    assert spec.protocol.steps == 6103 == 100_000_000 // TOKENS_PER_UPDATE
    assert spec.resources.max_main_tokens == 100_000_000
    assert spec.protocol.final_checkpoint is True
    assert tuple(spec.protocol.checkpoint_steps) == (1536, 2560, 3584)


def test_screen_horizon_is_half_of_it():
    spec = load("screen")
    assert spec.protocol.target_main_tokens == 50_000_000
    # 3,052 updates = the first update that reaches the 0.05B horizon (the driver stops at the target)
    assert spec.protocol.steps == 3052 == -(-50_000_000 // TOKENS_PER_UPDATE)
    assert 3051 * TOKENS_PER_UPDATE < 50_000_000 <= 3052 * TOKENS_PER_UPDATE
    assert spec.resources.max_main_tokens == 50_000_000
    assert spec.resources.max_trials <= 3  # the envelope allows three short trials


def test_lr_check_arms_differ_in_the_learning_rate_only():
    low, high = load("lr_check_3e-4"), load("lr_check_1e-3")
    assert (low.optimizer.lr, high.optimizer.lr) == (3e-4, 1e-3)
    assert low.protocol.steps == high.protocol.steps == 1024
    assert (
        low.protocol.target_main_tokens
        == high.protocol.target_main_tokens
        == 1024 * TOKENS_PER_UPDATE
    )
    assert low.experiment.seed == high.experiment.seed
    assert low.experiment.tag != high.experiment.tag
    for field in ("hypothesis", "stage", "recipe", "matched_baseline"):
        assert getattr(low.experiment, field) == getattr(high.experiment, field)
    # same optimizer apart from the LR
    a, b = dict(low.optimizer.matrix), dict(high.optimizer.matrix)
    assert a == b
    assert (low.optimizer.betas, low.optimizer.weight_decay) == (
        high.optimizer.betas,
        high.optimizer.weight_decay,
    )


def test_seed_variants_are_distinct_and_consistent():
    cal, hold = load("r5_cal"), load("r5_hold")
    assert cal.experiment.seed != hold.experiment.seed
    assert cal.experiment.tag != hold.experiment.tag
    for spec in (cal, hold):
        # the refresh bases are seeded by the run's seed, written out explicitly
        assert spec.optimizer.matrix["seed"] == spec.experiment.seed
    # nothing but identity and seeds differs between the two (the digest does)
    assert cal.digest() != hold.digest()
    for field in ("model", "data", "protocol", "runtime", "resources"):
        assert getattr(cal, field) == getattr(hold, field)
    base = load("r5_base")
    assert base.experiment.seed not in (cal.experiment.seed, hold.experiment.seed)


def test_checkpoint_steps_are_refresh_steps():
    for name in R5 + ["screen"]:
        spec = load(name)
        interval = spec.optimizer.matrix["refresh_interval"]
        steps = list(spec.protocol.checkpoint_steps)
        assert steps == sorted(set(steps))
        assert all(s % interval == 0 and 0 < s < spec.protocol.steps for s in steps), name


def test_gh200_variants_keep_the_global_batch():
    for l4, gh in (("r5_cal", "r5_cal_gh200"), ("r5_hold", "r5_hold_gh200")):
        a, b = load(l4), load(gh)
        assert a.data == b.data  # same global batch, same data
        assert a.protocol == b.protocol
        assert a.optimizer == b.optimizer and a.experiment.seed == b.experiment.seed
        assert a.runtime.microbatch_size == 8  # L4: 8 x 2 accumulation
        assert a.data.global_batch_sequences % a.runtime.microbatch_size == 0
        assert (
            b.runtime.microbatch_size == b.data.global_batch_sequences == 16
        )  # GH200: one microbatch
        assert a.digest() != b.digest()


@pytest.mark.parametrize("name", RUN_CONFIGS)
def test_optimizer_section_of_the_mandate(name):
    spec = load(name)
    o, matrix = spec.optimizer, dict(spec.optimizer.matrix)
    assert tuple(o.betas) == (0.9, 0.95)
    assert o.decay_rule == "ndim_lt_2" and o.weight_decay == 0.1
    assert matrix["refresh_interval"] == 128 and matrix["oversampling"] == 8
    assert matrix["from_zero"] is False
    history = {k: dict(v) for k, v in matrix["history"].items()}
    assert sorted(history) == sorted(SELECTED)
    assert all(v == {"mode": "full", "rank": 0} for v in history.values())
    observer = dict(matrix["observer"])
    assert list(observer["ranks"]) == [8, 16, 32, 64]
    assert observer["sketch_dim"] == 16
    assert observer["enabled"] is (not name.startswith("lr_check"))
    assert all(1 <= r <= 512 for r in observer["ranks"])  # m = 512: the smaller side of 512 x 1376


def test_the_digest_is_stable_and_follows_the_content():
    a, b = load("r5_cal"), load("r5_cal")
    assert a.digest() == b.digest()
    assert len(a.digest()) == 32 and all(c in "0123456789abcdef" for c in a.digest())
    tweaked = load_runspec(DIR / "r5_cal.yaml", ["optimizer.lr=0.002"])
    assert tweaked.digest() != a.digest()


def test_the_selected_matrices_exist_on_dense_42m():
    spec = load("r5_cal")
    adapter = build_dense("dense_42m", seed=0)
    comp = build_optimizer_for(spec, adapter, DistEnv())
    assert comp is not None and len(comp.parts) == 1
    opt = comp.parts[0].opt
    for key in SELECTED:
        assert opt.mode_of("model." + key) == ("full", 0)
        assert tuple(adapter.parameter("model." + key).shape) == (512, 1376)
    # every parameter belongs to the one optimizer; only the three selected ones may carry a history
    named = dict(adapter.named_parameters())
    assert sum(len(g["params"]) for g in opt.param_groups) == len(named)
    expected = 4 * sum(512 * 1376 + 512 + 1376 for _ in SELECTED)
    assert math.isclose(sum(opt.formula_bytes("model." + k) for k in SELECTED), expected)


def test_r5_uses_the_screened_lr():
    # E-0018 pre-registration: R5 peak LR 1e-3 (T-0039 screen, D-0044); screen and LR checks keep their own
    for name in ("r5_cal", "r5_hold", "r5_cal_gh200", "r5_hold_gh200"):
        assert load(name).optimizer.lr == 1e-3


def test_r5_reads_data_v2_and_the_screen_stays_on_v1():
    # RQ-0004 option A (T-0049): R5 on v2; the screen keeps the data it ran with (v1)
    for name in ("r5_cal", "r5_hold", "r5_cal_gh200", "r5_hold_gh200"):
        assert load(name).data.manifest == "src/physopt/configs/data/v2.json"
    assert load("screen").data.manifest == "src/physopt/configs/data/v1.json"

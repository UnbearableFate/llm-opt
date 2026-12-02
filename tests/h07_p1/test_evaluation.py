"""Per-sequence dev evaluation equals Runner.evaluate and is deterministic."""

import numpy as np
import pytest
import torch
from h07p1_helpers import SEQ_LEN, dev_source, fresh_runner

from physopt.experiments.h07_p1.evaluation import (
    DevSource,
    evaluate_per_sequence,
    load_eval,
    runner_evaluate,
)


def test_dev_source_covers_the_whole_dev_split_in_order(tiny):
    dev = dev_source(tiny)
    ids = dev.ids()
    assert len(ids) == 12 and ids == sorted(ids)
    sample = dev.get(ids[3])
    assert sample.input_ids.shape == (SEQ_LEN,) and int(sample.loss_mask.sum()) == SEQ_LEN
    assert sample.sample_id == ids[3]
    assert dev_source(tiny, limit=5).ids() == ids[:5]
    with pytest.raises(KeyError):  # a training id is not in the dev split
        runner, _ = fresh_runner(tiny)
        dev.get(runner.source.peek_global_batch()[0])


def test_totals_equal_runner_evaluate_and_are_bitwise_repeatable(tiny, tmp_path):
    runner, _ = fresh_runner(tiny)
    dev = dev_source(tiny)
    first = evaluate_per_sequence(runner, dev)
    second = evaluate_per_sequence(runner, dev)
    reference = runner_evaluate(runner, dev)
    # Runner.evaluate's own number: the microbatch sums, added in the same order
    assert first.runner_style_sum == reference.loss_sum
    assert first.total_tokens == reference.n_tokens == 12 * SEQ_LEN
    assert first.total_nll == pytest.approx(reference.loss_sum, rel=1e-6)
    assert first.mean_nll == pytest.approx(reference.mean_nll, rel=1e-6)
    # deterministic: identical arrays on a repeat at one state
    assert np.array_equal(first.nll_sum, second.nll_sum)
    assert np.array_equal(first.n_tokens, second.n_tokens)
    assert np.array_equal(first.sample_ids, np.asarray(dev.ids()))
    assert first.nll_sum.shape == (12,) and np.all(np.isfinite(first.nll_sum))
    # each sequence's sum is that sequence's own NLL (a one-sequence call agrees)
    one = evaluate_per_sequence(runner, dev, [dev.ids()[4]])
    assert one.nll_sum[0] == pytest.approx(first.nll_sum[4], rel=1e-5)
    # round trip through npz
    digest = first.save(tmp_path / "e.npz", step=0)
    loaded = load_eval(tmp_path / "e.npz")
    assert np.array_equal(loaded["nll_sum"], first.nll_sum) and len(digest) == 32
    assert float(loaded["runner_style_sum"]) == first.runner_style_sum


def test_evaluation_changes_no_training_state(tiny):
    runner, _ = fresh_runner(tiny)
    before = (
        runner.clock.as_dict(),
        runner.source.state_dict(),
        [p.detach().clone() for p in runner.adapter.params],
    )
    evaluate_per_sequence(runner, dev_source(tiny))
    runner_evaluate(runner, dev_source(tiny))
    assert runner.clock.as_dict() == before[0]
    assert runner.source.state_dict() == before[1]
    assert all(torch.equal(a, b) for a, b in zip(runner.adapter.params, before[2], strict=True))
    assert runner.adapter.model.training  # restored to the mode it had


def test_final_test_split_stays_closed(tiny):
    from physopt.data.dataset import FinalTestAccessError

    with pytest.raises(FinalTestAccessError):
        DevSource.open(tiny["manifest"], split="test", sequence_length=SEQ_LEN)

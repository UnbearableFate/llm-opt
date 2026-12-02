import numpy as np
import pytest

from physopt.experiments.n3_p0 import design
from physopt.experiments.n3_p0.design import Cell, Stream, draw_residuals, make_instance


def fixture(**kwargs):
    return Cell(
        seed=65001, buffers=2, batches_per_buffer=8, batch_size=3, band_periods=(4, 8), **kwargs
    )


def test_fixed_membership_and_reconstituted_exposure():
    cell = fixture()
    instance = make_instance(cell)
    fixed = instance.schedules["blue"].layout
    for name in ("blue", "red", "same_batch_random", "shuffled_feature_blue"):
        assert instance.schedules[name].layout is fixed
    for name, schedule in instance.schedules.items():
        batches = schedule.layout.members
        for w in range(cell.buffers):
            expected = np.arange(w * cell.examples_per_buffer, (w + 1) * cell.examples_per_buffer)
            np.testing.assert_array_equal(np.sort(batches[w].ravel()), expected)
            np.testing.assert_array_equal(np.sort(schedule.order[w]), np.arange(8))
        if name == "stratified":
            cluster_count = (instance.labels[batches] > 0).sum(axis=-1)
            assert np.all(np.ptp(cluster_count, axis=1) <= 1)
        if name in ("stratified", "ordinary_random"):
            assert not np.array_equal(batches, fixed.members)
    with pytest.raises(ValueError, match="read-only"):
        fixed.members[0, 0, 0] = -1


def test_shuffled_features_preserve_histogram_and_random_ties(monkeypatch):
    captured = []
    choose = design.imbalance_order

    def capture(features, ties, *, red=False):
        captured.append((features.copy(), ties.copy(), red))
        return choose(features, ties, red=red)

    monkeypatch.setattr(design, "imbalance_order", capture)
    make_instance(fixture())
    for i in (0, 3):
        raw, ties, _ = captured[i]
        shuffled, shuffled_ties, _ = captured[i + 2]
        np.testing.assert_array_equal(np.sort(raw), np.sort(shuffled))
        np.testing.assert_array_equal(ties, shuffled_ties)
    assert any(not np.array_equal(captured[i][0], captured[i + 2][0]) for i in (0, 3))
    np.testing.assert_array_equal(choose(np.ones(8, dtype=int), ties), ties)
    np.testing.assert_array_equal(choose(np.ones(8, dtype=int), ties, red=True), ties)


@pytest.mark.parametrize("law", ["fixed-buffer-mean", "iid"])
def test_residual_streams_replay_independently_of_signal_and_each_other(law):
    null = fixture(r2=0, residual_law=law)
    positive = fixture(r2=0.3, residual_law=law, curvature_contrast=0.6)
    a = draw_residuals(null, Stream.OUTCOME_RESIDUALS, 0)
    b = draw_residuals(positive, Stream.OUTCOME_RESIDUALS, 0) / positive.residual_scale
    np.testing.assert_allclose(a, b, atol=1e-15)
    np.testing.assert_array_equal(a, draw_residuals(null, Stream.OUTCOME_RESIDUALS, 0))
    assert not np.array_equal(a, draw_residuals(null, Stream.PREDICTOR_RESIDUALS, 0))
    assert not np.array_equal(a, draw_residuals(null, Stream.OUTCOME_RESIDUALS, 1))
    if law == "fixed-buffer-mean":
        np.testing.assert_allclose(a.reshape(2, 24, -1).sum(axis=1), 0, atol=1e-14)


def test_positive_curvature_and_population_grid_config():
    for dimension, condition_number, r2 in ((16, 10, 0), (128, 100, 0.01), (16, 1000, 0.3)):
        cell = fixture(
            dimension=dimension, condition_number=condition_number, r2=r2, curvature_contrast=0.9
        )
        assert cell.curvature[0] == 1
        assert cell.curvature[-1] == pytest.approx(condition_number)
        assert np.all(cell.curvature * (1 - cell.curvature_contrast) > 0)
        assert (cell.feature_scale**2 + cell.residual_scale**2) == pytest.approx(1)


def test_checks_buffer_duration_and_requires_a_real_bin():
    with pytest.raises(ValueError, match="band periods"):
        Cell(seed=65001, batches_per_buffer=8)
    with pytest.raises(ValueError, match="no nonzero Fourier bin"):
        Cell(seed=65001, batches_per_buffer=8, band_periods=(3.1, 3.2))

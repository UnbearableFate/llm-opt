import hashlib
import json
from dataclasses import replace
from io import StringIO
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from physopt.experiments.n3_r1.__main__ import DirectionSource, time_grid
from physopt.experiments.n3_r1.jvp import SequenceBatch, SequenceJVP
from physopt.models.dense import DenseSpec, build_dense


@pytest.fixture
def tiny():
    spec = DenseSpec("test", 2, 16, 32, 2, vocab=19, head_dim=8, max_positions=32)
    adapter = build_dense(spec, seed=91, dtype=torch.float64)
    adapter.model.eval()
    batch = SequenceBatch(
        input_ids=torch.tensor([[1, 8, 10, 3, 6], [5, 6, 2, 11, 0], [9, 4, 3, 2, 7]]),
        targets=torch.tensor([[8, 10, -100, 6, 7], [6, -100, 11, -100, 1], [4, 3, 2, 7, 1]]),
        loss_mask=torch.tensor([[1, 1, 0, 1, 1], [1, 0, 1, 0, 1], [1, 1, 1, 1, 1]]),
        sample_ids=torch.tensor([901, 703, 852]),
    )
    return adapter, batch


def test_forward_jvp_matches_independent_sequence_gradients(tiny):
    adapter, batch = tiny
    kernel = SequenceJVP(adapter)
    layout = kernel.layout
    emb = adapter.model.get_input_embeddings().weight
    assert emb is adapter.model.get_output_embeddings().weight
    assert layout[0]["name"] == "model.embed_tokens.weight"
    assert layout[0]["aliases"] == ["lm_head.weight"]
    assert kernel.width == sum(p.numel() for p in adapter.model.parameters())

    rng = torch.Generator().manual_seed(43)
    rows = torch.randn(4, kernel.width, dtype=kernel.dtype, generator=rng)
    rows[0, emb.numel() :] = 0  # Only the tied parameter contributes in this direction.
    rows[1].zero_()
    emb.grad = torch.full_like(emb, 3)
    state_before = {name: t.clone() for name, t in adapter.model.state_dict().items()}
    buffers_before = {name: t.clone() for name, t in adapter.named_buffers()}

    expected, means = [], []
    with sdpa_kernel(SDPBackend.MATH):
        for tokens, targets, mask in zip(batch.input_ids, batch.targets, batch.loss_mask):
            logits = adapter.model(input_ids=tokens[None, :], use_cache=False).logits[0]
            valid = mask.bool()
            loss = F.cross_entropy(logits[valid], targets[valid])
            grads = torch.autograd.grad(loss, adapter.params)
            expected.append(rows @ torch.cat([g.reshape(-1) for g in grads]))
            means.append(loss.detach())

    whole = kernel.project_chunk(batch, rows, layout=layout)
    batched = SequenceJVP(adapter, batch_directions=True).project_chunk(batch, rows, layout=layout)
    chunks = list(kernel.project(batch, iter((rows[:1], rows[1:3], rows[3:])), layout=layout))
    # Llama RMSNorm still computes in FP32 with FP64 parameters.
    torch.testing.assert_close(whole.derivatives, torch.stack(expected), atol=5e-7, rtol=5e-7)
    torch.testing.assert_close(batched.derivatives, torch.stack(expected), atol=5e-7, rtol=5e-7)
    torch.testing.assert_close(batched.derivatives, whole.derivatives, atol=5e-7, rtol=5e-7)
    torch.testing.assert_close(batched.mean_nll, whole.mean_nll, atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(whole.mean_nll, torch.stack(means), atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(whole.derivatives[:, 1], torch.zeros(3, dtype=kernel.dtype))
    torch.testing.assert_close(whole.derivatives, torch.cat([c.derivatives for c in chunks], dim=1))
    for result in (whole, batched, *chunks):
        assert torch.equal(result.sample_ids, batch.sample_ids)
        assert torch.equal(result.loss_mask, batch.loss_mask.bool())
        assert result.effective_tokens.tolist() == [4, 3, 5]
        assert not result.derivatives.requires_grad
    assert emb is adapter.model.get_input_embeddings().weight
    assert emb is adapter.model.get_output_embeddings().weight
    assert torch.equal(emb.grad, torch.full_like(emb, 3))
    assert all(p.grad is None for p in adapter.params if p is not emb)
    for name, t in adapter.model.state_dict().items():
        assert torch.equal(t, state_before[name])
    for name, t in adapter.named_buffers():
        assert torch.equal(t, buffers_before[name])

    with torch.no_grad():
        emb.add_(100)
    frozen = kernel.project_chunk(batch, rows, layout=layout)
    torch.testing.assert_close(frozen.derivatives, whole.derivatives)
    torch.testing.assert_close(frozen.mean_nll, whole.mean_nll)


def test_invalid_direction_metadata_and_sequences(tiny):
    adapter, batch = tiny
    kernel = SequenceJVP(adapter)
    rows = torch.zeros((1, kernel.width), dtype=kernel.dtype)
    layout = kernel.layout
    bad_alias = kernel.layout
    bad_alias[0]["aliases"].clear()
    for bad_layout in (bad_alias, list(reversed(layout))):
        with pytest.raises(ValueError, match="ordered parameter"):
            kernel.project_chunk(batch, rows, layout=bad_layout)
    with pytest.raises(ValueError, match="direction dtype"):
        kernel.project_chunk(batch, rows.float(), layout=layout)
    with pytest.raises(ValueError, match="tangent matrix"):
        kernel.project_chunk(batch, rows[:, :-1], layout=layout)
    with pytest.raises(ValueError, match="at least one valid"):
        kernel.project_chunk(
            replace(batch, loss_mask=torch.zeros_like(batch.loss_mask)),
            rows,
            layout=layout,
        )
    with torch.inference_mode(), pytest.raises(RuntimeError, match="disables forward AD"):
        kernel.project_chunk(batch, rows, layout=layout)
    rows[0, 0] = torch.nan
    with pytest.raises(FloatingPointError, match="nonfinite parameter tangent"):
        kernel.project_chunk(batch, rows, layout=layout)


def test_external_matrix_load_is_ordered_and_uses_the_same_kernel(tiny, tmp_path):
    adapter, batch = tiny
    adapter.model.float()
    kernel = SequenceJVP(adapter)
    args = SimpleNamespace(
        direction_seed=91,
        directions=3,
        direction_matrix=tmp_path / "directions.npy",
        direction_layout=tmp_path / "layout.json",
    )
    rows = torch.randn(3, kernel.width, generator=torch.Generator().manual_seed(12))
    np.save(args.direction_matrix, rows.numpy())
    args.direction_layout.write_text(json.dumps(kernel.layout))
    source = DirectionSource(args, kernel)
    chunks = list(
        kernel.project(batch, (source.read(0, 1), source.read(1, 3)), layout=source.layout)
    )
    whole = kernel.project_chunk(batch, rows, layout=kernel.layout)
    torch.testing.assert_close(whole.derivatives, torch.cat([c.derivatives for c in chunks], dim=1))
    args.direction_layout.write_text(json.dumps(list(reversed(kernel.layout))))
    with pytest.raises(ValueError, match="ordered parameter"):
        DirectionSource(args, kernel)


def test_timing_counts_short_axes_and_order(tiny, tmp_path):
    adapter, batch = tiny
    kernel = SequenceJVP(adapter)
    args = SimpleNamespace(
        direction_seed=91,
        direction_matrix=None,
        directions=3,
        output=tmp_path,
    )
    source = DirectionSource(args, kernel)
    torch.testing.assert_close(source.read(0, 3), torch.cat([source.read(0, 2), source.read(2, 3)]))

    class Reader:
        def read(self, ids):
            index = [batch.sample_ids.tolist().index(i) for i in ids]
            return {
                name: value[index].numpy()
                for name, value in zip(
                    ("input_ids", "targets", "loss_mask", "sample_id"),
                    (batch.input_ids, batch.targets, batch.loss_mask, batch.sample_ids),
                )
            }

    report, journal = {"grid": []}, StringIO()
    time_grid(
        args,
        report,
        kernel,
        source,
        Reader(),
        [703, 852],
        [852, 703, 901],
        [(2, 2)],
        journal,
        hashlib.blake2b(digest_size=16),
    )
    (cell,) = report["grid"]
    assert cell["warmup_tiles"] == 1
    assert cell["measured_tiles"] == 4
    assert cell["distinct_sequences_measured"] == 3
    assert cell["measured_input_tokens"] == 15
    assert cell["measured_effective_tokens"] == 12
    assert cell["measured_sequence_direction_pairs"] == 9
    assert cell["measured_directional_tokens"] == 45
    assert cell["measured_effective_directional_tokens"] == 36
    records = list(map(json.loads, journal.getvalue().splitlines()))
    dual_seconds = sum(record["seconds"]["jvp"] for record in records[1:])
    assert cell["measured_component_seconds"]["jvp"] == pytest.approx(dual_seconds)
    assert cell["jvp_only_directional_tokens_per_second"] == pytest.approx(45 / dual_seconds)
    assert [(r["directions"], r["window"]) for r in records[1:]] == [
        ([0, 2], [0, 2]),
        ([0, 2], [2, 3]),
        ([2, 3], [0, 2]),
        ([2, 3], [2, 3]),
    ]
    with np.load(tmp_path / records[-1]["output"]) as artifact:
        assert artifact["sample_ids"].tolist() == [901]
        assert artifact["direction_indices"].tolist() == [2]
        assert artifact["derivatives"].shape == (1, 1)


def test_pilot_precision_reference_uses_identical_rows_and_handles_zero(tiny):
    from physopt.experiments.n3_r1.__main__ import compare_precision

    adapter, batch = tiny
    adapter.model.float()
    kernel = SequenceJVP(adapter, bf16=True, batch_directions=True)
    rows = torch.randn(2, kernel.width, generator=torch.Generator().manual_seed(74))
    rows[0].zero_()
    summary = compare_precision(adapter, kernel, rows, batch)
    oracle = SequenceJVP(adapter).project_chunk(batch, rows, layout=kernel.layout)
    assert summary["reference"] == oracle.derivatives.tolist()
    assert summary["sample_ids"] == batch.sample_ids.tolist()
    assert summary["relative_error_row_major"][::2] == [None] * len(batch.sample_ids)
    values = torch.tensor(summary["timed_policy_values"])
    assert torch.isfinite(values).all() and 0 <= summary["relative_l2_error"] < 0.25


def test_completed_rate_survives_cutoff_during_later_cell(tiny, tmp_path):
    import runpy

    from physopt.experiments.n3_r1.__main__ import _write_json

    adapter, batch = tiny
    kernel = SequenceJVP(adapter)
    output = tmp_path / "step-6104-serial-pilot"
    output.mkdir()
    args = SimpleNamespace(direction_seed=7301, direction_matrix=None, directions=2, output=output)
    source = DirectionSource(args, kernel)
    fields = ("input_ids", "targets", "loss_mask", "sample_id")
    tensors = (batch.input_ids, batch.targets, batch.loss_mask, batch.sample_ids)

    class CutoffReader:
        reads = 0

        def read(self, ids):
            self.reads += 1
            # First cell: warmup + 3 samples x 2 directions. The second cell
            # completes its warmup and first measured tile before the cutoff.
            if self.reads == 10:
                raise SystemExit("PBS cutoff")
            rows = [batch.sample_ids.tolist().index(i) for i in ids]
            return {name: tensor[rows].numpy() for name, tensor in zip(fields, tensors, strict=True)}

    report = {"status": "running", "grid": [], "resolved_config": {
        "step": 6104, "grid": "pilot", "direction_mode": "serial", "directions": 2,
        "sequences": 3, "direction_seed": 7301, "direction_origin": "generated_timing_only",
    }}
    _write_json(output / "report.json", report)
    with (output / "tiles.jsonl").open("x") as journal, pytest.raises(SystemExit, match="PBS cutoff"):
        time_grid(args, report, kernel, source, CutoffReader(), [703, 852], [852, 703, 901],
                  [(1, 1), (2, 1)], journal, hashlib.blake2b(digest_size=16))
    assert report["grid"][1]["measured_tiles"] == 1
    # Analyze only what is on disk, bypassing the orderly invocation teardown.
    arm = {"seeds": [7301], "config": {
        "steps": [6104], "invocations_per_checkpoint": [{"grid": "pilot", "mode": "serial", "directions": 2}],
        "sequences_per_cell": 3, "tokens_per_sequence": 5,
        "full_sequences_per_checkpoint": 32768, "full_directions_per_checkpoint": 96,
    }}
    summary = runpy.run_path("research/work/T-0074/pilot.py")["summarize"](arm, tmp_path)
    saved, = summary["invocations"][output.name]["complete_cells"]
    assert saved["measured_tiles"] == 6 and saved["measured_directional_tokens"] == 30
    assert summary["peak_rates"][6104]["tile"] == saved["measured_directional_tokens_per_second"]
    assert summary["optimistic_jvp_hours"]["kernel"] > 0

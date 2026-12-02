"""Fixed-token data stream v1 (FineWeb-Edu text + codeparrot-clean code, TinyLlama tokenizer).

Public surface (interface of plan.md §4):

* :class:`SequenceDataset` – fixed-length sequences with the causal shift applied once.
* :class:`SequenceSource` / :class:`MixedSequenceSource` – resumable, world-size-independent
  global batches of sample ids; ``state_dict()/load_state_dict()`` hold the cursor.
* :class:`SampleReader` / :func:`fetch` / :func:`to_torch` – ids -> samples.
* :func:`iter_eval_batches` – first K sequences of a held-out split in fixed order.
* ``physopt data build|verify|info`` – build and check the on-disk data.
"""

from physopt.data.dataset import (
    FinalTestAccessError,
    SampleReader,
    SequenceDataset,
    add_event_sink,
    emit_event,
    iter_eval_batches,
    remove_event_sink,
    to_torch,
)
from physopt.data.manifest import data_root, default_manifest_path, fingerprint, load_manifest
from physopt.data.source import (
    Batch,
    MixedSequenceSource,
    SequenceSource,
    SequenceSourceProtocol,
    fetch,
    microbatch_slice,
)
from physopt.data.splits import decode_sample_id, encode_sample_id

__all__ = [
    "Batch",
    "FinalTestAccessError",
    "MixedSequenceSource",
    "SampleReader",
    "SequenceDataset",
    "SequenceSource",
    "SequenceSourceProtocol",
    "add_event_sink",
    "data_root",
    "decode_sample_id",
    "default_manifest_path",
    "emit_event",
    "encode_sample_id",
    "fetch",
    "fingerprint",
    "iter_eval_batches",
    "load_manifest",
    "microbatch_slice",
    "remove_event_sink",
    "to_torch",
]

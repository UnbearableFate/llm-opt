"""Pinned TinyLlama tokenizer (tokenizer files only; no weights, no chat template)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
)
EXPECTED_VOCAB = 32000
# ids reserved for control tokens in the TinyLlama/LLaMA vocabulary
UNK_ID, BOS_ID, EOS_ID = 0, 1, 2


class Encoder(Protocol):
    """What the build pipeline needs from a tokenizer."""

    eos_id: int

    def encode_batch(self, texts: Sequence[str]) -> list[np.ndarray]: ...


class TinyLlamaEncoder:
    """Fast tokenizer built from ``tokenizer.json``.

    No BOS/EOS is added by ``encode_batch`` (EOS is inserted between documents by the packer).
    The three control tokens are *removed from the added-token table in memory*, so a literal
    ``</s>`` / ``<s>`` / ``<unk>`` inside a document (common in HTML/XML code) is tokenised as
    ordinary text instead of silently injecting a boundary token. Documents therefore never
    contain ids 0–2; this is asserted for every encoded document.
    """

    def __init__(self, tokenizer_json: str | Path):
        from tokenizers import Tokenizer

        raw = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
        vocab = raw["model"]["vocab"]
        if isinstance(vocab, dict):
            by_id = {v: k for k, v in vocab.items()}
        else:  # unigram-style list of (piece, score)
            by_id = {i: p[0] for i, p in enumerate(vocab)}
        assert (by_id[UNK_ID], by_id[BOS_ID], by_id[EOS_ID]) == ("<unk>", "<s>", "</s>"), by_id
        raw["added_tokens"] = []
        self._tok = Tokenizer.from_str(json.dumps(raw))
        self.vocab_size = self._tok.get_vocab_size()
        if self.vocab_size != EXPECTED_VOCAB:
            raise ValueError(f"vocab size {self.vocab_size} != {EXPECTED_VOCAB}")
        self.unk_id, self.bos_id, self.eos_id = UNK_ID, BOS_ID, EOS_ID

    def encode_batch(self, texts: Sequence[str]) -> list[np.ndarray]:
        encs = self._tok.encode_batch(list(texts), add_special_tokens=False)
        out = []
        for e in encs:
            ids = np.asarray(e.ids, dtype=np.int64)
            if ids.size and ids.min() < 3:
                raise AssertionError("control token id produced inside a document")
            out.append(ids.astype(np.uint16))
        return out


def load_encoder(tokenizer_dir: str | Path) -> TinyLlamaEncoder:
    return TinyLlamaEncoder(Path(tokenizer_dir) / "tokenizer.json")

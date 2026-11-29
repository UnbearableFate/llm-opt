"""Normalisation, exact and near-duplicate machinery for the two domains."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

TOKEN_RE = re.compile(r"\w+|[^\w\s]")
MINHASH_SCHEME = "affine64"


def normalize_text(text: str) -> str:
    """Unicode NFC, then strip leading/trailing whitespace (text domain only)."""
    return unicodedata.normalize("NFC", text).strip()


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_valid_utf8(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


class UnionFind:
    """Union-find over strings whose root is always the smallest member.

    ``find(x)`` is therefore the lexicographically smallest repository of x's component, which
    makes the merged group id independent of the order in which pairs are united.
    """

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        parent = self.parent
        parent.setdefault(x, x)
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:  # path compression
            parent[x], x = root, parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        lo, hi = (ra, rb) if ra < rb else (rb, ra)
        self.parent[hi] = lo


# --- near duplicates ----------------------------------------------------------------------------
# The decision "A and B are near-duplicates" is always the *exact* Jaccard similarity of their
# 5-gram token-shingle sets being >= the threshold. MinHash/LSH only proposes candidate pairs;
# the audit over the published documents (``audit_pairs``) is exact as well, so a candidate-recall
# miss can delay a union but can never leave an eligible pair split across publications.

DocPrint = tuple[
    np.ndarray, np.ndarray
]  # (MinHash signature uint64[num_perm], sorted unique shingle hashes uint64)


def shingles(text: str, ngram: int) -> list[bytes]:
    toks = TOKEN_RE.findall(text)
    if not toks:
        return []
    if len(toks) < ngram:
        return [" ".join(toks).encode()]
    return [" ".join(toks[i : i + ngram]).encode() for i in range(len(toks) - ngram + 1)]


def shingle_hashes(sh: Sequence[bytes]) -> np.ndarray:
    """Sorted unique 64-bit hashes of the shingle set (deterministic, process independent)."""
    if not sh:
        return np.empty(0, dtype=np.uint64)
    digests = b"".join(hashlib.blake2b(x, digest_size=8).digest() for x in sh)
    return np.unique(np.frombuffer(digests, dtype="<u8"))


def exact_jaccard(a: np.ndarray, b: np.ndarray) -> float:
    """Jaccard similarity of two sorted-unique hash arrays."""
    if a.size == 0 and b.size == 0:
        return 1.0
    inter = int(np.intersect1d(a, b, assume_unique=True).size)
    return inter / (a.size + b.size - inter)


def doc_print(text: str, num_perm: int, ngram: int, seed: int) -> DocPrint:
    from datasketch import MinHash

    sh = shingles(text, ngram)
    m = MinHash(num_perm=num_perm, seed=seed, scheme=MINHASH_SCHEME)
    if sh:
        m.update_batch(sh)
    return np.asarray(m.hashvalues, dtype=np.uint64), shingle_hashes(sh)


def _print_chunk(args: tuple[Sequence[str], int, int, int]) -> list[DocPrint]:
    texts, num_perm, ngram, seed = args
    return [doc_print(t, num_perm, ngram, seed) for t in texts]


def doc_prints(
    texts: Sequence[str], num_perm: int, ngram: int, seed: int, procs: int = 1, chunk: int = 512
) -> list[DocPrint]:
    """MinHash signature + exact shingle-hash set per text (order preserved; same for any ``procs``)."""
    if procs <= 1 or len(texts) <= chunk:
        return _print_chunk((texts, num_perm, ngram, seed))
    jobs = [(texts[i : i + chunk], num_perm, ngram, seed) for i in range(0, len(texts), chunk)]
    with ProcessPoolExecutor(max_workers=procs, mp_context=get_context("fork")) as ex:
        parts = list(ex.map(_print_chunk, jobs))
    return [p for part in parts for p in part]


class NearDupIndex:
    """Incremental near-duplicate finder: LSH proposes, exact Jaccard decides.

    ``add`` returns the earlier keys whose shingle set has exact Jaccard >= ``threshold`` with the
    new document. LSH uses ``bands`` x ``rows`` slots (default 32 x 4: recall > 1 - 1e-10 at
    J = 0.85, deliberately generous because every candidate is confirmed exactly).
    """

    def __init__(
        self,
        threshold: float,
        num_perm: int,
        seed: int,
        bands: int = 32,
        rows: int = 4,
    ):
        from datasketch import MinHashLSH

        if bands * rows > num_perm:
            raise ValueError("bands * rows exceeds num_perm")
        self.threshold, self.num_perm, self.seed = threshold, num_perm, seed
        self._lsh = MinHashLSH(num_perm=num_perm, params=(bands, rows))
        self._shingles: dict[int, np.ndarray] = {}

    def _minhash(self, sig: np.ndarray):
        from datasketch import MinHash

        return MinHash(
            num_perm=self.num_perm, seed=self.seed, hashvalues=sig, scheme=MINHASH_SCHEME
        )

    def shingles_of(self, key: int) -> np.ndarray:
        return self._shingles[key]

    def add(self, key: int, doc: DocPrint) -> list[int]:
        sig, sh = doc
        mh = self._minhash(sig)
        hits = []
        for other in self._lsh.query(mh):
            o = self._shingles[other]
            lo, hi = sorted((o.size, sh.size))
            if hi and lo / hi < self.threshold:  # J <= min/max: cannot reach the threshold
                continue
            if exact_jaccard(o, sh) >= self.threshold:
                hits.append(other)
        self._lsh.insert(key, mh)
        self._shingles[key] = sh
        return sorted(hits)


def audit_pairs(shingle_sets: dict[int, np.ndarray], threshold: float) -> list[tuple[int, int]]:
    """All pairs among ``shingle_sets`` with exact Jaccard >= ``threshold`` (complete, no sampling).

    Complete because J(A, B) <= min(|A|, |B|) / max(|A|, |B|): only pairs whose sizes are within
    ``threshold`` of each other can qualify, and those are all intersected exactly.
    """
    keys = sorted(shingle_sets, key=lambda k: (shingle_sets[k].size, k))
    sizes = [shingle_sets[k].size for k in keys]
    out = []
    for i, a in enumerate(keys):
        sa = sizes[i]
        for j in range(i + 1, len(keys)):
            if sizes[j] * threshold > sa:  # sa / sizes[j] < threshold, and sizes only grow
                break
            if exact_jaccard(shingle_sets[a], shingle_sets[keys[j]]) >= threshold:
                out.append((min(a, keys[j]), max(a, keys[j])))
    return sorted(out)

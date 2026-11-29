"""Normalisation, exact and near-duplicate machinery for the two domains."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable, Sequence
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


# --- MinHash ------------------------------------------------------------------------------------


def shingles(text: str, ngram: int) -> list[bytes]:
    toks = TOKEN_RE.findall(text)
    if not toks:
        return []
    if len(toks) < ngram:
        return [" ".join(toks).encode()]
    return [" ".join(toks[i : i + ngram]).encode() for i in range(len(toks) - ngram + 1)]


def minhash_signature(text: str, num_perm: int, ngram: int, seed: int) -> np.ndarray:
    from datasketch import MinHash

    m = MinHash(num_perm=num_perm, seed=seed, scheme=MINHASH_SCHEME)
    sh = shingles(text, ngram)
    if sh:
        m.update_batch(sh)
    return np.asarray(m.hashvalues, dtype=np.uint64)


def _signature_chunk(args: tuple[Sequence[str], int, int, int]) -> list[np.ndarray]:
    texts, num_perm, ngram, seed = args
    return [minhash_signature(t, num_perm, ngram, seed) for t in texts]


def signatures(
    texts: Sequence[str], num_perm: int, ngram: int, seed: int, procs: int = 1, chunk: int = 512
) -> list[np.ndarray]:
    """MinHash signatures of ``texts`` (order preserved; identical for any ``procs``)."""
    if procs <= 1 or len(texts) <= chunk:
        return _signature_chunk((texts, num_perm, ngram, seed))
    jobs = [(texts[i : i + chunk], num_perm, ngram, seed) for i in range(0, len(texts), chunk)]
    with ProcessPoolExecutor(max_workers=procs, mp_context=get_context("fork")) as ex:
        parts = list(ex.map(_signature_chunk, jobs))
    return [s for part in parts for s in part]


class NearDupIndex:
    """Incremental MinHash-LSH. ``add`` returns earlier keys whose estimated Jaccard >= threshold.

    Candidate generation uses datasketch's LSH; every candidate is then confirmed against the
    estimated Jaccard (fraction of agreeing signature slots), so the result does not depend on
    the LSH band layout beyond candidate recall.
    """

    def __init__(self, threshold: float, num_perm: int, seed: int):
        from datasketch import MinHashLSH

        self.threshold = threshold
        self.num_perm = num_perm
        self.seed = seed
        self._lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        self._sigs: dict[int, np.ndarray] = {}

    def _minhash(self, sig: np.ndarray):
        from datasketch import MinHash

        return MinHash(
            num_perm=self.num_perm, seed=self.seed, hashvalues=sig, scheme=MINHASH_SCHEME
        )

    def add(self, key: int, sig: np.ndarray) -> list[int]:
        mh = self._minhash(sig)
        hits = []
        for other in self._lsh.query(mh):
            if float(np.mean(self._sigs[other] == sig)) >= self.threshold:
                hits.append(other)
        self._lsh.insert(key, mh)
        self._sigs[key] = sig
        return sorted(hits)


def group_repositories(
    records: Iterable[tuple[int, str]],
    sigs: Sequence[np.ndarray],
    threshold: float,
    num_perm: int,
    seed: int,
) -> tuple[UnionFind, int]:
    """Union repositories that own near-duplicate files.

    ``records`` is ``(ordinal, repo)`` in fixed order; ``sigs`` aligned with it. Returns the
    union-find and the number of near-duplicate file pairs found.
    """
    index = NearDupIndex(threshold, num_perm, seed)
    uf = UnionFind()
    repo_of: dict[int, str] = {}
    pairs = 0
    for (ordinal, repo), sig in zip(records, sigs, strict=True):
        uf.find(repo)
        for other in index.add(ordinal, sig):
            pairs += 1
            uf.union(repo, repo_of[other])
        repo_of[ordinal] = repo
    return uf, pairs

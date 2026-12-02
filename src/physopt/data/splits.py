"""Group-level split rule and stable identifiers for the fixed-token data stream.

Everything here is a pure function of its inputs; the formulas are the ones fixed in
docs/plan.md §2.2 and the T-B task card, and tests/data re-derive them independently.
"""

from __future__ import annotations

import hashlib

SPLIT_SALT = "|split-v1"
N_BUCKETS = 10_000
DEV_BUCKETS = (0, 50)  # [lo, hi)
TEST_BUCKETS = (50, 100)
TRAIN_BUCKETS = (100, N_BUCKETS)

PROBE_SALT = "|probe-v1"
PROBE_MOD = 100  # 1 % of the *training* groups form the held-out probe bucket

SPLITS = ("train", "dev", "test", "probe")
SPLIT_CODES = {"train": 0, "dev": 1, "test": 2, "probe": 3}
DOMAIN_IDS = {"text": 0, "code": 1}
DOMAIN_NAMES = {v: k for k, v in DOMAIN_IDS.items()}


def split_bucket(group_id: str, salt: str = SPLIT_SALT) -> int:
    """``int(SHA256((group_id + salt).encode()).hexdigest(), 16) % 10000``."""
    return int(hashlib.sha256((group_id + salt).encode()).hexdigest(), 16) % N_BUCKETS


def split_for_bucket(bucket: int) -> str:
    """0–49 dev, 50–99 final test, everything else train."""
    if not 0 <= bucket < N_BUCKETS:
        raise ValueError(f"bucket {bucket} outside [0, {N_BUCKETS})")
    if bucket < DEV_BUCKETS[1]:
        return "dev"
    if bucket < TEST_BUCKETS[1]:
        return "test"
    return "train"


def split_of_group(group_id: str) -> str:
    return split_for_bucket(split_bucket(group_id))


def is_probe_group(group_id: str, seed: int) -> bool:
    """True for the fixed-seed 1 % of groups that are held out of training as probe candidates.

    Only meaningful for groups whose split is ``train``; the probe set never overlaps dev/test
    because those are decided first.
    """
    digest = hashlib.sha256((f"{group_id}{PROBE_SALT}|{seed}").encode()).hexdigest()
    return int(digest, 16) % PROBE_MOD == 0


def hash63(text: str) -> int:
    """Stable non-negative int64 derived from a string (used for the integer ``group_id``)."""
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") & ((1 << 63) - 1)


# --- sample ids ---------------------------------------------------------------------------------
# sample_id = split(7 bit) << 56 | domain(8 bit) << 48 | seq_len(16 bit) << 32 | index(32 bit)
# Strictly positive int64, stable across runs, decodable.


def encode_sample_id(split: str, domain_id: int, seq_len: int, index: int) -> int:
    if split not in SPLIT_CODES:
        raise ValueError(f"unknown split {split!r}")
    if not (0 <= domain_id < 256 and 0 < seq_len < (1 << 16) and 0 <= index < (1 << 32)):
        raise ValueError(f"sample id field out of range: {domain_id=} {seq_len=} {index=}")
    return (SPLIT_CODES[split] << 56) | (domain_id << 48) | (seq_len << 32) | index


def decode_sample_id(sample_id: int) -> tuple[str, int, int, int]:
    sample_id = int(sample_id)
    code = (sample_id >> 56) & 0x7F
    names = {v: k for k, v in SPLIT_CODES.items()}
    if code not in names:
        raise ValueError(f"not a sample id: {sample_id}")
    return (
        names[code],
        (sample_id >> 48) & 0xFF,
        (sample_id >> 32) & 0xFFFF,
        sample_id & 0xFFFFFFFF,
    )

"""Split rule: hand-computed samples, boundaries, stable ids."""

import hashlib

import pytest

from physopt.data.splits import (
    SPLIT_CODES,
    decode_sample_id,
    encode_sample_id,
    hash63,
    is_probe_group,
    split_bucket,
    split_for_bucket,
    split_of_group,
)

# Computed by hand from the formula int(sha256((g + "|split-v1").encode()).hexdigest(), 16) % 10000
HAND = {
    "hello": 5085,
    "octocat/Hello-World": 1480,
    "group-0": 5435,
    "group-1": 4321,
    "ab12": 3735,
    "repo-50": 35,  # dev
    "repo-345": 46,  # dev
    "repo-90": 50,  # first final-test bucket
    "repo-1313": 89,  # final test
}


@pytest.mark.parametrize(("group", "bucket"), sorted(HAND.items()))
def test_bucket_matches_hand_computation(group, bucket):
    assert split_bucket(group) == bucket
    # and the formula spelled out literally
    assert int(hashlib.sha256((group + "|split-v1").encode()).hexdigest(), 16) % 10000 == bucket


@pytest.mark.parametrize(
    ("bucket", "split"),
    [(0, "dev"), (49, "dev"), (50, "test"), (99, "test"), (100, "train"), (9999, "train")],
)
def test_bucket_boundaries(bucket, split):
    assert split_for_bucket(bucket) == split


def test_bucket_out_of_range():
    for bad in (-1, 10000):
        with pytest.raises(ValueError):
            split_for_bucket(bad)


def test_split_of_group_examples():
    assert split_of_group("repo-50") == "dev"
    assert split_of_group("repo-1313") == "test"
    assert split_of_group("hello") == "train"


def test_split_depends_only_on_group_id():
    assert [split_of_group("x/y") for _ in range(3)] == [split_of_group("x/y")] * 3


def test_probe_rule_is_seeded_and_about_one_percent():
    flags = [is_probe_group(f"g{i}", seed=1) for i in range(20000)]
    assert 100 < sum(flags) < 300  # ~1 %
    assert flags != [is_probe_group(f"g{i}", seed=2) for i in range(20000)]
    # literal formula
    g, seed = "g17", 5
    h = int(hashlib.sha256(f"{g}|probe-v1|{seed}".encode()).hexdigest(), 16)
    assert is_probe_group(g, seed) == (h % 100 == 0)


def test_sample_id_roundtrip_and_order():
    sid = encode_sample_id("dev", 1, 1024, 12345)
    assert decode_sample_id(sid) == ("dev", 1, 1024, 12345)
    assert 0 < sid < 2**63
    # exact layout
    assert sid == (SPLIT_CODES["dev"] << 56) | (1 << 48) | (1024 << 32) | 12345
    assert encode_sample_id("dev", 1, 1024, 12346) == sid + 1
    assert (
        len({encode_sample_id(s, d, L, 7) for s in SPLIT_CODES for d in (0, 1) for L in (8, 16)})
        == 16
    )


def test_sample_id_rejects_bad_fields():
    for args in [
        ("nope", 0, 8, 0),
        ("train", 256, 8, 0),
        ("train", 0, 0, 0),
        ("train", 0, 8, 2**32),
    ]:
        with pytest.raises(ValueError):
            encode_sample_id(*args)
    with pytest.raises(ValueError):
        decode_sample_id(0x7F << 56)


def test_hash63_stable_and_nonnegative():
    assert hash63("abc") == hash63("abc") != hash63("abd")
    assert 0 <= hash63("abc") < 2**63
    assert hash63("abc") == int.from_bytes(hashlib.sha256(b"abc").digest()[:8], "big") & (2**63 - 1)

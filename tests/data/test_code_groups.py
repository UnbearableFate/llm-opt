"""Code grouping: repositories, exact duplicates, MinHash near-duplicate union."""

import json

import data_helpers as H
import numpy as np
import pytest

from physopt.data import dedup
from physopt.data.splits import split_of_group

# Quotas big enough that, with planted documents first in source order, every planted document is
# selected (selection takes the first documents of each split until the quota is met).
BIG = {
    "text": {"train": 100, "dev": 20, "test": 20, "probe": 10},
    "code": {"train": 5000, "dev": 5000, "test": 5000},
}


def _build(tmp_path, code_records, targets=None):
    texts = (
        H.texts_for("train", 40)
        + H.texts_for("dev", 6)
        + H.texts_for("test", 6)
        + H.texts_for("probe", 4)
    )
    spec = H.tiny_spec(targets=targets or BIG)
    manifest, _, root = H.write_tiny_manifest(
        tmp_path, spec=spec, texts=texts, code_files={"f1": code_records}
    )
    return manifest, root / "v1"


def _code_groups(manifest, base):
    out = {}
    for split, s in manifest["result"]["domains"]["code"]["splits"].items():
        out[split] = json.loads((base / s["files"]["groups"]["path"]).read_text())
    return out


def _spread_corpus():
    """Plenty of distinct repos in every split so quotas are met."""
    recs = []
    for split, n in (("train", 8), ("dev", 4), ("test", 4)):
        for k in range(n):
            repo = H.repo_for(split, k, prefix="solo")
            recs.append((repo, "a.py", H.code_text(10_000 + len(recs), 25), False))
    return recs


def _docs_by_group(manifest, base, split):
    """{group: [source ordinals]} of the documents stored in a code split."""
    s = manifest["result"]["domains"]["code"]["splits"][split]["files"]
    groups = json.loads((base / s["groups"]["path"]).read_text())
    gidx = np.load(base / s["group_idx"]["path"])
    src = np.load(base / s["src_ordinal"]["path"])
    out = {}
    for g, o in zip(gidx, src, strict=True):
        out.setdefault(groups[g], []).append(int(o))
    return out


@pytest.mark.parametrize(
    ("split_a", "split_b"), [("dev", "train"), ("dev", "test"), ("test", "train")]
)
def test_near_duplicate_files_unite_their_repositories(tmp_path, split_a, split_b):
    # The two repositories would land in different splits on their own; their near-identical files
    # must end up together, under the smallest repository name.
    a, b = H.repo_for(split_a, 7, prefix="zzz"), H.repo_for(split_b, 7, prefix="aaa")
    assert split_of_group(a) != split_of_group(b)
    base_text = H.code_text(4242, 60)
    edited = base_text.replace("fn_4242_0", "renamed_fn", 1)  # tiny edit
    sig = dedup.signatures([base_text, edited], 128, 5, 1)
    assert float(np.mean(sig[0] == sig[1])) >= 0.85, "fixture must be a >=0.85 near-duplicate"
    recs = [(a, "x.py", base_text, False), (b, "y.py", edited, False), *_spread_corpus()]
    manifest, base = _build(tmp_path, recs)
    lo = min(a, b)
    docs = _docs_by_group(manifest, base, split_of_group(lo))
    assert sorted(docs[lo]) == [1, 2]  # both planted files, ordinals 1 and 2, in one group
    all_groups = {g for gs in _code_groups(manifest, base).values() for g in gs}
    assert max(a, b) not in all_groups
    assert manifest["result"]["domains"]["code"]["scan"]["n_repos_merged_by_near_dup"] == 1


def test_dissimilar_files_in_other_repositories_are_not_united(tmp_path):
    a, b = H.repo_for("dev", 7, prefix="zzz"), H.repo_for("train", 7, prefix="aaa")
    recs = [
        (a, "x.py", H.code_text(1, 60), False),
        (b, "y.py", H.code_text(2, 60), False),
        *_spread_corpus(),
    ]
    manifest, base = _build(tmp_path, recs)
    assert manifest["result"]["domains"]["code"]["scan"]["n_repos_merged_by_near_dup"] == 0
    assert [1] == _docs_by_group(manifest, base, "dev")[a]
    assert [2] == _docs_by_group(manifest, base, "train")[b]


def test_unrelated_repositories_stay_separate(tmp_path):
    recs = _spread_corpus()
    manifest, _base = _build(tmp_path, recs)
    scan = manifest["result"]["domains"]["code"]["scan"]
    assert scan["n_repos"] == scan["n_groups"] == len({r for r, *_ in recs})
    assert scan["near_dup_pairs"] == 0


def test_union_find_group_is_smallest_member_and_order_independent():
    pairs = [("d", "c"), ("b", "a"), ("c", "b"), ("x", "y")]
    for order in (pairs, pairs[::-1]):
        uf = dedup.UnionFind()
        for p, q in order:
            uf.union(p, q)
        assert {uf.find(r) for r in "abcd"} == {"a"}
        assert uf.find("x") == uf.find("y") == "x"


def test_exact_duplicate_across_repositories_keeps_first(tmp_path):
    shared = H.code_text(777, 30)
    first, second = H.repo_for("train", 3, prefix="p"), H.repo_for("train", 4, prefix="p")
    recs = [(first, "s.py", shared, False), (second, "copy.py", shared, False), *_spread_corpus()]
    manifest, base = _build(tmp_path, recs)
    scan = manifest["result"]["domains"]["code"]["scan"]
    assert scan["dropped_exact_dup"] == 1
    # the first owner keeps the file; the repository that only owned the copy contributes nothing
    assert _docs_by_group(manifest, base, "train")[first] == [1]
    all_groups = {g for gs in _code_groups(manifest, base).values() for g in gs}
    assert second not in all_groups


def test_filters_applied_and_recorded(tmp_path):
    short, long_ = "x = 1\n", "# c\n" * 4000
    auto = (H.repo_for("train", 9, prefix="q"), "gen.py", H.code_text(5, 30), True)
    recs = _spread_corpus() + [
        ("q/short", "s.py", short, False),
        ("q/long", "l.py", long_, False),
        auto,
    ]
    manifest, _ = _build(tmp_path, recs)
    scan = manifest["result"]["domains"]["code"]["scan"]
    assert scan["dropped_length"] == 2 and scan["dropped_autogenerated"] == 1
    assert manifest["spec"]["domains"]["code"]["filters"] == {
        "min_chars": 20,
        "max_chars": 10_000,
        "drop_autogenerated": 1,
    }


def test_split_follows_group_id_hash_after_merge(tmp_path):
    a, b = H.repo_for("dev", 8, prefix="m"), H.repo_for("test", 8, prefix="m")
    t = H.code_text(31337, 60)
    recs = [
        (a, "a.py", t, False),
        (b, "b.py", t.replace("fn_31337_0", "other", 1), False),
        *_spread_corpus(),
    ]
    manifest, base = _build(tmp_path, recs)
    for split, gs in _code_groups(manifest, base).items():
        for g in gs:
            assert split_of_group(g) == split
    lo = min(a, b)
    assert sorted(_docs_by_group(manifest, base, split_of_group(lo))[lo]) == [1, 2]


def test_signatures_do_not_depend_on_process_count():
    texts = [H.code_text(i, 20) for i in range(6)]
    one = dedup.signatures(texts, 128, 5, 1, procs=1)
    many = dedup.signatures(texts, 128, 5, 1, procs=3, chunk=2)
    assert all(np.array_equal(x, y) for x, y in zip(one, many, strict=True))

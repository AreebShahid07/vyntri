"""Deterministic split tests (Master spec §14, §80)."""

from __future__ import annotations

import numpy as np
import pytest

from vyntri.data import split_manifest, stratified_split
from vyntri.exceptions import SplitError


def _ids(n, prefix="img"):
    return [f"{prefix}_{i:04d}.jpg" for i in range(n)]


def _labels(pattern, classes=("a", "b", "c")):
    y = []
    for i, count in enumerate(pattern):
        y += [classes[i]] * count
    return np.asarray(y)


def test_deterministic_same_seed():
    ids = _ids(90)
    y = _labels([30, 30, 30])
    a = stratified_split(ids, y, seed=7)
    b = stratified_split(ids, y, seed=7)
    for fa, fb in zip(a, b):
        assert (fa == fb).all()


def test_seed_changes_split():
    ids = _ids(90)
    y = _labels([30, 30, 30])
    a = stratified_split(ids, y, seed=1)
    b = stratified_split(ids, y, seed=2)
    a_sets = [frozenset(f.tolist()) for f in a]
    b_sets = [frozenset(f.tolist()) for f in b]
    assert a_sets != b_sets


def test_fold_sizes_match_fractions():
    ids = _ids(1000)
    y = _labels([400, 300, 300])
    train, val = stratified_split(ids, y, fractions=(0.8, 0.2))
    assert len(train) == pytest.approx(800, abs=30)
    assert len(val) == pytest.approx(200, abs=30)
    assert len(train) + len(val) == 1000


def test_stratification_preserved():
    ids = _ids(900)
    y = _labels([300, 300, 300])
    train, val = stratified_split(ids, y, fractions=(0.8, 0.2))
    for c in ("a", "b", "c"):
        frac = np.mean(y[train] == c)
        assert frac == pytest.approx(1 / 3, abs=0.05)


def test_guarantee_all_classes():
    # A rare 3-sample class must appear in both folds.
    ids = _ids(63)
    y = np.asarray(["common"] * 60 + ["rare"] * 3)
    train, val = stratified_split(ids, y, fractions=(0.8, 0.2), guarantee_all_classes=True)
    assert "rare" in set(y[train])
    assert "rare" in set(y[val])


def test_tiny_class_keeps_train():
    # A 1-sample class must land in train (earliest fold).
    ids = _ids(61)
    y = np.asarray(["common"] * 60 + ["rare"] * 1)
    train, val = stratified_split(ids, y, fractions=(0.8, 0.2), guarantee_all_classes=True)
    assert "rare" in set(y[train])


def test_manifest_hash_reproducible():
    ids = _ids(90)
    y = _labels([30, 30, 30])
    identity = {"digest": "abc", "path": "/x"}
    m1 = split_manifest(ids, y, seed=3, dataset_identity=identity)
    m2 = split_manifest(ids, y, seed=3, dataset_identity=identity)
    assert m1["manifest_hash"] == m2["manifest_hash"]
    assert m1["fold_sizes"] == m2["fold_sizes"]


def test_manifest_hash_changes_with_identity():
    ids = _ids(90)
    y = _labels([30, 30, 30])
    m1 = split_manifest(ids, y, seed=3, dataset_identity={"digest": "abc"})
    m2 = split_manifest(ids, y, seed=3, dataset_identity={"digest": "xyz"})
    assert m1["manifest_hash"] != m2["manifest_hash"]


def test_errors():
    with pytest.raises(SplitError):
        stratified_split([], [], fractions=(0.8, 0.2))
    with pytest.raises(SplitError):
        stratified_split(["a.jpg", "b.jpg"], ["same", "same"])
    with pytest.raises(SplitError):
        stratified_split(["a.jpg", "b.jpg"], ["x", "y"], fractions=(1.0, -1.0))

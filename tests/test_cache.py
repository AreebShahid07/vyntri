"""Feature cache tests (Master spec §10, §80)."""

from __future__ import annotations

import numpy as np
import pytest

from vyntri.backbones import backbone_identity
from vyntri.features import FeatureCache, FeatureMatrix, cache_key


def _matrix(n=10, d=4, class_names=None):
    rng = np.random.default_rng(0)
    names = class_names if class_names is not None else np.asarray(["a", "b"])
    labels = np.asarray([names[i % 2] for i in range(n)])
    return FeatureMatrix(
        features=rng.normal(size=(n, d)).astype(np.float32),
        labels=labels,
        class_names=names,
        sample_ids=np.asarray([f"img_{i}.jpg" for i in range(n)]),
        backbone="mobilenet_v3_small@w",
        transform="t",
    )


def test_put_get_roundtrip(tmp_path):
    cache = FeatureCache(str(tmp_path / "cache"))
    key = "abc"
    cache.put(key, _matrix())
    got = cache.get(key)
    assert got is not None
    assert np.array_equal(got.features, _matrix().features)
    assert got.n_samples == 10
    assert got.feature_dim == 4


def test_miss_returns_none(tmp_path):
    cache = FeatureCache(str(tmp_path / "cache"))
    assert cache.get("nope") is None


def test_clear_removes_entries(tmp_path):
    cache = FeatureCache(str(tmp_path / "cache"))
    cache.put("k1", _matrix())
    cache.put("k2", _matrix())
    assert cache.clear() == 2
    assert cache.get("k1") is None


def test_key_changes_with_provenance():
    identity = {"digest": "d1", "path": "/p"}
    base = cache_key(identity, "bb@w", "t1", "float32")
    assert cache_key(identity, "bb@w", "t1", "float32") == base  # deterministic
    assert cache_key({"digest": "d2", "path": "/p"}, "bb@w", "t1", "float32") != base  # dataset change
    assert cache_key(identity, "bb@w2", "t1", "float32") != base  # weights change
    assert cache_key(identity, "bb@w", "t2", "float32") != base  # transform change
    assert cache_key(identity, "bb@w", "t1", "float64") != base  # dtype change


def test_key_changes_with_backbone_identity():
    """Registered backbones have distinct identities, so the same dataset
    never reuses features extracted by another backbone (§10 provenance)."""
    identity = {"digest": "d1", "path": "/p"}
    mb = backbone_identity("mobilenet_v3_small")
    rn = backbone_identity("resnet18")
    assert mb != rn
    assert cache_key(identity, mb, "t", "float32") != cache_key(identity, rn, "t", "float32")
    # And the identity embeds the exact pretrained weights, not just the name.
    assert "MobileNet_V3_Small_Weights" in mb
    assert "ResNet18_Weights" in rn


def test_corrupt_entry_is_a_miss(tmp_path):
    cache = FeatureCache(str(tmp_path / "cache"))
    cache.put("key", _matrix())
    entry = cache.path_for("key")
    # Corrupt the labels file (truncated write simulation)
    (entry / "labels.npy").write_bytes(b"\x00garbage")
    assert cache.get("key") is None

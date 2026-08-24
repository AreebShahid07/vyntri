"""Tests for v1.2.0 explicit dataset splitting API."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from vyntri.data import FolderDataset, detect_layout, split, SplitResult
from vyntri.exceptions import DatasetError, SplitError


# ------------------------------------------------------------------
# split() basic behavior
# ------------------------------------------------------------------


def test_split_returns_split_result(tiny_dataset):
    """split() returns a SplitResult with train/val/test."""
    result = split(str(tiny_dataset))
    assert isinstance(result, SplitResult)
    assert isinstance(result.train, FolderDataset)
    assert isinstance(result.val, FolderDataset)
    assert isinstance(result.test, FolderDataset)
    assert result.seed == 42


def test_split_two_way(tiny_dataset):
    """split(train=0.8, test=0.2) produces no val."""
    result = split(str(tiny_dataset), train=0.8, test=0.2)
    assert result.val is None
    assert result.test is not None
    assert "val" not in result.fractions
    assert "val" not in result.counts


def test_split_val_computed_when_none(tiny_dataset):
    """val=None is computed as 1 - train - test."""
    result = split(str(tiny_dataset), train=0.6, test=0.2)
    # val should be 0.2
    assert result.val is not None
    assert abs(result.fractions["val"] - 0.2) < 1e-9


def test_split_fractions_validation(tiny_dataset):
    """Bad fractions raise SplitError."""
    # Fractions that make val negative
    with pytest.raises(SplitError, match="negative"):
        split(str(tiny_dataset), train=0.5, test=0.6)
    # Negative test
    with pytest.raises(SplitError, match="must be > 0"):
        split(str(tiny_dataset), train=0.8, test=-0.1)
    # Zero test
    with pytest.raises(SplitError, match="must be > 0"):
        split(str(tiny_dataset), train=0.8, test=0.0)
    # Zero train
    with pytest.raises(SplitError, match="must be > 0"):
        split(str(tiny_dataset), train=0.0, test=0.2)
    # Explicit val that doesn't sum to 1
    with pytest.raises(SplitError, match="sum to 1"):
        split(str(tiny_dataset), train=0.5, val=0.1, test=0.6)


def test_split_reproducible(tiny_dataset):
    """Same seed produces same manifest_hash."""
    r1 = split(str(tiny_dataset), seed=42)
    r2 = split(str(tiny_dataset), seed=42)
    assert r1.manifest["manifest_hash"] == r2.manifest["manifest_hash"]
    # Same train IDs
    assert set(r1.train.sample_ids.tolist()) == set(r2.train.sample_ids.tolist())


def test_split_manifest_changes_with_seed(tiny_dataset):
    """Different seed → different manifest_hash."""
    r1 = split(str(tiny_dataset), seed=42)
    r2 = split(str(tiny_dataset), seed=99)
    assert r1.manifest["manifest_hash"] != r2.manifest["manifest_hash"]


def test_split_manifest_changes_with_fractions(tiny_dataset):
    """Different fractions → different manifest_hash."""
    r1 = split(str(tiny_dataset), train=0.7, test=0.2)
    r2 = split(str(tiny_dataset), train=0.6, test=0.3)
    assert r1.manifest["manifest_hash"] != r2.manifest["manifest_hash"]


def test_split_raises_on_explicit_layout(split_dataset):
    """split() on an explicit layout raises SplitError."""
    with pytest.raises(SplitError, match="already has an explicit"):
        split(str(split_dataset))


# ------------------------------------------------------------------
# FolderDataset.from_ids
# ------------------------------------------------------------------


def test_folder_dataset_from_ids(tiny_dataset):
    """from_ids creates a logical subset without physical copy."""
    full = FolderDataset(str(tiny_dataset))
    all_ids = full.sample_ids.tolist()
    subset_ids = all_ids[:6]
    subset = FolderDataset.from_ids(str(tiny_dataset), subset_ids)
    assert len(subset) == 6
    assert set(subset.sample_ids.tolist()) == set(subset_ids)
    # Same root, same images on disk
    assert subset.root == full.root


def test_folder_dataset_from_ids_no_images_outside_subset(tiny_dataset):
    """Subset length matches requested IDs."""
    full = FolderDataset(str(tiny_dataset))
    all_ids = full.sample_ids.tolist()
    for n in [3, 6, 9]:
        subset = FolderDataset.from_ids(str(tiny_dataset), all_ids[:n])
        assert len(subset) == n


def test_folder_dataset_from_ids_invalid_id(tiny_dataset):
    """Nonexistent ID raises DatasetError."""
    with pytest.raises(DatasetError, match="not found"):
        FolderDataset.from_ids(str(tiny_dataset), ["nonexistent.png"])


def test_folder_dataset_from_ids_duplicate_id(tiny_dataset):
    """Duplicate ID raises DatasetError."""
    full = FolderDataset(str(tiny_dataset))
    ids = full.sample_ids.tolist()
    with pytest.raises(DatasetError, match="Duplicate"):
        FolderDataset.from_ids(str(tiny_dataset), [ids[0], ids[0]])


# ------------------------------------------------------------------
# split() produces correct counts
# ------------------------------------------------------------------


def test_split_counts_sum_to_total(tiny_dataset):
    """Split counts sum to total dataset size."""
    full = FolderDataset(str(tiny_dataset))
    result = split(str(tiny_dataset))
    total = sum(result.counts.values())
    assert total == len(full)


def test_split_preserves_class_balance(tiny_dataset):
    """Each split has at least one sample per class."""
    result = split(str(tiny_dataset))
    full = FolderDataset(str(tiny_dataset))
    for split_name, ds in [("train", result.train), ("val", result.val), ("test", result.test)]:
        if ds is None:
            continue
        for cls in full.class_names:
            assert cls in ds.class_names, f"{split_name} missing class {cls}"


# ------------------------------------------------------------------
# Deprecation warning
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# fit() with SplitResult / FolderDataset
# ------------------------------------------------------------------


def _make_mock_matrix(ds):
    """Create a mock FeatureMatrix from a FolderDataset."""
    from vyntri.features import FeatureMatrix

    n = len(ds)
    labels = ds.labels
    class_names = np.array(sorted(set(labels)))
    return FeatureMatrix(
        features=np.zeros((n, 576), dtype=np.float32),
        labels=labels,
        class_names=class_names,
        sample_ids=ds.sample_ids,
        backbone="mobilenet_v3_small",
        transform="test",
    )


def test_fit_rejects_split_result_directly(tiny_dataset):
    """fit(SplitResult) must raise DatasetError in v1.4.0."""
    from vyntri.model import Vyntri
    from vyntri.exceptions import DatasetError

    s = split(str(tiny_dataset))
    model = Vyntri()
    with pytest.raises(DatasetError, match="no longer accepts SplitResult"):
        model.fit(s)


def test_fit_accepts_split_result_explicit_roles(tiny_dataset):
    """fit(train=s.train, val=s.val) works."""
    from unittest.mock import patch
    from vyntri.model import Vyntri

    s = split(str(tiny_dataset))
    model = Vyntri()
    train_matrix = _make_mock_matrix(s.train)
    val_matrix = _make_mock_matrix(s.val)
    with patch.object(model, "_extract") as mock_extract:
        mock_extract.side_effect = [(train_matrix, False), (val_matrix, False)]
        model.fit(train=s.train, val=s.val)
    assert model.state == "fitted"
    assert len(model.classes_) > 0


def test_fit_split_result_uses_val(tiny_dataset):
    """fit(train=s.train, val=s.val) uses s.val for validation."""
    from unittest.mock import patch
    from vyntri.model import Vyntri

    s = split(str(tiny_dataset), train=0.6, test=0.2)
    assert s.val is not None
    model = Vyntri()
    train_matrix = _make_mock_matrix(s.train)
    val_matrix = _make_mock_matrix(s.val)
    with patch.object(model, "_extract") as mock_extract:
        mock_extract.side_effect = [(train_matrix, False), (val_matrix, False)]
        model.fit(train=s.train, val=s.val)
    # validation_accuracy_ should be computed (val exists)
    assert model.validation_accuracy_ is not None


def test_fit_split_result_without_val_does_not_split(tiny_dataset):
    """fit(train=s.train) with no val does NOT split."""
    from unittest.mock import patch
    from vyntri.model import Vyntri

    s = split(str(tiny_dataset), train=0.8, test=0.2)  # no val
    assert s.val is None
    model = Vyntri()
    train_matrix = _make_mock_matrix(s.train)
    with patch.object(model, "_extract") as mock_extract:
        mock_extract.return_value = (train_matrix, False)
        model.fit(train=s.train)
    # validation_accuracy_ should be None (no val)
    assert model.validation_accuracy_ is None
    # _extract should be called exactly once (no val extraction)
    assert mock_extract.call_count == 1


def test_fit_folder_dataset_without_validation(tiny_dataset):
    """fit(FolderDataset) without val_dataset does NOT split."""
    from unittest.mock import patch
    from vyntri.model import Vyntri

    fds = FolderDataset(str(tiny_dataset))
    model = Vyntri()
    train_matrix = _make_mock_matrix(fds)
    with patch.object(model, "_extract") as mock_extract:
        mock_extract.return_value = (train_matrix, False)
        model.fit(fds)
    assert model.validation_accuracy_ is None
    assert mock_extract.call_count == 1


def test_fit_folder_dataset_with_val_dataset(tiny_dataset):
    """fit(train=FolderDataset, val=FolderDataset) uses the explicit val."""
    from unittest.mock import patch
    from vyntri.model import Vyntri

    s = split(str(tiny_dataset))
    model = Vyntri()
    train_matrix = _make_mock_matrix(s.train)
    val_matrix = _make_mock_matrix(s.val)
    with patch.object(model, "_extract") as mock_extract:
        mock_extract.side_effect = [(train_matrix, False), (val_matrix, False)]
        model.fit(train=s.train, val=s.val)
    assert model.validation_accuracy_ is not None


def test_evaluate_accepts_folder_dataset(tiny_dataset):
    """evaluate(FolderDataset) works directly."""
    from unittest.mock import patch
    from vyntri.model import Vyntri

    s = split(str(tiny_dataset))
    model = Vyntri()
    train_matrix = _make_mock_matrix(s.train)
    val_matrix = _make_mock_matrix(s.val)
    with patch.object(model, "_extract") as mock_extract:
        mock_extract.side_effect = [(train_matrix, False), (val_matrix, False)]
        model.fit(train=s.train, val=s.val)
    # Now evaluate with a FolderDataset
    test_matrix = _make_mock_matrix(s.test)
    with patch.object(model, "_extract", return_value=(test_matrix, False)):
        result = model.evaluate(s.test)
    assert result.n_samples == len(s.test)


def test_fit_folder_per_class_uses_all_as_training(tiny_dataset):
    """fit(str(path)) with folder-per-class uses ALL images as training."""
    from unittest.mock import patch
    from vyntri.model import Vyntri
    from vyntri.features import FeatureMatrix

    model = Vyntri()
    n = len(FolderDataset(str(tiny_dataset)))
    labels = np.array(["blue"] * 6 + ["green"] * 6 + ["red"] * 6)
    mock_matrix = FeatureMatrix(
        features=np.zeros((n, 576), dtype=np.float32),
        labels=labels,
        class_names=np.array(["blue", "green", "red"]),
        sample_ids=np.array(labels),
        backbone="mobilenet_v3_small",
        transform="test",
    )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with patch.object(model, "_extract", return_value=(mock_matrix, False)):
            model.fit(str(tiny_dataset))
        # No implicit split deprecation warning — all images are training data.
        dep = [x for x in w if issubclass(x.category, DeprecationWarning)
               and "split" in str(x.message).lower()]
        assert len(dep) == 0, f"Unexpected deprecation warnings: {dep}"
    assert model.state == "fitted"
    assert model.validation_accuracy_ is None


# ------------------------------------------------------------------
# Scheduled fit with SplitResult
# ------------------------------------------------------------------


def test_fit_scheduled_accepts_split_result(tiny_dataset):
    """fit(train=s.train, val=s.val, target_accuracy=...) routes to _fit_scheduled."""
    from unittest.mock import patch
    from vyntri.model import Vyntri

    s = split(str(tiny_dataset))
    model = Vyntri()
    train_matrix = _make_mock_matrix(s.train)
    val_matrix = _make_mock_matrix(s.val)
    with patch.object(model, "_extract") as mock_extract, \
         patch.object(model, "_fit_scheduled") as mock_sched:
        mock_extract.side_effect = [(train_matrix, False), (val_matrix, False)]
        model.fit(train=s.train, val=s.val, target_accuracy=0.99)
    # _fit_scheduled should have been called (target_accuracy triggers it)
    assert mock_sched.called
    call_args, call_kwargs = mock_sched.call_args
    # train_matrix is the first positional arg
    assert call_args[0] is train_matrix


# ------------------------------------------------------------------
# Auto backbone without validation raises
# ------------------------------------------------------------------


def test_fit_auto_backbone_without_validation_raises(tiny_dataset):
    """backbone='auto' without val must raise DatasetError."""
    from vyntri.model import Vyntri
    from vyntri.exceptions import DatasetError

    # Two-way split: no val
    s = split(str(tiny_dataset), train=0.8, test=0.2)
    assert s.val is None
    model = Vyntri(backbone="auto")
    with pytest.raises(DatasetError, match="backbone='auto' requires"):
        model.fit(train=s.train)

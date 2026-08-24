"""Vyntri 1.4.0 — API correctness and regression tests.

Tests cover:
- fit(train=..., val=...) contract
- SplitResult rejection
- Implicit splitting removal
- adaptation= canonical field
- whitening= deprecated alias
- val_fraction deprecation
- Validation-dependent behavior (backbone='auto', target_accuracy)
- Serialization migration (whitening -> adaptation)
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from vyntri import Vyntri
from vyntri.config import Config
from vyntri.data import FolderDataset, SplitResult, split
from vyntri.exceptions import ConfigurationError, DatasetError

from conftest import make_image_dataset, make_split_dataset


# ======================================================================
# fit(train=..., val=...) contract
# ======================================================================
class TestFitContract:
    def test_fit_train_keyword(self, tmp_path):
        """fit(train=path) uses all images as training."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green", "blue"), per_class=8
        )
        model = Vyntri(num_workers=0)
        model.fit(train=str(data), progress=False)
        assert model.state == "fitted"
        assert model.validation_accuracy_ is None

    def test_fit_positional(self, tmp_path):
        """fit(path) is equivalent to fit(train=path)."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=8
        )
        model = Vyntri(num_workers=0)
        model.fit(str(data), progress=False)
        assert model.state == "fitted"

    def test_fit_train_path(self, tmp_path):
        """fit(train=Path) works."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=8
        )
        model = Vyntri(num_workers=0)
        model.fit(train=Path(str(data)), progress=False)
        assert model.state == "fitted"

    def test_fit_train_folder_dataset(self, tmp_path):
        """fit(train=FolderDataset) works."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=8
        )
        fds = FolderDataset(str(data))
        model = Vyntri(num_workers=0)
        model.fit(train=fds, progress=False)
        assert model.state == "fitted"

    def test_fit_train_and_val_paths(self, tmp_path):
        """fit(train=path, val=path) uses both."""
        data = make_split_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=8
        )
        model = Vyntri(num_workers=0)
        model.fit(
            train=str(data / "train"),
            val=str(data / "val"),
            progress=False,
        )
        assert model.state == "fitted"
        assert model.validation_accuracy_ is not None

    def test_fit_train_and_val_folder_datasets(self, tmp_path):
        """fit(train=FolderDataset, val=FolderDataset) works."""
        data = make_split_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=8
        )
        train_ds = FolderDataset(str(data / "train"))
        val_ds = FolderDataset(str(data / "val"))
        model = Vyntri(num_workers=0)
        model.fit(train=train_ds, val=val_ds, progress=False)
        assert model.state == "fitted"
        assert model.validation_accuracy_ is not None

    def test_fit_train_val_none(self, tmp_path):
        """fit(train=path, val=None) is same as train-only."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=8
        )
        model = Vyntri(num_workers=0)
        model.fit(train=str(data), val=None, progress=False)
        assert model.state == "fitted"
        assert model.validation_accuracy_ is None

    def test_single_folder_uses_all_samples(self, tmp_path):
        """fit(single_folder) does NOT create implicit validation split."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green", "blue"), per_class=10
        )
        model = Vyntri(num_workers=0)
        model.fit(str(data), progress=False)
        # All samples should be in training, none held out
        assert model.validation_accuracy_ is None
        # The model should be fitted on the entire dataset
        assert model.state == "fitted"

    def test_explicit_val_is_exactly_supplied(self, tmp_path):
        """explicit val= is exactly the supplied validation dataset."""
        data = make_split_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=8
        )
        val_ds = FolderDataset(str(data / "val"))
        model = Vyntri(num_workers=0)
        model.fit(
            train=str(data / "train"),
            val=val_ds,
            progress=False,
        )
        assert model.validation_accuracy_ is not None
        assert model.state == "fitted"

    def test_split_result_rejected_directly(self, tmp_path):
        """fit(SplitResult) must raise DatasetError."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=8
        )
        s = split(str(data), train=0.7, test=0.2, seed=42)
        model = Vyntri(num_workers=0)
        with pytest.raises(DatasetError, match="no longer accepts SplitResult"):
            model.fit(s)

    def test_split_result_rejected_as_train(self, tmp_path):
        """fit(train=SplitResult) must raise DatasetError."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=8
        )
        s = split(str(data), train=0.7, test=0.2, seed=42)
        model = Vyntri(num_workers=0)
        with pytest.raises(DatasetError, match="no longer accepts SplitResult"):
            model.fit(train=s)

    def test_split_result_rejected_as_val(self, tmp_path):
        """fit(val=SplitResult) must raise DatasetError."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=8
        )
        s = split(str(data), train=0.7, test=0.2, seed=42)
        model = Vyntri(num_workers=0)
        with pytest.raises(DatasetError, match="no longer accepts SplitResult"):
            model.fit(train=str(data), val=s)

    def test_fit_with_split_roles(self, tmp_path):
        """fit(train=s.train, val=s.val) is the recommended pattern."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green", "blue"), per_class=8
        )
        s = split(str(data), train=0.6, test=0.2, seed=42)
        model = Vyntri(num_workers=0)
        model.fit(train=s.train, val=s.val, progress=False)
        assert model.state == "fitted"
        assert model.validation_accuracy_ is not None

    def test_fit_no_implicit_split(self, tmp_path):
        """Single folder: all images are training, none held out."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=10
        )
        n_total = len(FolderDataset(str(data)))
        model = Vyntri(num_workers=0)
        model.fit(str(data), progress=False)
        assert model.validation_accuracy_ is None
        # All samples used: sample_counts_ sums to total
        assert sum(model.sample_counts_.values()) == n_total

    def test_test_data_never_consumed_by_fit(self, tmp_path):
        """test/ directory is never automatically consumed by fit()."""
        data = make_split_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=10
        )
        # fit with only train (test directory exists but is ignored)
        model = Vyntri(num_workers=0)
        model.fit(train=str(data / "train"), progress=False)
        assert model.state == "fitted"
        # test dir exists but was not consumed
        assert model.validation_accuracy_ is None


# ======================================================================
# Validation-dependent behavior
# ======================================================================
class TestValidationDependencies:
    def test_target_accuracy_requires_val(self, tmp_path):
        """target_accuracy without val must raise DatasetError."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=8
        )
        model = Vyntri(num_workers=0)
        with pytest.raises(DatasetError, match="target_accuracy requires"):
            model.fit(str(data), target_accuracy=0.95, progress=False)

    def test_auto_backbone_requires_val(self, tmp_path):
        """backbone='auto' without val must raise DatasetError."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=8
        )
        model = Vyntri(backbone="auto", num_workers=0)
        with pytest.raises(DatasetError, match="backbone='auto' requires"):
            model.fit(str(data), progress=False)

    def test_target_accuracy_works_with_val(self, tmp_path):
        """target_accuracy with explicit val works."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green", "blue"), per_class=10
        )
        s = split(str(data), train=0.6, test=0.2, seed=42)
        model = Vyntri(num_workers=0)
        model.fit(
            train=s.train, val=s.val, target_accuracy=0.99, progress=False
        )
        assert model.state == "fitted"

    def test_auto_backbone_works_with_val(self, tmp_path):
        """backbone='auto' with explicit val works."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green", "blue"), per_class=10
        )
        s = split(str(data), train=0.6, test=0.2, seed=42)
        model = Vyntri(backbone="auto", num_workers=0)
        model.fit(train=s.train, val=s.val, progress=False)
        assert model.state == "fitted"


# ======================================================================
# adaptation= canonical field
# ======================================================================
class TestAdaptationField:
    def test_adaptation_fk(self):
        """Vyntri(adaptation='fk') works."""
        m = Vyntri(adaptation="fk")
        assert m.config.adaptation == "fk"

    def test_adaptation_slce(self):
        """Vyntri(adaptation='slce') works."""
        m = Vyntri(adaptation="slce")
        assert m.config.adaptation == "slce"

    def test_adaptation_none(self):
        """Vyntri(adaptation='none') works."""
        m = Vyntri(adaptation="none")
        assert m.config.adaptation == "none"

    def test_default_is_fk(self):
        """Default adaptation is 'fk'."""
        m = Vyntri()
        assert m.config.adaptation == "fk"


# ======================================================================
# whitening= deprecated alias
# ======================================================================
class TestWhiteningDeprecated:
    def test_whitening_still_works(self):
        """Vyntri(whitening='fk') still works with DeprecationWarning."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m = Vyntri(whitening="fk")
            assert m.config.adaptation == "fk"
            dep = [x for x in w if issubclass(x.category, DeprecationWarning)]
            assert any("whitening" in str(x.message) for x in dep)

    def test_both_aliases_fail(self):
        """Vyntri(adaptation='fk', whitening='slce') must raise."""
        with pytest.raises(ConfigurationError, match="Cannot specify both"):
            Vyntri(adaptation="fk", whitening="slce")


# ======================================================================
# val_fraction deprecation
# ======================================================================
class TestValFractionDeprecated:
    def test_val_fraction_default_zero(self):
        """Default val_fraction is 0.0 (no implicit splitting)."""
        c = Config()
        assert c.val_fraction == 0.0

    def test_val_fraction_nonzero_warns(self):
        """Non-zero val_fraction emits DeprecationWarning."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            c = Config(val_fraction=0.2)
            dep = [x for x in w if issubclass(x.category, DeprecationWarning)]
            assert any("val_fraction" in str(x.message) for x in dep)

    def test_val_fraction_does_not_split_fit(self, tmp_path):
        """val_fraction=0.2 on Config does NOT cause implicit splitting."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=10
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            model = Vyntri(val_fraction=0.2, num_workers=0)
        model.fit(str(data), progress=False)
        assert model.validation_accuracy_ is None
        # All samples should be used for training
        n_total = len(FolderDataset(str(data)))
        assert sum(model.sample_counts_.values()) == n_total


# ======================================================================
# Serialization migration
# ======================================================================
class TestSerializationMigration:
    def test_config_from_dict_old_whitening(self):
        """Config.from_dict({'whitening': 'fk'}) migrates to adaptation."""
        c = Config.from_dict({"whitening": "fk"})
        assert c.adaptation == "fk"

    def test_config_from_dict_new_adaptation(self):
        """Config.from_dict({'adaptation': 'fk'}) works directly."""
        c = Config.from_dict({"adaptation": "fk"})
        assert c.adaptation == "fk"

    def test_config_from_dict_conflict(self):
        """Config.from_dict with both whitening and adaptation fails."""
        with pytest.raises(ConfigurationError, match="Cannot specify both"):
            Config.from_dict({"adaptation": "fk", "whitening": "slce"})

    def test_config_to_json_uses_adaptation(self):
        """Config.to_json() uses 'adaptation' key."""
        c = Config(adaptation="fk")
        data = json.loads(c.to_json())
        assert "adaptation" in data
        assert "whitening" not in data

    def test_config_roundtrip(self):
        """Config -> JSON -> Config preserves adaptation."""
        c = Config(adaptation="slce")
        c2 = Config.from_json(c.to_json())
        assert c2.adaptation == "slce"

    def test_model_save_load_uses_adaptation(self, tmp_path):
        """Saved model metadata uses adaptation, not whitening."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=8
        )
        model = Vyntri(adaptation="fk", num_workers=0)
        model.fit(str(data), progress=False)
        path = model.save(str(tmp_path / "model.vyntri"))
        loaded = Vyntri.load(path)
        assert loaded.config.adaptation == "fk"
        assert loaded.state == "fitted"

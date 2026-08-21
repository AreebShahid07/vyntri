"""Regression tests for Vyntri 1.3.0 stability and correctness fixes.

Each test reproduces a specific bug that existed in 1.2.0 and verifies the fix.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from vyntri import Vyntri, Config
from vyntri.data import FolderDataset, SplitResult, split
from vyntri.exceptions import (
    ConfigurationError,
    DatasetError,
    EvaluationError,
    FineTuneError,
)
from conftest import make_image_dataset


# ======================================================================
# A1: _print_fit_summary uses fitted config instead of mutable config
# ======================================================================
class TestA1_PrintSummaryUsesFittedConfig:
    def test_summary_shows_fitted_regularization(self, tmp_path):
        """After mutating config.post-fit, summary must show the original value."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=6
        )
        model = Vyntri(seed=0, num_workers=0)
        model.fit(str(data), progress=False)
        # Mutate config after fitting.
        model.config.regularization = 999
        summary = model.summary()
        # The fitted regularization (1e-4) must appear, not 999.
        assert "999" not in summary
        assert "0.0001" in summary or "1e-04" in summary

    def test_print_fit_summary_uses_fitted_config(self, tmp_path):
        """_print_fit_summary must not reflect post-fit config mutations."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=6
        )
        model = Vyntri(seed=0, num_workers=0, regularization=1e-3)
        model.fit(str(data), progress=False)
        # Mutate config after fitting.
        model.config.regularization = 42.0
        # Calling _print_fit_summary should use the fitted config (1e-3).
        # We capture stdout to verify.
        import io
        import sys
        old_stdout = sys.stdout
        sys.stdout = buffer = io.StringIO()
        try:
            model._print_fit_summary(
                type("Mock", (), {"n_samples": 12})(),
                from_cache=False,
                total_s=1.0,
            )
        finally:
            sys.stdout = old_stdout
        output = buffer.getvalue()
        assert "42" not in output
        assert "0.001" in output or "1e-03" in output


# ======================================================================
# A2: Scheduled fit with no-validation does not crash
# ======================================================================
class TestA2_ScheduledFitNoValidation:
    def test_split_result_no_val_with_target_accuracy(self, tmp_path):
        """fit(SplitResult(val=None), target_accuracy=...) must not crash."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green", "blue"), per_class=8
        )
        ds = split(str(data), train=0.7, test=0.2, seed=42)
        # ds.val should be None since we didn't request a val fraction explicitly
        # Actually split(train=0.7, test=0.2) gives val=0.1 by default.
        # Let's create a two-way split.
        ds2 = split(str(data), train=0.8, test=0.2, seed=42)
        # ds2.val should be None (two-way split).
        assert ds2.val is None
        model = Vyntri(seed=0, num_workers=0)
        # This should NOT crash — the scheduler should skip refine_last_layer.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            model.fit(ds2, target_accuracy=0.95, progress=False)
        assert model.state == "fitted"
        # validation_accuracy_ should be None (no validation set).
        assert model.validation_accuracy_ is None

    def test_folder_dataset_no_val_with_target_accuracy(self, tmp_path):
        """fit(FolderDataset, target_accuracy=...) must not crash."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green", "blue"), per_class=8
        )
        ds = FolderDataset(str(data))
        model = Vyntri(seed=0, num_workers=0)
        model.fit(ds, target_accuracy=0.95, progress=False)
        assert model.state == "fitted"
        assert model.validation_accuracy_ is None


# ======================================================================
# A3: save() persists history_ and class_to_idx_
# ======================================================================
class TestA3_SavePreservesHistoryAndRegistry:
    def test_save_load_preserves_history(self, tmp_path):
        """history_ must survive save/load roundtrip."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=6
        )
        model = Vyntri(seed=0, num_workers=0)
        model.fit(str(data), progress=False)
        assert "fit" in model.history_
        model.save(str(tmp_path / "model.vyntri"))
        loaded = Vyntri.load(str(tmp_path / "model.vyntri"))
        assert "fit" in loaded.history_
        assert loaded.history_["fit"]["validation_accuracy"] == model.history_["fit"]["validation_accuracy"]

    def test_save_load_preserves_update_history(self, tmp_path):
        """update() history must survive save/load roundtrip."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=6
        )
        model = Vyntri(seed=0, num_workers=0)
        model.fit(str(data), progress=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            model.update(str(data))
        assert "updates" in model.history_
        model.save(str(tmp_path / "model.vyntri"))
        loaded = Vyntri.load(str(tmp_path / "model.vyntri"))
        assert "updates" in loaded.history_
        assert len(loaded.history_["updates"]) == 1

    def test_save_load_preserves_class_to_idx(self, tmp_path):
        """class_to_idx_ must survive save/load roundtrip."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green", "blue"), per_class=6
        )
        model = Vyntri(seed=0, num_workers=0)
        model.fit(str(data), progress=False)
        assert model.class_to_idx_ is not None
        model.save(str(tmp_path / "model.vyntri"))
        loaded = Vyntri.load(str(tmp_path / "model.vyntri"))
        assert loaded.class_to_idx_ is not None
        assert loaded.class_to_idx_ == model.class_to_idx_

    def test_save_load_preserves_class_to_idx_after_update(self, tmp_path):
        """class_to_idx_ with update-added classes must survive save/load."""
        a = make_image_dataset(
            tmp_path / "a", classes=("red", "green"), per_class=6
        )
        b = make_image_dataset(
            tmp_path / "b", classes=("blue",), per_class=6
        )
        model = Vyntri(seed=0, num_workers=0)
        model.fit(str(a), progress=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            model.update(str(b))
        assert "blue" in model.class_to_idx_
        model.save(str(tmp_path / "model.vyntri"))
        loaded = Vyntri.load(str(tmp_path / "model.vyntri"))
        assert loaded.class_to_idx_ == model.class_to_idx_


# ======================================================================
# A4-A6: update(), fine_tune(), analyze() accept FolderDataset
# ======================================================================
class TestA4_UpdateAcceptsFolderDataset:
    def test_update_with_folder_dataset(self, tmp_path):
        """update() must accept a FolderDataset directly."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=6
        )
        model = Vyntri(seed=0, num_workers=0)
        model.fit(str(data), progress=False)
        ds = FolderDataset(str(data))
        result = model.update(ds)
        assert result.n_samples > 0
        assert model.state == "updated"

    def test_update_with_path_object(self, tmp_path):
        """update() must accept a Path object."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=6
        )
        model = Vyntri(seed=0, num_workers=0)
        model.fit(str(data), progress=False)
        result = model.update(Path(str(data)))
        assert result.n_samples > 0


class TestA5_FineTuneAcceptsSplitResult:
    def test_fine_tune_with_split_result(self, tmp_path):
        """fine_tune() must accept a SplitResult with validation."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green", "blue"), per_class=8
        )
        model = Vyntri(seed=0, num_workers=0)
        model.fit(str(data), progress=False)
        ds = split(str(data), train=0.7, test=0.2, seed=42)
        assert ds.val is not None
        result = model.fine_tune(ds, scope="last_layer", epochs=1, batch_size=8, progress=False)
        assert result.gradient_steps > 0
        assert model.state == "fine_tuned"

    def test_fine_tune_with_folder_dataset(self, tmp_path):
        """fine_tune() must accept a FolderDataset."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green", "blue"), per_class=8
        )
        model = Vyntri(seed=0, num_workers=0)
        model.fit(str(data), progress=False)
        ds = FolderDataset(str(data))
        result = model.fine_tune(ds, scope="last_layer", epochs=1, batch_size=8, progress=False)
        assert result.gradient_steps > 0

    def test_fine_tune_split_result_no_val_raises(self, tmp_path):
        """fine_tune() with SplitResult(val=None) must raise."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green", "blue"), per_class=8
        )
        model = Vyntri(seed=0, num_workers=0)
        model.fit(str(data), progress=False)
        ds = split(str(data), train=0.8, test=0.2, seed=42)
        assert ds.val is None
        with pytest.raises(DatasetError, match="validation"):
            model.fine_tune(ds, scope="last_layer", epochs=1, progress=False)


class TestA6_AnalyzeAcceptsFolderDataset:
    def test_analyze_with_folder_dataset(self, tmp_path):
        """analyze() must accept a FolderDataset."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=6
        )
        ds = FolderDataset(str(data))
        model = Vyntri(seed=0, num_workers=0)
        result = model.analyze(ds)
        assert result.n_classes == 2
        assert result.n_images == 12

    def test_analyze_with_path_object(self, tmp_path):
        """analyze() must accept a Path object."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=6
        )
        model = Vyntri(seed=0, num_workers=0)
        result = model.analyze(Path(str(data)))
        assert result.n_classes == 2


# ======================================================================
# B1: _extract_single respects config.dtype
# ======================================================================
class TestB1_ExtractSingleRespectsDtype:
    def test_single_prediction_uses_config_dtype(self, tmp_path):
        """_extract_single must produce features in the configured dtype."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=6
        )
        model = Vyntri(seed=0, num_workers=0, dtype="float32")
        model.fit(str(data), progress=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            # Access the internal method to check dtype.
            from PIL import Image as PILImage
            img = PILImage.open(str(data / "red" / "red_00.png")).convert("RGB")
            feats = model._extract_single(img)
            assert feats.dtype == np.float32


# ======================================================================
# B2: save/load state semantics
# ======================================================================
class TestB2_SaveLoadStateSemantics:
    def test_loaded_state_matches_pre_save(self, tmp_path):
        """loaded.state should reflect the state before saving, not 'loaded'."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=6
        )
        model = Vyntri(seed=0, num_workers=0)
        model.fit(str(data), progress=False)
        assert model.state == "fitted"
        model.save(str(tmp_path / "model.vyntri"))
        assert model.state == "saved"
        loaded = Vyntri.load(str(tmp_path / "model.vyntri"))
        assert loaded.state == "fitted"

    def test_loaded_state_after_update(self, tmp_path):
        """A saved 'updated' model should load as 'updated'."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=6
        )
        model = Vyntri(seed=0, num_workers=0)
        model.fit(str(data), progress=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            model.update(str(data))
        assert model.state == "updated"
        model.save(str(tmp_path / "model.vyntri"))
        loaded = Vyntri.load(str(tmp_path / "model.vyntri"))
        assert loaded.state == "updated"


# ======================================================================
# B3: predict() handles corrupt images gracefully
# ======================================================================
class TestB3_PredictCorruptImage:
    def test_predict_non_image_raises_dataset_error(self, tmp_path):
        """Predicting on a non-image file should raise DatasetError, not raw PIL error."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green"), per_class=6
        )
        model = Vyntri(seed=0, num_workers=0)
        model.fit(str(data), progress=False)
        # Create a corrupt file (not an image).
        corrupt = tmp_path / "corrupt.png"
        corrupt.write_bytes(b"this is not an image file")
        with pytest.raises(DatasetError, match="Cannot read image"):
            model.predict(str(corrupt))

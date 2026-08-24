"""End-to-end Vyntri model tests on a tiny real image dataset.

Runs MobileNetV3-Small feature extraction on CPU; weights are downloaded on
first use (cached by torch hub afterwards).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vyntri import Vyntri
from vyntri.exceptions import ConfigurationError, DatasetError, EvaluationError, SerializationError
from conftest import make_image_dataset


def _fast_model(tmp_path, **kwargs):
    """Model on solid-color classes; very separable for a pretrained backbone."""
    return Vyntri(seed=0, num_workers=0, **kwargs)


def test_fit_and_evaluate_pipeline(tmp_path):
    data = make_image_dataset(tmp_path / "train_data", classes=("red", "green", "blue", "yellow"), per_class=8)
    test = make_image_dataset(tmp_path / "test_data", classes=("red", "green", "blue", "yellow"), per_class=5, seed=99)

    from vyntri.data import split
    s = split(str(data), train=0.7, test=0.2, seed=42)
    model = _fast_model(tmp_path)
    model.fit(train=s.train, val=s.val)
    assert model.state == "fitted"
    assert model.validation_accuracy_ is not None
    assert model.validation_accuracy_ >= 0.75

    result = model.evaluate(str(test))
    assert result.accuracy >= 0.8
    assert result.macro_f1 >= 0.8
    assert result.weighted_f1 >= 0.8
    assert result.balanced_accuracy >= 0.8
    assert result.confusion_matrix.shape == (4, 4)
    assert result.n_samples == 20
    assert set(result.class_names) == {"blue", "green", "red", "yellow"}

    # Evaluation must not change state (test-set immutability, §69)
    assert model.state == "fitted"


def test_predict_single_and_batch(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green", "blue"), per_class=8)
    model = _fast_model(tmp_path).fit(str(data))

    img_path = data / "red" / "red_00.png"
    pred = model.predict(str(img_path))
    assert pred.label == "red"
    assert 0.0 < pred.confidence <= 1.0

    batch = model.predict_batch(str(data))
    assert len(batch.paths) == 24
    assert len(batch.labels) == 24
    assert len(batch.confidences) == 24
    # All red images must be classified red (match on the class folder, not
    # the path substring -- temp dir names can contain "red", e.g. "predict").
    red_labels = [l for p, l in zip(batch.paths, batch.labels) if Path(p).parent.name == "red"]
    assert red_labels == ["red"] * len(red_labels)


def test_predict_accepts_pil_image(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green"), per_class=8)
    model = _fast_model(tmp_path).fit(str(data))
    img = Image.open(data / "green" / "green_03.png")
    assert model.predict(img).label == "green"


def test_predict_batch_csv_json_output(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green"), per_class=6)
    model = _fast_model(tmp_path).fit(str(data))
    csv_path = tmp_path / "preds.csv"
    json_path = tmp_path / "preds.json"
    model.predict_batch(str(data), out_path=str(csv_path))
    model.predict_batch(str(data), out_path=str(json_path))
    assert csv_path.is_file()
    assert json_path.is_file()
    with pytest.raises(ConfigurationError):
        model.predict_batch(str(data), out_path=str(tmp_path / "preds.txt"))


def test_resnet18_backbone_pipeline(tmp_path):
    """End-to-end fit/evaluate with the v0.4 ResNet18 backbone (§51).
    Downloads ResNet18 ImageNet weights on first use (torch hub caches them)."""
    data = make_image_dataset(tmp_path / "train_data", classes=("red", "green", "blue", "yellow"), per_class=8)
    test = make_image_dataset(tmp_path / "test_data", classes=("red", "green", "blue", "yellow"), per_class=5, seed=99)

    from vyntri.data import split
    s = split(str(data), train=0.7, test=0.2, seed=42)
    model = _fast_model(tmp_path, backbone="resnet18")
    model.fit(train=s.train, val=s.val)
    assert model.feature_dim_ == 512
    assert model.metadata_["backbone_id"].startswith("resnet18@")
    assert model.validation_accuracy_ >= 0.75

    result = model.evaluate(str(test))
    assert result.accuracy >= 0.8
    assert result.confusion_matrix.shape == (4, 4)

    # Predictions work with the non-default backbone too.
    assert model.predict(str(data / "red" / "red_00.png")).label == "red"


def test_resnet50_backbone_pipeline(tmp_path):
    """End-to-end fit/evaluate with the v0.4 ResNet50 backbone (§51).
    Downloads ResNet50 ImageNet weights on first use (torch hub caches them)."""
    data = make_image_dataset(tmp_path / "train_data", classes=("red", "green", "blue"), per_class=6)
    test = make_image_dataset(tmp_path / "test_data", classes=("red", "green", "blue"), per_class=4, seed=99)

    from vyntri.data import split
    s = split(str(data), train=0.7, test=0.2, seed=42)
    model = _fast_model(tmp_path, backbone="resnet50")
    model.fit(train=s.train, val=s.val)
    assert model.feature_dim_ == 2048
    assert model.metadata_["backbone_id"].startswith("resnet50@")
    assert model.validation_accuracy_ >= 0.75

    result = model.evaluate(str(test))
    assert result.accuracy >= 0.8
    assert result.confusion_matrix.shape == (3, 3)


def test_explicit_split_fit(tmp_path):
    from conftest import make_split_dataset

    root = make_split_dataset(tmp_path / "explicit", classes=("red", "green", "blue"), per_class=8)
    model = _fast_model(tmp_path).fit(str(root))
    assert model.metadata_["layout"] == "explicit"
    result = model.evaluate(str(root / "test"))
    assert result.accuracy >= 0.8


def test_save_load_roundtrip_predictions_match(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green", "blue"), per_class=8)
    model = _fast_model(tmp_path).fit(str(data))
    saved = model.save(str(tmp_path / "model.vyntri"))
    assert model.state == "saved"

    loaded = Vyntri.load(saved)
    assert loaded.state == "fitted"
    # load() restores the fitted config (which may differ from the
    # original mutable config, e.g. auto-resolved projection_dim).
    assert loaded.config == model._fitted_config()
    assert np.array_equal(loaded.classes_, model.classes_)
    assert loaded.validation_accuracy_ == model.validation_accuracy_

    img = str(data / "blue" / "blue_05.png")
    p1 = model.predict(img)
    p2 = loaded.predict(img)
    assert p1.label == p2.label
    assert abs(p1.confidence - p2.confidence) < 1e-6


def test_load_rejects_non_model_file(tmp_path):
    f = tmp_path / "junk.vyntri"
    f.write_text("not a model")
    with pytest.raises(SerializationError):
        Vyntri.load(str(f))


def test_analyze(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green", "blue"), per_class=6)
    model = Vyntri()
    result = model.analyze(str(data))
    assert result.n_classes == 3
    assert result.n_images == 18
    assert result.class_distribution == {"blue": 6, "green": 6, "red": 6}
    assert result.min_class_size == 6
    assert result.max_class_size == 6
    assert result.layout == "folder_per_class"
    assert "total" in result.split  # val_fraction=0.0 -> no hypothetical split


def test_summary_after_fit(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green"), per_class=6)
    model = _fast_model(tmp_path).fit(str(data))
    summary = model.summary()
    assert "Validation accuracy" in summary
    assert "State: fitted" in summary


def test_cache_hit_on_second_fit(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green", "blue"), per_class=8)
    model = _fast_model(tmp_path)
    model.fit(str(data))
    assert model.metadata_["feature_cache"] == "miss"
    model2 = _fast_model(tmp_path)
    model2.fit(str(data))
    assert model2.metadata_["feature_cache"] == "hit"


def test_cache_invalidation_on_dataset_change(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green"), per_class=6)
    model = _fast_model(tmp_path)
    model.fit(str(data))
    assert model.metadata_["feature_cache"] == "miss"
    # Add an image -> identity digest changes -> cache must miss
    Image.new("RGB", (32, 32), (9, 9, 9)).save(data / "red" / "new_extra.png")
    model2 = _fast_model(tmp_path)
    model2.fit(str(data))
    assert model2.metadata_["feature_cache"] == "miss"


def test_clear_cache(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green"), per_class=6)
    model = _fast_model(tmp_path).fit(str(data))
    removed = model.clear_cache()
    assert removed >= 1
    model2 = _fast_model(tmp_path).fit(str(data))
    assert model2.metadata_["feature_cache"] == "miss"


def test_evaluate_unknown_class_raises(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green"), per_class=6)
    test = make_image_dataset(tmp_path / "test", classes=("red", "green", "blue"), per_class=4, seed=5)
    model = _fast_model(tmp_path).fit(str(data))
    with pytest.raises(EvaluationError):
        model.evaluate(str(test))


def test_predict_missing_file_raises(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green"), per_class=6)
    model = _fast_model(tmp_path).fit(str(data))
    with pytest.raises(DatasetError):
        model.predict(str(tmp_path / "missing.jpg"))


def test_adaptation_none_pipeline(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green", "blue"), per_class=8)
    model = Vyntri(adaptation="none", shrinkage="none", seed=0)
    model.fit(str(data))
    assert model.projection_ is None
    # Single folder = all training, no validation.
    assert model.validation_accuracy_ is None
    result = model.evaluate(str(data))
    assert result.accuracy >= 0.8


def test_post_fit_config_mutation_does_not_change_inference(tmp_path):
    """Mutating model.config after fit must not silently change the trained
    model: post-fit operations read the fitted (resolved) config (§18)."""
    data = make_image_dataset(tmp_path / "data", classes=("red", "green", "blue"), per_class=8)
    model = _fast_model(tmp_path).fit(str(data))
    img = str(data / "blue" / "blue_05.png")
    acc_before = model.evaluate(str(data)).accuracy
    conf_before = model.predict(img).confidence

    # User mutates current config (only the next fit would pick this up).
    model.config.input_size = 96
    model.config.dtype = "float64"

    assert model.evaluate(str(data)).accuracy == acc_before
    p = model.predict(img)
    assert p.label == "blue"
    assert abs(p.confidence - conf_before) < 1e-9


def test_fitted_config_is_stored_and_authoritative(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green"), per_class=6)
    model = _fast_model(tmp_path, projection_dim=2).fit(str(data))
    stored = model.metadata_["config"]
    # projection_dim=None was auto-resolved and pinned in the stored config.
    assert stored["projection_dim"] == 2
    assert model._fitted_config().regularization == model.config.regularization


def test_refit_with_new_config(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green"), per_class=6)
    model = _fast_model(tmp_path).fit(str(data))
    model.config = model.config.copy(regularization=1e-2)
    model.fit(str(data))  # explicit refit applies the new config
    assert model.classifier_.lambda_reg == 1e-2


def test_update_requires_fitted_model(tmp_path):
    model = Vyntri()
    with pytest.raises(ConfigurationError):
        model.update(str(tmp_path))


def test_fine_tune_requires_fit_first(tmp_path):
    model = Vyntri()
    with pytest.raises(ConfigurationError):
        model.fine_tune(str(tmp_path))

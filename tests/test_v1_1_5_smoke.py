"""Vyntri 1.1.5 stabilization: final public API smoke test.

Exercises the complete lifecycle: fit, evaluate, predict, predict_batch,
update, save, load, clear_cache, fine_tune, summary, repr — verifying the
model works as a coherent public API without any errors.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from vyntri import Vyntri, Config, __version__
from vyntri.exceptions import ConfigurationError, EvaluationError
from conftest import make_image_dataset, make_split_dataset


def test_version_is_1_5_1():
    assert __version__ == "1.5.1"


def test_runtime_version_matches_pyproject():
    pyproject = (Path(__file__).parent.parent / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    assert match is not None
    assert match.group(1) == __version__


def test_config_defaults():
    cfg = Config()
    assert cfg.backbone == "mobilenet_v3_small"
    assert cfg.adaptation == "fk"
    assert cfg.shrinkage == "diagonal"
    assert cfg.regularization == 1e-4


def test_full_lifecycle(tmp_path):
    """End-to-end: fit -> evaluate -> predict -> predict_batch -> save -> load."""
    data = make_image_dataset(
        tmp_path / "data", classes=("red", "green", "blue"), per_class=8
    )
    test = make_image_dataset(
        tmp_path / "test", classes=("red", "green", "blue"), per_class=4, seed=99
    )

    # Fit with explicit split
    from vyntri.data import split
    s = split(str(data), train=0.7, test=0.2, seed=42)
    model = Vyntri(seed=0, num_workers=0)
    model.fit(train=s.train, val=s.val, progress=False)
    assert model.state == "fitted"
    assert model.validation_accuracy_ >= 0.75

    # Evaluate
    ev = model.evaluate(str(test))
    assert ev.accuracy >= 0.8
    assert ev.n_samples == 12

    # Predict single
    pred = model.predict(str(data / "red" / "red_00.png"))
    assert pred.label in {"red", "green", "blue"}
    assert 0.0 < pred.confidence <= 1.0

    # Predict batch
    batch = model.predict_batch(str(data))
    assert len(batch.labels) == 24

    # Summary
    s = model.summary()
    assert "State: fitted" in s
    assert "Classes: 3" in s

    # Repr
    r = repr(model)
    assert "Vyntri(" in r

    # Save / Load
    path = model.save(str(tmp_path / "model.vyntri"))
    loaded = Vyntri.load(path)
    assert loaded.state == "fitted"
    assert loaded.classes_.tolist() == model.classes_.tolist()

    # Predictions match after load
    p1 = model.predict(str(data / "blue" / "blue_05.png"))
    p2 = loaded.predict(str(data / "blue" / "blue_05.png"))
    assert p1.label == p2.label

    # Update
    batch_b = make_image_dataset(
        tmp_path / "new", classes=("green",), per_class=4, seed=5
    )
    result = model.update(str(batch_b))
    assert model.state == "updated"
    assert len(model.classes_) == 3

    # Clear cache
    removed = model.clear_cache()
    assert removed >= 0


def test_fit_rejects_invalid_params(tmp_path):
    model = Vyntri()
    with pytest.raises(ConfigurationError):
        model.fit(str(tmp_path), target_accuracy=1.5)
    with pytest.raises(ConfigurationError):
        model.fit(str(tmp_path), max_time_seconds=-1.0)


def test_evaluate_rejects_unknown_classes(tmp_path):
    data = make_image_dataset(
        tmp_path / "data", classes=("red", "green"), per_class=6
    )
    test = make_image_dataset(
        tmp_path / "test", classes=("red", "green", "blue"), per_class=4, seed=5
    )
    model = Vyntri(seed=0, num_workers=0).fit(str(data))
    with pytest.raises(EvaluationError):
        model.evaluate(str(test))


def test_predict_rejects_missing_file(tmp_path):
    data = make_image_dataset(
        tmp_path / "data", classes=("red", "green"), per_class=6
    )
    model = Vyntri(seed=0, num_workers=0).fit(str(data))
    with pytest.raises(Exception):
        model.predict(str(tmp_path / "nonexistent.jpg"))


def test_operations_before_fit_rejected():
    model = Vyntri()
    with pytest.raises(ConfigurationError):
        model.evaluate(".")
    with pytest.raises(ConfigurationError):
        model.predict("x.jpg")
    with pytest.raises(ConfigurationError):
        model.save("x.vyntri")
    with pytest.raises(ConfigurationError):
        model.update(".")
    with pytest.raises(ConfigurationError):
        model.fine_tune(".")


def test_adaptation_none_pipeline(tmp_path):
    data = make_image_dataset(
        tmp_path / "data", classes=("red", "green"), per_class=8
    )
    model = Vyntri(adaptation="none", shrinkage="none", seed=0, num_workers=0)
    model.fit(str(data))
    assert model.projection_ is None
    assert model.predict(str(data / "red" / "red_00.png")).label == "red"

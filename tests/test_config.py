"""Config validation tests (Master spec §17, §18)."""

from __future__ import annotations

import pytest

from vyntri import Config, Vyntri
from vyntri.exceptions import ConfigurationError


def test_defaults():
    cfg = Config()
    assert cfg.backbone == "mobilenet_v3_small"
    assert cfg.whitening == "fk"
    assert cfg.shrinkage == "diagonal"
    assert cfg.regularization == 1e-4
    assert cfg.seed == 42


def test_invalid_values_rejected():
    with pytest.raises(ConfigurationError):
        Config(whitening="lda")
    with pytest.raises(ConfigurationError):
        Config(shrinkage="pooled")
    with pytest.raises(ConfigurationError):
        Config(shrinkage_alpha=1.5)
    with pytest.raises(ConfigurationError):
        Config(regularization=0.0)
    with pytest.raises(ConfigurationError):
        Config(projection_dim=0)
    with pytest.raises(ConfigurationError):
        Config(device="tpu")
    with pytest.raises(ConfigurationError):
        Config(dtype="float16")
    with pytest.raises(ConfigurationError):
        Config(val_fraction=1.0)


def test_to_dict_roundtrip():
    cfg = Config(backbone="mobilenet_v3_small", shrinkage_alpha=0.25, seed=7)
    restored = Config.from_dict(cfg.to_dict())
    assert restored == cfg


def test_advanced_user_config():
    model = Vyntri(
        backbone="mobilenet_v3_small",
        whitening="fk",
        shrinkage="diagonal",
        shrinkage_alpha=0.25,
        regularization=1e-3,
        projection_dim=16,
        seed=42,
    )
    assert model.config.shrinkage_alpha == 0.25
    assert model.config.regularization == 1e-3
    assert model.config.projection_dim == 16


def test_predict_before_fit_raises(tiny_dataset):
    model = Vyntri()
    with pytest.raises(ConfigurationError):
        model.evaluate(str(tiny_dataset))
    with pytest.raises(ConfigurationError):
        model.predict("x.jpg")
    with pytest.raises(ConfigurationError):
        model.predict_batch(".")
    with pytest.raises(ConfigurationError):
        model.save("m.vyntri")

"""Config validation tests (Master spec §17, §18, §50)."""

from __future__ import annotations

import json
from dataclasses import fields

import pytest

from vyntri import Config, Vyntri
from vyntri.exceptions import ConfigurationError


def test_defaults():
    cfg = Config()
    assert cfg.backbone == "mobilenet_v3_small"
    assert cfg.adaptation == "fk"
    assert cfg.shrinkage == "diagonal"
    assert cfg.regularization == 1e-4
    assert cfg.seed == 42


def test_invalid_values_rejected():
    with pytest.raises(ConfigurationError):
        Config(backbone="vit_b_16")  # not in the registry
    with pytest.raises(ConfigurationError):
        Config(adaptation="lda")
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
        Config(backbone="resnet18", candidates=["resnet18"])  # candidates only with auto
    with pytest.raises(ConfigurationError):
        Config(backbone="auto", candidates=["vit_b_16"])  # invalid candidate


def test_to_dict_roundtrip():
    cfg = Config(backbone="mobilenet_v3_small", shrinkage_alpha=0.25, seed=7)
    restored = Config.from_dict(cfg.to_dict())
    assert restored == cfg


def test_unknown_kwarg_raises_configuration_error():
    with pytest.raises(ConfigurationError, match="Unknown configuration parameter"):
        Vyntri(adaptation="fk", no_such_option=True)


def test_resnet18_backbone_accepted():
    cfg = Config(backbone="resnet18")
    assert cfg.backbone == "resnet18"
    assert Vyntri(backbone="resnet18").config.backbone == "resnet18"


def test_advanced_user_config():
    model = Vyntri(
        backbone="mobilenet_v3_small",
        adaptation="fk",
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


def test_describe_covers_all_fields():
    describe = Config.describe()
    names = {f.name for f in fields(Config)}
    assert set(describe) == names
    for info in describe.values():
        for key in ("type", "default", "valid_values", "description", "example",
                    "cache_implications", "interaction"):
            assert key in info, f"missing {key!r} in describe() for {info}"


def test_describe_param_includes_current_value():
    cfg = Config(shrinkage_alpha=0.25)
    info = cfg.describe_param("shrinkage_alpha")
    assert info["current_value"] == 0.25
    assert info["default"] == 0.5


def test_describe_param_unknown_raises():
    with pytest.raises(ConfigurationError, match="Unknown parameter"):
        Config().describe_param("learning_rate")


def test_json_roundtrip():
    cfg = Config(regularization=1e-3, projection_dim=16, dtype="float64")
    restored = Config.from_json(cfg.to_json())
    assert restored == cfg
    # Raw JSON is plain and schema-complete.
    raw = json.loads(cfg.to_json())
    assert raw["regularization"] == 1e-3
    assert raw["dtype"] == "float64"


def test_repr_shows_only_non_defaults():
    assert repr(Config()) == "Config(defaults)"
    r = repr(Config(shrinkage_alpha=0.25, seed=7))
    assert "shrinkage_alpha=0.25" in r
    assert "seed=7" in r
    assert "regularization" not in r  # default value omitted


def test_cache_relevant_keys():
    keys = Config().cache_relevant_keys()
    assert set(keys) == {"dtype", "input_size", "backbone", "cache_dir"}
    assert keys["dtype"] == "float32"


def test_interaction_notes_adaptation_none():
    cfg = Config(adaptation="none", shrinkage="diagonal")
    notes = cfg.interaction_notes()
    assert any("shrinkage" in n and "ignored" in n for n in notes)


def test_interaction_notes_defaults():
    notes = Config().interaction_notes()
    assert any("projection_dim is auto-resolved" in n for n in notes)


def test_diff_and_classify_changes():
    base = Config()
    changed = base.copy(dtype="float64", shrinkage="none", cache_dir="./other_cache")
    diff = base.diff_from(changed)
    assert set(diff) == {"dtype", "shrinkage", "cache_dir"}
    classified = base.classify_changes(changed)
    assert classified["extraction"] == ["dtype"]
    assert classified["fit"] == ["shrinkage"]
    assert classified["safe"] == ["cache_dir"]


def test_copy_applies_overrides_and_validates():
    cfg = Config(seed=7)
    assert cfg.copy(seed=1).seed == 1
    assert cfg.seed == 7  # original unchanged
    with pytest.raises(ConfigurationError):
        cfg.copy(regularization=-1.0)

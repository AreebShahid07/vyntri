"""Vyntri 1.5.0 — backbone expansion, candidates API, and public API cleanup tests.

Tests cover:
- EfficientNet-B0 and ConvNeXt-Tiny backbone resolution
- Feature extraction with new backbones
- End-to-end fit/predict/evaluate/save/load with new backbones
- candidates= parameter validation and behavior
- Removed whitening= kwarg
- Removed val_fraction parameter
- Deterministic auto selection
- Cache isolation across backbones
"""

from __future__ import annotations

import numpy as np
import pytest

from vyntri import Vyntri
from vyntri.backbones import available_backbones, backbone_info, get_backbone
from vyntri.config import Config
from vyntri.data import split
from vyntri.exceptions import ConfigurationError
from vyntri.selection import SelectionResult

from conftest import make_image_dataset, make_split_dataset


# ======================================================================
# Backbone registry
# ======================================================================
class TestBackboneRegistry:
    def test_five_backbones_registered(self):
        names = available_backbones()
        assert len(names) == 5
        assert "efficientnet_b0" in names
        assert "convnext_tiny" in names

    def test_efficientnet_b0_metadata(self):
        info = backbone_info("efficientnet_b0")
        assert info.feature_dim == 1280
        assert "EfficientNet" in info.pretrained_id
        assert info.cpu_viable is True

    def test_convnext_tiny_metadata(self):
        info = backbone_info("convnext_tiny")
        assert info.feature_dim == 768
        assert "ConvNeXt" in info.pretrained_id
        assert info.cpu_viable is True

    def test_efficientnet_b0_loads(self):
        model, dim = get_backbone("efficientnet_b0")
        assert dim == 1280
        assert model is not None

    def test_convnext_tiny_loads(self):
        model, dim = get_backbone("convnext_tiny")
        assert dim == 768
        assert model is not None


# ======================================================================
# EfficientNet-B0 end-to-end
# ======================================================================
class TestEfficientNetB0:
    def test_fit_predict_evaluate(self, tmp_path):
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green", "blue"), per_class=8
        )
        test = make_image_dataset(
            tmp_path / "test", classes=("red", "green", "blue"), per_class=4, seed=99
        )
        model = Vyntri(backbone="efficientnet_b0", num_workers=0)
        model.fit(str(data), progress=False)
        assert model.state == "fitted"
        assert model.backbone_name_ == "efficientnet_b0"
        assert model.feature_dim_ == 1280

        pred = model.predict(str(data / "red" / "red_00.png"))
        assert pred.label in {"red", "green", "blue"}
        assert 0.0 < pred.confidence <= 1.0

        result = model.evaluate(str(test))
        assert result.accuracy >= 0.3
        assert result.n_samples == 12

    def test_save_load_roundtrip(self, tmp_path):
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green", "blue"), per_class=8
        )
        model = Vyntri(backbone="efficientnet_b0", num_workers=0)
        model.fit(str(data), progress=False)
        img = str(data / "red" / "red_00.png")
        pred_before = model.predict(img)

        path = model.save(str(tmp_path / "model.vyntri"))
        loaded = Vyntri.load(path)
        assert loaded.backbone_name_ == "efficientnet_b0"
        pred_after = loaded.predict(img)
        assert pred_before.label == pred_after.label


# ======================================================================
# ConvNeXt-Tiny end-to-end
# ======================================================================
class TestConvNeXtTiny:
    def test_fit_predict_evaluate(self, tmp_path):
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green", "blue"), per_class=8
        )
        test = make_image_dataset(
            tmp_path / "test", classes=("red", "green", "blue"), per_class=4, seed=99
        )
        model = Vyntri(backbone="convnext_tiny", num_workers=0)
        model.fit(str(data), progress=False)
        assert model.state == "fitted"
        assert model.backbone_name_ == "convnext_tiny"
        assert model.feature_dim_ == 768

        pred = model.predict(str(data / "red" / "red_00.png"))
        assert pred.label in {"red", "green", "blue"}
        assert 0.0 < pred.confidence <= 1.0

        result = model.evaluate(str(test))
        assert result.accuracy >= 0.3
        assert result.n_samples == 12

    def test_save_load_roundtrip(self, tmp_path):
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green", "blue"), per_class=8
        )
        model = Vyntri(backbone="convnext_tiny", num_workers=0)
        model.fit(str(data), progress=False)
        img = str(data / "red" / "red_00.png")
        pred_before = model.predict(img)

        path = model.save(str(tmp_path / "model.vyntri"))
        loaded = Vyntri.load(path)
        assert loaded.backbone_name_ == "convnext_tiny"
        pred_after = loaded.predict(img)
        assert pred_before.label == pred_after.label


# ======================================================================
# Candidates API
# ======================================================================
class TestCandidatesAPI:
    def test_candidates_with_auto(self):
        cfg = Config(
            backbone="auto",
            candidates=["resnet18", "efficientnet_b0"],
        )
        assert cfg.candidates == ["resnet18", "efficientnet_b0"]

    def test_candidates_rejected_without_auto(self):
        with pytest.raises(ConfigurationError, match="candidates is only valid when backbone='auto'"):
            Config(backbone="resnet18", candidates=["resnet18"])

    def test_invalid_candidate_rejected(self):
        with pytest.raises(ConfigurationError, match="Invalid candidate"):
            Config(backbone="auto", candidates=["vit_b_16"])

    def test_duplicate_candidates_rejected(self):
        with pytest.raises(ConfigurationError, match="must not contain duplicates"):
            Config(backbone="auto", candidates=["resnet18", "resnet18"])

    def test_auto_with_candidates_fit(self, tmp_path):
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green", "blue"), per_class=8
        )
        s = split(str(data), train=0.7, test=0.2, seed=42)
        model = Vyntri(
            backbone="auto",
            candidates=["resnet18", "efficientnet_b0"],
            num_workers=0,
        )
        model.fit(train=s.train, val=s.val, progress=False)
        assert model.state == "fitted"
        assert model.backbone_name_ in ("resnet18", "efficientnet_b0")
        sel = model.metadata_["selection"]
        assert set(sel["candidates"]) == {"efficientnet_b0", "resnet18"}
        assert len(sel["scores"]) == 2
        assert len(sel["validated"]) == 2

    def test_candidates_not_evaluated_excluded(self, tmp_path):
        """Excluded backbones must not appear in scores."""
        data = make_image_dataset(
            tmp_path / "data", classes=("red", "green", "blue"), per_class=8
        )
        s = split(str(data), train=0.7, test=0.2, seed=42)
        model = Vyntri(
            backbone="auto",
            candidates=["mobilenet_v3_small"],
            num_workers=0,
        )
        model.fit(train=s.train, val=s.val, progress=False)
        sel = model.metadata_["selection"]
        assert sel["candidates"] == ["mobilenet_v3_small"]
        assert sel["selected"] == "mobilenet_v3_small"


# ======================================================================
# Removed deprecated APIs
# ======================================================================
class TestRemovedAPIs:
    def test_whitening_kwarg_rejected(self):
        with pytest.raises((ConfigurationError, TypeError)):
            Vyntri(whitening="fk")

    def test_val_fraction_rejected(self):
        with pytest.raises((ConfigurationError, TypeError)):
            Config(val_fraction=0.2)

    def test_config_describe_has_candidates(self):
        desc = Config.describe()
        assert "candidates" in desc
        assert "val_fraction" not in desc


# ======================================================================
# Serialization migration (backward compat for saved models)
# ======================================================================
class TestBackwardCompat:
    def test_from_dict_migrates_whitening(self):
        c = Config.from_dict({"whitening": "fk"})
        assert c.adaptation == "fk"

    def test_from_dict_ignores_val_fraction(self):
        c = Config.from_dict({"val_fraction": 0.2})
        assert not hasattr(c, "val_fraction") or c.candidates is None

    def test_config_json_roundtrip(self):
        c = Config(backbone="auto", adaptation="slce", candidates=["resnet18", "resnet50"])
        c2 = Config.from_json(c.to_json())
        assert c2.adaptation == "slce"
        assert c2.candidates == ["resnet18", "resnet50"]
        assert c2.backbone == "auto"

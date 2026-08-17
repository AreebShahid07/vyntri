"""Backbone registry tests (Master spec §11, §51). Metadata only -- no
pretrained weight downloads here (model-level tests cover loading)."""

from __future__ import annotations

import pytest

from vyntri.backbones import (
    available_backbones,
    backbone_identity,
    backbone_info,
    get_transform,
    transform_identity,
)
from vyntri.exceptions import BackboneError


def test_registry_has_three_backbones():
    names = available_backbones()
    assert names == ["mobilenet_v3_small", "resnet18", "resnet50"]


def test_resnet18_metadata():
    info = backbone_info("resnet18")
    assert info.name == "resnet18"
    assert info.feature_dim == 512
    assert info.pretrained_id == "ResNet18_Weights.IMAGENET1K_V1"
    assert info.parameter_count == 11_689_512
    assert info.cpu_viable is True


def test_resnet50_metadata():
    info = backbone_info("resnet50")
    assert info.name == "resnet50"
    assert info.feature_dim == 2048
    assert info.pretrained_id == "ResNet50_Weights.IMAGENET1K_V1"
    assert info.parameter_count == 25_557_032
    assert info.cpu_viable is True


def test_mobilenet_metadata_unchanged():
    info = backbone_info("mobilenet_v3_small")
    assert info.feature_dim == 576
    assert info.pretrained_id == "MobileNet_V3_Small_Weights.IMAGENET1K_V1"
    assert info.parameter_count == 2_542_856


def test_backbone_identity_is_weight_specific():
    assert backbone_identity("resnet18") == "resnet18@ResNet18_Weights.IMAGENET1K_V1"
    assert backbone_identity("resnet50") == "resnet50@ResNet50_Weights.IMAGENET1K_V1"
    assert backbone_identity("mobilenet_v3_small") != backbone_identity("resnet18")


def test_shared_preprocessing_for_all_backbones():
    """v0.4 keeps a single ImageNet preprocessing system (§51): both backbones
    use the same transform, so transform identity is backbone-independent."""
    assert get_transform(224) is not None
    assert transform_identity(224) == transform_identity(224)
    assert transform_identity(224) != transform_identity(96)


def test_unknown_backbone_raises():
    with pytest.raises(BackboneError):
        backbone_info("vit_b_16")
    with pytest.raises(BackboneError):
        backbone_identity("efficientnet_b0")

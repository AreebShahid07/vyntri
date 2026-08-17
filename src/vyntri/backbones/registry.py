"""Pretrained backbone registry (Master spec §11).

v0.1 ships a single backbone -- MobileNetV3-Small -- chosen for the
ordinary-laptop classroom use case (CPU-friendly, fast, 576-d features).
The registry design allows adding ResNet18/50 in v0.4 without API changes.

Each entry carries: canonical name, constructor, pretrained weight
identifier, preprocessing (owned by the backbone), feature endpoint,
feature dimension, parameter count, and CPU viability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import torch
import torchvision.models as models
from torchvision import transforms

from ..exceptions import BackboneError

_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]


@dataclass(frozen=True)
class BackboneInfo:
    """Static metadata for a registered backbone."""

    name: str
    feature_dim: int
    pretrained_id: str
    parameter_count: int
    cpu_viable: bool
    factory: Callable[[], torch.nn.Module]


def _mobilenet_v3_small() -> torch.nn.Module:
    weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier = torch.nn.Identity()  # feature endpoint
    model.eval()
    return model


_BACKBONES: Dict[str, BackboneInfo] = {}


def _register(info: BackboneInfo) -> None:
    _BACKBONES[info.name] = info


_register(
    BackboneInfo(
        name="mobilenet_v3_small",
        feature_dim=576,
        pretrained_id="MobileNet_V3_Small_Weights.IMAGENET1K_V1",
        parameter_count=2_542_856,
        cpu_viable=True,
        factory=_mobilenet_v3_small,
    )
)


def available_backbones() -> list:
    """Names of all registered backbones (sorted)."""
    return sorted(_BACKBONES)


def get_backbone(name: str) -> Tuple[torch.nn.Module, int]:
    """Load a frozen feature-extractor module. Returns ``(model, feature_dim)``."""
    info = _BACKBONES.get((name or "").lower())
    if info is None:
        raise BackboneError(
            f"Unknown backbone {name!r}. Available: {available_backbones()}."
        )
    try:
        model = info.factory()
    except Exception as exc:  # network failure, missing weights, ...
        raise BackboneError(
            f"Could not load pretrained backbone {name!r}: {exc}. "
            "Check the torchvision weights download (requires internet on first use)."
        ) from exc
    return model, info.feature_dim


def backbone_identity(name: str) -> str:
    """Stable identity string used in feature-cache keys."""
    info = _BACKBONES.get((name or "").lower())
    if info is None:
        raise BackboneError(f"Unknown backbone {name!r}.")
    return f"{info.name}@{info.pretrained_id}"


def backbone_info(name: str) -> BackboneInfo:
    info = _BACKBONES.get((name or "").lower())
    if info is None:
        raise BackboneError(f"Unknown backbone {name!r}.")
    return info


def get_transform(input_size: int = 224) -> transforms.Compose:
    """ImageNet preprocessing owned by the backbone family."""
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=_MEAN, std=_STD),
        ]
    )


def transform_identity(input_size: int = 224) -> str:
    """Signature of the transform, part of the cache key."""
    return f"imagenet-resize256-crop{input_size}-normalize"

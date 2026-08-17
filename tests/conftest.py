"""Shared test fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

COLORS = {
    "red": (220, 40, 40),
    "green": (40, 200, 60),
    "blue": (40, 60, 220),
    "yellow": (230, 210, 40),
    "magenta": (200, 40, 200),
}


def _solid_image(color, size=(224, 224), noise=8, seed=0):
    rng = np.random.default_rng(seed)
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :, 0] = color[0]
    arr[:, :, 1] = color[1]
    arr[:, :, 2] = color[2]
    arr = arr.astype(np.int16)
    arr += rng.integers(-noise, noise + 1, size=arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def make_image_dataset(root, classes=("red", "green", "blue"), per_class=6, seed=0, size=(224, 224)):
    """Create a folder-per-class dataset of solid-color images."""
    root = Path(root)
    names = list(classes)
    for i, name in enumerate(names):
        class_dir = root / name
        class_dir.mkdir(parents=True, exist_ok=True)
        for j in range(per_class):
            img = _solid_image(COLORS[name], size=size, seed=seed * 100 + i * 10 + j)
            img.save(class_dir / f"{name}_{j:02d}.png")
    return root


def make_split_dataset(root, classes=("red", "green", "blue"), per_class=6, seed=0):
    """Create an explicit train/val/test dataset."""
    root = Path(root)
    for split in ("train", "val", "test"):
        make_image_dataset(root / split, classes=classes, per_class=per_class, seed=seed)
    return root


@pytest.fixture
def tiny_dataset(tmp_path):
    """A small folder-per-class dataset (3 classes x 6 images)."""
    return make_image_dataset(tmp_path / "animals")


@pytest.fixture
def split_dataset(tmp_path):
    """An explicit train/val/test dataset."""
    return make_split_dataset(tmp_path / "explicit")


@pytest.fixture
def classy_features():
    """Well-separated synthetic features: 3 classes in 2D + a noisy dim."""
    rng = np.random.default_rng(0)
    n = 120
    centers = np.array([[2.0, 0.0], [-1.0, 1.5], [0.0, -1.5]])
    X = np.zeros((n, 3))
    y = []
    for i in range(3):
        X[i * 40 : (i + 1) * 40, :2] = centers[i] + rng.normal(0, 0.3, size=(40, 2))
        X[i * 40 : (i + 1) * 40, 2] = rng.normal(0, 0.05, size=40)  # near-zero variance
        y += [f"c{i}"] * 40
    return X.astype(np.float32), np.asarray(y)

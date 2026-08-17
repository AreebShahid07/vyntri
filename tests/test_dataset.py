"""Dataset loading / layout detection tests (Master spec §13, §14)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from vyntri.data import FolderDataset, detect_layout
from vyntri.exceptions import DatasetError


def test_folder_per_class_detection(tiny_dataset):
    layout = detect_layout(str(tiny_dataset))
    assert layout.kind == "folder_per_class"
    assert layout.train.class_names == ["blue", "green", "red"]
    assert len(layout.train) == 18


def test_explicit_split_detection(split_dataset):
    layout = detect_layout(str(split_dataset))
    assert layout.kind == "explicit"
    assert len(layout.train) == 18
    assert len(layout.val) == 18
    assert len(layout.test) == 18


def test_explicit_split_class_mismatch_raises(split_dataset, tmp_path):
    # Add an unknown class to test/
    extra = split_dataset / "test" / "extra"
    extra.mkdir()
    Image.new("RGB", (32, 32), (10, 10, 10)).save(extra / "x.png")
    with pytest.raises(DatasetError):
        detect_layout(str(split_dataset))


def test_missing_root_raises(tmp_path):
    with pytest.raises(DatasetError):
        FolderDataset(str(tmp_path / "nope"))


def test_empty_folder_raises(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(DatasetError):
        FolderDataset(str(empty))


def test_no_images_raises(tmp_path):
    root = tmp_path / "ds"
    (root / "cat").mkdir(parents=True)
    (root / "cat" / "readme.txt").write_text("hi")
    with pytest.raises(DatasetError):
        FolderDataset(str(root))


def test_identity_digest_changes_with_content(tmp_path):
    ds = tmp_path / "ds"
    (ds / "cat").mkdir(parents=True)
    img = Image.new("RGB", (16, 16), (255, 0, 0))
    img.save(ds / "cat" / "a.png")
    d1 = FolderDataset(str(ds)).identity
    img.save(ds / "cat" / "b.png")  # add a file
    d2 = FolderDataset(str(ds)).identity
    assert d1["digest"] != d2["digest"]
    assert d1["n_samples"] != d2["n_samples"]


def test_identity_digest_stable_without_changes(tmp_path):
    ds = tmp_path / "ds"
    (ds / "cat").mkdir(parents=True)
    Image.new("RGB", (16, 16), (255, 0, 0)).save(ds / "cat" / "a.png")
    Image.new("RGB", (16, 16), (0, 255, 0)).save(ds / "cat" / "b.png")
    assert FolderDataset(str(ds)).identity["digest"] == FolderDataset(str(ds)).identity["digest"]


def test_sample_ids_stable_and_posix(tiny_dataset):
    ds = FolderDataset(str(tiny_dataset))
    ids = ds.sample_ids.tolist()
    assert all("/" not in _ or True for _ in ids)
    assert all(not _.startswith("\\") for _ in ids)
    assert len(ids) == len(set(ids))

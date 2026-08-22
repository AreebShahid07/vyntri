"""Folder-per-class dataset loading with stable ordering and identity.

Two layouts are supported (Master spec §13):

- **folder-per-class**: ``root/cat/``, ``root/dog/``, ...
- **explicit split**: ``root/train/cat/``, ``root/val/cat/``, ``root/test/cat/``

:class:`FolderDataset` wraps one labeled folder (a class root), while
:func:`detect_layout` decides whether a given root is a class root or a split
root and returns the per-split datasets.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from ..exceptions import DatasetError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

SPLIT_DIRS = ("train", "val", "test")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _iter_images(class_dir: Path, include_subdirs: bool = False) -> List[Path]:
    if include_subdirs:
        return sorted(
            p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
    return sorted(
        p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def _is_class_dir(path: Path) -> bool:
    """A class dir contains at least one image file (not only subdirs)."""
    return path.is_dir() and any(
        p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS for p in path.iterdir()
    )


def _is_class_root(path: Path) -> bool:
    """A split root contains class subdirectories that hold images."""
    return path.is_dir() and any(_is_class_dir(p) for p in path.iterdir())


class FolderDataset:
    """One labeled folder (class root) with stable ordering and sample IDs.

    ``sample_ids`` are paths relative to ``root`` in POSIX form, unique and
    stable across runs (independent of OS separators). ``identity`` is a
    content-aware digest (path + per-file size + mtime) that feeds the feature
    cache key: any dataset change invalidates cached features.
    """

    def __init__(
        self,
        root: str,
        *,
        transform: Optional[Callable] = None,
        max_samples_per_class: Optional[int] = None,
        include_subdirs: bool = False,
        sample_ids: Optional[Sequence[str]] = None,
    ) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise DatasetError(f"Dataset root not found: {root}")
        self.transform = transform
        self.max_samples_per_class = max_samples_per_class
        self.include_subdirs = include_subdirs

        entries = sorted(p for p in self.root.iterdir() if p.is_dir())
        if not entries:
            raise DatasetError(
                f"No class subdirectories found in {root}. Expected a folder-per-class "
                "layout (one subfolder per category containing images)."
            )
        self.class_names: List[str] = [p.name for p in entries]
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}

        all_samples: List[Tuple[str, int]] = []
        for class_dir in entries:
            paths = _iter_images(class_dir, include_subdirs)
            if max_samples_per_class is not None:
                paths = paths[: max(0, max_samples_per_class)]
            all_samples.extend(
                (p.relative_to(self.root).as_posix(), self.class_to_idx[class_dir.name])
                for p in paths
            )

        if not all_samples:
            raise DatasetError(f"No images found under {root}.")

        # If sample_ids is provided, filter to only those samples.
        if sample_ids is not None:
            all_ids_map = {sid: idx for sid, idx in all_samples}
            # Validate: no duplicates, all IDs must exist
            seen: set = set()
            for sid in sample_ids:
                if sid in seen:
                    raise DatasetError(f"Duplicate sample_id in subset: {sid}")
                if sid not in all_ids_map:
                    raise DatasetError(
                        f"sample_id {sid!r} not found in dataset at {root}."
                    )
                seen.add(sid)
            self._samples = [(sid, all_ids_map[sid]) for sid in sample_ids]
        else:
            self._samples = all_samples

        self._sample_ids = np.array([s[0] for s in self._samples], dtype=object)
        self._labels_idx = np.array([s[1] for s in self._samples], dtype=np.int64)
        self.identity = self._compute_identity()

    @classmethod
    def from_ids(
        cls, root: str, sample_ids: Sequence[str], **kwargs
    ) -> "FolderDataset":
        """Create a FolderDataset subset by sample IDs (no physical copy)."""
        return cls(root, sample_ids=sample_ids, **kwargs)

    # ------------------------------------------------------------------
    # Torch Dataset interface (used by the feature extractor)
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int):
        rel_path, class_idx = self._samples[index]
        with Image.open(self.root / rel_path) as im:
            image = im.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.class_names[class_idx], rel_path

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------
    @property
    def labels(self) -> np.ndarray:
        """Class names aligned with ``sample_ids``."""
        names = np.asarray(self.class_names)
        return names[self._labels_idx]

    @property
    def sample_ids(self) -> np.ndarray:
        return self._sample_ids

    def class_distribution(self) -> Dict[str, int]:
        return {name: int(np.sum(self._labels_idx == idx)) for name, idx in self.class_to_idx.items()}

    def _compute_identity(self) -> Dict[str, object]:
        lines = []
        for rel_path, _ in self._samples:
            abs_path = self.root / rel_path
            try:
                st = abs_path.stat()
                lines.append(f"{rel_path}|{st.st_size}|{st.st_mtime_ns}")
            except OSError:
                lines.append(f"{rel_path}|missing")
        digest = _sha256("\n".join(lines))
        return {
            "path": str(self.root.resolve()),
            "n_samples": len(self._samples),
            "digest": digest[:16],
        }


@dataclass
class DatasetLayout:
    """Detected dataset layout (Master spec §13/§14)."""

    root: str
    kind: str  # "folder_per_class" | "explicit"
    train: FolderDataset
    val: Optional[FolderDataset] = None
    test: Optional[FolderDataset] = None
    warnings: List[str] = field(default_factory=list)


def detect_layout(root: str) -> DatasetLayout:
    """Detect the layout of ``root`` and load the labeled folders.

    - If ``root`` contains ``train/`` (with class subdirs) -- optionally
      ``val/`` and ``test/`` -- the explicit layout is used and the splits
      are validated (classes in val/test must be a subset of train classes).
    - Otherwise ``root`` itself is a folder-per-class dataset.
    """
    root_path = Path(root)
    if not root_path.is_dir():
        raise DatasetError(f"Dataset root not found: {root}")

    # A split is "explicit" when a train/val/test subfolder itself contains
    # class subdirectories (not when a class happens to be named 'train').
    explicit = {name: root_path / name for name in SPLIT_DIRS if _is_class_root(root_path / name)}
    has_explicit = bool(explicit)

    if not has_explicit:
        # Before assuming folder-per-class, check if root contains directories
        # that *look* like splits (contain class subdirs with images) but aren't
        # named train/val/test.  This catches the common Kaggle pattern
        # Training/Testing, Train/Test, etc. and gives an actionable error
        # instead of a confusing "No images found" message.
        children = [c for c in root_path.iterdir() if c.is_dir()]
        split_like = [c for c in children if _is_class_root(c)]
        if split_like:
            dir_names = sorted(c.name for c in split_like)
            raise DatasetError(
                f"Could not determine the dataset layout in {root}.\n\n"
                "Vyntri supports two layouts:\n\n"
                "  1. Folder-per-class:\n"
                "     dataset/\n"
                "       cats/\n"
                "       dogs/\n\n"
                "  2. Explicit split (lowercase names):\n"
                "     dataset/\n"
                "       train/\n"
                "         cats/\n"
                "       val/        # optional\n"
                "         cats/\n"
                "       test/       # optional\n"
                "         cats/\n\n"
                f"Your dataset contains directories that look like splits\n"
                f"but are not named 'train', 'val', or 'test':\n\n"
                f"  Found: {dir_names}\n\n"
                "Rename them to lowercase 'train' and 'test' (and optionally\n"
                "'val'), or use vyntri.data.split() to create a split from\n"
                "a folder-per-class layout."
            )
        train = FolderDataset(root)
        return DatasetLayout(root=root, kind="folder_per_class", train=train)

    if "train" not in explicit:
        raise DatasetError(
            f"Explicit split detected in {root} but no valid train/ folder found. "
            "Expected train/ with class subdirectories."
        )
    train = FolderDataset(str(explicit["train"]))
    val = FolderDataset(str(explicit["val"])) if "val" in explicit else None
    test = FolderDataset(str(explicit["test"])) if "test" in explicit else None

    warnings: List[str] = []
    train_classes = set(train.class_names)
    for split_name, ds in (("val", val), ("test", test)):
        if ds is None:
            continue
        extra = sorted(set(ds.class_names) - train_classes)
        if extra:
            raise DatasetError(
                f"Split folder {split_name}/ in {root} contains classes not present in "
                f"train/: {extra}. Keep class names consistent across splits."
            )
        missing = sorted(train_classes - set(ds.class_names))
        if missing:
            warnings.append(
                f"{split_name}/ is missing classes present in train/: {missing}. "
                "Evaluation will only cover the classes it contains."
            )

    return DatasetLayout(root=root, kind="explicit", train=train, val=val, test=test, warnings=warnings)

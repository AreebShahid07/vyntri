"""Dataset loading and deterministic splitting (v0.1, v1.2.0)."""

from .dataset import FolderDataset, detect_layout, DatasetLayout
from .split import stratified_split, split_manifest, split, SplitResult

__all__ = [
    "FolderDataset",
    "detect_layout",
    "DatasetLayout",
    "stratified_split",
    "split_manifest",
    "split",
    "SplitResult",
]

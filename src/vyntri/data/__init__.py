"""Dataset loading and deterministic splitting (v0.1)."""

from .dataset import FolderDataset, detect_layout, DatasetLayout
from .split import stratified_split, split_manifest

__all__ = ["FolderDataset", "detect_layout", "DatasetLayout", "stratified_split", "split_manifest"]

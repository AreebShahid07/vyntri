"""Feature matrix container and provenance-keyed disk cache.

Cache keys (Master spec §10) must include enough provenance to prevent
incorrect reuse: dataset fingerprint (path + file sizes + mtimes), backbone
identity (name + exact pretrained weights), preprocessing/transform version,
extractor version, dtype, and cache schema version.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from ..exceptions import CacheError

# Bump when the cache file layout or provenance semantics change.
CACHE_SCHEMA_VERSION = 1
EXTRACTOR_VERSION = "1"

# Cache file layout version marker inside metadata (double protection).
_CACHE_SCHEMA_KEY = "cache_schema_version"


def cache_key(
    dataset_identity: Dict[str, object],
    backbone_id: str,
    transform_sig: str,
    dtype: str = "float32",
) -> str:
    """Stable cache key from extraction provenance."""
    parts = [
        dataset_identity.get("digest", ""),
        dataset_identity.get("path", ""),
        backbone_id,
        transform_sig,
        f"extractor-v{EXTRACTOR_VERSION}",
        dtype,
        f"schema-v{CACHE_SCHEMA_VERSION}",
    ]
    raw = "\n".join(str(p) for p in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


@dataclass
class FeatureMatrix:
    """Cached/extracted feature matrix with provenance metadata."""

    features: np.ndarray
    labels: np.ndarray
    class_names: np.ndarray
    sample_ids: np.ndarray
    backbone: str
    transform: str
    metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return int(self.features.shape[0])

    @property
    def feature_dim(self) -> int:
        return int(self.features.shape[1])


class FeatureCache:
    """Filesystem cache of :class:`FeatureMatrix` objects.

    Layout::

        cache_dir/
          features/<key>/
            metadata.json
            features.npy
            labels.npy
            sample_ids.npy
            class_names.npy
    """

    def __init__(self, cache_dir: str = ".vyntri_cache") -> None:
        self.cache_dir = Path(cache_dir)
        self.features_dir = self.cache_dir / "features"
        try:
            self.features_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise CacheError(f"Could not create cache directory {self.features_dir}: {exc}") from exc

    # ------------------------------------------------------------------
    def path_for(self, key: str) -> Path:
        return self.features_dir / key

    def contains(self, key: str) -> bool:
        return (self.path_for(key) / "metadata.json").is_file()

    def get(self, key: str) -> Optional[FeatureMatrix]:
        """Return the cached FeatureMatrix, or None on miss/corruption."""
        entry = self.path_for(key)
        meta_path = entry / "metadata.json"
        if not meta_path.is_file():
            return None
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            if metadata.get(_CACHE_SCHEMA_KEY) != CACHE_SCHEMA_VERSION:
                return None  # stale schema: treat as a miss
            features = np.load(entry / "features.npy", mmap_mode=None)
            labels = np.load(entry / "labels.npy", allow_pickle=True)
            sample_ids = np.load(entry / "sample_ids.npy", allow_pickle=True)
            class_names = np.load(entry / "class_names.npy", allow_pickle=True)
            matrix = FeatureMatrix(
                features=features,
                labels=labels,
                class_names=class_names,
                sample_ids=sample_ids,
                backbone=metadata.get("backbone", ""),
                transform=metadata.get("transform", ""),
                metadata=metadata,
            )
            # Guard against a truncated/corrupt write: sizes must line up.
            if matrix.n_samples != len(matrix.labels):
                return None
            return matrix
        except Exception:
            return None

    def put(self, key: str, matrix: FeatureMatrix) -> Path:
        """Persist a FeatureMatrix under ``key``. Returns the entry directory."""
        entry = self.path_for(key)
        try:
            entry.mkdir(parents=True, exist_ok=True)
            metadata = dict(matrix.metadata)
            metadata.update(
                {
                    "backbone": matrix.backbone,
                    "transform": matrix.transform,
                    "feature_dim": matrix.feature_dim,
                    "n_samples": matrix.n_samples,
                    "dtype": str(matrix.features.dtype),
                    "key": key,
                    _CACHE_SCHEMA_KEY: CACHE_SCHEMA_VERSION,
                }
            )
            (entry / "metadata.json").write_text(
                json.dumps(metadata, indent=2, default=str), encoding="utf-8"
            )
            np.save(entry / "features.npy", matrix.features)
            np.save(entry / "labels.npy", matrix.labels, allow_pickle=True)
            np.save(entry / "sample_ids.npy", matrix.sample_ids, allow_pickle=True)
            np.save(entry / "class_names.npy", matrix.class_names, allow_pickle=True)
        except OSError as exc:
            raise CacheError(f"Could not write cache entry {key}: {exc}") from exc
        return entry

    def metadata(self, key: str) -> Optional[Dict]:
        meta_path = self.path_for(key) / "metadata.json"
        if not meta_path.is_file():
            return None
        try:
            return json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def clear(self) -> int:
        """Remove all cached entries. Returns the number of entries removed."""
        removed = 0
        for entry in self.features_dir.iterdir():
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
        return removed

    def keys(self) -> list:
        return sorted(p.name for p in self.features_dir.iterdir() if p.is_dir())

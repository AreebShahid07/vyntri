"""Feature matrix container and provenance-keyed disk cache.

Cache keys (Master spec §10) must include enough provenance to prevent
incorrect reuse: dataset fingerprint (path + file sizes + mtimes), backbone
identity (name + exact pretrained weights), preprocessing/transform version,
extractor version, dtype, and cache schema version.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from ..exceptions import CacheError

# Bump when the cache file layout or provenance semantics change.
CACHE_SCHEMA_VERSION = 2  # v2: Unicode arrays (no pickle), mtime_ns fingerprint
EXTRACTOR_VERSION = "1"


def _save_string_array(path: Path, arr: np.ndarray) -> None:
    """Save a string array as Unicode .npy (no pickle required)."""
    arr = np.asarray(arr)
    if arr.dtype.kind in ("U", "S", "O"):
        # Convert object/byte strings to Unicode; handle scalars.
        flat = np.asarray([str(x) for x in arr.flat], dtype="<U256")
        arr = flat.reshape(arr.shape)
    np.save(path, arr)


def _load_string_array(path: Path) -> np.ndarray:
    """Load a string array, trying no-pickle first (v2), falling back to
    pickle for legacy v1 caches."""
    try:
        return np.load(path, allow_pickle=False)
    except ValueError:
        # Legacy v1 cache stored object-dtype arrays with pickle.
        return np.load(path, allow_pickle=True)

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

    _REQUIRED_ARRAYS = ("features.npy", "labels.npy", "sample_ids.npy", "class_names.npy")

    def contains(self, key: str) -> bool:
        """True only when the entry directory has metadata + every required array."""
        entry = self.path_for(key)
        meta = entry / "metadata.json"
        if not meta.is_file():
            return False
        return all((entry / f).is_file() for f in self._REQUIRED_ARRAYS)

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
            labels = _load_string_array(entry / "labels.npy")
            sample_ids = _load_string_array(entry / "sample_ids.npy")
            class_names = _load_string_array(entry / "class_names.npy")
            # --- integrity checks ----------------------------------------
            if features.ndim != 2:
                return None
            if len(features) != len(labels):
                return None
            if len(features) != len(sample_ids):
                return None
            meta_fd = int(metadata.get("feature_dim", -1))
            if meta_fd != features.shape[1]:
                return None
            meta_n = int(metadata.get("n_samples", -1))
            if meta_n != len(features):
                return None
            matrix = FeatureMatrix(
                features=features,
                labels=labels,
                class_names=class_names,
                sample_ids=sample_ids,
                backbone=metadata.get("backbone", ""),
                transform=metadata.get("transform", ""),
                metadata=metadata,
            )
            return matrix
        except Exception:
            return None

    def put(self, key: str, matrix: FeatureMatrix) -> Path:
        """Persist a FeatureMatrix under ``key``. Returns the entry directory.

        Uses a temporary directory + atomic rename so a crash mid-write
        never leaves an apparently-valid partial cache entry.
        """
        entry = self.path_for(key)
        tmp_dir = Path(
            tempfile.mkdtemp(
                prefix=f".{key[:8]}.",
                dir=str(self.features_dir),
            )
        )
        try:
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
            (tmp_dir / "metadata.json").write_text(
                json.dumps(metadata, indent=2, default=str), encoding="utf-8"
            )
            np.save(tmp_dir / "features.npy", matrix.features)
            _save_string_array(tmp_dir / "labels.npy", matrix.labels)
            _save_string_array(tmp_dir / "sample_ids.npy", matrix.sample_ids)
            _save_string_array(tmp_dir / "class_names.npy", matrix.class_names)
            # Atomic rename: either the old entry or the new one exists,
            # never a half-written directory.
            #
            # On POSIX, os.replace() atomically replaces an existing
            # directory. On Windows, os.replace() cannot overwrite a
            # directory, so we remove first.
            try:
                os.replace(str(tmp_dir), str(entry))
            except (OSError, FileNotFoundError):
                # Windows path: remove old entry, then rename.
                shutil.rmtree(entry, ignore_errors=True)
                os.replace(str(tmp_dir), str(entry))
        except OSError as exc:
            shutil.rmtree(tmp_dir, ignore_errors=True)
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

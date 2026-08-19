"""Sufficient statistics for continual analytic updates (v0.2, Master spec §25-26).

The v0.2 design maintains, in the *raw feature space*:

- ``n`` -- total training samples seen,
- ``xtx`` -- the uncentered Gram ``X^T X`` (float64, ``d x d``),
- ``class_sums`` -- per-class feature sums ``s_c = sum_{i in c} x_i``,
- ``class_counts`` -- per-class sample counts.

These are sufficient to refit *both* stages of the analytic pipeline exactly
as a joint refit over all data would:

- FK whitening needs ``X^T X`` and per-class means/counts
  (:meth:`FKProjection.fit_from_statistics`).
- The ridge classifier in the projected space needs ``X~^T X~`` and per-class
  sums of ``X~ = (X - mean) W``, both computable from the statistics.

The old raw features are never retained: ``update()`` consumes only the new
batch, which is the honest benefit (privacy/statelessness). Memory note
(V3 report §7): the statistics are ``O(d^2)``, so they beat raw features only
when ``n >> d``; at ``n < d`` raw features are smaller. This is documented,
not hidden.

``to_dict``/``from_dict`` round-trip through the model serialization (arrays
inside the nested dict are handled by the zip/npy format).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np


@dataclass
class SufficientStatistics:
    """Accumulated sufficient statistics over training features."""

    n: int
    xtx: np.ndarray
    class_sums: Dict[str, np.ndarray]
    class_counts: Dict[str, int] = field(default_factory=dict)

    # ------------------------------------------------------------------
    @classmethod
    def from_features(cls, features: np.ndarray, labels: np.ndarray) -> "SufficientStatistics":
        """Build statistics from a feature matrix (float64 accumulation)."""
        X = np.asarray(features, dtype=np.float64)
        n = int(X.shape[0])
        xtx = X.T @ X
        class_sums: Dict[str, np.ndarray] = {}
        class_counts: Dict[str, int] = {}
        for c in np.unique(labels):
            mask = labels == c
            class_sums[str(c)] = X[mask].sum(axis=0)
            class_counts[str(c)] = int(mask.sum())
        return cls(n=n, xtx=xtx, class_sums=class_sums, class_counts=class_counts)

    def add(self, features: np.ndarray, labels: np.ndarray) -> None:
        """Accumulate a new batch of (feature, label) training samples."""
        X = np.asarray(features, dtype=np.float64)
        n_new = int(X.shape[0])
        if n_new == 0:
            return
        self.xtx = self.xtx + X.T @ X
        self.n += n_new
        for c in np.unique(labels):
            mask = labels == c
            key = str(c)
            self.class_sums[key] = self.class_sums.get(key, np.zeros(self.xtx.shape[0], dtype=np.float64)) + X[mask].sum(axis=0)
            self.class_counts[key] = self.class_counts.get(key, 0) + int(mask.sum())

    # ------------------------------------------------------------------
    @property
    def classes(self) -> np.ndarray:
        """All classes seen so far (sorted, matching ``np.unique`` order)."""
        return np.asarray(sorted(self.class_counts.keys()))

    @property
    def feature_dim(self) -> int:
        return int(self.xtx.shape[0])

    def global_mean(self) -> np.ndarray:
        """Mean of all training features (float64)."""
        if self.n == 0:
            raise ValueError("Sufficient statistics are empty.")
        total = np.zeros(self.feature_dim, dtype=np.float64)
        for s_c in self.class_sums.values():
            total = total + np.asarray(s_c, dtype=np.float64)
        return total / self.n

    # ------------------------------------------------------------------
    def projected_gram(self, W: Optional[np.ndarray], mean: np.ndarray) -> np.ndarray:
        """``X~^T X~`` for ``X~ = (X - mean) W`` (``W=None`` -> identity)."""
        centered = self.xtx - self.n * np.outer(mean, mean)
        if W is None:
            return centered
        return (W.T @ centered) @ W

    def projected_class_sums(self, W: Optional[np.ndarray], mean: np.ndarray) -> Dict[str, np.ndarray]:
        """Per-class sums of ``X~ = (X - mean) W``."""
        result: Dict[str, np.ndarray] = {}
        for c, s_c in self.class_sums.items():
            s_c = np.asarray(s_c, dtype=np.float64)
            n_c = int(self.class_counts[c])
            centered = s_c - n_c * mean
            result[c] = centered @ W if W is not None else centered
        return result

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "n": self.n,
            "xtx": self.xtx,
            "class_sums": {k: v for k, v in self.class_sums.items()},
            "class_counts": {k: int(v) for k, v in self.class_counts.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SufficientStatistics":
        return cls(
            n=int(data["n"]),
            xtx=np.asarray(data["xtx"], dtype=np.float64),
            class_sums={k: np.asarray(v, dtype=np.float64) for k, v in data["class_sums"].items()},
            class_counts={k: int(v) for k, v in data["class_counts"].items()},
        )

    def copy(self) -> "SufficientStatistics":
        """Deep copy of the statistics (for transactional rollback)."""
        return SufficientStatistics(
            n=self.n,
            xtx=self.xtx.copy(),
            class_sums={k: v.copy() for k, v in self.class_sums.items()},
            class_counts=dict(self.class_counts),
        )

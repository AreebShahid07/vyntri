"""Covariance shrinkage for the FK within-class covariance.

Generic form (Master spec §7)::

    Sigma_shrink = (1 - alpha) * Sigma + alpha * T

v0.1 ships two targets:

- ``diagonal`` -- ``T = diag(Sigma)``, the per-feature variances. This is the
  V3-validated default (V3 report §3: diagonal target helps 46/60 cells).
- ``none`` -- no shrinkage.

Ledoit-Wolf and pooled targets are research-validated but arrive in a later
version (v0.8) per the version roadmap.

The covariance is estimated from *sufficient statistics* (``X^T X``, per-class
sums, counts) so the same estimator serves both the initial fit and
continual updates (v0.2): ``within_class_covariance(features, labels)`` is a
thin wrapper that builds the statistics and delegates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from ..exceptions import ProjectionError

VALID_SHRINKAGE = ("diagonal", "none")


@dataclass
class ShrinkageResult:
    """Output of a covariance shrinkage estimation."""

    covariance: np.ndarray
    alpha: float
    method: str
    target: str
    condition_number: float


def diagonal_target(cov: np.ndarray) -> np.ndarray:
    """Keep only the per-feature variances."""
    return np.diag(np.diag(cov))


def shrink_toward(cov: np.ndarray, target: np.ndarray, alpha: float) -> np.ndarray:
    """Return ``(1 - alpha) * cov + alpha * target``."""
    alpha = float(alpha)
    if not 0.0 <= alpha <= 1.0:
        raise ProjectionError(f"shrinkage alpha must be in [0, 1], got {alpha}.")
    return (1.0 - alpha) * cov + alpha * target


def _per_class_stats(features: np.ndarray, labels: np.ndarray):
    """Per-class sums and counts for float64 features."""
    class_sums: Dict[str, np.ndarray] = {}
    class_counts: Dict[str, int] = {}
    for c in np.unique(labels):
        mask = labels == c
        class_sums[str(c)] = features[mask].sum(axis=0)
        class_counts[str(c)] = int(mask.sum())
    return class_sums, class_counts


def _within_class_scatter(
    xtx: np.ndarray,
    class_sums: Dict[str, np.ndarray],
    class_counts: Dict[str, int],
) -> np.ndarray:
    """Unscaled within-class scatter ``X^T X - sum_c s_c s_c^T / n_c``."""
    S = np.asarray(xtx, dtype=np.float64).copy()
    for c in class_sums:
        s_c = np.asarray(class_sums[c], dtype=np.float64)
        n_c = int(class_counts[c])
        S = S - np.outer(s_c, s_c) / n_c
    return S


def within_class_covariance_from_stats(
    xtx: np.ndarray,
    class_sums: Dict[str, np.ndarray],
    class_counts: Dict[str, int],
    n: int,
) -> np.ndarray:
    """Pooled within-class covariance from sufficient statistics."""
    n = int(n)
    if n == 0:
        raise ProjectionError("Cannot estimate covariance from an empty sample set.")
    return _within_class_scatter(xtx, class_sums, class_counts) / n


def within_class_covariance(features: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Pooled within-class covariance from raw features (float64)."""
    features = np.asarray(features, dtype=np.float64)
    n, _ = features.shape
    class_sums, class_counts = _per_class_stats(features, labels)
    return within_class_covariance_from_stats(features.T @ features, class_sums, class_counts, n)


def shrink_within_class_from_stats(
    xtx: np.ndarray,
    class_sums: Dict[str, np.ndarray],
    class_counts: Dict[str, int],
    n: int,
    method: str = "diagonal",
    alpha: Optional[float] = None,
) -> ShrinkageResult:
    """Shrink the pooled within-class covariance from sufficient statistics."""
    method = (method or "none").lower()
    if method not in VALID_SHRINKAGE:
        raise ProjectionError(
            f"Unknown shrinkage method {method!r}. v0.1 supports: {VALID_SHRINKAGE}. "
            "Other targets (ledoit_wolf, pooled, identity) arrive in a later version."
        )

    S = within_class_covariance_from_stats(xtx, class_sums, class_counts, n)

    if method == "none":
        return ShrinkageResult(
            covariance=S,
            alpha=0.0,
            method="none",
            target="none",
            condition_number=float(np.linalg.cond(S)),
        )

    a = float(alpha) if alpha is not None else 0.5
    cov = shrink_toward(S, diagonal_target(S), a)
    return ShrinkageResult(
        covariance=cov,
        alpha=a,
        method="diagonal",
        target="diagonal",
        condition_number=float(np.linalg.cond(cov)),
    )


def shrink_within_class(
    features: np.ndarray,
    labels: np.ndarray,
    method: str = "diagonal",
    alpha: Optional[float] = None,
) -> ShrinkageResult:
    """Estimate the pooled within-class covariance with optional shrinkage."""
    features = np.asarray(features, dtype=np.float64)
    n, _ = features.shape
    class_sums, class_counts = _per_class_stats(features, labels)
    return shrink_within_class_from_stats(
        features.T @ features, class_sums, class_counts, n, method=method, alpha=alpha
    )

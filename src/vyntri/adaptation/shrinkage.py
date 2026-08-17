"""Covariance shrinkage for the FK within-class covariance.

Generic form (Master spec §7)::

    Sigma_shrink = (1 - alpha) * Sigma + alpha * T

v0.1 ships two targets:

- ``diagonal`` -- ``T = diag(Sigma)``, the per-feature variances. This is the
  V3-validated default (V3 report §3: diagonal target helps 46/60 cells).
- ``none`` -- no shrinkage.

Ledoit-Wolf and pooled targets are research-validated but arrive in a later
version (v0.8) per the version roadmap.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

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


def within_class_covariance(features: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Pooled within-class covariance (float64, memory-lean).

    Computed as ``X^T X / n - sum_c (n_c/n) mu_c mu_c^T`` to avoid materializing
    class-centered copies.
    """
    features = np.asarray(features, dtype=np.float64)
    n, d = features.shape
    if n == 0:
        raise ProjectionError("Cannot estimate covariance from an empty sample set.")
    S = (features.T @ features) / n
    for c in np.unique(labels):
        mask = labels == c
        n_c = int(mask.sum())
        if n_c == 0:
            continue
        mean_c = features[mask].mean(axis=0)
        S = S - (n_c / n) * np.outer(mean_c, mean_c)
    return S


def shrink_within_class(
    features: np.ndarray,
    labels: np.ndarray,
    method: str = "diagonal",
    alpha: Optional[float] = None,
) -> ShrinkageResult:
    """Estimate the pooled within-class covariance with optional shrinkage.

    Parameters
    ----------
    features, labels:
        Training data (labels are class names).
    method:
        ``"diagonal"`` or ``"none"``.
    alpha:
        Fixed shrinkage intensity in [0, 1] for ``diagonal`` (default 0.5).
    """
    method = (method or "none").lower()
    if method not in VALID_SHRINKAGE:
        raise ProjectionError(
            f"Unknown shrinkage method {method!r}. v0.1 supports: {VALID_SHRINKAGE}. "
            "Other targets (ledoit_wolf, pooled, identity) arrive in a later version."
        )

    S = within_class_covariance(features, labels)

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

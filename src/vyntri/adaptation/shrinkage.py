"""Covariance shrinkage for the FK within-class covariance.

Generic form (Master spec §7)::

    Sigma_shrink = (1 - alpha) * Sigma + alpha * T

Targets:

- ``diagonal`` -- ``T = diag(Sigma)``, the per-feature variances. This is the
  V3-validated default (V3 report §3: diagonal target helps 46/60 cells).
- ``ledoit_wolf`` (v0.8) -- ``T = mu * I`` (scaled identity preserving total
  variance) with the intensity *data-estimated* by the Ledoit-Wolf
  estimator (Ledoit & Wolf, "A Well-Conditioned Estimator for Large-
  Dimensional Covariance Matrices", J. Multivariate Analysis 88(2), 2004).
  The estimator is a faithful NumPy port of the reference implementation in
  scikit-learn's ``covariance.ledoit_wolf``; ``shrinkage_alpha`` is ignored
  (the intensity is estimated from the data). Because the estimator needs
  per-sample fourth-order moments, it is computed from *raw features* at the
  initial fit; the statistics-only continual-update path raises a clear
  error for this target (Master spec §26, §86: statistics-only updates apply
  where the method supports them).
- ``none`` -- no shrinkage.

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

VALID_SHRINKAGE = ("diagonal", "ledoit_wolf", "none")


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


def ledoit_wolf_shrinkage(X_centered: np.ndarray) -> float:
    """Data-estimated Ledoit-Wolf shrinkage intensity toward scaled identity.

    Faithful port of scikit-learn's ``ledoit_wolf_shrinkage`` (Ledoit & Wolf
    2004). ``X_centered`` must already be centered. Returns ``alpha`` in
    ``[0, 1]`` such that the shrunk covariance is
    ``(1 - alpha) * S + alpha * mu * I`` with ``mu = trace(S) / d``.
    """
    X = np.asarray(X_centered, dtype=np.float64)
    n_samples, n_features = X.shape
    if n_features == 1:
        return 0.0
    if n_samples < 2:
        return 0.0

    X2 = X ** 2
    emp_cov_trace = X2.sum(axis=0) / n_samples  # diagonal of the empirical cov
    mu = float(emp_cov_trace.sum()) / n_features

    beta_ = float(np.sum(X2.T @ X2))
    delta_ = float(np.sum((X.T @ X) ** 2)) / n_samples ** 2

    beta = 1.0 / (n_features * n_samples) * (beta_ / n_samples - delta_)
    delta = delta_ - 2.0 * mu * float(np.sum(emp_cov_trace)) + n_features * mu ** 2
    delta /= n_features

    # Never shrink more than the fully-shrunk estimate (would invert signs).
    beta = min(beta, delta)
    if beta == 0.0:
        return 0.0
    return float(min(beta / delta, 1.0))


def ledoit_wolf_covariance(X_centered: np.ndarray):
    """Ledoit-Wolf shrunk covariance toward scaled identity.

    Returns ``(shrunk_covariance, alpha)`` for already-centered data. The
    target is ``mu * I`` with ``mu = trace(S) / d`` (preserves total
    variance), and ``alpha`` is the data-estimated intensity (Ledoit & Wolf
    2004).
    """
    X = np.asarray(X_centered, dtype=np.float64)
    n_samples, n_features = X.shape
    alpha = ledoit_wolf_shrinkage(X)
    if n_features == 1:
        return np.atleast_2d(np.mean(X ** 2)), 0.0
    emp_cov = (X.T @ X) / n_samples
    mu = float(np.trace(emp_cov)) / n_features
    shrunk = (1.0 - alpha) * emp_cov
    shrunk.flat[:: n_features + 1] += alpha * mu
    return shrunk, alpha


def shrink_within_class_from_stats(
    xtx: np.ndarray,
    class_sums: Dict[str, np.ndarray],
    class_counts: Dict[str, int],
    n: int,
    method: str = "diagonal",
    alpha: Optional[float] = None,
    precomputed_covariance: Optional[np.ndarray] = None,
) -> ShrinkageResult:
    """Shrink the pooled within-class covariance from sufficient statistics.

    ``precomputed_covariance`` (v0.8) supplies a raw-feature covariance for
    methods that need data beyond the sufficient statistics: ``ledoit_wolf``
    requires per-sample fourth-order moments, so the caller must compute it
    from raw features (``fit``) and pass it here; the statistics-only
    continual path cannot and raises a clear error.
    """
    method = (method or "none").lower()
    if method not in VALID_SHRINKAGE:
        raise ProjectionError(
            f"Unknown shrinkage method {method!r}. Valid values: {VALID_SHRINKAGE}."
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

    if method == "ledoit_wolf":
        if precomputed_covariance is None:
            raise ProjectionError(
                "shrinkage='ledoit_wolf' needs raw features: the Ledoit-Wolf "
                "estimator requires per-sample fourth-order moments that the "
                "sufficient statistics do not carry. This path (e.g. a "
                "continual model.update) cannot re-estimate it. Re-fit from "
                "raw data, or use shrinkage='diagonal' for statistics-only "
                "analytic updates."
            )
        cov = np.asarray(precomputed_covariance, dtype=np.float64)
        # The precomputed covariance is already the shrunk estimate; recover
        # the applied intensity from its diagonal for the report:
        # shrunk_ii = (1 - a) S_ii + a * mu  ->  a = (shrunk_ii - S_ii) / (mu - S_ii).
        mu = float(np.trace(S)) / max(int(S.shape[0]), 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = mu - np.diag(S)
            ratios = np.where(np.abs(denom) > 1e-12, (np.diag(cov) - np.diag(S)) / denom, np.nan)
        good = ratios[np.isfinite(ratios)]
        a = float(np.clip(np.mean(good), 0.0, 1.0)) if good.size else 0.0
        return ShrinkageResult(
            covariance=cov,
            alpha=a,
            method="ledoit_wolf",
            target="scaled_identity",
            condition_number=float(np.linalg.cond(cov)),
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
    """Estimate the pooled within-class covariance with optional shrinkage.

    ``ledoit_wolf`` is computed from the raw class-centered data (v0.8).
    """
    features = np.asarray(features, dtype=np.float64)
    n, _ = features.shape
    class_sums, class_counts = _per_class_stats(features, labels)
    if (method or "none").lower() == "ledoit_wolf":
        Xc = _class_centered(features, labels)
        cov, a = ledoit_wolf_covariance(Xc)
        return ShrinkageResult(
            covariance=cov,
            alpha=a,
            method="ledoit_wolf",
            target="scaled_identity",
            condition_number=float(np.linalg.cond(cov)),
        )
    return shrink_within_class_from_stats(
        features.T @ features, class_sums, class_counts, n, method=method, alpha=alpha
    )


def _class_centered(features: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Center each sample by its class mean (pooled within-class data)."""
    Xc = np.empty_like(features)
    for c in np.unique(labels):
        mask = labels == c
        Xc[mask] = features[mask] - features[mask].mean(axis=0)
    return Xc

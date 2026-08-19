"""Analytic projections: FK discriminative whitening and SLCE (v0.8).

FK (Fukunaga–Koontz) / discriminative-whitening projection. This is a
research-derived component (not a Vyntri invention). The recipe
(Master spec §6):

1. Center features (training mean).
2. Estimate the within-class scatter ``S_W`` (memory-lean:
   ``X^T X - sum_c n_c mu_c mu_c^T``), optionally shrunk.
3. Eigendecompose ``S_W = V Lambda V^T`` in float64.
4. Apply a *regularized inverse square root* via eigenvalue flooring
   ``S_W^{-1/2} = V diag(max(Lambda, floor))^{-1/2} V^T`` -- never an
   explicit inverse; ill-conditioning is handled by flooring.
5. Whiten the class means with ``S_W^{-1/2}``.
6. Eigendecompose the whitened between-class matrix.
7. Keep the top-``k`` discriminative directions
   (``k = min(projection_dim, C-1, d)``).
8. Projection ``W = S_W^{-1/2} U_k``; ``transform(X) = (X - mean) W``.

Numerical notes
---------------
- Scatter matrices are accumulated in float64; the eigendecompositions run in
  float64 (public-library hardening; the V3 research verified the float32
  path, float64 is strictly safer). ``W`` and ``mean_`` are stored in the
  training input dtype so the pipeline stays float32 where the research
  validated it (float32 is a *storage* choice).
- The eigenvalue floor is always at least ``eps * lambda_max`` so no
  eigenvalue can produce an infinite inverse square root.
- Diagnostics: ``spectrum_`` (discriminative eigenvalues, descending),
  ``within_spectrum_`` (pre-floor S_W eigenvalues), ``effective_rank_``.
"""

from __future__ import annotations

from typing import Dict, Optional, Union

import numpy as np

from ..exceptions import NumericalError, ProjectionError
from .shrinkage import shrink_within_class, shrink_within_class_from_stats


class FKProjection:
    """Closed-form discriminative whitening projection.

    Parameters
    ----------
    projection_dim:
        Maximum discriminative directions to keep. Effective rank is
        ``min(projection_dim, n_classes - 1, n_features)``.
    floor_ratio:
        Relative eigenvalue floor ``floor = floor_ratio * lambda_max`` when
        ``eigenvalue_floor`` is not given.
    eigenvalue_floor:
        Absolute eigenvalue floor; overrides ``floor_ratio``. The effective
        floor is always at least ``eps * lambda_max``.
    shrinkage:
        ``"diagonal"`` (default) or ``"none"``, applied to ``S_W``.
    shrinkage_alpha:
        Shrinkage intensity in [0, 1] (default 0.5).
    """

    def __init__(
        self,
        projection_dim: int = 128,
        floor_ratio: float = 1e-4,
        eigenvalue_floor: Optional[float] = None,
        shrinkage: str = "diagonal",
        shrinkage_alpha: Optional[float] = None,
    ) -> None:
        self.projection_dim = int(projection_dim)
        self.floor_ratio = float(floor_ratio)
        self.eigenvalue_floor = eigenvalue_floor
        self.shrinkage = shrinkage
        self.shrinkage_alpha = shrinkage_alpha

        self.W: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.spectrum_: Optional[np.ndarray] = None
        self.within_spectrum_: Optional[np.ndarray] = None
        self.shrinkage_alpha_: float = 0.0
        self.classes_: Optional[np.ndarray] = None
        self.effective_rank_: Optional[int] = None
        self.effective_floor_: Optional[float] = None
        """Actual eigenvalue floor applied during fit (v0.3 diagnostic)."""

    # ------------------------------------------------------------------
    def fit(self, features: np.ndarray, labels: np.ndarray) -> "FKProjection":
        """Fit from raw features (builds sufficient statistics, then delegates)."""
        features = np.asarray(features)
        unique = np.unique(labels)
        if len(unique) < 2:
            raise ProjectionError(
                f"Need at least 2 classes to fit a projection, got {len(unique)}."
            )
        n, d = features.shape
        if n < 2 or d < 1:
            raise ProjectionError(f"Need at least 2 samples and 1 feature, got n={n}, d={d}.")

        X64 = features.astype(np.float64)
        xtx = X64.T @ X64
        class_sums: Dict[str, np.ndarray] = {}
        class_counts: Dict[str, int] = {}
        for c in unique:
            mask = labels == c
            class_sums[str(c)] = X64[mask].sum(axis=0)
            class_counts[str(c)] = int(mask.sum())
        # Ledoit-Wolf (v0.8) needs per-sample fourth-order moments that the
        # sufficient statistics do not carry, so the shrunk within-class
        # covariance is estimated from the raw class-centered data here.
        precomputed = None
        if self.shrinkage == "ledoit_wolf":
            precomputed = shrink_within_class(features, labels, method="ledoit_wolf").covariance
        return self.fit_from_statistics(
            xtx, class_sums, class_counts, n,
            dtype=features.dtype, precomputed_covariance=precomputed,
        )

    def fit_from_statistics(
        self,
        xtx: np.ndarray,
        class_sums: Dict[str, np.ndarray],
        class_counts: Dict[str, int],
        n_samples: int,
        dtype: np.dtype = np.float32,
        precomputed_covariance: Optional[np.ndarray] = None,
    ) -> "FKProjection":
        """Fit from sufficient statistics (continual-update path, v0.2).

        ``xtx`` is the uncentered Gram ``X^T X`` (float64), ``class_sums`` are
        per-class feature sums, ``class_counts`` per-class sample counts. This
        is the *same math* as :meth:`fit` -- the raw-feature path only builds
        these statistics and delegates -- so a sequential update reproduces a
        joint refit over all data exactly (V3 Stage 7, measured to 1e-9).
        """
        dtype = np.dtype(dtype)
        unique = np.asarray(sorted(class_sums.keys()))
        if len(unique) < 2:
            raise ProjectionError(
                f"Need at least 2 classes to fit a projection, got {len(unique)}."
            )
        self.classes_ = unique

        n = int(n_samples)
        d = np.asarray(xtx).shape[0]
        if n < 2 or d < 1:
            raise ProjectionError(f"Need at least 2 samples and 1 feature, got n={n}, d={d}.")

        # --- Scatter matrices in float64 (stability hardening) -----------
        XtX = np.asarray(xtx, dtype=np.float64)
        global_sum = np.zeros(d, dtype=np.float64)
        for c in unique:
            global_sum = global_sum + np.asarray(class_sums[str(c)], dtype=np.float64)
        mean_global = global_sum / n
        self.mean_ = mean_global.astype(dtype)

        S_W = XtX.copy()
        S_B = np.zeros((d, d), dtype=np.float64)
        for c in unique:
            s_c = np.asarray(class_sums[str(c)], dtype=np.float64)
            n_c = int(class_counts[str(c)])
            if n_c == 0:
                continue
            mean_c = s_c / n_c
            S_W = S_W - n_c * np.outer(mean_c, mean_c)
            diff = (mean_c - mean_global).reshape(-1, 1)
            S_B = S_B + n_c * (diff @ diff.T)

        # --- Optional covariance shrinkage -------------------------------
        if self.shrinkage and self.shrinkage != "none":
            res = shrink_within_class_from_stats(
                XtX, class_sums, class_counts, n,
                method=self.shrinkage, alpha=self.shrinkage_alpha,
                precomputed_covariance=precomputed_covariance,
            )
            self.shrinkage_alpha_ = float(res.alpha)
            S_W = res.covariance
        else:
            self.shrinkage_alpha_ = 0.0

        # --- Eigendecompose S_W and floor --------------------------------
        try:
            eigvals, eigvecs = np.linalg.eigh(S_W)
        except np.linalg.LinAlgError as exc:
            raise NumericalError(f"Eigendecomposition of within-class scatter failed: {exc}") from exc
        self.within_spectrum_ = eigvals.copy()

        lam_max = float(np.max(eigvals)) if eigvals.size else 1.0
        if not np.isfinite(lam_max):
            raise NumericalError("Within-class scatter produced non-finite eigenvalues.")
        # Use abs() so negative lam_max (shouldn't happen from eigh, but
        # defensive) doesn't collapse the floor to zero.
        scale = max(abs(lam_max), 1.0)
        if self.eigenvalue_floor is not None:
            floor = float(self.eigenvalue_floor)
        else:
            floor = self.floor_ratio * scale
        eps = np.finfo(np.float64).eps
        floor = max(floor, eps * scale)

        self.effective_floor_ = float(floor)

        floored = np.maximum(eigvals, floor)
        inv_sqrt = (eigvecs * (floored ** -0.5)) @ eigvecs.T
        if not np.all(np.isfinite(inv_sqrt)):
            raise NumericalError(
                "FK inverse-square-root produced non-finite values. "
                "The within-class covariance may be degenerate."
            )

        # --- Whiten class means; eigen the between-class matrix -----------
        S_B_w = np.zeros((d, d), dtype=np.float64)
        for c in unique:
            s_c = np.asarray(class_sums[str(c)], dtype=np.float64)
            n_c = int(class_counts[str(c)])
            if n_c == 0:
                continue
            mean_c = s_c / n_c
            mu_tilde = inv_sqrt @ (mean_c - mean_global)
            S_B_w = S_B_w + n_c * np.outer(mu_tilde, mu_tilde)

        disc_vals, disc_vecs = np.linalg.eigh(S_B_w)
        disc_vals = disc_vals[::-1]
        disc_vecs = disc_vecs[:, ::-1]
        self.spectrum_ = np.maximum(disc_vals, 0.0)

        # --- Keep top-k discriminative directions -------------------------
        k = min(self.projection_dim, len(unique) - 1, d)
        k = max(k, 1)
        U = disc_vecs[:, :k]
        W64 = inv_sqrt @ U
        self.W = W64.astype(dtype)
        self.effective_rank_ = int(k)
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        if self.W is None or self.mean_ is None:
            raise ProjectionError("Projection not fitted yet. Call fit() first.")
        features = np.asarray(features)
        return (features - self.mean_) @ self.W

    def fit_transform(self, features: np.ndarray, labels: np.ndarray) -> np.ndarray:
        return self.fit(features, labels).transform(features)

    # ------------------------------------------------------------------
    def state_dict(self) -> dict:
        return {
            "name": "fk",
            "projection_dim": self.projection_dim,
            "floor_ratio": self.floor_ratio,
            "eigenvalue_floor": self.eigenvalue_floor,
            "shrinkage": self.shrinkage,
            "shrinkage_alpha": self.shrinkage_alpha,
            "shrinkage_alpha_": self.shrinkage_alpha_,
            "W": self.W,
            "mean_": self.mean_,
            "spectrum_": self.spectrum_,
            "within_spectrum_": self.within_spectrum_,
            "classes_": None if self.classes_ is None else list(self.classes_),
            "effective_rank_": self.effective_rank_,
            "effective_floor_": self.effective_floor_,
        }

    def load_state_dict(self, state: dict) -> "FKProjection":
        self.projection_dim = int(state["projection_dim"])
        self.floor_ratio = float(state["floor_ratio"])
        self.eigenvalue_floor = state.get("eigenvalue_floor")
        self.shrinkage = state.get("shrinkage", "diagonal")
        self.shrinkage_alpha = state.get("shrinkage_alpha")
        self.shrinkage_alpha_ = float(state.get("shrinkage_alpha_", 0.0))
        self.W = state["W"]
        self.mean_ = state["mean_"]
        self.spectrum_ = state["spectrum_"]
        self.within_spectrum_ = state["within_spectrum_"]
        self.classes_ = np.asarray(state["classes_"]) if state.get("classes_") is not None else None
        self.effective_rank_ = state.get("effective_rank_")
        self.effective_floor_ = state.get("effective_floor_")
        return self


class SLCEProjection:
    """Supervised Linear Centroid-Encoder (SLCE) projection (v0.8, §32).

    Established research: Ghosh & Kirby, "Yet Another Algorithm for
    Supervised Principal Component Analysis: Supervised Linear
    Centroid-Encoder", Pattern Recognition 2024 (arXiv:2306.04622). Vyntri's
    contribution is implementation and evaluation, not the method. This is a
    faithful NumPy port of the Vyntri research implementation
    (``vyntri-research/vyntri/projection/slce.py``).

    The method maps each sample toward the *centroid of its class* with an
    orthonormal linear projection. With data ``X`` (n x d) and the centroid
    matrix ``C~`` (row i = centroid of the class of sample i), the rank-k
    projection solves the paper's Eq. 15 (minimize the centroid-
    reconstruction loss) whose closed-form solution (Eq. 17) is the
    eigendecomposition of the symmetric matrix ``M = X^T C~ + C~^T X - X^T X``,
    keeping the eigenvectors with the largest *positive* eigenvalues. After
    mean subtraction the centroid matrix is linearly dependent, so ``M`` has
    at most ``C-1`` positive eigenvalues (paper Property 3); directions with
    zero or negative eigenvalues no longer reduce the loss and are discarded
    (paper Property 6).

    Effective rank: ``min(projection_dim, n_positive_, n_classes - 1)``.
    Diagnostics: ``spectrum_`` (eigenvalues of ``M``, descending),
    ``n_positive_``, ``effective_floor_``. The eigenvalue floor is used only
    to decide "positive" under float32 rounding; it is not an inverse
    square-root floor (SLCE never inverts a covariance).

    Resource limits (§55): fit materializes the centroid matrix (n x d) and
    a symmetric d x d eigenproblem -- O(n d) memory plus O(d^2); see
    :meth:`estimate_memory`. Shrinkage does not apply (SLCE is not a
    within-class covariance method), and the projection is not supported by
    the statistics-only continual-update path.
    """

    def __init__(
        self,
        projection_dim: int = 128,
        eigenvalue_floor: Optional[float] = None,
    ) -> None:
        self.projection_dim = int(projection_dim)
        self.eigenvalue_floor = eigenvalue_floor

        self.W: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.spectrum_: Optional[np.ndarray] = None
        self.n_positive_: int = 0
        self.effective_floor_: Optional[float] = None
        self.effective_rank_: Optional[int] = None
        self.classes_: Optional[np.ndarray] = None

    @staticmethod
    def estimate_memory(n_samples: int, n_features: int) -> int:
        """Peak float64 bytes during :meth:`fit` (centroid + eigenproblem)."""
        n, d = int(n_samples), int(n_features)
        return 8 * (n * d + 2 * d * d)

    # ------------------------------------------------------------------
    def fit(self, features: np.ndarray, labels: np.ndarray) -> "SLCEProjection":
        features = np.asarray(features)
        unique = np.unique(labels)
        if len(unique) < 2:
            raise ProjectionError(
                f"Need at least 2 classes to fit a projection, got {len(unique)}."
            )
        self.classes_ = unique
        n, d = features.shape
        if n < 2 or d < 1:
            raise ProjectionError(f"Need at least 2 samples and 1 feature, got n={n}, d={d}.")
        dtype = features.dtype

        X = features.astype(np.float64)
        mean_global = X.mean(axis=0)
        self.mean_ = mean_global.astype(dtype)
        Xc = X - mean_global

        # --- Centroid matrix C~ (n x d): row i = centered class centroid ---
        centroids = {}
        for c in unique:
            X_c = X[labels == c]
            centroids[str(c)] = X_c.mean(axis=0) - mean_global
        C = np.stack([centroids[str(lbl)] for lbl in labels])  # (n, d)

        # --- Symmetric M = X^T C~ + C~^T X - X^T X (paper Eq. 17) --------
        XtC = Xc.T @ C
        M = XtC + XtC.T - Xc.T @ Xc
        M = (M + M.T) / 2.0  # enforce exact symmetry for eigh

        try:
            eigvals, eigvecs = np.linalg.eigh(M)
        except np.linalg.LinAlgError as exc:
            raise NumericalError(
                f"Eigendecomposition of the SLCE objective failed: {exc}"
            ) from exc
        # eigh returns ascending; reverse to descending.
        eigvals = eigvals[::-1]
        eigvecs = eigvecs[:, ::-1]
        self.spectrum_ = eigvals.copy()
        if not np.all(np.isfinite(eigvals)):
            raise NumericalError("SLCE produced non-finite eigenvalues.")

        lam_max = float(eigvals[0]) if eigvals.size else 1.0
        if self.eigenvalue_floor is not None:
            floor = float(self.eigenvalue_floor)
        else:
            floor = np.finfo(np.float64).eps * max(lam_max, 1.0)
        self.effective_floor_ = float(floor)
        self.n_positive_ = int((eigvals > floor).sum())

        # Property 6: only positive eigenvalues reduce the loss; at most C-1
        # are positive (Property 3).  Do NOT force k >= 1: when
        # n_positive_ == 0 there is no discriminative direction to keep.
        k = min(self.projection_dim, self.n_positive_, len(unique) - 1)
        if k <= 0:
            raise ProjectionError(
                "SLCE found no positive discriminative eigenvalues. "
                f"n_positive_={self.n_positive_}, n_classes={len(unique)}. "
                "Consider using whitening='fk' or adding more diverse data."
            )
        self.W = eigvecs[:, :k].astype(dtype)
        self.effective_rank_ = int(k)
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        if self.W is None or self.mean_ is None:
            raise ProjectionError("Projection not fitted yet. Call fit() first.")
        features = np.asarray(features)
        return (features - self.mean_) @ self.W

    def fit_transform(self, features: np.ndarray, labels: np.ndarray) -> np.ndarray:
        return self.fit(features, labels).transform(features)

    # ------------------------------------------------------------------
    def state_dict(self) -> dict:
        return {
            "name": "slce",
            "projection_dim": self.projection_dim,
            "eigenvalue_floor": self.eigenvalue_floor,
            "W": self.W,
            "mean_": self.mean_,
            "spectrum_": self.spectrum_,
            "n_positive_": self.n_positive_,
            "effective_floor_": self.effective_floor_,
            "effective_rank_": self.effective_rank_,
            "classes_": None if self.classes_ is None else list(self.classes_),
        }

    def load_state_dict(self, state: dict) -> "SLCEProjection":
        self.projection_dim = int(state["projection_dim"])
        self.eigenvalue_floor = state.get("eigenvalue_floor")
        self.W = state["W"]
        self.mean_ = state["mean_"]
        self.spectrum_ = state["spectrum_"]
        self.n_positive_ = int(state.get("n_positive_", 0))
        self.effective_floor_ = state.get("effective_floor_")
        self.effective_rank_ = state.get("effective_rank_")
        self.classes_ = np.asarray(state["classes_"]) if state.get("classes_") is not None else None
        return self


def make_projection(
    whitening: str,
    projection_dim: int,
    floor_ratio: float,
    eigenvalue_floor: Optional[float],
    shrinkage: str,
    shrinkage_alpha: Optional[float],
) -> Union[FKProjection, SLCEProjection, None]:
    """Build a projection for a whitening name. ``None`` = no projection."""
    if whitening == "fk":
        return FKProjection(
            projection_dim=projection_dim,
            floor_ratio=floor_ratio,
            eigenvalue_floor=eigenvalue_floor,
            shrinkage=shrinkage,
            shrinkage_alpha=shrinkage_alpha,
        )
    if whitening == "slce":
        return SLCEProjection(
            projection_dim=projection_dim,
            eigenvalue_floor=eigenvalue_floor,
        )
    if whitening == "none":
        return None
    raise ProjectionError(
        f"Unknown whitening {whitening!r}. Valid values: 'fk', 'slce', 'none'."
    )

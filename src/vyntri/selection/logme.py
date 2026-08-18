"""LogME transferability score (v0.7, Master spec §12, §54).

Established research: You et al., "LogME: Practical Assessment of Pre-trained
Models for Transfer Learning", ICML 2021 (https://proceedings.mlr.press/v139/you21b.html).

LogME scores how well frozen features ``f`` can linearly fit the labels ``y``
by computing, per class, the maximum *log evidence* of a Bayesian linear
model, with the weight prior ``alpha`` and noise precision ``beta`` estimated
by fixed-point iteration. The reported score is the mean evidence over
classes. Higher LogME => the representation is expected to transfer better.

This is a faithful NumPy port of the Vyntri research implementation
(``vyntri-research/vyntri/selection/logme.py``), which itself follows the
official reference (https://github.com/thuml/LogME): SVD of the feature
matrix, per-class evidence maximization over the singular spectrum, epsilon
1e-5, at most 11 fixed-point iterations, convergence when the relative change
of alpha/beta is below 1e-3.

Why LogME is the v0.7 default scorer: the V3 Stage-6 selection benchmark
measured ranking quality (Spearman, top-1 selection accuracy, regret vs the
oracle backbone) for LogME / H-score / LEEP / NLEEP / PACTran across five
datasets (CIFAR-10, SVHN, FMNIST, Oxford-Pets, CIFAR-100). LogME picked the
oracle backbone in 4/5 datasets with zero regret; LEEP was unreliable
(1/5) and is deliberately not exposed. The scorer is a literature method,
not a Vyntri invention.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

_EPSILON = 1e-5
_MAX_ITER = 11
_CONV_TOL = 1e-3


class LogME:
    """LogME transferability scorer (classification).

    Usage::

        scorer = LogME()
        score = scorer.score(features, labels)   # higher is better

    The score is computed on the *deterministic train split* only; the
    validation split (and never the test split) is reserved for the
    top-k analytic validation that follows scoring (Master spec §4, §12).
    """

    def __init__(self) -> None:
        self.score_: Optional[float] = None
        self.alphas: List[float] = []
        self.betas: List[float] = []
        self.ms: Optional[np.ndarray] = None  # per-class posterior means (C, D)

    # ------------------------------------------------------------------
    def fit(self, features: np.ndarray, labels: np.ndarray) -> "LogME":
        features = np.asarray(features, dtype=np.float64)
        if features.ndim != 2:
            raise ValueError(f"features must be 2D (n x d), got shape {features.shape}.")

        unique = np.unique(labels)
        if len(unique) < 2:
            raise ValueError(f"LogME needs at least 2 classes, got {len(unique)}.")
        label_map = {lbl: i for i, lbl in enumerate(unique)}
        y = np.array([label_map[lbl] for lbl in labels], dtype=np.int64)

        N, D = features.shape
        u, s, vh = self._svd(features)
        # Squared singular values as a column vector, matching the reference
        # (keeps every broadcast below (k, 1), never (k, k)).
        sigma = (s ** 2).reshape(-1, 1)
        num_classes = len(unique)

        evidences = []
        ms = []
        self.alphas, self.betas = [], []
        for i in range(num_classes):
            n_i = int((y == i).sum())
            if n_i == 0:
                raise ValueError(f"Class {i} has no samples; cannot compute LogME.")

            y_ = (y == i).astype(np.float64).reshape(-1, 1)
            x = u.T @ y_  # (k, 1) projection onto the principal subspace
            x2 = x ** 2
            # Residual energy in the null space (y_ is 0/1 so (y_**2).sum() = n_i)
            res_x2 = float((y_ ** 2).sum() - x2.sum())

            alpha, beta = 1.0, 1.0
            evidence = None
            for _ in range(_MAX_ITER):
                t = alpha / beta
                gamma = float((sigma / (sigma + t)).sum())
                m2 = float((sigma * x2 / ((t + sigma) ** 2)).sum())
                res2 = float((x2 / ((1 + sigma / t) ** 2)).sum()) + res_x2

                alpha = gamma / (m2 + _EPSILON)
                beta = (N - gamma) / (res2 + _EPSILON)
                t_ = alpha / beta

                evidence = (
                    D / 2.0 * np.log(alpha)
                    + N / 2.0 * np.log(beta)
                    - 0.5 * np.sum(np.log(alpha + beta * sigma))
                    - beta / 2.0 * res2
                    - alpha / 2.0 * m2
                    - N / 2.0 * np.log(2 * np.pi)
                ) / N

                if abs(t_ - t) / t <= _CONV_TOL:
                    break

            evidences.append(float(evidence))

            # Per-class posterior mean of the weights (official formula; s
            # must be a column so the products stay (k, 1)).
            m = (vh.T @ (s.reshape(-1, 1) * x / (t + sigma))).reshape(-1)
            ms.append(m)
            self.alphas.append(float(alpha))
            self.betas.append(float(beta))

        self.ms = np.stack(ms)
        self.score_ = float(np.mean(evidences))
        return self

    def score(self, features: np.ndarray, labels: np.ndarray) -> float:
        """Fit and return the LogME transferability score."""
        return self.fit(features, labels).score_

    # ------------------------------------------------------------------
    @staticmethod
    def _svd(features: np.ndarray):
        """SVD of the feature matrix; for N > D use the Gram-matrix trick so
        the per-class iterations stay cheap (matches the reference)."""
        N, D = features.shape
        if N > D:
            u2, s2, vh = np.linalg.svd(features.T @ features)
            s = np.sqrt(s2)
            u_times_sigma = features @ vh.T
            k = int((s > 1e-10).sum())
            s = s[:k]
            vh = vh[:k]
            u = u_times_sigma[:, :k] / s.reshape(1, -1)
            return u, s, vh
        u, s, vh = np.linalg.svd(features, full_matrices=False)
        return u, s, vh

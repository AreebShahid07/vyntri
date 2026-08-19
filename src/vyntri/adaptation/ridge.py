"""Analytic (closed-form) ridge classifier.

    W = (X^T X + lambda I)^{-1} X^T Y

solved via ``np.linalg.solve`` (never forming the inverse explicitly).

Numerical notes (Master spec §8; V3 report §13): the solve is always promoted
to float64. Cached features are float32, and when n < d the Gram matrix
``X^T X`` is rank-deficient; a float32 solve then degrades catastrophically
(measured in the V3 archive, EXP-STAGE5-002: 0.22 vs 0.48 test accuracy on
CIFAR-10/resnet50 with n=2000, d=2048). Float32 is a storage choice; the math
is defined over the reals. ``lambda * I`` regularizes the diagonal, so
``d > n``, ``d == n``, duplicated features, and zero-variance dimensions all
remain solvable.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..exceptions import AdaptationError, NumericalError


class AnalyticRidge:
    """Analytic (closed-form) ridge classifier on feature vectors."""

    def __init__(self, lambda_reg: float = 1e-4) -> None:
        if lambda_reg <= 0:
            raise AdaptationError(
                f"lambda_reg must be > 0, got {lambda_reg}."
            )
        self.lambda_reg = float(lambda_reg)
        self.W: Optional[np.ndarray] = None
        self.classes_: Optional[np.ndarray] = None
        self.condition_number_: Optional[float] = None

    # ------------------------------------------------------------------
    def fit(self, features: np.ndarray, labels: np.ndarray) -> "AnalyticRidge":
        features = np.asarray(features, dtype=np.float64)
        if features.ndim != 2 or features.shape[0] == 0:
            raise AdaptationError(f"Expected a non-empty 2D feature matrix, got {features.shape}.")
        unique = np.unique(labels)
        if len(unique) < 2:
            raise AdaptationError(
                f"Need at least 2 classes to fit a classifier, got {len(unique)}."
            )
        if features.shape[1] < 1:
            raise AdaptationError("Features must have at least one dimension.")

        self.classes_ = unique
        n_classes = len(unique)

        label_map = {lbl: i for i, lbl in enumerate(unique)}
        y_indices = np.array([label_map[lbl] for lbl in labels], dtype=np.int64)
        Y = np.eye(n_classes)[y_indices]

        G = features.T @ features + self.lambda_reg * np.eye(features.shape[1])
        C = features.T @ Y

        if not np.all(np.isfinite(G)):
            raise NumericalError(
                "Gram matrix contains non-finite values. Check for NaN/Inf in features."
            )

        self.condition_number_ = float(np.linalg.cond(G))
        self.W = self._solve(G, C)
        return self

    def fit_from_statistics(
        self,
        gram_xtx: np.ndarray,
        per_class_sums: dict,
        class_names,
    ) -> "AnalyticRidge":
        """Fit from sufficient statistics (continual-update path, v0.2).

        ``gram_xtx`` is ``X^T X`` of the (already projected/centered) features
        and ``per_class_sums`` maps each class to its feature sum -- exactly
        the two quantities :meth:`fit` computes from raw features, so a
        sequential update reproduces a joint refit (V3 Stage 7).
        """
        class_names = list(class_names)
        if len(class_names) < 2:
            raise AdaptationError(
                f"Need at least 2 classes to fit a classifier, got {len(class_names)}."
            )
        G = np.asarray(gram_xtx, dtype=np.float64) + self.lambda_reg * np.eye(
            np.asarray(gram_xtx).shape[0]
        )
        C = np.column_stack(
            [np.asarray(per_class_sums[c], dtype=np.float64) for c in class_names]
        )
        self.classes_ = np.asarray(class_names)
        self.condition_number_ = float(np.linalg.cond(G))
        self.W = self._solve(G, C)
        return self

    def _solve(self, G: np.ndarray, C: np.ndarray) -> np.ndarray:
        if not np.all(np.isfinite(G)):
            raise NumericalError(
                "Gram matrix contains non-finite values. Check for NaN/Inf in features."
            )
        try:
            W = np.linalg.solve(G, C)
        except np.linalg.LinAlgError as exc:
            raise AdaptationError(
                f"Analytic ridge solve failed: {exc}. Try increasing regularization "
                f"(currently {self.lambda_reg})."
            ) from exc
        if not np.all(np.isfinite(W)):
            raise NumericalError(
                "Ridge solve produced non-finite weights. Try increasing regularization."
            )
        return W

    # ------------------------------------------------------------------
    def decision_function(self, features: np.ndarray) -> np.ndarray:
        if self.W is None:
            raise AdaptationError("Classifier not fitted yet. Call fit() first.")
        features = np.asarray(features)
        if features.ndim == 1:
            features = features.reshape(1, -1)
        if features.shape[1] != self.W.shape[0]:
            raise AdaptationError(
                f"Feature dimension mismatch: model expects {self.W.shape[0]}, "
                f"got {features.shape[1]}."
            )
        logits = features.astype(np.float64) @ self.W
        if not np.all(np.isfinite(logits)):
            raise NumericalError("Classifier produced non-finite scores.")
        return logits

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        logits = self.decision_function(features)
        exp_logits = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp_logits / exp_logits.sum(axis=1, keepdims=True)

    def predict(self, features: np.ndarray) -> np.ndarray:
        indices = np.argmax(self.decision_function(features), axis=1)
        return self.classes_[indices]

    def score(self, features: np.ndarray, labels: np.ndarray) -> float:
        """Mean accuracy, sklearn-style."""
        return float(np.mean(self.predict(features) == np.asarray(labels)))

    # ------------------------------------------------------------------
    def state_dict(self) -> dict:
        return {
            "name": "analytic_ridge",
            "lambda_reg": self.lambda_reg,
            "W": self.W,
            # classes_ as a portable list (object-dtype numpy arrays are not
            # weights_only-safe for torch.load).
            "classes_": None if self.classes_ is None else list(self.classes_),
            "condition_number_": self.condition_number_,
        }

    def load_state_dict(self, state: dict) -> "AnalyticRidge":
        self.lambda_reg = float(state["lambda_reg"])
        self.W = state["W"]
        self.classes_ = np.asarray(state["classes_"]) if state.get("classes_") is not None else None
        self.condition_number_ = state.get("condition_number_")
        return self

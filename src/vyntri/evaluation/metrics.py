"""Classification metrics for evaluation (numpy-only, sklearn-free).

Implements accuracy, macro/weighted F1, balanced accuracy, and per-class
recall/F1 from a confusion matrix. Zero-division classes (no support or no
prediction) score 0, matching standard library semantics.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from ..exceptions import EvaluationError


def confusion_matrix(labels: np.ndarray, predictions: np.ndarray, class_names: List[str]) -> np.ndarray:
    """Return a ``(C, C)`` confusion matrix aligned with ``class_names``."""
    class_names = list(class_names)
    index = {name: i for i, name in enumerate(class_names)}
    cm = np.zeros((len(class_names), len(class_names)), dtype=np.int64)
    for true, pred in zip(np.asarray(labels), np.asarray(predictions)):
        cm[index[true], index[pred]] += 1
    return cm


def _per_class_metrics(cm: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-class precision, recall, F1 (0 for degenerate classes)."""
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1)          # true class counts
    predicted = cm.sum(axis=0)        # predicted class counts

    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(
        2 * precision * recall,
        denom,
        out=np.zeros_like(tp),
        where=denom > 0,
    )
    return precision, recall, f1


def evaluate_classification(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_names: List[str],
) -> Dict[str, object]:
    """Compute the full metric set from true labels and predictions."""
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    if labels.shape != predictions.shape:
        raise EvaluationError(
            f"labels and predictions must have the same shape, got {labels.shape} vs {predictions.shape}."
        )
    if len(labels) == 0:
        raise EvaluationError("Cannot evaluate an empty sample set.")

    unknown_true = sorted(set(np.asarray(labels, dtype=object).tolist()) - set(class_names))
    if unknown_true:
        raise EvaluationError(
            f"Labels contain classes the model does not know: {unknown_true}. "
            "Evaluate with data whose classes match the fitted model."
        )
    unknown_pred = sorted(set(np.asarray(predictions, dtype=object).tolist()) - set(class_names))
    if unknown_pred:
        raise EvaluationError(
            f"Predictions contain classes the model does not know: {unknown_pred}. "
            "Ensure predictions come from the same fitted model."
        )

    cm = confusion_matrix(labels, predictions, class_names)
    precision, recall, f1 = _per_class_metrics(cm)
    support = cm.sum(axis=1).astype(np.float64)

    accuracy = float(np.mean(labels == predictions))
    macro_f1 = float(f1.mean())
    with np.errstate(invalid="ignore", divide="ignore"):
        weighted_f1 = float(np.nansum(f1 * support) / support.sum()) if support.sum() > 0 else 0.0
    balanced_accuracy = float(recall.mean())

    per_class = {
        name: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i, name in enumerate(class_names)
    }

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "balanced_accuracy": balanced_accuracy,
        "confusion_matrix": cm,
        "class_names": list(class_names),
        "per_class": per_class,
        "n_samples": int(len(labels)),
    }

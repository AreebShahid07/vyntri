"""Explicit result objects (Master spec §23).

Common fields are accessible directly: ``results.accuracy``,
``results.macro_f1``, ``results.timings``, ``results.confusion_matrix``.
v0.1 defines the result types the v0.1 API produces; SelectionResult,
UpdateResult and FineTuneResult arrive with their features.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class AnalysisResult:
    """Output of ``model.analyze("./dataset")``."""

    path: str
    layout: str
    n_images: int
    n_classes: int
    classes: List[str]
    class_distribution: Dict[str, int]
    min_class_size: int
    max_class_size: int
    backbone: str
    split: Dict[str, int]
    image_size_sample: List[List[int]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    timings: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        data = {
            "path": self.path,
            "layout": self.layout,
            "n_images": self.n_images,
            "n_classes": self.n_classes,
            "classes": self.classes,
            "class_distribution": self.class_distribution,
            "min_class_size": self.min_class_size,
            "max_class_size": self.max_class_size,
            "backbone": self.backbone,
            "split": self.split,
            "warnings": self.warnings,
            "timings": self.timings,
        }
        if self.image_size_sample:
            data["image_size_sample"] = self.image_size_sample
        return data


@dataclass
class EvaluationResult:
    """Output of ``model.evaluate("./test")``. Observational only."""

    accuracy: float
    macro_f1: float
    weighted_f1: float
    balanced_accuracy: float
    confusion_matrix: object  # np.ndarray (kept as object for dataclass brevity)
    class_names: List[str]
    per_class: Dict[str, Dict[str, float]]
    n_samples: int
    timings: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "weighted_f1": self.weighted_f1,
            "balanced_accuracy": self.balanced_accuracy,
            "confusion_matrix": self.confusion_matrix.tolist(),
            "class_names": self.class_names,
            "per_class": self.per_class,
            "n_samples": self.n_samples,
            "timings": self.timings,
        }


@dataclass
class UpdateResult:
    """Output of ``model.update("./new_data")`` (v0.2).

    ``in_sample_accuracy`` is accuracy on the update batch itself -- it is
    NOT a held-out evaluation (use :meth:`evaluate` for that).
    """

    classes_before: List[str]
    classes_after: List[str]
    new_classes: List[str]
    n_samples: int
    samples_per_class: Dict[str, int]
    in_sample_accuracy: Optional[float]
    timings: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "classes_before": self.classes_before,
            "classes_after": self.classes_after,
            "new_classes": self.new_classes,
            "n_samples": self.n_samples,
            "samples_per_class": self.samples_per_class,
            "in_sample_accuracy": self.in_sample_accuracy,
            "timings": self.timings,
        }


@dataclass
class PredictionResult:
    """Output of ``model.predict("./image.jpg")``."""

    path: str
    label: str
    confidence: float

    def to_dict(self) -> dict:
        return {"path": self.path, "label": self.label, "confidence": self.confidence}


@dataclass
class BatchPredictionResult:
    """Output of ``model.predict_batch("./images")``."""

    paths: List[str]
    labels: List[str]
    confidences: List[float]
    timings: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "predictions": [
                {"path": p, "label": l, "confidence": c}
                for p, l, c in zip(self.paths, self.labels, self.confidences)
            ],
            "timings": self.timings,
        }

    def to_csv(self, out_path: str) -> str:
        """Write predictions to a CSV file. Returns the path written."""
        with open(out_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["path", "label", "confidence"])
            for p, l, c in zip(self.paths, self.labels, self.confidences):
                writer.writerow([p, l, f"{c:.6f}"])
        return out_path

    def to_json(self, out_path: str) -> str:
        """Write predictions to a JSON file. Returns the path written."""
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)
        return out_path

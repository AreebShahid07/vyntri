"""Explicit result objects (Master spec §23).

Common fields are accessible directly: ``results.accuracy``,
``results.macro_f1``, ``results.timings``, ``results.confusion_matrix``.
SelectionResult arrives with automatic backbone selection (v0.7).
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

    def __repr__(self) -> str:
        return (
            f"AnalysisResult(layout={self.layout!r}, images={self.n_images}, "
            f"classes={self.n_classes}, split={self.split})"
        )

    def __str__(self) -> str:
        lines = [
            "Dataset Analysis",
            "=" * 40,
            f"  Path:      {self.path}",
            f"  Layout:    {self.layout}",
            f"  Images:    {self.n_images}",
            f"  Classes:   {self.n_classes}",
            f"  Classes:   {', '.join(self.classes)}",
        ]
        if self.split:
            split_str = ', '.join(f"{k}={v}" for k, v in self.split.items())
            lines.append(f"  Split:     {split_str}")
        if self.warnings:
            lines.append("")
            lines.append("  Warnings:")
            for w in self.warnings:
                lines.append(f"    ⚠ {w}")
        return '\n'.join(lines)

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

    def __repr__(self) -> str:
        return (
            f"EvaluationResult(accuracy={self.accuracy:.4f}, "
            f"macro_f1={self.macro_f1:.4f}, samples={self.n_samples})"
        )

    def __str__(self) -> str:
        lines = [
            "Evaluation",
            "=" * 40,
            f"  Accuracy:         {self.accuracy:.1%}",
            f"  Macro F1:         {self.macro_f1:.1%}",
            f"  Weighted F1:      {self.weighted_f1:.1%}",
            f"  Balanced Accuracy:{self.balanced_accuracy:.1%}",
            f"  Samples:          {self.n_samples}",
            f"  Classes:          {len(self.class_names)}",
        ]
        return '\n'.join(lines)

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
class FineTuneResult:
    """Output of ``model.fine_tune(...)`` (v0.5).

    ``best_validation_accuracy`` is the accuracy of the best-on-validation
    checkpoint -- the checkpoint restored into the model (Master spec §28:
    validation is used for tuning and checkpoint selection; the final test
    set is never used during fitting).
    """

    scope: str
    epochs: int
    gradient_steps: int
    trainable_parameters: int
    optimizer: str
    learning_rate: float
    weight_decay: float
    best_validation_accuracy: Optional[float]
    history: List[Dict] = field(default_factory=list)
    timings: Dict[str, float] = field(default_factory=dict)
    n_train: int = 0
    n_val: int = 0

    def to_dict(self) -> dict:
        return {
            "scope": self.scope,
            "epochs": self.epochs,
            "gradient_steps": self.gradient_steps,
            "trainable_parameters": self.trainable_parameters,
            "optimizer": self.optimizer,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "best_validation_accuracy": self.best_validation_accuracy,
            "history": self.history,
            "timings": self.timings,
            "n_train": self.n_train,
            "n_val": self.n_val,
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

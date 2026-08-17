"""The public ``Vyntri`` model (Master spec §16, §19-§22).

    from vyntri import Vyntri

    model = Vyntri()
    model.fit("./dataset")
    print(model.evaluate("./test").accuracy)
    model.predict("./image.jpg")

Simple by default, configurable by design: every meaningful stage
(backbone, whitening, shrinkage, regularization, projection dimension) is a
validated constructor parameter (see :class:`~vyntri.config.Config`).

State machine (Master spec §70): ``new`` -> ``fitted`` -> ``saved`` /
``loaded``. ``evaluate()`` never changes model state; ``fit()`` is the only
operation that builds state (calling it again refits with the current
configuration -- the previous fitted state is explicitly invalidated).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch
from PIL import Image

from .adaptation import AnalyticRidge, make_projection
from .backbones import backbone_identity, backbone_info, get_backbone, get_transform
from .config import Config
from .data import DatasetLayout, FolderDataset, detect_layout, stratified_split
from .exceptions import (
    ConfigurationError,
    DatasetError,
    EvaluationError,
    SerializationError,
)
from .data.dataset import IMAGE_EXTENSIONS as _IMAGE_EXTENSIONS
from .continual import SufficientStatistics
from .features import FeatureCache, FeatureExtractor, FeatureMatrix, cache_key
from .evaluation import evaluate_classification
from .results import (
    AnalysisResult,
    BatchPredictionResult,
    EvaluationResult,
    PredictionResult,
    UpdateResult,
)
from .serialization import load_model as _load_artifact
from .serialization import save_model as _save_artifact

_FITTED_STATES = ("fitted", "updated", "saved", "loaded")


def _require_fitted(model: "Vyntri") -> None:
    if model.state not in _FITTED_STATES:
        raise ConfigurationError(
            f"Model is {model.state!r}; fit it first (model.fit('./dataset'))."
        )


class Vyntri:
    """Rapid analytic adaptation of pretrained vision representations."""

    def __init__(self, **kwargs) -> None:
        # Accept any Config field as a keyword (layer 3/4 control).
        try:
            self.config = Config(**kwargs)
        except TypeError as exc:
            raise ConfigurationError(
                f"Unknown configuration parameter in Vyntri(**kwargs): {exc}. "
                f"Valid parameters: {sorted(f.name for f in Config.__dataclass_fields__.values())}."
            ) from exc
        self._state = "new"

        # Fitted artifacts
        self.classes_: Optional[np.ndarray] = None
        self.class_to_idx_: Optional[Dict[str, int]] = None
        self.feature_dim_: Optional[int] = None
        self.backbone_: Optional[torch.nn.Module] = None
        self.backbone_name_: Optional[str] = None
        self.projection_ = None  # FKProjection or None (whitening="none")
        self.classifier_: Optional[AnalyticRidge] = None
        self.validation_accuracy_: Optional[float] = None
        # Continual state (v0.2): sufficient statistics + per-class train counts
        self._stats: Optional[SufficientStatistics] = None
        self.sample_counts_: Optional[Dict[str, int]] = None
        self.metadata_: Dict[str, object] = {}
        self.history_: Dict[str, object] = {}

    # ------------------------------------------------------------------
    # State / introspection
    # ------------------------------------------------------------------
    @property
    def state(self) -> str:
        """One of ``"new" | "fitted" | "saved" | "loaded"``."""
        return self._state

    # ------------------------------------------------------------------
    # Dataset analysis
    # ------------------------------------------------------------------
    def analyze(self, dataset: str) -> AnalysisResult:
        """Inspect a dataset folder without fitting (cheap, no extraction)."""
        t0 = time.perf_counter()
        layout = detect_layout(dataset)
        ds = layout.train
        dist = ds.class_distribution()

        sizes = []
        for name in ds.class_names[:3]:
            first = next(
                (p for p in (ds.root / name).iterdir() if p.suffix.lower() in _IMAGE_EXTENSIONS),
                None,
            )
            if first is not None:
                try:
                    with Image.open(first) as im:
                        sizes.append([im.width, im.height])
                except OSError:
                    pass

        if layout.kind == "explicit":
            split = {k: len(v) for k, v in (("train", layout.train), ("val", layout.val), ("test", layout.test)) if v is not None}
        else:
            folds = stratified_split(
                ds.sample_ids,
                ds.labels,
                fractions=(1.0 - self.config.val_fraction, self.config.val_fraction),
                seed=self.config.seed,
            )
            split = {"train": int(len(folds[0])), "val": int(len(folds[1]))}

        warnings = list(layout.warnings)
        if dist and min(dist.values()) < 2:
            warnings.append(
                f"Smallest class has {min(dist.values())} image(s); validation may be unstable "
                "for that class."
            )

        elapsed = time.perf_counter() - t0
        return AnalysisResult(
            path=str(Path(dataset).resolve()),
            layout=layout.kind,
            n_images=len(ds),
            n_classes=len(ds.class_names),
            classes=list(ds.class_names),
            class_distribution=dist,
            min_class_size=min(dist.values()),
            max_class_size=max(dist.values()),
            backbone=self.config.backbone,
            split=split,
            image_size_sample=sizes,
            warnings=warnings,
            timings={"analyze_s": round(elapsed, 4)},
        )

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------
    def fit(self, dataset: str) -> "Vyntri":
        """Adapt to a folder-per-class dataset (Master spec §19).

        Steps: validate dataset -> resolve split -> load backbone -> extract
        frozen features (cached) -> fit projection -> apply shrinkage -> fit
        analytic classifier -> validate -> store state. No gradient training.
        """
        t_total = time.perf_counter()
        cfg = self.config

        layout = detect_layout(dataset)
        if layout.kind == "explicit":
            train_ds, val_ds = layout.train, layout.val
            if val_ds is None:
                raise DatasetError(
                    f"Explicit split in {dataset} has no val/ folder. Provide val/ or use "
                    "a single folder-per-class layout and let Vyntri split it."
                )
        else:
            train_ds = val_ds = layout.train

        # --- Backbone ----------------------------------------------------
        self.backbone_name_ = cfg.backbone
        backbone, feature_dim = get_backbone(cfg.backbone)
        self.backbone_ = backbone
        self.feature_dim_ = int(feature_dim)
        backbone_id = backbone_identity(cfg.backbone)

        # --- Feature extraction (cached) ---------------------------------
        t_feat = time.perf_counter()
        extractor = FeatureExtractor(
            backbone,
            device=cfg.device,
            input_size=cfg.input_size,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            backbone_id=backbone_id,
        )
        cache = FeatureCache(cfg.cache_dir)

        if layout.kind == "explicit":
            train_matrix, train_hit = self._extract(extractor, cache, train_ds, cfg)
            val_matrix, val_hit = self._extract(extractor, cache, val_ds, cfg)
        else:
            full_matrix, full_hit = self._extract(extractor, cache, train_ds, cfg)
            train_idx, val_idx = stratified_split(
                full_matrix.sample_ids,
                full_matrix.labels,
                fractions=(1.0 - cfg.val_fraction, cfg.val_fraction),
                seed=cfg.seed,
            )
            train_matrix = self._slice_matrix(full_matrix, train_idx)
            val_matrix = self._slice_matrix(full_matrix, val_idx)
            train_hit = val_hit = full_hit
        feature_extraction_s = time.perf_counter() - t_feat

        # --- Fit projection ----------------------------------------------
        t_proj = time.perf_counter()
        n_classes = len(train_matrix.class_names)
        dim = cfg._resolved_projection_dim(self.feature_dim_, n_classes)
        self.projection_ = make_projection(
            whitening=cfg.whitening,
            projection_dim=dim,
            floor_ratio=cfg.floor_ratio,
            eigenvalue_floor=cfg.eigenvalue_floor,
            shrinkage=cfg.shrinkage,
            shrinkage_alpha=cfg.shrinkage_alpha,
        )
        if self.projection_ is not None:
            self.projection_.fit(train_matrix.features, train_matrix.labels)
        projection_s = time.perf_counter() - t_proj

        # --- Fit analytic classifier --------------------------------------
        t_adapt = time.perf_counter()
        train_features = self._project(train_matrix.features)
        self.classifier_ = AnalyticRidge(lambda_reg=cfg.regularization)
        self.classifier_.fit(train_features, train_matrix.labels)
        adaptation_s = time.perf_counter() - t_adapt

        # --- Validate on the validation split -----------------------------
        t_val = time.perf_counter()
        val_features = self._project(val_matrix.features)
        val_pred = self.classifier_.predict(val_features)
        self.validation_accuracy_ = float(np.mean(val_pred == val_matrix.labels))
        validation_s = time.perf_counter() - t_val

        # --- Store state ---------------------------------------------------
        self.classes_ = self.classifier_.classes_
        # Class registry: stable per-name ids assigned at first sight (sorted at fit).
        self.class_to_idx_ = {name: i for i, name in enumerate(self.classes_)}
        self._stats = SufficientStatistics.from_features(train_matrix.features, train_matrix.labels)
        self.sample_counts_ = dict(self._stats.class_counts)
        resolved_config = cfg.copy(projection_dim=dim)
        # Remember whether projection_dim was user-pinned (vs auto-resolved), so
        # continual updates can grow the auto cap as classes arrive.
        self.metadata_["projection_dim_pinned"] = cfg.projection_dim is not None
        self.metadata_ = {
            "dataset": str(Path(dataset).resolve()),
            "layout": layout.kind,
            "n_train": int(train_matrix.n_samples),
            "n_val": int(val_matrix.n_samples),
            "feature_dim": self.feature_dim_,
            "feature_cache": "hit" if train_hit else "miss",
            "backbone_id": backbone_id,
            "dataset_identity": train_ds.identity,
            "split_seed": cfg.seed,
            "val_fraction": cfg.val_fraction,
            "config": resolved_config.to_dict(),
            "timings": {
                "feature_extraction_s": round(feature_extraction_s, 4),
                "projection_s": round(projection_s, 4),
                "adaptation_s": round(adaptation_s, 4),
                "validation_s": round(validation_s, 4),
                "total_s": round(time.perf_counter() - t_total, 4),
            },
        }
        self.history_["fit"] = {
            "validation_accuracy": self.validation_accuracy_,
            "timings": self.metadata_["timings"],
            "cache": self.metadata_["feature_cache"],
        }
        self._state = "fitted"
        self._print_fit_summary(train_matrix, train_hit, time.perf_counter() - t_total)
        return self

    # ------------------------------------------------------------------
    # Evaluation (observational only)
    # ------------------------------------------------------------------
    def evaluate(self, test_dataset: str) -> EvaluationResult:
        """Evaluate on a test folder. Never changes model state (§21, §69)."""
        _require_fitted(self)
        t0 = time.perf_counter()
        # Post-fit operations use the config the model was *fitted* with, never
        # the mutable current config: mutating model.config after fit affects
        # only the next fit, not this model's interpretation (Master spec §18).
        cfg = self._fitted_config()

        # Accept either an explicit test folder or a plain folder-per-class set.
        layout = detect_layout(test_dataset)
        test_ds = layout.test if layout.kind == "explicit" else layout.train
        unknown = sorted(set(test_ds.class_names) - set(self.classes_.tolist()))
        if unknown:
            raise EvaluationError(
                f"Test data contains classes the model does not know: {unknown}. "
                "Final test sets must match the fitted classes."
            )

        extractor = FeatureExtractor(
            self.backbone_,
            device=cfg.device,
            input_size=cfg.input_size,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            backbone_id=self.metadata_.get("backbone_id", ""),
        )
        cache = FeatureCache(cfg.cache_dir)
        matrix, _ = self._extract(extractor, cache, test_ds, cfg)

        features = self._project(matrix.features)
        pred = self.classifier_.predict(features)
        proba = self.classifier_.predict_proba(features)
        confidences = proba.max(axis=1)

        metrics = evaluate_classification(matrix.labels, pred, list(self.classes_))
        elapsed = time.perf_counter() - t0
        result = EvaluationResult(
            accuracy=metrics["accuracy"],
            macro_f1=metrics["macro_f1"],
            weighted_f1=metrics["weighted_f1"],
            balanced_accuracy=metrics["balanced_accuracy"],
            confusion_matrix=metrics["confusion_matrix"],
            class_names=metrics["class_names"],
            per_class=metrics["per_class"],
            n_samples=metrics["n_samples"],
            timings={"evaluate_s": round(elapsed, 4), "inference_s": round(elapsed, 4)},
        )
        self.history_.setdefault("evaluations", []).append(
            {"accuracy": result.accuracy, "n_samples": result.n_samples, "timings": result.timings}
        )
        return result

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(self, image: Union[str, Path, Image.Image]) -> PredictionResult:
        """Predict the class of a single image (path or PIL image)."""
        _require_fitted(self)
        t0 = time.perf_counter()
        if isinstance(image, (str, Path)):
            path = str(image)
            if not Path(path).is_file():
                raise DatasetError(f"Image not found: {path}")
            img = Image.open(path).convert("RGB")
        else:
            path = "<PIL image>"
            img = image.convert("RGB")

        features = self._extract_single(img)
        label, confidence = self._predict_features(features)
        return PredictionResult(
            path=path,
            label=str(label),
            confidence=float(confidence),
        )

    def predict_batch(
        self,
        images: Union[str, Path, List[Union[str, Path]]],
        out_path: Optional[str] = None,
    ) -> BatchPredictionResult:
        """Predict a whole folder of images, or a list of image paths.

        Preserves filenames; optionally writes CSV/JSON to ``out_path``.
        """
        _require_fitted(self)
        t0 = time.perf_counter()
        if isinstance(images, (str, Path)) and Path(images).is_dir():
            folder = Path(images)
            # Recursive scan: loose images and class-subfolder layouts both work.
            paths = sorted(
                p for p in folder.rglob("*")
                if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
            )
            if not paths:
                raise DatasetError(f"No images found in folder: {folder}")
        else:
            if isinstance(images, (str, Path)):
                images = [images]
            paths = [Path(p) for p in images]
            for p in paths:
                if not p.is_file():
                    raise DatasetError(f"Image not found: {p}")

        labels: List[str] = []
        confidences: List[float] = []
        for p in paths:
            label, confidence = self._predict_features(self._extract_single(Image.open(p).convert("RGB")))
            labels.append(str(label))
            confidences.append(float(confidence))

        result = BatchPredictionResult(
            paths=[str(p) for p in paths],
            labels=labels,
            confidences=confidences,
            timings={"predict_batch_s": round(time.perf_counter() - t0, 4)},
        )
        if out_path is not None:
            suffix = Path(out_path).suffix.lower()
            if suffix == ".csv":
                result.to_csv(out_path)
            elif suffix == ".json":
                result.to_json(out_path)
            else:
                raise ConfigurationError(
                    f"out_path must end in .csv or .json, got {out_path!r}."
                )
        return result

    # ------------------------------------------------------------------
    # Summary / save / load / cache
    # ------------------------------------------------------------------
    def summary(self) -> str:
        """Human-readable summary of configuration and fitted state."""
        lines = ["Vyntri", f"State: {self.state}"]
        lines.append(f"Backbone: {self.config.backbone}")
        lines.append(f"Whitening: {self.config.whitening}")
        lines.append(f"Shrinkage: {self.config.shrinkage} (alpha={self.config.shrinkage_alpha})")
        lines.append(f"Regularization: {self.config.regularization}")
        lines.append(f"Seed: {self.config.seed}")
        if self.state in _FITTED_STATES:
            lines.append(f"Classes: {len(self.classes_)} ({', '.join(map(str, self.classes_))})")
            lines.append(f"Feature dimension: {self.feature_dim_}")
            lines.append(f"Projection dimension: {self._effective_projection_dim()}")
            if self.validation_accuracy_ is not None:
                lines.append(f"Validation accuracy: {self.validation_accuracy_:.1%}")
            else:
                lines.append("Validation accuracy: n/a (model updated since fit)")
            if self.sample_counts_:
                lines.append(
                    "Training samples: "
                    + ", ".join(f"{k}={v}" for k, v in sorted(self.sample_counts_.items()))
                )
            timings = self.metadata_.get("timings", {})
            if timings:
                lines.append(
                    "Timings: " + ", ".join(f"{k}={v}s" for k, v in timings.items())
                )
        return "\n".join(lines)

    def save(self, path: str) -> str:
        """Persist the fitted model. Returns the path written."""
        _require_fitted(self)
        state = {
            "config": self.config.to_dict(),
            "classes_": list(self.classes_),
            "class_to_idx_": self.class_to_idx_,
            "feature_dim_": self.feature_dim_,
            "backbone_name_": self.backbone_name_,
            "projection": None if self.projection_ is None else self.projection_.state_dict(),
            "classifier": self.classifier_.state_dict(),
            "validation_accuracy_": self.validation_accuracy_,
            "metadata": self.metadata_,
            "sample_counts_": self.sample_counts_ or {},
            "sufficient_statistics": (
                None if self._stats is None else self._stats.to_dict()
            ),
        }
        _save_artifact(state, path)
        self._state = "saved"
        return path

    @classmethod
    def load(cls, path: str) -> "Vyntri":
        """Load a model saved with :meth:`save`. Reconstructs the backbone."""
        artifact = _load_artifact(path)
        config = Config.from_dict(artifact["config"])
        model = cls()
        model.config = config
        model._state = "loaded"

        model.classes_ = np.asarray(artifact["classes_"])
        model.class_to_idx_ = artifact.get("class_to_idx_")
        model.feature_dim_ = int(artifact["feature_dim_"])
        model.backbone_name_ = artifact.get("backbone_name_", config.backbone)

        backbone, feature_dim = get_backbone(config.backbone)
        model.backbone_ = backbone
        model.feature_dim_ = int(feature_dim)

        proj_state = artifact.get("projection")
        if proj_state is not None:
            # Only FK produces projection state in v0.1; the saved model is
            # authoritative, so reconstruct it as FK regardless of config.
            model.projection_ = make_projection(
                whitening="fk",
                projection_dim=int(proj_state.get("projection_dim", config.projection_dim or 1)),
                floor_ratio=config.floor_ratio,
                eigenvalue_floor=config.eigenvalue_floor,
                shrinkage=config.shrinkage,
                shrinkage_alpha=config.shrinkage_alpha,
            )
            model.projection_.load_state_dict(proj_state)
        else:
            model.projection_ = None

        model.classifier_ = AnalyticRidge().load_state_dict(artifact["classifier"])
        model.validation_accuracy_ = artifact.get("validation_accuracy_")
        model.metadata_ = dict(artifact.get("metadata", {}))
        stats = artifact.get("sufficient_statistics")
        model._stats = SufficientStatistics.from_dict(stats) if stats is not None else None
        model.sample_counts_ = artifact.get("sample_counts_")
        return model

    def clear_cache(self) -> int:
        """Delete all cached features for this model's cache directory."""
        return FeatureCache(self.config.cache_dir).clear()

    # ------------------------------------------------------------------
    # Continual learning (v0.2, Master spec §25-27, §49)
    # ------------------------------------------------------------------
    def update(self, dataset: str) -> UpdateResult:
        """Add new training data (existing and/or new classes) analytically.

        Maintains sufficient statistics (``X^T X``, per-class sums/counts) in
        the raw feature space; the FK projection and the ridge classifier are
        re-solved from those statistics, so the result matches a joint refit
        over all data (V3 Stage 7: measured equivalence). Old raw features
        are never retained. ``evaluate()`` never changes this state.

        The fit-time validation split is not extended; to check the updated
        model on held-out data use :meth:`evaluate`.
        """
        _require_fitted(self)
        if self._stats is None:
            raise ConfigurationError(
                "This model has no sufficient statistics and cannot be updated. "
                "Re-fit it with this version of Vyntri (model.fit) and try again."
            )
        t_total = time.perf_counter()
        cfg = self._fitted_config()

        layout = detect_layout(dataset)
        ds = layout.train

        # --- Extract new features (cached) --------------------------------
        t_feat = time.perf_counter()
        extractor = FeatureExtractor(
            self.backbone_,
            device=cfg.device,
            input_size=cfg.input_size,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            backbone_id=self.metadata_.get("backbone_id", ""),
        )
        cache = FeatureCache(cfg.cache_dir)
        matrix, from_cache = self._extract(extractor, cache, ds, cfg)
        extraction_s = time.perf_counter() - t_feat

        classes_before = list(self.classes_)
        new_classes = sorted(set(matrix.labels.tolist()) - set(classes_before))

        # --- Accumulate statistics and refit projection --------------------
        self._stats.add(matrix.features, matrix.labels)
        t_proj = time.perf_counter()
        if self.projection_ is not None:
            # The projection cap must grow with the class count, exactly as a
            # joint refit would: FK can keep at most C-1 discriminative
            # directions, and the initial fit was capped for the smaller C.
            # (If the user pinned projection_dim, that pin is respected.)
            pinned = self.metadata_.get("projection_dim_pinned", False)
            if pinned:
                cap = cfg.projection_dim
            else:
                cap = min(128, self.feature_dim_, len(self._stats.classes) - 1)
            self.projection_.projection_dim = max(1, int(cap))
            self.projection_.fit_from_statistics(
                self._stats.xtx,
                self._stats.class_sums,
                self._stats.class_counts,
                self._stats.n,
                dtype=matrix.features.dtype,
            )
        projection_s = time.perf_counter() - t_proj

        # --- Refit classifier from statistics ------------------------------
        t_adapt = time.perf_counter()
        W = None if self.projection_ is None else self.projection_.W
        mean = (
            np.zeros(self.feature_dim_)
            if self.projection_ is None
            else self.projection_.mean_
        )
        gram = self._stats.projected_gram(W, mean)
        sums = self._stats.projected_class_sums(W, mean)
        self.classifier_ = AnalyticRidge(lambda_reg=cfg.regularization)
        self.classifier_.fit_from_statistics(gram, sums, self._stats.classes.tolist())
        adaptation_s = time.perf_counter() - t_adapt

        # --- In-sample accuracy on the update batch ------------------------
        pred = self.classifier_.predict(self._project(matrix.features))
        in_sample = float(np.mean(pred == matrix.labels))

        # --- Update class registry (stable ids, new classes get new ids) ---
        next_id = (max(self.class_to_idx_.values()) + 1) if self.class_to_idx_ else 0
        for c in new_classes:
            self.class_to_idx_[c] = next_id
            next_id += 1
        self.classes_ = self.classifier_.classes_
        self.sample_counts_ = dict(self._stats.class_counts)
        # Fit-time validation accuracy is no longer meaningful after an update.
        self.validation_accuracy_ = None

        total_s = time.perf_counter() - t_total
        update_record = {
            "n_samples": int(matrix.n_samples),
            "classes_added": new_classes,
            "in_sample_accuracy": in_sample,
            "cache": "hit" if from_cache else "miss",
            "timings": {
                "feature_extraction_s": round(extraction_s, 4),
                "projection_s": round(projection_s, 4),
                "adaptation_s": round(adaptation_s, 4),
                "total_s": round(total_s, 4),
            },
        }
        self.metadata_.setdefault("updates", []).append(update_record)
        self.history_.setdefault("updates", []).append(update_record)
        self._state = "updated"

        print(
            f"Vyntri update: +{matrix.n_samples} samples | "
            f"classes {len(classes_before)} -> {len(self.classes_)}"
            + (f" | new: {', '.join(new_classes)}" if new_classes else "")
        )

        per_class = {}
        for c in matrix.labels:
            per_class[str(c)] = per_class.get(str(c), 0) + 1
        return UpdateResult(
            classes_before=classes_before,
            classes_after=list(self.classes_),
            new_classes=new_classes,
            n_samples=int(matrix.n_samples),
            samples_per_class=per_class,
            in_sample_accuracy=in_sample,
            timings=update_record["timings"],
        )

    def fine_tune(self, *args, **kwargs):
        """Gradient fine-tuning arrives in v0.5 (Master spec §52)."""
        raise NotImplementedError(
            "Vyntri 0.1 does not include gradient fine-tuning (model.fine_tune). "
            "It is planned for v0.5."
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _fitted_config(self) -> Config:
        """The resolved config the model was fitted with (authoritative)."""
        saved = self.metadata_.get("config")
        if isinstance(saved, dict):
            return Config.from_dict(saved)
        return self.config

    def _extract(self, extractor, cache, dataset: FolderDataset, cfg) -> tuple:
        """Extract features with caching. Returns ``(FeatureMatrix, from_cache)``."""
        key = cache_key(
            dataset.identity,
            extractor.backbone_id,
            extractor.transform_sig,
            dtype=cfg.dtype,
        )
        if cfg.cache_enabled:
            cached = cache.get(key)
            if cached is not None:
                return cached, True
        matrix = extractor.extract(dataset, dtype=cfg.dtype)
        if cfg.cache_enabled:
            cache.put(key, matrix)
        return matrix, False

    def _slice_matrix(self, matrix: FeatureMatrix, idx: np.ndarray) -> FeatureMatrix:
        return FeatureMatrix(
            features=matrix.features[idx],
            labels=matrix.labels[idx],
            class_names=matrix.class_names,
            sample_ids=matrix.sample_ids[idx],
            backbone=matrix.backbone,
            transform=matrix.transform,
            metadata=dict(matrix.metadata),
        )

    def _project(self, features: np.ndarray) -> np.ndarray:
        if self.projection_ is not None:
            return self.projection_.transform(features)
        return np.asarray(features)

    def _extract_single(self, img: Image.Image) -> np.ndarray:
        cfg = self._fitted_config()
        transform = get_transform(cfg.input_size)
        tensor = transform(img).unsqueeze(0).to(self._device(cfg.device))
        with torch.no_grad():
            feats = self.backbone_(tensor).cpu().numpy().flatten()
        return feats.reshape(1, -1).astype(cfg.dtype)

    def _predict_features(self, features: np.ndarray):
        proj = self._project(features)
        logits = self.classifier_.decision_function(proj)
        proba = np.exp(logits - logits.max(axis=1, keepdims=True))
        proba = proba / proba.sum(axis=1, keepdims=True)
        idx = int(np.argmax(proba, axis=1)[0])
        return self.classes_[idx], float(proba[0, idx])

    def _device(self, device: str = "auto"):
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def _effective_projection_dim(self) -> int:
        if self.projection_ is None:
            return self.feature_dim_
        return self.projection_.W.shape[1]

    def _print_fit_summary(self, train_matrix, from_cache: bool, total_s: float) -> None:
        cfg = self.config
        proj_name = "FK" if cfg.whitening == "fk" else "none"
        shrink_name = cfg.shrinkage if cfg.whitening == "fk" else "n/a"
        print("Vyntri")
        print(f"Dataset: {self.metadata_['dataset']}")
        print(f"Classes: {len(self.classes_)}")
        print(f"Images (train): {train_matrix.n_samples}")
        print(f"Backbone: {self.backbone_name_}")
        print(f"Features: {self.feature_dim_}")
        print(f"Feature cache: {'HIT' if from_cache else 'MISS'}")
        print(f"Projection: {proj_name}")
        print(f"Shrinkage: {shrink_name}")
        print(f"Classifier: Analytic Ridge (lambda={cfg.regularization})")
        print(f"Validation accuracy: {self.validation_accuracy_:.1%}")
        print(f"Total time: {total_s:.1f} s")

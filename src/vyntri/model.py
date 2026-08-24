"""The public ``Vyntri`` model (Master spec §16, §19-§22).

    from vyntri import Vyntri

    model = Vyntri()
    model.fit("./dataset")
    print(model.evaluate("./test").accuracy)
    model.predict("./image.jpg")

Simple by default, configurable by design: every meaningful stage
(backbone, whitening, shrinkage, regularization, projection dimension) is a
validated constructor parameter (see :class:`~vyntri.config.Config`).

State machine (Master spec §70): ``new`` -> ``fitted`` -> ``updated`` /
``fine_tuned`` -> ``saved`` / ``loaded``. ``evaluate()`` never changes model
state; ``fit()`` rebuilds state (calling it again refits with the current
configuration and discards any previous fitted or fine-tuned state).
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from .adaptation import AnalyticRidge, make_projection
from .backbones import (
    available_backbones,
    backbone_identity,
    backbone_info,
    get_backbone,
    get_transform,
)
from .config import Config
from .data import DatasetLayout, FolderDataset, SplitResult, detect_layout, split, stratified_split
from .exceptions import (
    ConfigurationError,
    DatasetError,
    EvaluationError,
    FineTuneError,
    SerializationError,
    SplitError,
)
from .data.dataset import IMAGE_EXTENSIONS as _IMAGE_EXTENSIONS
from .continual import SufficientStatistics
from .features import FeatureCache, FeatureExtractor, FeatureMatrix, cache_key
from .evaluation import evaluate_classification
from .finetuning import FineTunedModel, build_finetuned_model, train_finetuned
from .results import (
    AnalysisResult,
    BatchPredictionResult,
    EvaluationResult,
    FineTuneResult,
    PredictionResult,
    UpdateResult,
)
from .selection import BackboneSelector, SelectionResult
from .serialization import load_model as _load_artifact
from .serialization import save_model as _save_artifact
from .scheduling import EscalationScheduler, build_ladder

_FITTED_STATES = ("fitted", "updated", "fine_tuned", "saved", "loaded")


def _require_fitted(model: "Vyntri") -> None:
    if model.state not in _FITTED_STATES:
        raise ConfigurationError(
            f"Model is {model.state!r}; fit it first (model.fit('./dataset'))."
        )


def _validate_split_sizes(train_idx, val_idx, context: str = "fit") -> None:
    """Raise a clear error when a split produces an empty fold."""
    if len(train_idx) == 0:
        raise SplitError(
            f"{context}: training split is empty. The dataset may be too small "
            "for the requested train/validation split."
        )
    if len(val_idx) == 0:
        raise SplitError(
            f"{context}: validation split is empty. The dataset may be too small "
            "for the requested train/validation split."
        )


class Vyntri:
    """Rapid analytic adaptation of pretrained vision representations."""

    def __init__(self, **kwargs) -> None:
        # Handle deprecated 'whitening' kwarg -> 'adaptation'.
        if "whitening" in kwargs:
            if "adaptation" in kwargs:
                raise ConfigurationError(
                    "Cannot specify both 'adaptation' and deprecated 'whitening'. "
                    "Use only 'adaptation'."
                )
            warnings.warn(
                "'whitening' is deprecated; use 'adaptation' instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            kwargs["adaptation"] = kwargs.pop("whitening")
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
        self.finetuned_model_: Optional[FineTunedModel] = None
        self.validation_accuracy_: Optional[float] = None
        # Backbone auto-selection result (v0.7, "backbone='auto'").
        self.selection_result_: Optional[SelectionResult] = None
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
        """One of ``"new" | "fitted" | "updated" | "fine_tuned" | "saved" | "loaded"``."""
        return self._state

    @property
    def fitted_config(self) -> Config:
        """The resolved config the model was fitted with (authoritative).

        Reporting, evaluation, and serialization use this config rather
        than the mutable ``self.config``.  For unfitted models, falls back
        to ``self.config``.
        """
        return self._fitted_config()

    def __repr__(self) -> str:
        parts = [f"state={self.state!r}", f"backbone={self.config.backbone!r}"]
        if self.state in _FITTED_STATES:
            parts.append(f"classes={len(self.classes_)}")
            if self.finetuned_model_ is not None:
                ft = self.metadata_.get("finetune", {})
                parts.append(f"finetuned(scope={ft.get('scope', '?')!r})")
            elif self.projection_ is not None:
                parts.append(f"projection={type(self.projection_).__name__}")
        return f"Vyntri({', '.join(parts)})"

    # ------------------------------------------------------------------
    # Shared dataset normalization
    # ------------------------------------------------------------------
    def _resolve_fit_dataset(self, dataset, role: str = "train"):
        """Resolve a fit() dataset argument to (FolderDataset, layout_label, path).

        Accepts str, Path, or FolderDataset. Raises DatasetError for
        invalid types.  For a single folder-per-class directory, ALL
        images become training data (no implicit split).
        """
        if isinstance(dataset, FolderDataset):
            return dataset, "folder_per_class", str(dataset.root.resolve())
        path = str(Path(dataset).resolve())
        layout = detect_layout(path)
        if layout.kind == "explicit":
            return layout.train, "explicit", path
        # Single folder-per-class: all images are training data.
        return layout.train, "folder_per_class", path

    def _resolve_dataset_input(self, dataset, val_dataset=None):
        """Normalize dataset input to (FolderDataset, Optional[FolderDataset], str).

        Accepts str, Path, FolderDataset, or SplitResult. For SplitResult,
        val_dataset is ignored (SplitResult carries its own val).
        Used by update(), fine_tune(), and analyze() for backward compat.
        """
        if isinstance(dataset, SplitResult):
            return dataset.train, dataset.val, "split_result"
        if isinstance(dataset, FolderDataset):
            return dataset, val_dataset, "folder_dataset"
        # str or Path: detect layout.
        path = str(Path(dataset).resolve())
        layout = detect_layout(path)
        if layout.kind == "explicit":
            if layout.val is None:
                raise DatasetError(
                    f"Explicit split in {path} has no val/ folder. Provide val/ or use "
                    "a single folder-per-class layout and let Vyntri split it."
                )
            return layout.train, layout.val, "explicit"
        # Single folder: all images are training data.
        return layout.train, layout.train, "folder_per_class"

    # ------------------------------------------------------------------
    # Dataset analysis
    # ------------------------------------------------------------------
    def analyze(self, dataset: Union[str, Path, FolderDataset]) -> AnalysisResult:
        """Inspect a dataset folder without fitting (cheap, no extraction)."""
        t0 = time.perf_counter()
        if isinstance(dataset, FolderDataset):
            ds = dataset
            layout_kind = "folder_per_class"
        else:
            layout = detect_layout(str(dataset))
            ds = layout.train
            layout_kind = layout.kind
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

        if layout_kind == "explicit" and not isinstance(dataset, FolderDataset):
            split = {k: len(v) for k, v in (("train", layout.train), ("val", layout.val), ("test", layout.test)) if v is not None}
        elif self.config.val_fraction > 0.0:
            folds = stratified_split(
                ds.sample_ids,
                ds.labels,
                fractions=(1.0 - self.config.val_fraction, self.config.val_fraction),
                seed=self.config.seed,
            )
            split = {"train": int(len(folds[0])), "val": int(len(folds[1]))}
        else:
            split = {"total": len(ds)}

        warnings = list(layout.warnings) if not isinstance(dataset, FolderDataset) else []
        if dist and min(dist.values()) < 2:
            warnings.append(
                f"Smallest class has {min(dist.values())} image(s); validation may be unstable "
                "for that class."
            )

        elapsed = time.perf_counter() - t0
        return AnalysisResult(
            path=str(ds.root.resolve()) if isinstance(dataset, FolderDataset) else str(Path(dataset).resolve()),
            layout=layout_kind,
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
    # Backbone auto-selection (v0.7, Master spec §12, §54)
    # ------------------------------------------------------------------
    def select_backbone(self, dataset: str, top_k: int = 2) -> SelectionResult:
        """Score, rank, and select a backbone for ``dataset`` (advanced mode).

        Candidates are all registered backbones. Each is scored cheaply with
        LogME on frozen features (cached), the top-k are validated with the
        configured analytic pipeline on the validation split, and the winner
        is selected validation-only -- the final test split is never
        inspected. Does not fit the model: use ``Vyntri(backbone="auto")``
        with :meth:`fit` to select and fit in one call.
        """
        return self._select_backbone(dataset, self.config, top_k=top_k)

    def _select_backbone(self, dataset, cfg, top_k: int = 2) -> SelectionResult:
        """Extract frozen features per candidate (cached) and run the
        selector. The split is deterministic (same seed/fractions as fit)."""
        layout = detect_layout(dataset)
        candidates = available_backbones()
        entries: Dict[str, tuple] = {}
        for name in candidates:
            backbone, _feature_dim = get_backbone(name)
            extractor = FeatureExtractor(
                backbone,
                device=cfg.device,
                input_size=cfg.input_size,
                batch_size=cfg.batch_size,
                num_workers=cfg.num_workers,
                backbone_id=backbone_identity(name),
            )
            cache = FeatureCache(cfg.cache_dir)
            if layout.kind == "explicit":
                if layout.val is None:
                    raise DatasetError(
                        f"Explicit split in {dataset} has no val/ folder. Provide val/ or use "
                        "a single folder-per-class layout and let Vyntri split it."
                    )
                train_matrix, _ = self._extract(extractor, cache, layout.train, cfg)
                val_matrix, _ = self._extract(extractor, cache, layout.val, cfg)
            else:
                if cfg.val_fraction <= 0.0:
                    raise DatasetError(
                        "backbone selection requires a validation dataset. "
                        "Pass a path with explicit train/val/ layout, or set val_fraction > 0."
                    )
                full_matrix, _ = self._extract(extractor, cache, layout.train, cfg)
                train_idx, val_idx = stratified_split(
                    full_matrix.sample_ids,
                    full_matrix.labels,
                    fractions=(1.0 - cfg.val_fraction, cfg.val_fraction),
                    seed=cfg.seed,
                )
                _validate_split_sizes(train_idx, val_idx, context=f"backbone selection for {name}")
                train_matrix = self._slice_matrix(full_matrix, train_idx)
                val_matrix = self._slice_matrix(full_matrix, val_idx)
            entries[name] = (
                train_matrix.features,
                train_matrix.labels,
                val_matrix.features,
                val_matrix.labels,
            )
        selector = BackboneSelector(cfg, top_k=top_k, seed=cfg.seed)
        return selector.select(entries)

    def _select_backbone_from_datasets(
        self,
        train_ds: FolderDataset,
        val_ds: Optional[FolderDataset],
        cfg: Config,
        top_k: int = 2,
    ) -> SelectionResult:
        """Backbone selection using pre-split FolderDataset objects.

        Used when fit() receives a SplitResult or explicit train/val datasets.
        Never re-splits; uses train_ds and val_ds directly.
        """
        if val_ds is None or val_ds is train_ds:
            raise DatasetError(
                "backbone='auto' requires a validation set. "
                "Use vyntri.data.split() to create a train/val split, "
                "or provide val_dataset= to fit()."
            )
        candidates = available_backbones()
        entries: Dict[str, tuple] = {}
        for name in candidates:
            backbone, _feature_dim = get_backbone(name)
            extractor = FeatureExtractor(
                backbone,
                device=cfg.device,
                input_size=cfg.input_size,
                batch_size=cfg.batch_size,
                num_workers=cfg.num_workers,
                backbone_id=backbone_identity(name),
            )
            cache = FeatureCache(cfg.cache_dir)
            train_matrix, _ = self._extract(extractor, cache, train_ds, cfg)
            val_matrix, _ = self._extract(extractor, cache, val_ds, cfg)
            entries[name] = (
                train_matrix.features,
                train_matrix.labels,
                val_matrix.features,
                val_matrix.labels,
            )
        selector = BackboneSelector(cfg, top_k=top_k, seed=cfg.seed)
        return selector.select(entries)

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------
    def fit(
        self,
        train: Union[str, Path, FolderDataset],
        *,
        val: Optional[Union[str, Path, FolderDataset]] = None,
        target_accuracy: Optional[float] = None,
        max_time_seconds: Optional[float] = None,
        progress: bool = True,
    ) -> "Vyntri":
        """Adapt to a dataset (Master spec §19).

        ``train`` is required and specifies the training data.
        ``val`` is optional and specifies the validation data.
        Passing a ``SplitResult`` directly is not accepted; extract
        ``.train`` and ``.val`` explicitly.

        Steps: validate dataset -> resolve split -> load backbone -> extract
        frozen features (cached) -> fit projection -> apply shrinkage -> fit
        analytic classifier -> validate -> store state. No gradient training
        unless the escalation scheduler's refinement rung runs.

        Parameters
        ----------
        train : str, Path, or FolderDataset
            Training dataset. All supplied images are training data.
            Vyntri does not automatically create a validation split.
        val : str, Path, or FolderDataset, optional
            Validation dataset. Required for ``target_accuracy`` and
            ``backbone='auto'``.
        target_accuracy : float, optional
            Stop when validation hits this accuracy (escalation scheduler).
            Requires explicit validation.
        max_time_seconds : float, optional
            Maximum time budget for adaptation (after feature extraction).
        progress : bool
            Show progress bar (default True).
        """
        t_total = time.perf_counter()
        cfg = self.config

        if target_accuracy is not None and not (0.0 < target_accuracy <= 1.0):
            raise ConfigurationError(
                f"target_accuracy must be in (0, 1], got {target_accuracy}."
            )
        if max_time_seconds is not None and max_time_seconds <= 0:
            raise ConfigurationError(
                f"max_time_seconds must be > 0, got {max_time_seconds}."
            )
        scheduled = target_accuracy is not None or max_time_seconds is not None

        # --- Reject SplitResult passed directly or as train= ---
        if isinstance(train, SplitResult):
            raise DatasetError(
                "fit() no longer accepts SplitResult directly. Pass train=s.train "
                "and val=s.val explicitly. Use s.test with evaluate()."
            )
        if isinstance(val, SplitResult):
            raise DatasetError(
                "fit() no longer accepts SplitResult for val=. Pass val=s.val "
                "explicitly instead of the full SplitResult."
            )

        # --- Resolve train dataset ---
        train_ds, layout_label, dataset_path = self._resolve_fit_dataset(train, role="train")

        # --- Resolve val dataset (optional) ---
        val_ds = None
        if val is not None:
            val_ds, _, _ = self._resolve_fit_dataset(val, role="val")
        elif isinstance(train, FolderDataset):
            # Bare FolderDataset without val: check if explicit layout has val.
            pass  # val_ds stays None
        elif not isinstance(train, FolderDataset):
            # String/Path: check if explicit layout provides val.
            train_path = str(Path(train).resolve())
            layout = detect_layout(train_path)
            if layout.kind == "explicit" and layout.val is not None:
                val_ds = layout.val
                dataset_path = str(layout.train.root.resolve())
                train_ds = layout.train

        # --- Validation-dependent feature requirements ---
        has_val = val_ds is not None and val_ds is not train_ds
        if target_accuracy is not None and not has_val:
            raise DatasetError(
                "target_accuracy requires an explicit validation dataset. "
                "Pass val=... to fit(), or create one with vyntri.data.split()."
            )
        if cfg.backbone == "auto" and not has_val:
            raise DatasetError(
                "backbone='auto' requires an explicit validation dataset. "
                "Pass val=... to fit(), or use vyntri.data.split()."
            )

        # --- Snapshot current fitted state for transactional recovery ----
        _prev = {
            "_state": self._state,
            "classes_": self.classes_,
            "class_to_idx_": self.class_to_idx_,
            "feature_dim_": self.feature_dim_,
            "backbone_": self.backbone_,
            "backbone_name_": self.backbone_name_,
            "projection_": self.projection_,
            "classifier_": self.classifier_,
            "finetuned_model_": self.finetuned_model_,
            "validation_accuracy_": self.validation_accuracy_,
            "selection_result_": self.selection_result_,
            "_stats": self._stats,
            "sample_counts_": self.sample_counts_,
            "metadata_": dict(self.metadata_),
            "history_": dict(self.history_),
        }

        try:
            # --- Auto backbone selection (v0.7, §12, §54) ---------------------
            # Reset any stale selection from a previous fit("auto") so that a
            # subsequent fit("resnet18") does not expose stale selection metadata.
            self.selection_result_ = None
            selection: Optional[SelectionResult] = None
            if cfg.backbone == "auto":
                if has_val:
                    # Explicit validation: use datasets directly.
                    selection = self._select_backbone_from_datasets(
                        train_ds, val_ds, cfg, top_k=2
                    )
                else:
                    raise DatasetError(
                        "backbone='auto' requires an explicit validation dataset. "
                        "Pass val=... to fit(), or use vyntri.data.split()."
                    )
                self.selection_result_ = selection
                cfg = cfg.copy(backbone=selection.selected)

            # --- Backbone ----------------------------------------------------
            self.backbone_name_ = cfg.backbone
            backbone, feature_dim = get_backbone(cfg.backbone)
            self.backbone_ = backbone
            self.feature_dim_ = int(feature_dim)
            # A fresh analytic fit discards any previous fine-tuned state.
            self.finetuned_model_ = None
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

            if has_val:
                # Explicit validation — extract train and val separately.
                train_matrix, train_hit = self._extract(extractor, cache, train_ds, cfg)
                val_matrix, val_hit = self._extract(extractor, cache, val_ds, cfg)
                img_train, img_val = train_ds, val_ds
                if img_train.transform is None:
                    img_train.transform = get_transform(cfg.input_size)
            else:
                # No validation — extract train only.
                train_matrix, train_hit = self._extract(extractor, cache, train_ds, cfg)
                # Create a dummy val_matrix for downstream code.
                val_matrix = FeatureMatrix(
                    features=np.zeros((0, train_matrix.feature_dim), dtype=train_matrix.features.dtype),
                    labels=np.array([], dtype=train_matrix.labels.dtype),
                    class_names=train_matrix.class_names,
                    sample_ids=np.array([], dtype=object),
                    backbone=train_matrix.backbone,
                    transform=train_matrix.transform,
                )
                val_hit = train_hit
                img_train = train_ds
                img_val = None
            feature_extraction_s = time.perf_counter() - t_feat

            if scheduled and img_val is not None:
                result = self._fit_scheduled(
                    train_matrix,
                    val_matrix,
                    img_train,
                    img_val,
                    cfg,
                    dataset_path=dataset_path,
                    layout_label=layout_label,
                    backbone_id=backbone_id,
                    train_hit=train_hit,
                    train_ds=train_ds,
                    target_accuracy=target_accuracy,
                    max_time_seconds=max_time_seconds,
                    t_total=t_total,
                    feature_extraction_s=feature_extraction_s,
                    progress=progress,
                    selection=selection,
                )
                return result

            # --- Fit projection / classifier ----------------------------------
            # With auto selection (v0.7) the winner was already validated during
            # selection; it is refit on train + validation (V3 41.2) instead of
            # the train-only fit below.
            if selection is not None:
                self._install_selected_winner(selection, train_matrix, val_matrix, cfg)
                projection_s = adaptation_s = validation_s = 0.0
            else:
                t_proj = time.perf_counter()
                n_classes = len(train_matrix.class_names)
                dim = cfg._resolved_projection_dim(self.feature_dim_, n_classes)
                self.projection_ = make_projection(
                    whitening=cfg.adaptation,
                    projection_dim=dim,
                    floor_ratio=cfg.floor_ratio,
                    eigenvalue_floor=cfg.eigenvalue_floor,
                    shrinkage=cfg.shrinkage,
                    shrinkage_alpha=cfg.shrinkage_alpha,
                )
                if self.projection_ is not None:
                    self.projection_.fit(train_matrix.features, train_matrix.labels)
                projection_s = time.perf_counter() - t_proj

                # --- Fit analytic classifier ------------------------------------
                t_adapt = time.perf_counter()
                train_features = self._project(train_matrix.features)
                self.classifier_ = AnalyticRidge(lambda_reg=cfg.regularization)
                self.classifier_.fit(train_features, train_matrix.labels)
                adaptation_s = time.perf_counter() - t_adapt

                # --- Validate on the validation split ---------------------------
                t_val = time.perf_counter()
                if val_matrix.n_samples > 0:
                    val_features = self._project(val_matrix.features)
                    val_pred = self.classifier_.predict(val_features)
                    self.validation_accuracy_ = float(np.mean(val_pred == val_matrix.labels))
                else:
                    self.validation_accuracy_ = None
                validation_s = time.perf_counter() - t_val

                # --- Store state -------------------------------------------------
                self.classes_ = self.classifier_.classes_
                # Class registry: stable per-name ids at first sight (sorted at fit).
                self.class_to_idx_ = {name: i for i, name in enumerate(self.classes_)}
                self._stats = SufficientStatistics.from_features(train_matrix.features, train_matrix.labels)
                self.sample_counts_ = dict(self._stats.class_counts)

            resolved_config = cfg.copy(projection_dim=cfg._resolved_projection_dim(self.feature_dim_, len(train_matrix.class_names)))
            # Remember whether projection_dim was user-pinned (vs auto-resolved), so
            # continual updates can grow the auto cap as classes arrive.
            self.metadata_["projection_dim_pinned"] = cfg.projection_dim is not None
            timings = {
                "feature_extraction_s": round(feature_extraction_s, 4),
                "projection_s": round(projection_s, 4),
                "adaptation_s": round(adaptation_s, 4),
                "validation_s": round(validation_s, 4),
                "total_s": round(time.perf_counter() - t_total, 4),
            }
            if selection is not None:
                timings["selection_s"] = round(selection.timings.get("selection_s", 0.0), 4)
                timings["refit_s"] = round(selection.refit_s, 4)
            self.metadata_ = {
                "dataset": dataset_path,
                "layout": layout_label,
                "n_train": int(train_matrix.n_samples),
                "n_val": int(val_matrix.n_samples),
                "feature_dim": self.feature_dim_,
                "feature_cache": "hit" if train_hit else "miss",
                "backbone_id": backbone_id,
                "dataset_identity": train_ds.identity,
                "split_seed": cfg.seed,
                "val_fraction": cfg.val_fraction,
                "config": resolved_config.to_dict(),
                "timings": timings,
            }
            if selection is not None:
                self.metadata_["selection"] = selection.to_dict()
            self.history_["fit"] = {
                "validation_accuracy": self.validation_accuracy_,
                "timings": self.metadata_["timings"],
                "cache": self.metadata_["feature_cache"],
            }
            if selection is not None:
                self.history_["fit"]["selection"] = selection.to_dict()
            self._state = "fitted"
            self._print_fit_summary(
                train_matrix, train_hit, time.perf_counter() - t_total, selection=selection
            )
            return self
        except Exception:
            # Transactional rollback: restore the pre-fit state so the model
            # remains valid (fitted or new) rather than half-mutated.
            for attr, val in _prev.items():
                setattr(self, attr, val)
            raise

    # ------------------------------------------------------------------
    # Target / time-budget fit (v0.6, Master spec §29-30)
    # ------------------------------------------------------------------
    def _fit_scheduled(
        self,
        train_matrix,
        val_matrix,
        img_train,
        img_val,
        cfg,
        *,
        dataset_path,
        layout_label,
        backbone_id,
        train_hit,
        train_ds,
        target_accuracy,
        max_time_seconds,
        t_total,
        feature_extraction_s,
        progress,
        selection: Optional[SelectionResult] = None,
    ) -> "Vyntri":
        """Run the escalation ladder, then install the winner's state.

        Selection is validation-only; the final test set is never touched
        (V3 41.2). The analytic winner is refit on train + validation before
        being installed; the refinement winner is a budget-aware fine-tuned
        model. Every decision is recorded in ``metadata_["schedule"]``.
        ``selection`` (v0.7) records an auto-selected backbone that was
        resolved before the ladder ran.
        """
        n_classes = len(train_matrix.class_names)
        ladder_t0 = time.perf_counter()
        scheduler = EscalationScheduler(
            target_accuracy=target_accuracy,
            max_time_s=max_time_seconds,
            seed=cfg.seed,
            ladder=build_ladder(cfg.adaptation),
        )
        artifacts: Dict[str, dict] = {}
        while True:
            stage = scheduler.propose()
            if stage is None:
                break
            acc, fit_s, artifact = self._execute_schedule_stage(
                stage, train_matrix, val_matrix, img_train, img_val, cfg, n_classes, scheduler
            )
            artifacts[stage] = artifact
            scheduler.observe(stage, acc, fit_s)
        ladder_s = time.perf_counter() - ladder_t0
        schedule = scheduler.finish(ladder_s)

        winner = schedule.best_name
        refine_artifact = artifacts.get("refine_last_layer", {})
        refine_skipped = refine_artifact.get("skipped")
        if winner == "refine_last_layer" and not refine_skipped:
            record = self._install_refine_winner(
                refine_artifact, cfg, train_matrix, img_train, img_val
            )
            self.metadata_["finetune"] = record
            self.history_["fine_tune"] = dict(record)
            self._state = "fine_tuned"
        else:
            # Either an analytic winner, or refine was skipped (no validation).
            # Fall back to the best analytic stage.
            analytic_name = winner if winner != "refine_last_layer" else "fk"
            self._install_analytic_winner(analytic_name, train_matrix, val_matrix, cfg, schedule)
            self._state = "fitted"

        dim = cfg._resolved_projection_dim(self.feature_dim_, n_classes)
        resolved_config = cfg.copy(projection_dim=dim)
        total_s = time.perf_counter() - t_total
        self.metadata_ = {
            "dataset": dataset_path,
            "layout": layout_label,
            "n_train": int(train_matrix.n_samples),
            "n_val": int(val_matrix.n_samples),
            "feature_dim": self.feature_dim_,
            "feature_cache": "hit" if train_hit else "miss",
            "backbone_id": backbone_id,
            "dataset_identity": train_ds.identity,
            "split_seed": cfg.seed,
            "val_fraction": cfg.val_fraction,
            "config": resolved_config.to_dict(),
            "schedule": schedule.to_dict(),
            # Remember whether projection_dim was user-pinned, so continual
            # updates can grow the auto cap as classes arrive.
            "projection_dim_pinned": cfg.projection_dim is not None,
            "timings": {
                "feature_extraction_s": round(feature_extraction_s, 4),
                "scheduling_s": round(ladder_s, 4),
                "refit_s": round(schedule.refit_s, 4),
                "total_s": round(total_s, 4),
            },
        }
        if selection is not None:
            self.metadata_["selection"] = selection.to_dict()
            self.metadata_["timings"]["selection_s"] = round(
                selection.timings.get("selection_s", 0.0), 4
            )
        self.history_["fit"] = {
            "validation_accuracy": self.validation_accuracy_,
            "timings": self.metadata_["timings"],
            "cache": self.metadata_["feature_cache"],
            "schedule": schedule.to_dict(),
        }
        if selection is not None:
            self.history_["fit"]["selection"] = selection.to_dict()

        if progress:
            self._print_schedule_summary(
                train_matrix, val_matrix, train_hit, target_accuracy, scheduler, schedule, cfg,
                total_s, selection=selection,
            )
        return self

    def _execute_schedule_stage(
        self, stage, train_matrix, val_matrix, img_train, img_val, cfg, n_classes, scheduler
    ):
        """Run one ladder rung on the given train/val splits.

        Returns ``(validation_accuracy, fit_s, artifact)``; ``artifact``
        carries the fitted components for the winner-install step.
        """
        t0 = time.perf_counter()
        if stage == "ridge":
            proj, clf = self._fit_analytic(
                train_matrix.features, train_matrix.labels, cfg, whitening="none"
            )
            acc = self._val_accuracy(proj, clf, val_matrix.features, val_matrix.labels)
            return acc, time.perf_counter() - t0, {"kind": "analytic"}
        if stage == "fk":
            dim = cfg._resolved_projection_dim(self.feature_dim_, n_classes)
            proj, clf = self._fit_analytic(
                train_matrix.features,
                train_matrix.labels,
                cfg,
                whitening=cfg.adaptation,
                projection_dim=dim,
            )
            acc = self._val_accuracy(proj, clf, val_matrix.features, val_matrix.labels)
            return acc, time.perf_counter() - t0, {"kind": "analytic"}
        if stage == "refine_last_layer":
            # Limited gradient refinement (V3 Stage 9 protocol: Adam, lr=1e-3,
            # wd=1e-4, 3 epochs, head-only), budget-aware: training stops
            # after the current epoch once the remaining ladder budget is
            # spent, keeping the best-on-validation checkpoint.
            if img_val is None:
                # No validation set available — cannot run gradient refinement.
                return 0.0, time.perf_counter() - t0, {"kind": "refine", "skipped": "no_validation_set"}
            finetuned, _unfrozen, n_trainable = build_finetuned_model(
                self.backbone_, self.feature_dim_, n_classes, "last_layer"
            )
            class_pos = {str(c): i for i, c in enumerate(train_matrix.class_names)}

            def _class_index(names):
                return np.asarray([class_pos[str(c)] for c in names], dtype=np.int64)

            train_loader = DataLoader(
                img_train, batch_size=cfg.batch_size, shuffle=True,
                num_workers=cfg.num_workers, drop_last=False,
            )
            val_loader = DataLoader(
                img_val, batch_size=cfg.batch_size, shuffle=False,
                num_workers=cfg.num_workers,
            )
            out = train_finetuned(
                finetuned,
                train_loader,
                val_loader,
                _class_index,
                lr=1e-3,
                weight_decay=1e-4,
                epochs=3,
                max_time_s=scheduler.remaining_time(),
                device=self._device(cfg.device),
                seed=cfg.seed,
                progress=False,
            )
            acc = out["best_val_acc"]
            artifact = {"kind": "refine", "model": finetuned, "out": out, "n_trainable": n_trainable}
            return acc, time.perf_counter() - t0, artifact
        raise ValueError(f"Unknown schedule stage {stage!r}.")

    def _install_analytic_state(
        self, train_matrix, val_matrix, cfg, whitening, selection_accuracy
    ) -> tuple:
        """V3 41.2: refit the analytic pipeline on train + validation and
        install state. ``selection_accuracy`` is kept as the reported
        validation accuracy (the pre-refit selection score); the refit's own
        validation score is returned for transparency and is never used for
        selection. Returns ``(refit_s, refit_val_acc)``."""
        n_classes = len(train_matrix.class_names)
        dim = cfg._resolved_projection_dim(self.feature_dim_, n_classes)
        all_features = np.concatenate([train_matrix.features, val_matrix.features], axis=0)
        all_labels = np.concatenate([train_matrix.labels, val_matrix.labels], axis=0)
        t_refit = time.perf_counter()
        proj, clf = self._fit_analytic(
            all_features, all_labels, cfg, whitening=whitening, projection_dim=dim
        )
        refit_s = round(time.perf_counter() - t_refit, 4)
        refit_val_acc = self._val_accuracy(
            proj, clf, val_matrix.features, val_matrix.labels
        )
        self.projection_ = proj
        self.classifier_ = clf
        self.classes_ = clf.classes_
        self.class_to_idx_ = {name: i for i, name in enumerate(self.classes_)}
        self._stats = SufficientStatistics.from_features(all_features, all_labels)
        self.sample_counts_ = dict(self._stats.class_counts)
        self.validation_accuracy_ = selection_accuracy
        return refit_s, refit_val_acc

    def _install_analytic_winner(self, winner, train_matrix, val_matrix, cfg, schedule) -> None:
        """Install the escalation scheduler's analytic winner (v0.6)."""
        whitening = cfg.adaptation if winner == "fk" else "none"
        refit_s, refit_val_acc = self._install_analytic_state(
            train_matrix, val_matrix, cfg, whitening, schedule.best_accuracy
        )
        schedule.refit_s = refit_s
        schedule.refit_val_acc = refit_val_acc

    def _install_selected_winner(self, selection, train_matrix, val_matrix, cfg) -> None:
        """Install the auto-selected backbone's analytic fit (v0.7)."""
        refit_s, refit_val_acc = self._install_analytic_state(
            train_matrix, val_matrix, cfg, cfg.adaptation, selection.selected_accuracy
        )
        selection.refit_s = refit_s
        selection.refit_val_acc = refit_val_acc

    def _install_refine_winner(self, artifact, cfg, train_matrix, img_train, img_val) -> dict:
        """Install the budget-aware fine-tuned model (same state transition
        as :meth:`fine_tune`). Returns the metadata record."""
        finetuned = artifact["model"]
        out = artifact["out"]
        self.finetuned_model_ = finetuned
        self.projection_ = None
        self.classifier_ = None
        self._stats = None
        self.sample_counts_ = None
        self.validation_accuracy_ = None
        self.classes_ = np.asarray(train_matrix.class_names)
        self.class_to_idx_ = {name: i for i, name in enumerate(self.classes_)}
        return {
            "scope": "last_layer",
            "epochs": 3,
            "epochs_run": int(out["epochs_run"]),
            "budget_hit": bool(out["budget_hit"]),
            "optimizer": "Adam",
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "n_steps": int(out["n_steps"]),
            "n_trainable": int(artifact["n_trainable"]),
            "n_train": int(len(img_train)),
            "n_val": int(len(img_val)),
            "best_val_acc": float(out["best_val_acc"]),
            "timings": {
                "training_s": out["training_s"],
                "validation_s": out["validation_s"],
            },
        }

    def _print_schedule_summary(
        self, train_matrix, val_matrix, train_hit, target_accuracy, scheduler, schedule, cfg,
        total_s, selection=None,
    ) -> None:
        print("Vyntri")
        print(f"Dataset: {self.metadata_['dataset']}")
        print(f"Classes: {len(self.classes_)}")
        print(f"Images (train/val): {train_matrix.n_samples} / {val_matrix.n_samples}")
        if selection is not None:
            print(f"Backbone: auto -> {selection.selected} (selected)")
        else:
            print(f"Backbone: {self.backbone_name_}")
        print(f"Features: {self.feature_dim_}")
        print(f"Feature cache: {'HIT' if train_hit else 'MISS'}")
        if selection is not None:
            print(
                "Selection (LogME): "
                + ", ".join(f"{n}={selection.scores[n]:.3f}" for n in selection.ranked)
            )
        print(f"Target accuracy: {target_accuracy}")
        print(f"Ladder: {' -> '.join(scheduler.ladder)}")
        best = (
            f"{schedule.best_accuracy:.1%}" if schedule.best_accuracy >= 0 else "n/a"
        )
        print(
            f"Best stage: {schedule.best_name} (validation {best})"
            + (" | TARGET REACHED" if schedule.target_reached else " | target not reached")
        )
        for s in schedule.stages:
            if s.skipped:
                print(f"  - {s.name}: skipped ({s.skipped})")
            else:
                print(f"  - {s.name}: validation {s.accuracy:.1%} in {s.fit_s:.2f}s")
        if self.finetuned_model_ is not None:
            print("Classifier: fine-tuned head (last_layer)")
        else:
            print(f"Classifier: Analytic Ridge (lambda={cfg.regularization})")
        print(f"Total time: {total_s:.1f} s")

    def _fit_analytic(self, features, labels, cfg, *, whitening, projection_dim=None, regularization=None):
        """Fit projection + analytic ridge on ``features`` (shared by the
        plain and scheduled fit paths). Returns ``(projection, classifier)``."""
        n_classes = len(np.unique(labels))
        dim = (
            projection_dim
            if projection_dim is not None
            else cfg._resolved_projection_dim(int(features.shape[1]), n_classes)
        )
        proj = make_projection(
            whitening=whitening,
            projection_dim=dim,
            floor_ratio=cfg.floor_ratio,
            eigenvalue_floor=cfg.eigenvalue_floor,
            shrinkage=cfg.shrinkage,
            shrinkage_alpha=cfg.shrinkage_alpha,
        )
        if proj is not None:
            proj.fit(features, labels)
        X = proj.transform(features) if proj is not None else np.asarray(features)
        clf = AnalyticRidge(
            lambda_reg=regularization if regularization is not None else cfg.regularization
        )
        clf.fit(X, labels)
        return proj, clf

    def _val_accuracy(self, proj, clf, features, labels) -> float:
        X = proj.transform(features) if proj is not None else np.asarray(features)
        return float(np.mean(clf.predict(X) == labels))

    # ------------------------------------------------------------------
    # Evaluation (observational only)
    # ------------------------------------------------------------------
    def evaluate(self, test_dataset: Union[str, Path, FolderDataset]) -> EvaluationResult:
        """Evaluate on a test dataset. Never changes model state (§21, §69).

        Parameters
        ----------
        test_dataset : str, Path, or FolderDataset
            Path to a dataset layout, or a pre-loaded FolderDataset to
            evaluate directly.
        """
        _require_fitted(self)
        t0 = time.perf_counter()
        # Post-fit operations use the config the model was *fitted* with, never
        # the mutable current config: mutating model.config after fit affects
        # only the next fit, not this model's interpretation (Master spec §18).
        cfg = self._fitted_config()

        # Resolve test dataset.
        if isinstance(test_dataset, FolderDataset):
            test_ds = test_dataset
        else:
            # Accept either an explicit test folder or a plain folder-per-class set.
            layout = detect_layout(str(test_dataset))
            if layout.kind == "explicit" and layout.test is None:
                raise EvaluationError(
                    f"Explicit dataset at {test_dataset} has no test/ directory. "
                    "Provide a test/ folder or evaluate against a single class-folder layout."
                )
            test_ds = layout.test if layout.kind == "explicit" else layout.train
        unknown = sorted(set(test_ds.class_names) - set(self.classes_.tolist()))
        if unknown:
            raise EvaluationError(
                f"Test data contains classes the model does not know: {unknown}. "
                "Final test sets must match the fitted classes."
            )

        if self.finetuned_model_ is not None:
            # Gradient fine-tuning path: images run end-to-end through the
            # fine-tuned backbone + head (no analytic projection).
            pred, proba = self._finetuned_score(test_ds, cfg)
            true = test_ds.labels
        else:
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
            true = matrix.labels
            features = self._project(matrix.features)
            pred = self.classifier_.predict(features)
            proba = self.classifier_.predict_proba(features)
        confidences = proba.max(axis=1)

        metrics = evaluate_classification(true, pred, list(self.classes_))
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
            try:
                with Image.open(path) as im:
                    img = im.convert("RGB")
            except (OSError, SyntaxError) as exc:
                raise DatasetError(
                    f"Cannot read image: {path}. File may be corrupt or not an image."
                ) from exc
        else:
            path = "<PIL image>"
            img = image.convert("RGB")

        label, confidence = self._predict_image(img)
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
        cfg = self._fitted_config()
        device = self._device(cfg.device)
        transform = get_transform(cfg.input_size)
        batch_size = cfg.batch_size

        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start : start + batch_size]
            tensors: List[torch.Tensor] = []
            for p in batch_paths:
                with Image.open(p) as im:
                    tensors.append(transform(im.convert("RGB")))
            batch = torch.stack(tensors).to(device)

            if self.finetuned_model_ is not None:
                self.finetuned_model_.eval()
                with torch.no_grad():
                    logits = self.finetuned_model_(batch)
                proba = torch.softmax(logits, dim=1).cpu().numpy()
                for i in range(len(batch_paths)):
                    idx = int(np.argmax(proba[i]))
                    labels.append(str(self.classes_[idx]))
                    confidences.append(float(proba[i, idx]))
            else:
                with torch.no_grad():
                    feats = self.backbone_(batch).cpu().numpy().astype(cfg.dtype)
                proj = self._project(feats)
                logits = self.classifier_.decision_function(proj)
                proba = np.exp(logits - logits.max(axis=1, keepdims=True))
                proba = proba / proba.sum(axis=1, keepdims=True)
                for i in range(len(batch_paths)):
                    idx = int(np.argmax(proba[i]))
                    labels.append(str(self.classes_[idx]))
                    confidences.append(float(proba[i, idx]))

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
        # Use fitted config when available (authoritative), fall back to
        # current config for unfitted models.
        cfg = self._fitted_config() if self.state in _FITTED_STATES else self.config
        lines = ["Vyntri", f"State: {self.state}"]
        if self.metadata_.get("selection"):
            lines.append(f"Backbone: auto -> {self.backbone_name_} (selected)")
        else:
            lines.append(f"Backbone: {cfg.backbone}")
        lines.append(f"Adaptation: {cfg.adaptation}")
        lines.append(f"Shrinkage: {cfg.shrinkage} (alpha={cfg.shrinkage_alpha})")
        lines.append(f"Regularization: {cfg.regularization}")
        lines.append(f"Seed: {cfg.seed}")
        if self.state in _FITTED_STATES:
            lines.append(f"Classes: {len(self.classes_)} ({', '.join(map(str, self.classes_))})")
            lines.append(f"Feature dimension: {self.feature_dim_}")
            if self.finetuned_model_ is not None:
                ft = self.metadata_.get("finetune", {})
                lines.append(
                    f"Fine-tuning: scope={ft.get('scope')}, "
                    f"best validation accuracy={ft.get('best_val_acc')}"
                )
            else:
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
            schedule = self.metadata_.get("schedule")
            if schedule:
                target = schedule.get("target_accuracy")
                lines.append(
                    f"Scheduled fit: target={target}, best stage="
                    f"{schedule.get('best_name')} ({schedule.get('best_accuracy'):.1%}), "
                    f"target reached={schedule.get('target_reached')}"
                )
            selection = self.metadata_.get("selection")
            if selection:
                scores = ", ".join(
                    f"{n}={selection['scores'][n]:.3f}" for n in selection["ranked"]
                )
                lines.append(
                    f"Backbone selection: {selection['selected']} "
                    f"(LogME: {scores})"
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
            "config": self._fitted_config().to_dict(),
            "classes_": list(self.classes_),
            "class_to_idx_": self.class_to_idx_,
            "feature_dim_": self.feature_dim_,
            "backbone_name_": self.backbone_name_,
            "projection": None if self.projection_ is None else self.projection_.state_dict(),
            "classifier": None if self.classifier_ is None else self.classifier_.state_dict(),
            "validation_accuracy_": self.validation_accuracy_,
            "metadata": self.metadata_,
            "sample_counts_": self.sample_counts_ or {},
            "sufficient_statistics": (
                None if self._stats is None else self._stats.to_dict()
            ),
            "history_": self.history_,
        }
        if self.finetuned_model_ is not None:
            # Fine-tuned weights (backbone + head) round-trip as numpy arrays
            # through the same no-pickle artifact format.
            state["finetuned"] = {
                "scope": self.metadata_.get("finetune", {}).get("scope", "last_layer"),
                "state_dict": {
                    k: v.detach().cpu().numpy()
                    for k, v in self.finetuned_model_.state_dict().items()
                },
            }
        self.metadata_["_pre_save_state"] = self._state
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
        model.metadata_ = dict(artifact.get("metadata", {}))
        # Restore the pre-save state so loaded.state reflects what the
        # model was before saving (fitted/updated/fine_tuned), not always "loaded".
        pre_save = model.metadata_.pop("_pre_save_state", None)
        model._state = pre_save if pre_save else "loaded"

        model.classes_ = np.asarray(artifact["classes_"])
        model.class_to_idx_ = artifact.get("class_to_idx_")
        model.feature_dim_ = int(artifact["feature_dim_"])
        model.backbone_name_ = artifact.get("backbone_name_", config.backbone)

        # The saved artifact carries the user's requested config; for
        # ``backbone="auto"`` (v0.7) the *resolved* winner lives in the fitted
        # metadata config, and the model must be reconstructed from that.
        resolved = model.metadata_.get("config") or config.to_dict()
        backbone_name = resolved.get("backbone") or config.backbone
        backbone, feature_dim = get_backbone(backbone_name)
        model.backbone_ = backbone
        model.feature_dim_ = int(feature_dim)

        proj_state = artifact.get("projection")
        if proj_state is not None:
            # Reconstruct the projection from the *fitted resolved* config so
            # SLCE (v0.8) round-trips as SLCE and FK as FK.
            whitening = resolved.get("adaptation", resolved.get("whitening", config.adaptation))
            model.projection_ = make_projection(
                whitening=whitening,
                projection_dim=int(proj_state.get("projection_dim", config.projection_dim or 1)),
                floor_ratio=config.floor_ratio,
                eigenvalue_floor=config.eigenvalue_floor,
                shrinkage=config.shrinkage,
                shrinkage_alpha=config.shrinkage_alpha,
            )
            model.projection_.load_state_dict(proj_state)
        else:
            model.projection_ = None

        classifier_state = artifact.get("classifier")
        model.classifier_ = (
            AnalyticRidge().load_state_dict(classifier_state)
            if classifier_state is not None
            else None
        )
        model.validation_accuracy_ = artifact.get("validation_accuracy_")
        stats = artifact.get("sufficient_statistics")
        model._stats = SufficientStatistics.from_dict(stats) if stats is not None else None
        model.sample_counts_ = artifact.get("sample_counts_")
        model.history_ = artifact.get("history_", {})

        finetuned = artifact.get("finetuned")
        if finetuned is not None:
            head = torch.nn.Linear(model.feature_dim_, len(model.classes_))
            model.finetuned_model_ = FineTunedModel(model.backbone_, head)
            state_dict = {
                k: torch.from_numpy(v) for k, v in finetuned["state_dict"].items()
            }
            model.finetuned_model_.load_state_dict(state_dict)
            if "finetune" not in model.metadata_:
                model.metadata_["finetune"] = {"scope": finetuned.get("scope", "last_layer")}

        # --- Validate artifact internal consistency ----------------------
        if model.projection_ is not None and model.projection_.W is not None:
            if model.projection_.W.shape[0] != model.feature_dim_:
                raise SerializationError(
                    f"Artifact projection input dim {model.projection_.W.shape[0]} "
                    f"does not match backbone feature_dim {model.feature_dim_}."
                )
        if model.classifier_ is not None and model.classifier_.W is not None:
            proj_dim = (
                model.projection_.W.shape[1]
                if model.projection_ is not None and model.projection_.W is not None
                else model.feature_dim_
            )
            if model.classifier_.W.shape[0] != proj_dim:
                raise SerializationError(
                    f"Artifact classifier input dim {model.classifier_.W.shape[0]} "
                    f"does not match projected dim {proj_dim}."
                )
            if model.classifier_.W.shape[1] != len(model.classes_):
                raise SerializationError(
                    f"Artifact classifier output dim {model.classifier_.W.shape[1]} "
                    f"does not match n_classes {len(model.classes_)}."
                )
        if model.classifier_ is not None and model.classifier_.classes_ is not None:
            if len(model.classifier_.classes_) != len(model.classes_):
                raise SerializationError(
                    f"Artifact classifier has {len(model.classifier_.classes_)} classes "
                    f"but model has {len(model.classes_)}."
                )

        # Restore selection_result_ from metadata if present.
        sel_meta = model.metadata_.get("selection")
        if sel_meta is not None:
            model.selection_result_ = SelectionResult(
                candidates=sel_meta.get("candidates", []),
                metric=sel_meta.get("metric", "logme"),
                scores=sel_meta.get("scores", {}),
                ranked=sel_meta.get("ranked", []),
                top_k=sel_meta.get("top_k", 2),
                validated=sel_meta.get("validated", []),
                validation_accuracies=sel_meta.get("validation_accuracies", {}),
                selected=sel_meta.get("selected", ""),
                selected_accuracy=sel_meta.get("selected_accuracy", 0.0),
                seed=sel_meta.get("seed", 42),
            )

        return model

    def clear_cache(self) -> int:
        """Delete all cached features for this model's cache directory.

        Uses the fitted configuration's cache_dir when the model is fitted,
        so changing ``model.config.cache_dir`` after fitting does not
        accidentally clear a different directory.
        """
        cfg = self._fitted_config() if self.state in _FITTED_STATES else self.config
        return FeatureCache(cfg.cache_dir).clear()

    # ------------------------------------------------------------------
    # Continual learning (v0.2, Master spec §25-27, §49)
    # ------------------------------------------------------------------
    def update(self, dataset: Union[str, Path, FolderDataset]) -> UpdateResult:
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
        if self.finetuned_model_ is not None:
            raise FineTuneError(
                "model.update() requires the analytic model, but this model was "
                "gradient fine-tuned (model.fine_tune). The sufficient statistics "
                "describe the original frozen features. Re-fit (model.fit) to "
                "restore the analytic path before continuing analytic updates."
            )
        if self._stats is None:
            raise ConfigurationError(
                "This model has no sufficient statistics and cannot be updated. "
                "Re-fit it with this version of Vyntri (model.fit) and try again."
            )
        t_total = time.perf_counter()
        cfg = self._fitted_config()
        # v0.8 advanced methods that need data beyond the sufficient
        # statistics cannot support statistics-only continual updates
        # (Master spec §26, §86): fail clearly instead of silently degrading.
        if cfg.adaptation == "slce":
            raise ConfigurationError(
                "model.update() requires the FK projection, but this model was "
                "fitted with adaptation='slce' (v0.8, advanced). SLCE is not "
                "supported by the statistics-only analytic update path. Re-fit "
                "(model.fit) or use adaptation='fk' for continual learning."
            )
        if cfg.shrinkage == "ledoit_wolf":
            raise ConfigurationError(
                "model.update() requires statistics-only shrinkage, but this "
                "model used shrinkage='ledoit_wolf' (v0.8): the Ledoit-Wolf "
                "estimator needs raw features, which the sufficient statistics "
                "do not carry. Re-fit (model.fit) or use shrinkage='diagonal' "
                "for continual updates."
            )

        ds, _val_ds, _label = self._resolve_dataset_input(dataset)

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

        # --- Snapshot for transactional rollback ---------------------------
        _prev_stats = self._stats.copy()
        _prev_projection = self.projection_
        _prev_classifier = self.classifier_
        _prev_classes = self.classes_
        _prev_class_to_idx = dict(self.class_to_idx_)
        _prev_sample_counts = dict(self.sample_counts_)
        _prev_validation_accuracy = self.validation_accuracy_

        try:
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
        except Exception:
            # Transactional rollback: restore pre-update state.
            self._stats = _prev_stats
            self.projection_ = _prev_projection
            self.classifier_ = _prev_classifier
            self.classes_ = _prev_classes
            self.class_to_idx_ = _prev_class_to_idx
            self.sample_counts_ = _prev_sample_counts
            self.validation_accuracy_ = _prev_validation_accuracy
            raise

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

    def fine_tune(
        self,
        dataset: Union[str, Path, FolderDataset, SplitResult],
        *,
        scope: str = "last_layer",
        epochs: int = 3,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: Optional[int] = None,
        seed: Optional[int] = None,
        progress: bool = True,
    ) -> FineTuneResult:
        """Gradient fine-tuning (v0.5, Master spec §28, §52).

        Trains a linear head (and optionally part or all of the backbone) on
        the fitted classes, validating on a held-out split every epoch and
        restoring the best-on-validation checkpoint. This is a separate path
        from the analytic adaptation: once applied, the analytic projection /
        classifier state is replaced by the fine-tuned model, and analytic
        :meth:`update` is no longer available until :meth:`fit` is called
        again (which also restores the pretrained backbone weights).

        Scopes (architecture-aware, V3 Stage 9 grouping):

        - ``last_layer`` -- new linear head only, backbone frozen.
        - ``last_block`` -- head + the backbone's last feature block
          (ResNet ``layer4`` / MobileNet's final block).
        - ``full`` -- head + the entire backbone.

        Defaults follow the V3 Stage 9 protocol (Adam, lr=1e-3, wd=1e-4,
        3 epochs, batch 32). The final test set is never used here.
        """
        from .finetuning.scope import VALID_SCOPES

        _require_fitted(self)
        if scope not in VALID_SCOPES:
            raise FineTuneError(
                f"Invalid fine-tuning scope {scope!r}. Valid scopes: {VALID_SCOPES}."
            )
        if epochs < 1:
            raise FineTuneError(f"epochs must be >= 1, got {epochs}.")
        if lr <= 0.0 or weight_decay < 0.0:
            raise FineTuneError(f"lr must be > 0 and weight_decay >= 0, got lr={lr}, weight_decay={weight_decay}.")

        t_total = time.perf_counter()
        cfg = self._fitted_config()

        # --- Resolve train/validation splits (never the test set) --------
        if isinstance(dataset, SplitResult):
            train_ds = dataset.train
            val_ds = dataset.val
            full = dataset.train
            if val_ds is None:
                raise DatasetError(
                    "fine_tune() requires a validation split for checkpoint selection. "
                    "Use split() with val > 0, or provide a dataset with val/."
                )
        elif isinstance(dataset, FolderDataset):
            full = dataset
            if cfg.val_fraction > 0.0:
                train_idx, val_idx = stratified_split(
                    full.sample_ids, full.labels,
                    fractions=(1.0 - cfg.val_fraction, cfg.val_fraction),
                    seed=cfg.seed,
                )
                _validate_split_sizes(train_idx, val_idx, context="fine_tune")
                train_ds = Subset(full, train_idx)
                val_ds = Subset(full, val_idx)
            else:
                raise DatasetError(
                    "fine_tune() requires a validation split for checkpoint selection. "
                    "Use split() with val > 0, or provide a dataset with val/."
                )
        else:
            layout = detect_layout(str(Path(dataset).resolve()))
            if layout.kind == "explicit":
                train_ds, val_ds = layout.train, layout.val
                full = layout.train
                if val_ds is None:
                    raise DatasetError(
                        f"Explicit split in {dataset} has no val/ folder. Provide val/ or use "
                        "a single folder-per-class layout and let Vyntri split it."
                    )
            elif cfg.val_fraction > 0.0:
                warnings.warn(
                    "Passing a folder-per-class path to fine_tune() implicitly creates a "
                    "train/validation split. This behavior is deprecated. Use split() instead.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                full = layout.train
                train_idx, val_idx = stratified_split(
                    full.sample_ids, full.labels,
                    fractions=(1.0 - cfg.val_fraction, cfg.val_fraction),
                    seed=cfg.seed,
                )
                _validate_split_sizes(train_idx, val_idx, context="fine_tune")
                train_ds = Subset(full, train_idx)
                val_ds = Subset(full, val_idx)
            else:
                raise DatasetError(
                    "fine_tune() requires a validation split for checkpoint selection. "
                    "Use split() with val > 0, or provide a dataset with val/."
                )

        unknown = sorted(set(full.class_names) - set(self.classes_.tolist()))
        if unknown:
            raise FineTuneError(
                f"Fine-tuning data contains classes the model does not know: {unknown}. "
                "Fine-tuning reuses the fitted class mapping; add new classes via "
                "model.update() (analytic) or re-fit first."
            )
        if full.transform is None:
            full.transform = get_transform(cfg.input_size)
        # Ensure val_ds FolderDataset also has the transform set (SplitResult path).
        if isinstance(val_ds, FolderDataset) and val_ds.transform is None:
            val_ds.transform = get_transform(cfg.input_size)

        # --- Build the fine-tuned model and run the gradient loop --------
        class_pos = {str(c): i for i, c in enumerate(self.classes_)}
        def _class_index(names):
            return np.asarray([class_pos[str(c)] for c in names], dtype=np.int64)

        finetuned, _unfrozen, n_trainable = build_finetuned_model(
            self.backbone_, self.feature_dim_, len(self.classes_), scope
        )
        bsz = batch_size if batch_size is not None else cfg.batch_size
        nw = cfg.num_workers
        train_loader = DataLoader(
            train_ds, batch_size=bsz, shuffle=True, num_workers=nw, drop_last=False,
        )
        val_loader = DataLoader(
            val_ds, batch_size=bsz, shuffle=False, num_workers=nw,
        )
        out = train_finetuned(
            finetuned,
            train_loader,
            val_loader,
            _class_index,
            lr=lr,
            weight_decay=weight_decay,
            epochs=epochs,
            device=self._device(cfg.device),
            seed=seed if seed is not None else cfg.seed,
            progress=progress,
        )

        # --- Switch the model to the fine-tuned path ----------------------
        self.finetuned_model_ = finetuned
        self.projection_ = None
        self.classifier_ = None
        self._stats = None
        self.sample_counts_ = None
        self.validation_accuracy_ = None

        total_s = time.perf_counter() - t_total
        record = {
            "scope": scope,
            "epochs": epochs,
            "optimizer": "Adam",
            "lr": lr,
            "weight_decay": weight_decay,
            "n_steps": out["n_steps"],
            "n_trainable": n_trainable,
            "n_train": int(len(train_ds)),
            "n_val": int(len(val_ds)),
            "best_val_acc": float(out["best_val_acc"]),
            "timings": {
                "training_s": out["training_s"],
                "validation_s": out["validation_s"],
                "total_s": round(total_s, 4),
            },
        }
        self.metadata_["finetune"] = record
        self.history_["fine_tune"] = dict(record)
        self._state = "fine_tuned"

        if progress:
            print("Vyntri fine-tune")
            print(f"Scope: {scope}")
            print(f"Epochs: {epochs} | Steps: {record['n_steps']} | Trainable params: {n_trainable:,}")
            print(f"Optimizer: Adam (lr={lr}, weight_decay={weight_decay})")
            print(f"Best validation accuracy: {record['best_val_acc']:.1%}")
            print(f"Total time: {total_s:.1f} s")

        return FineTuneResult(
            scope=scope,
            epochs=epochs,
            gradient_steps=record["n_steps"],
            trainable_parameters=n_trainable,
            optimizer="Adam",
            learning_rate=lr,
            weight_decay=weight_decay,
            best_validation_accuracy=record["best_val_acc"],
            history=out["history"],
            timings=record["timings"],
            n_train=record["n_train"],
            n_val=record["n_val"],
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

    def _predict_image(self, img: Image.Image):
        """Predict one PIL image, routing through the fine-tuned model when
        present and the analytic path otherwise."""
        if self.finetuned_model_ is not None:
            cfg = self._fitted_config()
            transform = get_transform(cfg.input_size)
            tensor = transform(img).unsqueeze(0).to(self._device(cfg.device))
            self.finetuned_model_.eval()
            with torch.no_grad():
                logits = self.finetuned_model_(tensor)
            proba = torch.softmax(logits, dim=1).cpu().numpy()[0]
            idx = int(np.argmax(proba))
            return self.classes_[idx], float(proba[idx])
        return self._predict_features(self._extract_single(img))

    def _finetuned_score(self, dataset: FolderDataset, cfg: Config):
        """Batch logits for ``dataset`` through the fine-tuned model.

        Returns ``(pred_labels, proba)`` aligned with ``dataset.labels``.
        Observational only: no gradient, no state change."""
        if dataset.transform is None:
            dataset.transform = get_transform(cfg.input_size)
        loader = DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            drop_last=False,
        )
        device = self._device(cfg.device)
        self.finetuned_model_.eval()
        preds: List[np.ndarray] = []
        probas: List[np.ndarray] = []
        with torch.no_grad():
            for images, _class_names, _sample_ids in loader:
                logits = self.finetuned_model_(images.to(device))
                proba = torch.softmax(logits, dim=1).cpu().numpy()
                preds.append(self.classes_[proba.argmax(axis=1)])
                probas.append(proba)
        return np.concatenate(preds), np.concatenate(probas, axis=0)

    def _extract_single(self, img: Image.Image) -> np.ndarray:
        cfg = self._fitted_config()
        transform = get_transform(cfg.input_size)
        tensor = transform(img).unsqueeze(0).to(self._device(cfg.device))
        with torch.no_grad():
            feats = self.backbone_(tensor).cpu().numpy()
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

    def _print_fit_summary(self, train_matrix, from_cache: bool, total_s: float, selection=None) -> None:
        cfg = self._fitted_config()
        proj_name = {"fk": "FK", "slce": "SLCE", "none": "none"}.get(cfg.adaptation, cfg.adaptation)
        shrink_name = cfg.shrinkage if cfg.adaptation == "fk" else "n/a"
        print("Vyntri")
        print(f"Dataset: {self.metadata_['dataset']}")
        print(f"Classes: {len(self.classes_)}")
        print(f"Images (train): {train_matrix.n_samples}")
        if selection is not None:
            print(f"Backbone: auto -> {selection.selected} (selected)")
        else:
            print(f"Backbone: {self.backbone_name_}")
        print(f"Features: {self.feature_dim_}")
        print(f"Feature cache: {'HIT' if from_cache else 'MISS'}")
        if selection is not None:
            print(
                "Selection (LogME): "
                + ", ".join(f"{n}={selection.scores[n]:.3f}" for n in selection.ranked)
            )
            print(
                "Validated (top-k): "
                + ", ".join(
                    f"{n}={selection.validation_accuracies[n]:.1%}" for n in selection.validated
                )
            )
        print(f"Projection: {proj_name}")
        print(f"Shrinkage: {shrink_name}")
        print(f"Classifier: Analytic Ridge (lambda={cfg.regularization})")
        if self.validation_accuracy_ is not None:
            print(f"Validation accuracy: {self.validation_accuracy_:.1%}")
        else:
            print("Validation accuracy: N/A (no validation set)")
        print(f"Total time: {total_s:.1f} s")

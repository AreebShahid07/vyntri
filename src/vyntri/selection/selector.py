"""Backbone auto-selection (v0.7, Master spec §12, §54).

``Vyntri(backbone=\"auto\")`` resolves to a concrete backbone at fit time by:

1. **scoring candidates cheaply** -- LogME transferability on the frozen
   features of each candidate (deterministic train split only);
2. **ranking** them by score;
3. **validating the top-k** with the configured analytic pipeline on the
   validation split;
4. **selecting** the best validation performer (ties broken toward the
   cheaper, lower parameter-count backbone -- the CPU classroom priority);
5. **freezing** the selection -- the winner is then fit as a normal model and
   refit on train + validation (V3 41.2); the final test split is never
   inspected during selection (Master spec §4, §12).

Ranking quality is research-validated (V3 Stage 6, five datasets): LogME
picked the oracle backbone in 4/5 datasets with zero regret. The selector
keeps the Master spec §59 interface -- ``score`` / ``rank`` / ``select`` --
and returns a :class:`SelectionResult` in advanced mode.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..adaptation import AnalyticRidge, make_projection
from ..backbones import backbone_info
from ..exceptions import ConfigurationError
from .logme import LogME

VALID_METRICS = ("logme",)


@dataclass
class SelectionResult:
    """Outcome of backbone auto-selection (§23).

    ``selected_accuracy`` is the *selection* accuracy: validation accuracy of
    the top-k winner measured before the final refit. After the model refits
    on train + validation (V3 41.2), ``refit_val_acc`` reports the refit
    model's accuracy on the validation split for transparency -- it is never
    used for selection.
    """

    candidates: List[str]
    metric: str
    scores: Dict[str, float]
    ranked: List[str]
    top_k: int
    validated: List[str]
    validation_accuracies: Dict[str, float]
    selected: str
    selected_accuracy: float
    seed: int = 42
    n_train: int = 0
    n_val: int = 0
    refit_val_acc: Optional[float] = None
    refit_s: float = 0.0
    timings: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "candidates": self.candidates,
            "metric": self.metric,
            "scores": self.scores,
            "ranked": self.ranked,
            "top_k": self.top_k,
            "validated": self.validated,
            "validation_accuracies": self.validation_accuracies,
            "selected": self.selected,
            "selected_accuracy": self.selected_accuracy,
            "seed": self.seed,
            "n_train": self.n_train,
            "n_val": self.n_val,
            "refit_val_acc": self.refit_val_acc,
            "refit_s": round(self.refit_s, 4),
            "timings": {k: round(v, 4) for k, v in self.timings.items()},
        }


class BackboneSelector:
    """Score, rank, and select among candidate backbones (spec §59).

    Pure decision logic: given per-candidate train/validation feature
    matrices, it scores with LogME, ranks, validates the top-k with the
    configured analytic pipeline, and returns a :class:`SelectionResult`.
    The model drives feature extraction (cached) and calls :meth:`select`.
    """

    def __init__(
        self,
        cfg,
        top_k: int = 2,
        metric: str = "logme",
        seed: Optional[int] = None,
    ) -> None:
        self.cfg = cfg
        if metric not in VALID_METRICS:
            raise ConfigurationError(
                f"Invalid selection metric {metric!r}. Valid metrics: {VALID_METRICS}. "
                "Only LogME is research-validated for public use so far (V3 Stage 6)."
            )
        if top_k < 1:
            raise ConfigurationError(f"top_k must be >= 1, got {top_k}.")
        self.metric = metric
        self.top_k = int(top_k)
        self.seed = seed if seed is not None else cfg.seed

    # ------------------------------------------------------------------
    def score(self, features: np.ndarray, labels: np.ndarray) -> float:
        """Cheap transferability score for one candidate's train features."""
        return LogME().score(features, labels)

    def rank(self, scores: Dict[str, float]) -> List[str]:
        """Deterministic ranking: score descending, name ascending on ties."""
        return sorted(scores, key=lambda name: (-scores[name], name))

    # ------------------------------------------------------------------
    def select(self, candidates: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> SelectionResult:
        """Run scoring -> ranking -> top-k validation -> selection.

        ``candidates`` maps a backbone name to
        ``(train_features, train_labels, val_features, val_labels)``.

        Selection is validation-only; the test split is never part of this
        call. Returns a :class:`SelectionResult`; the caller refits the
        winner on train + validation (V3 41.2).
        """
        if not candidates:
            raise ConfigurationError("No candidate backbones to select from.")
        t_total = time.perf_counter()

        t_score0 = time.perf_counter()
        scores: Dict[str, float] = {}
        for name, (train_f, train_l, _val_f, _val_l) in candidates.items():
            scores[name] = self.score(train_f, train_l)
        scoring_s = time.perf_counter() - t_score0

        ranked = self.rank(scores)
        validated = ranked[: self.top_k]

        t_val0 = time.perf_counter()
        validation_accuracies: Dict[str, float] = {}
        for name in validated:
            train_f, train_l, val_f, val_l = candidates[name]
            validation_accuracies[name] = self._validate(train_f, train_l, val_f, val_l)
        validation_s = time.perf_counter() - t_val0

        # Selection: best validation accuracy; ties are broken toward the
        # cheaper (lower parameter-count) backbone, prioritizing the CPU
        # classroom use case (Master spec §11). The LogME score already did
        # its job in ranking which candidates reach top-k.
        def key(name):
            return (
                validation_accuracies[name],
                -backbone_info(name).parameter_count,
                -ranked.index(name),
            )

        selected = max(validated, key=key)

        n_train = int(candidates[selected][0].shape[0])
        n_val = int(candidates[selected][2].shape[0])
        return SelectionResult(
            candidates=sorted(candidates),
            metric=self.metric,
            scores=scores,
            ranked=ranked,
            top_k=self.top_k,
            validated=validated,
            validation_accuracies=validation_accuracies,
            selected=selected,
            selected_accuracy=float(validation_accuracies[selected]),
            seed=self.seed,
            n_train=n_train,
            n_val=n_val,
            timings={
                "scoring_s": scoring_s,
                "validation_s": validation_s,
                "selection_s": time.perf_counter() - t_total,
            },
        )

    # ------------------------------------------------------------------
    def _validate(self, train_f, train_l, val_f, val_l) -> float:
        """Validation accuracy of the configured analytic pipeline."""
        cfg = self.cfg
        n_classes = len(np.unique(train_l))
        dim = cfg._resolved_projection_dim(int(train_f.shape[1]), n_classes)
        proj = make_projection(
            whitening=cfg.adaptation,
            projection_dim=dim,
            floor_ratio=cfg.floor_ratio,
            eigenvalue_floor=cfg.eigenvalue_floor,
            shrinkage=cfg.shrinkage,
            shrinkage_alpha=cfg.shrinkage_alpha,
        )
        if proj is not None:
            proj.fit(train_f, train_l)
        X_train = proj.transform(train_f) if proj is not None else train_f
        clf = AnalyticRidge(lambda_reg=cfg.regularization)
        clf.fit(X_train, train_l)
        X_val = proj.transform(val_f) if proj is not None else val_f
        return float(np.mean(clf.predict(X_val) == val_l))

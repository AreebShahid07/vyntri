"""Resolved configuration for a :class:`~vyntri.model.Vyntri` model.

Every public parameter is validated here (Master spec §17). Defaults carry
their provenance in docstrings and are documented in the README (§73):

- ``backbone="mobilenet_v3_small"`` -- default; v1.5.0 also ships
  ``"resnet18"``, ``"resnet50"``, ``"efficientnet_b0"``, and
  ``"convnext_tiny"`` via the shared registry. ``"auto"`` selects at fit time.
- ``adaptation="fk"`` + ``shrinkage="diagonal"`` -- the configuration that won
  the V3 research matrix (fk+diag best in 14/20 dataset x backbone cells;
  V3 report §2, §3).
- ``regularization=1e-4`` -- the V3 baseline lambda. V3 report §13 notes a
  lambda sweep is not yet part of the research archive; this default is a
  documented baseline, not a claimed optimum.
- ``candidates=None`` -- subset of backbones for ``auto`` selection.

v0.3 additions (Master spec §17, §18, §50):
- :meth:`describe` returns structured parameter documentation.
- :meth:`to_json` / :meth:`from_json` for JSON round-trip.
- :meth:`__repr__` shows non-default values for quick inspection.
- :meth:`cache_relevant_keys` lists the subset of parameters that affect
  the feature cache key.
- Cross-field interaction notes via :meth:`interaction_notes`.

v1.5.0 changes:
- ``val_fraction`` removed; use ``vyntri.data.split()`` for explicit roles.
- ``whitening`` kwarg removed; use ``adaptation``.
- ``candidates`` added for user-controlled auto-selection.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional, Tuple, Union

from .backbones import available_backbones
from .exceptions import ConfigurationError

VALID_ADAPTATION = ("fk", "slce", "none")
VALID_SHRINKAGE = ("diagonal", "ledoit_wolf", "none")
VALID_DEVICES = ("auto", "cpu", "cuda")
VALID_DTYPES = ("float32", "float64")

# Version of the serialized schema. Bump only on breaking format changes.
SCHEMA_VERSION = 1

# --- Parameter metadata for describe() ------------------------------------
# Each entry: (default, valid_values, description, cache_implications)
_PARAM_META: Dict[str, Dict[str, Any]] = {
    "backbone": {
        "type": "str",
        "default": "mobilenet_v3_small",
        "valid_values": "'mobilenet_v3_small', 'resnet18', 'resnet50', 'efficientnet_b0', 'convnext_tiny', or 'auto'",
        "description": "Backbone name from the registry, or 'auto' to select it at "
        "fit time. When 'auto', candidates are scored cheaply (LogME), the top-k are "
        "validated, and the winner is selected validation-only. "
        "Use the 'candidates' parameter to limit which backbones are evaluated. "
        "Feature dims: 576 (MobileNetV3-Small), 512 (ResNet18), 2048 (ResNet50), "
        "1280 (EfficientNet-B0), 768 (ConvNeXt-Tiny).",
        "example": "auto",
        "cache_implications": "Changes backbone identity in cache key; 'auto' "
        "extracts every candidate once (cached), so repeat fits are cheap.",
        "interaction": "Determines feature_dim and parameter count. Larger "
        "backbones are slower to extract on CPU but higher capacity. 'auto' "
        "costs one extraction per candidate on the first run.",
    },
    "adaptation": {
        "type": "str",
        "default": "fk",
        "valid_values": VALID_ADAPTATION,
        "description": "Feature projection: 'fk' (FK/discriminative whitening, default), "
        "'slce' (supervised linear centroid-encoder, v0.8, advanced), or "
        "'none' (raw features).",
        "example": "slce",
        "cache_implications": "None — projection is fitted, not cached.",
        "interaction": "With 'none' or 'slce', shrinkage has no effect. SLCE does "
        "not support the statistics-only continual-update path.",
    },
    "shrinkage": {
        "type": "str",
        "default": "diagonal",
        "valid_values": VALID_SHRINKAGE,
        "description": "Covariance shrinkage target for the FK within-class covariance: "
        "'diagonal' (default), 'ledoit_wolf' (v0.8: data-estimated intensity "
        "toward scaled identity, Ledoit & Wolf 2004), or 'none'.",
        "example": "ledoit_wolf",
        "cache_implications": "None — projection is fitted, not cached.",
        "interaction": "Only applies when adaptation='fk'. With adaptation='none' "
        "or 'slce', ignored. 'ledoit_wolf' needs raw features (not the "
        "statistics-only update path) and ignores shrinkage_alpha.",
    },
    "shrinkage_alpha": {
        "type": "float",
        "default": 0.5,
        "valid_values": "[0.0, 1.0]",
        "description": "Shrinkage intensity: (1 - alpha) * S_W + alpha * T. Ignored "
        "when shrinkage='ledoit_wolf' (the intensity is data-estimated).",
        "example": 0.25,
        "cache_implications": "None — projection is fitted, not cached.",
        "interaction": "Only meaningful when shrinkage in ('diagonal',) and adaptation='fk'.",
    },
    "regularization": {
        "type": "float",
        "default": 1e-4,
        "valid_values": "> 0",
        "description": "Ridge regularization lambda for the analytic classifier.",
        "example": 1e-3,
        "cache_implications": "None — classifier is fitted, not cached.",
        "interaction": "Higher values increase bias, reduce variance. Critical for d ≈ n regimes.",
    },
    "projection_dim": {
        "type": "Optional[int]",
        "default": None,
        "valid_values": ">= 1 or None (auto-resolved at fit time)",
        "description": "Max discriminative directions for FK. None -> min(128, feature_dim, C-1).",
        "example": 32,
        "cache_implications": "None — projection is fitted, not cached.",
        "interaction": "FK can never keep more than C-1 directions. None auto-resolves.",
    },
    "seed": {
        "type": "int",
        "default": 42,
        "valid_values": "any int",
        "description": "Determinism seed for the dataset split (and future random stages).",
        "example": 7,
        "cache_implications": "Affects split but not feature cache (split is post-extraction).",
        "interaction": "Deterministic hash-based split depends on this.",
    },
    "device": {
        "type": "str",
        "default": "auto",
        "valid_values": VALID_DEVICES,
        "description": "'auto' (CUDA when available, else CPU), 'cpu', or 'cuda'.",
        "example": "cpu",
        "cache_implications": "None — features are stored as numpy arrays regardless of device.",
        "interaction": "CPU is a first-class path (classroom use case).",
    },
    "dtype": {
        "type": "str",
        "default": "float32",
        "valid_values": VALID_DTYPES,
        "description": "Feature storage dtype. Cached feature matrices use this dtype; "
        "solves internally promote to float64.",
        "example": "float64",
        "cache_implications": "Changes dtype in cache key — different dtype = separate cache entry.",
        "interaction": "float32 is faster to cache; float64 avoids any rounding. "
        "Internal solves always use float64.",
    },
    "eigenvalue_floor": {
        "type": "Optional[float]",
        "default": None,
        "valid_values": "> 0 or None (uses floor_ratio * lambda_max)",
        "description": "Absolute eigenvalue floor for FK's inverse square root.",
        "example": 1e-8,
        "cache_implications": "None — projection is fitted, not cached.",
        "interaction": "Overrides floor_ratio when set. Always at least eps * lambda_max.",
    },
    "floor_ratio": {
        "type": "float",
        "default": 1e-4,
        "valid_values": "> 0",
        "description": "Relative eigenvalue floor for FK when eigenvalue_floor is unset.",
        "example": 1e-6,
        "cache_implications": "None — projection is fitted, not cached.",
        "interaction": "Ignored when eigenvalue_floor is explicitly set.",
    },
    "cache_dir": {
        "type": "str",
        "default": ".vyntri_cache",
        "valid_values": "any valid path string",
        "description": "Directory for the feature cache.",
        "example": "./my_cache",
        "cache_implications": "Determines where cached features are stored.",
        "interaction": "Separate cache dirs do not share entries.",
    },
    "cache_enabled": {
        "type": "bool",
        "default": True,
        "valid_values": "True / False",
        "description": "Whether extracted features are persisted and reused.",
        "example": False,
        "cache_implications": "When False, extraction always runs from scratch.",
        "interaction": "Disabling is useful for debugging or one-off runs.",
    },
    "batch_size": {
        "type": "int",
        "default": 32,
        "valid_values": ">= 1",
        "description": "Extraction/inference batch size.",
        "example": 64,
        "cache_implications": "None — output is identical regardless of batch size.",
        "interaction": "Larger batches are faster on GPU; CPU benefit varies.",
    },
    "num_workers": {
        "type": "int",
        "default": 0,
        "valid_values": ">= 0",
        "description": "DataLoader workers for extraction (0 = main process; safest default).",
        "example": 2,
        "cache_implications": "None — output is identical regardless of workers.",
        "interaction": "0 is safest for CPU; >0 can speed up on multi-core.",
    },
    "candidates": {
        "type": "Optional[List[str]]",
        "default": None,
        "valid_values": "list of backbone names, or None for all",
        "description": "Subset of backbones to evaluate when backbone='auto'. None = all available.",
        "example": ["resnet18", "efficientnet_b0"],
        "cache_implications": "Only affects which backbones are extracted.",
        "interaction": "Only valid when backbone='auto'. Rejected otherwise.",
    },
    "input_size": {
        "type": "int",
        "default": 224,
        "valid_values": ">= 16",
        "description": "Center-crop size fed to the backbone (ImageNet preprocessing).",
        "example": 224,
        "cache_implications": "Changes transform signature in cache key.",
        "interaction": "Most backbones expect 224; changing may reduce accuracy.",
    },
}

# Parameters that feed into the feature cache key (§10).
_CACHE_RELEVANT = ("dtype", "input_size", "backbone", "cache_dir")



@dataclass
class Config:
    """Validated configuration for a Vyntri model.

    Interaction notes
    -----------------
    - ``shrinkage`` applies to the within-class covariance used by FK
      whitening. With ``adaptation="none"`` it has no effect (documented).
    - ``projection_dim=None`` resolves to ``min(128, feature_dim, C-1)`` at
      fit time; FK can never keep more than ``C-1`` discriminative directions.
    - ``dtype`` is the feature *storage* dtype. Internal solves are always
      promoted to float64 for numerical stability.
    """

    # Layer 3 controls ---------------------------------------------------
    backbone: str = "mobilenet_v3_small"
    """Backbone name from the registry, or ``"auto"`` (v0.7) to select it at
    fit time. v0.4: ``"mobilenet_v3_small"`` (default, 576-d),
    ``"resnet18"`` (512-d), or ``"resnet50"`` (2048-d). "auto" scores all
    candidates cheaply (LogME), validates the top-k with the configured
    analytic pipeline on the validation split, and selects the winner
    (validation-only; the test split is never used)."""

    adaptation: str = "fk"
    """Feature adaptation: ``"fk"`` (FK/discriminative whitening, default),
    ``"slce"`` (supervised linear centroid-encoder, v0.8, advanced), or
    ``"none"`` (raw features). Cache implications: none."""

    shrinkage: str = "diagonal"
    """Covariance shrinkage target for the FK within-class covariance:
    ``"diagonal"`` (default), ``"ledoit_wolf"`` (v0.8, data-estimated
    intensity toward scaled identity, Ledoit & Wolf 2004), or ``"none"``.
    No effect without ``adaptation="fk"``."""

    shrinkage_alpha: float = 0.5
    """Shrinkage intensity in [0, 1]: ``(1 - alpha) * S_W + alpha * T``.
    Ignored when ``shrinkage="ledoit_wolf"`` (data-estimated)."""

    regularization: float = 1e-4
    """Ridge regularization lambda (> 0) for the analytic classifier."""

    projection_dim: Optional[int] = None
    """Max discriminative directions for FK. ``None`` -> resolved at fit time
    to ``min(128, feature_dim, C-1)``."""

    seed: int = 42
    """Determinism seed for the dataset split (and future random stages)."""

    device: str = "auto"
    """``"auto"`` (CUDA when available, else CPU), ``"cpu"``, or ``"cuda"``."""

    # Layer 4 numerics ---------------------------------------------------
    dtype: str = "float32"
    """Feature storage dtype (``"float32"``/``"float64"``). Cached feature
    matrices use this dtype; solves internally promote to float64."""

    eigenvalue_floor: Optional[float] = None
    """Absolute eigenvalue floor for FK's inverse square root. ``None`` ->
    ``floor_ratio * lambda_max``."""

    floor_ratio: float = 1e-4
    """Relative eigenvalue floor for FK when ``eigenvalue_floor`` is unset."""

    # Execution ----------------------------------------------------------
    cache_dir: str = ".vyntri_cache"
    """Directory for the feature cache. Cache implications: keyed on dataset
    fingerprint + backbone + preprocessing + dtype + schema version."""

    cache_enabled: bool = True
    """Whether extracted features are persisted and reused."""

    batch_size: int = 32
    """Extraction/inference batch size."""

    num_workers: int = 0
    """DataLoader workers for extraction (0 = main process; safest default)."""

    candidates: Optional[List[str]] = None
    """Subset of backbone names to evaluate when ``backbone='auto'``.
    ``None`` means all registered backbones. Only valid with ``backbone='auto'``."""

    input_size: int = 224
    """Center-crop size fed to the backbone (ImageNet preprocessing)."""

    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        self.validate()

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        """Show non-default values for quick inspection (§18)."""
        ref = Config()
        changed = {}
        for f in fields(self):
            val = getattr(self, f.name)
            default = getattr(ref, f.name)
            if val != default:
                changed[f.name] = val
        if not changed:
            return "Config(defaults)"
        items = ", ".join(f"{k}={v!r}" for k, v in changed.items())
        return f"Config({items})"

    # ------------------------------------------------------------------
    def validate(self) -> None:
        """Raise :class:`ConfigurationError` on any invalid value."""
        if self.backbone != "auto" and self.backbone not in available_backbones():
            raise ConfigurationError(
                f"Invalid backbone {self.backbone!r}. Available backbones: "
                f"{available_backbones()}, or 'auto' (v0.7) to select at fit time."
            )
        if self.adaptation not in VALID_ADAPTATION:
            raise ConfigurationError(
                f"Invalid adaptation {self.adaptation!r}. Valid values: {VALID_ADAPTATION}. "
                "Use 'fk' (default) or 'none'."
            )
        if self.shrinkage not in VALID_SHRINKAGE:
            raise ConfigurationError(
                f"Invalid shrinkage {self.shrinkage!r}. Valid values: {VALID_SHRINKAGE}. "
                "'diagonal' (default), 'ledoit_wolf', and 'none' are available."
            )
        if not 0.0 <= self.shrinkage_alpha <= 1.0:
            raise ConfigurationError(
                f"shrinkage_alpha must be in [0, 1], got {self.shrinkage_alpha}."
            )
        if self.regularization <= 0.0:
            raise ConfigurationError(
                f"regularization must be > 0, got {self.regularization}."
            )
        if self.projection_dim is not None and self.projection_dim < 1:
            raise ConfigurationError(
                f"projection_dim must be >= 1 or None, got {self.projection_dim}."
            )
        if self.device not in VALID_DEVICES:
            raise ConfigurationError(
                f"Invalid device {self.device!r}. Valid values: {VALID_DEVICES}."
            )
        if self.dtype not in VALID_DTYPES:
            raise ConfigurationError(
                f"Invalid dtype {self.dtype!r}. Valid values: {VALID_DTYPES}."
            )
        if self.eigenvalue_floor is not None and self.eigenvalue_floor <= 0.0:
            raise ConfigurationError(
                f"eigenvalue_floor must be > 0 when set, got {self.eigenvalue_floor}."
            )
        if self.floor_ratio <= 0.0:
            raise ConfigurationError(
                f"floor_ratio must be > 0, got {self.floor_ratio}."
            )
        if self.candidates is not None:
            if self.backbone != "auto":
                raise ConfigurationError(
                    f"candidates is only valid when backbone='auto', got backbone={self.backbone!r}."
                )
            valid = set(available_backbones())
            for c in self.candidates:
                if c not in valid:
                    raise ConfigurationError(
                        f"Invalid candidate backbone {c!r}. Available: {sorted(valid)}."
                    )
            if len(self.candidates) != len(set(self.candidates)):
                raise ConfigurationError(
                    "candidates must not contain duplicates."
                )
        if self.batch_size < 1:
            raise ConfigurationError(f"batch_size must be >= 1, got {self.batch_size}.")
        if self.num_workers < 0:
            raise ConfigurationError(f"num_workers must be >= 0, got {self.num_workers}.")
        if self.input_size < 16:
            raise ConfigurationError(
                f"input_size must be >= 16, got {self.input_size}."
            )

    # ------------------------------------------------------------------
    # Export / import (v0.3, §18, §50)
    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        """Plain-dict view of the configuration (JSON-serializable)."""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        """Build a validated Config from a dict (unknown keys ignored).

        If a serialized config contains the removed ``whitening`` key
        (pre-1.5.0), it is silently migrated to ``adaptation``.
        Raises ``ConfigurationError`` if both ``whitening`` and ``adaptation``
        are present with conflicting values.
        """
        known = {f.name for f in fields(cls)}
        if "whitening" in data and "adaptation" in data:
            raise ConfigurationError(
                "Cannot specify both 'adaptation' and 'whitening' "
                "in serialized config. Use only 'adaptation'."
            )
        migrated = {}
        for k, v in data.items():
            if k == "whitening" and "adaptation" not in data:
                migrated["adaptation"] = v
            elif k == "val_fraction":
                # Removed in 1.5.0 — silently ignored for backward compat.
                continue
            elif k in known:
                migrated[k] = v
        # candidates only applies when backbone='auto'; clear it for concrete backbones.
        if migrated.get("backbone") != "auto":
            migrated.pop("candidates", None)
        return cls(**migrated)

    def to_json(self, indent: int = 2) -> str:
        """Serialize the configuration to a JSON string (§50)."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "Config":
        """Build a validated Config from a JSON string (§50)."""
        return cls.from_dict(json.loads(text))

    def copy(self, **overrides) -> "Config":
        """Return a copy with ``overrides`` applied and validated.

        When ``backbone`` is overridden to a non-``"auto"`` value,
        ``candidates`` is automatically cleared.
        """
        values = self.to_dict()
        values.update(overrides)
        # candidates only applies when backbone='auto'; clear it when
        # backbone is overridden to a concrete name.
        if "backbone" in overrides and overrides["backbone"] != "auto":
            values["candidates"] = None
        return Config.from_dict(values)

    # ------------------------------------------------------------------
    # Parameter documentation (v0.3, §17)
    # ------------------------------------------------------------------
    @staticmethod
    def describe() -> Dict[str, Dict[str, Any]]:
        """Structured parameter documentation for every public field.

        Returns a dict keyed by parameter name, each value containing:
        type, default, valid_values, description, example,
        cache_implications, interaction.
        """
        return {k: dict(v) for k, v in _PARAM_META.items()}

    def describe_param(self, name: str) -> Dict[str, Any]:
        """Return documentation for a single parameter (§17).

        Raises :class:`ConfigurationError` for unknown parameter names.
        """
        if name not in _PARAM_META:
            valid = sorted(_PARAM_META.keys())
            raise ConfigurationError(
                f"Unknown parameter {name!r}. Valid parameters: {valid}."
            )
        info = dict(_PARAM_META[name])
        info["current_value"] = getattr(self, name)
        return info

    def cache_relevant_keys(self) -> Dict[str, Any]:
        """Return the subset of config values that affect the feature cache key.

        These are the parameters that, when changed, produce a different
        cache entry (Master spec §10).
        """
        return {k: getattr(self, k) for k in _CACHE_RELEVANT}

    # ------------------------------------------------------------------
    # Cross-field interaction notes (v0.3, §17)
    # ------------------------------------------------------------------
    def interaction_notes(self) -> List[str]:
        """Human-readable notes about cross-field interactions.

        Returns a list of note strings describing how the current parameter
        values interact (e.g., shrinkage is ignored when whitening='none').
        """
        notes: List[str] = []
        if self.adaptation in ("none", "slce") and self.shrinkage != "none":
            notes.append(
                f"shrinkage={self.shrinkage!r} is ignored because adaptation={self.adaptation!r}. "
                "Shrinkage only applies to the FK within-class covariance."
            )
        if self.shrinkage == "ledoit_wolf":
            notes.append(
                "shrinkage='ledoit_wolf' ignores shrinkage_alpha (the intensity is "
                "data-estimated) and needs raw features: model.update() (the "
                "statistics-only continual path) cannot re-estimate it -- re-fit "
                "or use shrinkage='diagonal'."
            )
        if self.adaptation == "slce":
            notes.append(
                "adaptation='slce' (v0.8, advanced) is not supported by the "
                "statistics-only model.update() path; re-fit to continue analytic "
                "continual learning."
            )
        if self.eigenvalue_floor is not None:
            notes.append(
                f"eigenvalue_floor={self.eigenvalue_floor} overrides floor_ratio "
                f"({self.floor_ratio}). The effective floor is always at least "
                "eps * lambda_max."
            )
        if self.dtype == "float64":
            notes.append(
                "dtype='float64' doubles storage and cache size vs float32. "
                "Internal solves always use float64 regardless."
            )
        if self.projection_dim is None:
            notes.append(
                "projection_dim is auto-resolved at fit time to "
                "min(128, feature_dim, n_classes - 1)."
            )
        if self.cache_enabled and self.cache_dir == ".vyntri_cache":
            notes.append(
                "Using default cache_dir='.vyntri_cache'. Change cache_dir "
                "to isolate caches for different experiments."
            )
        return notes

    # ------------------------------------------------------------------
    # Critical-parameter change detection (v0.3, §18)
    # ------------------------------------------------------------------
    # Parameters that require re-extraction of features when changed.
    _CRITICAL_EXTRACT = frozenset({"backbone", "dtype", "input_size"})
    # Parameters that require re-fitting the projection when changed.
    _CRITICAL_FIT = frozenset({
        "adaptation", "shrinkage", "shrinkage_alpha", "projection_dim",
        "regularization", "eigenvalue_floor", "floor_ratio",
    })

    def diff_from(self, other: "Config") -> Dict[str, Tuple[Any, Any]]:
        """Compare this config to another, returning changed fields.

        Returns ``{param_name: (old_value, new_value)}`` for parameters
        that differ.  Useful for detecting which stage of the pipeline
        is invalidated by a config change.
        """
        changes: Dict[str, Tuple[Any, Any]] = {}
        for f in fields(self):
            a = getattr(self, f.name)
            b = getattr(other, f.name)
            if a != b:
                changes[f.name] = (b, a)
        return changes

    def classify_changes(self, other: "Config") -> Dict[str, List[str]]:
        """Classify changes from ``other`` into pipeline stages.

        Returns ``{"extraction": [...], "fit": [...], "safe": [...]}``.
        """
        changes = self.diff_from(other)
        result: Dict[str, List[str]] = {"extraction": [], "fit": [], "safe": []}
        for name, (old, new) in changes.items():
            if name in self._CRITICAL_EXTRACT:
                result["extraction"].append(name)
            elif name in self._CRITICAL_FIT:
                result["fit"].append(name)
            else:
                result["safe"].append(name)
        return result

    # ------------------------------------------------------------------
    # Fit-time resolution
    # ------------------------------------------------------------------
    def _resolved_projection_dim(self, feature_dim: int, n_classes: int) -> int:
        """Resolve ``projection_dim`` at fit time."""
        if self.projection_dim is not None:
            return int(self.projection_dim)
        return int(max(1, min(128, feature_dim, n_classes - 1)))

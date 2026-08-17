"""Resolved configuration for a :class:`~vyntri.model.Vyntri` model.

Every public parameter is validated here (Master spec §17). Defaults carry
their provenance in docstrings and are documented in the README (§73):

- ``backbone="mobilenet_v3_small"`` -- v0.1 ships one backbone: the
  ordinary-laptop classroom use case (V3 environment: CPU-only).
- ``whitening="fk"`` + ``shrinkage="diagonal"`` -- the configuration that won
  the V3 research matrix (fk+diag best in 14/20 dataset x backbone cells;
  V3 report §2, §3).
- ``regularization=1e-4`` -- the V3 baseline lambda. V3 report §13 notes a
  lambda sweep is not yet part of the research archive; this default is a
  documented baseline, not a claimed optimum.
- ``val_fraction=0.2`` -- deterministic hash-based stratified split; V3 used
  60/20/20 including a research test fold, the public library uses 80/20 for
  fit-time train/validation.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Optional, Union

from .exceptions import ConfigurationError

VALID_WHITENING = ("fk", "none")
VALID_SHRINKAGE = ("diagonal", "none")
VALID_DEVICES = ("auto", "cpu", "cuda")
VALID_DTYPES = ("float32", "float64")

# Version of the serialized schema. Bump only on breaking format changes.
SCHEMA_VERSION = 1


@dataclass
class Config:
    """Validated configuration for a Vyntri model.

    Interaction notes
    -----------------
    - ``shrinkage`` applies to the within-class covariance used by FK
      whitening. With ``whitening="none"`` it has no effect (documented).
    - ``projection_dim=None`` resolves to ``min(128, feature_dim, C-1)`` at
      fit time; FK can never keep more than ``C-1`` discriminative directions.
    - ``dtype`` is the feature *storage* dtype. Internal solves are always
      promoted to float64 for numerical stability.
    """

    # Layer 3 controls ---------------------------------------------------
    backbone: str = "mobilenet_v3_small"
    """Backbone name from the registry. v0.1: ``"mobilenet_v3_small"``."""

    whitening: str = "fk"
    """Feature whitening: ``"fk"`` (discriminative FK whitening) or
    ``"none"`` (raw features). Cache implications: none."""

    shrinkage: str = "diagonal"
    """Covariance shrinkage target for the FK within-class covariance:
    ``"diagonal"`` or ``"none"``. No effect without ``whitening="fk"``."""

    shrinkage_alpha: float = 0.5
    """Shrinkage intensity in [0, 1]: ``(1 - alpha) * S_W + alpha * T``."""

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

    val_fraction: float = 0.2
    """Fraction of a single-folder dataset held out for validation at fit."""

    input_size: int = 224
    """Center-crop size fed to the backbone (ImageNet preprocessing)."""

    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        self.validate()

    # ------------------------------------------------------------------
    def validate(self) -> None:
        """Raise :class:`ConfigurationError` on any invalid value."""
        if self.whitening not in VALID_WHITENING:
            raise ConfigurationError(
                f"Invalid whitening {self.whitening!r}. Valid values: {VALID_WHITENING}. "
                "Use 'fk' (default) or 'none'."
            )
        if self.shrinkage not in VALID_SHRINKAGE:
            raise ConfigurationError(
                f"Invalid shrinkage {self.shrinkage!r}. Valid values: {VALID_SHRINKAGE}. "
                "v0.1 ships 'diagonal' (default) and 'none'."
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
        if not 0.0 < self.val_fraction < 1.0:
            raise ConfigurationError(
                f"val_fraction must be in (0, 1), got {self.val_fraction}."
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
    def to_dict(self) -> dict:
        """Plain-dict view of the configuration (JSON-serializable)."""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        """Build a validated Config from a dict (unknown keys ignored)."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def copy(self, **overrides) -> "Config":
        """Return a copy with ``overrides`` applied and validated."""
        values = self.to_dict()
        values.update(overrides)
        return Config.from_dict(values)

    # ------------------------------------------------------------------
    def _resolved_projection_dim(self, feature_dim: int, n_classes: int) -> int:
        """Resolve ``projection_dim`` at fit time."""
        if self.projection_dim is not None:
            return int(self.projection_dim)
        return int(max(1, min(128, feature_dim, n_classes - 1)))

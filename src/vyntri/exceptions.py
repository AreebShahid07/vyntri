"""Vyntri exception taxonomy.

Every public error inherits from :class:`VyntriError`. Each message should
explain *what* failed, *why* it likely failed, and *what the user can change*
(Master spec §41). Never hide a numerical failure by silently returning an
arbitrary model.
"""

from __future__ import annotations


class VyntriError(Exception):
    """Base class for all Vyntri errors."""


class DatasetError(VyntriError):
    """Invalid or unreadable dataset."""


class SplitError(VyntriError):
    """A train/validation/test split could not be produced or is invalid."""


class BackboneError(VyntriError):
    """Unknown backbone, failed weight load, or invalid backbone use."""


class FeatureExtractionError(VyntriError):
    """Feature extraction failed."""


class CacheError(VyntriError):
    """Feature cache is corrupt or could not be read/written."""


class ProjectionError(VyntriError):
    """A projection could not be fitted or applied."""


class NumericalError(VyntriError):
    """A computation produced non-finite or numerically unsafe results."""


class AdaptationError(VyntriError):
    """The analytic classifier could not be fitted or applied."""


class EvaluationError(VyntriError):
    """Evaluation is impossible for the given data (e.g. unknown classes)."""


class SerializationError(VyntriError):
    """A model could not be saved or loaded."""


class FineTuneError(VyntriError):
    """Gradient fine-tuning failed or is impossible for the given state."""


class ConfigurationError(VyntriError):
    """An invalid configuration value or an illegal state transition."""

"""Analytic adaptation components (v0.1): FK projection, shrinkage, ridge."""

from .projection import FKProjection, make_projection
from .ridge import AnalyticRidge
from .shrinkage import ShrinkageResult, shrink_within_class

__all__ = [
    "FKProjection",
    "make_projection",
    "AnalyticRidge",
    "ShrinkageResult",
    "shrink_within_class",
]

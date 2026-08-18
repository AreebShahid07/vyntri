"""Analytic adaptation components: FK/SLCE projections, shrinkage, ridge."""

from .projection import FKProjection, SLCEProjection, make_projection
from .ridge import AnalyticRidge
from .shrinkage import (
    ShrinkageResult,
    ledoit_wolf_covariance,
    ledoit_wolf_shrinkage,
    shrink_within_class,
)

__all__ = [
    "FKProjection",
    "SLCEProjection",
    "make_projection",
    "AnalyticRidge",
    "ShrinkageResult",
    "ledoit_wolf_covariance",
    "ledoit_wolf_shrinkage",
    "shrink_within_class",
]

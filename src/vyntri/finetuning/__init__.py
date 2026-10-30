"""Gradient fine-tuning.

Kept strictly separate from the analytic adaptation path: fine-tuning
trains a gradient head (+ optional backbone blocks) and replaces the
analytic classifier/projection state when applied.
"""

from .scope import FineTunedModel, build_finetuned_model, freeze_backbone
from .trainer import train_finetuned

__all__ = ["FineTunedModel", "build_finetuned_model", "freeze_backbone", "train_finetuned"]

"""Fine-tuning scopes (v0.5, Master spec §28, §52).

Gradient fine-tuning is standard practice, not a Vyntri invention. The
block-level scope grouping follows the V3 research ``GradientRefiner``
(``vyntri-research/vyntri/refinement/fine_tune.py``): parameters are grouped
at block granularity in forward order, and a scope unfreezes the trailing
groups. That is what makes the scopes *architecture-aware* without
hardcoding module paths -- ``last_block`` means ResNet's ``layer4`` and
MobileNet's final feature block on their respective architectures.

Public scope semantics (Master spec §28):

- ``last_layer`` -- train only the new linear head; the backbone stays
  fully frozen (a linear probe on frozen features).
- ``last_block`` -- the head plus the backbone's last feature block.
- ``full`` -- the head plus the entire backbone.

Optimizer defaults (Adam, lr=1e-3, weight_decay=1e-4, 3 epochs, batch 32)
follow the V3 Stage 9 budgeted fine-tuning protocol (V3 19.3, the refiner
defaults).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from ..exceptions import FineTuneError

VALID_SCOPES = ("last_layer", "last_block", "full")


class FineTunedModel(nn.Module):
    """Frozen-feature backbone plus a trainable linear head.

    ``forward(x)`` returns class logits. The backbone is shared with the
    analytic feature extractor; after fine-tuning the analytic path is
    invalidated (see :class:`~vyntri.model.Vyntri`), so sharing is safe.
    """

    def __init__(self, backbone: nn.Module, head: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def _parameter_groups(model: nn.Module) -> List[str]:
    """Block-level parameter group names in forward order.

    Parameters are grouped at block granularity: ``features.12.0.weight``
    groups under ``features.12`` and ``layer4.0.conv1.weight`` under
    ``layer4.0`` (first two name parts when the second is numeric), otherwise
    the first part only. This yields one group per conv block, which maps
    cleanly to the trailing-block scopes on both MobileNet and ResNet style
    backbones (same approach as the V3 research GradientRefiner).
    """
    groups: Dict[str, None] = {}
    for name, _ in model.named_parameters():
        parts = name.split(".")
        if len(parts) >= 2 and parts[1].isdigit():
            key = f"{parts[0]}.{parts[1]}"
        else:
            key = parts[0]
        groups.setdefault(key, None)
    return list(groups.keys())


def freeze_backbone(backbone: nn.Module, scope: str) -> List[str]:
    """Freeze all backbone params, then unfreeze the ones in ``scope``.

    Returns the list of unfrozen parameter names. The linear head is a
    separate module and is always trainable.
    """
    if scope not in VALID_SCOPES:
        raise FineTuneError(
            f"Invalid fine-tuning scope {scope!r}. Valid scopes: {VALID_SCOPES}."
        )
    for param in backbone.parameters():
        param.requires_grad = False

    groups = _parameter_groups(backbone)
    if scope == "full":
        chosen = set(groups)
    elif scope == "last_block":
        chosen = set(groups[-1:])
    else:  # last_layer: head only
        chosen = set()

    unfrozen = []
    for name, param in backbone.named_parameters():
        parts = name.split(".")
        key = f"{parts[0]}.{parts[1]}" if len(parts) >= 2 and parts[1].isdigit() else parts[0]
        if key in chosen:
            param.requires_grad = True
            unfrozen.append(name)
    return unfrozen


def build_finetuned_model(
    backbone: nn.Module,
    feature_dim: int,
    n_classes: int,
    scope: str,
) -> Tuple[FineTunedModel, List[str], int]:
    """Attach a fresh linear head and apply ``scope``'s freeze mask.

    Returns ``(model, unfrozen_backbone_names, n_trainable_parameters)``.
    """
    head = nn.Linear(feature_dim, n_classes)
    model = FineTunedModel(backbone, head)
    unfrozen = freeze_backbone(backbone, scope)
    n_trainable = (
        sum(p.numel() for p in backbone.parameters() if p.requires_grad)
        + sum(p.numel() for p in head.parameters())
    )
    return model, unfrozen, int(n_trainable)

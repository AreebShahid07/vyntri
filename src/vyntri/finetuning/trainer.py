"""Gradient fine-tuning loop (v0.5, Master spec §28, §52).

Runs a fixed-epoch Adam loop over a :class:`FineTunedModel`, validates on a
held-out split after every epoch, keeps the best-on-validation checkpoint,
and restores it at the end ("use validation for checkpoint selection").

Default hyperparameters (Adam, lr=1e-3, weight_decay=1e-4, 3 epochs) are the
V3 Stage 9 budgeted fine-tuning protocol (V3 19.3). Validation accuracy is
reported per epoch and used for selection; the final test set is never
touched here.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@torch.no_grad()
def _score_loader(
    model: nn.Module,
    loader: DataLoader,
    class_index: Callable[[List[str]], np.ndarray],
    device: torch.device,
) -> float:
    """Accuracy over ``loader`` through the fine-tuned model."""
    model.eval()
    correct = total = 0
    for images, class_names, _ in loader:
        logits = model(images.to(device))
        pred = logits.argmax(dim=1).cpu().numpy()
        targets = class_index(class_names)
        correct += int(np.sum(pred == targets))
        total += int(len(class_names))
    return correct / max(total, 1)


def train_finetuned(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_index: Callable[[List[str]], np.ndarray],
    *,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    epochs: int = 3,
    max_time_s: Optional[float] = None,
    device: Optional[torch.device] = None,
    seed: int = 42,
    progress: bool = True,
) -> Dict[str, object]:
    """Run the gradient loop; return the best-on-validation checkpoint.

    ``max_time_s`` bounds the loop (research V3 41.1): training stops after
    the current epoch once the budget is exceeded, keeping the best-on-
    validation checkpoint seen so far. Used by the v0.6 escalation
    scheduler's ``refine_last_layer`` rung.

    Returns a dict with ``best_val_acc``, ``history`` (per-epoch loss /
    val_acc / steps), ``n_steps``, ``best_state``, ``training_s`` and
    ``validation_s``. The model is left with the best-validating weights
    restored.
    """
    device = device or torch.device("cpu")
    # Move the entire candidate model (backbone + head) to the target device
    # before training.  The head is created on CPU by build_finetuned_model.
    model = model.to(device)

    # Preserve the caller's global RNG state so fine-tuning does not
    # silently destroy reproducibility downstream.
    _np_state = np.random.get_state()
    _torch_state = torch.random.get_rng_state()
    _cuda_state = (
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    )
    torch.manual_seed(seed)
    np.random.seed(seed)

    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters after applying the scope freeze mask.")
    optimizer = torch.optim.Adam(trainable, lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    n_train = len(train_loader.dataset)
    best_val_acc = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, float]] = []
    n_steps = 0
    training_s = 0.0
    validation_s = 0.0

    # A fully frozen backbone must stay in eval() mode during training:
    # batch-norm running statistics would otherwise drift on tiny batches and
    # corrupt the frozen features the head is trying to learn from. When any
    # backbone block is trainable (last_block/full) it trains normally.
    backbone_trainable = any(p.requires_grad for p in model.backbone.parameters())

    t_loop_start = time.perf_counter()
    budget_hit = False
    for epoch in range(epochs):
        model.head.train()
        model.backbone.train(backbone_trainable)
        running_loss = 0.0
        t0 = time.perf_counter()
        for images, class_names, _ in train_loader:
            images = images.to(device)
            targets = torch.as_tensor(class_index(class_names)).to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(images)
            n_steps += 1
        training_s += time.perf_counter() - t0

        t0 = time.perf_counter()
        val_acc = _score_loader(model, val_loader, class_index, device)
        validation_s += time.perf_counter() - t0

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        record = {
            "epoch": epoch + 1,
            "loss": running_loss / max(n_train, 1),
            "val_acc": val_acc,
            "steps": n_steps,
        }
        history.append(record)
        if progress:
            print(
                f"    [fine_tune] epoch {epoch + 1}/{epochs} "
                f"loss={record['loss']:.4f} val_acc={val_acc:.4f} steps={n_steps}"
            )
        if max_time_s is not None and time.perf_counter() - t_loop_start >= max_time_s:
            budget_hit = True
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Restore the caller's global RNG state.
    np.random.set_state(_np_state)
    torch.random.set_rng_state(_torch_state)
    if _cuda_state is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(_cuda_state)

    return {
        "best_val_acc": best_val_acc,
        "history": history,
        "n_steps": n_steps,
        "best_state": best_state,
        "training_s": round(training_s, 4),
        "validation_s": round(validation_s, 4),
        "budget_hit": budget_hit,
        "epochs_run": len(history),
    }

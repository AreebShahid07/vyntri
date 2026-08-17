"""Deterministic, hash-based stratified splitting (Master spec §14).

Each sample is assigned to a fold via ``sha256(sample_id | seed)`` bucketed
proportionally to the fractions. Bucketing is done per class so the class
distribution is preserved across folds. The result depends only on the sample
IDs, labels, fractions, and seed -- never on Python's RNG or library versions
-- which makes splits reproducible exactly.

``guarantee_all_classes`` (default True) runs a deterministic post-pass that
moves one sample of every class into each empty fold (smallest sample ID from
the class's most populated fold), so every class appears in every fold
whenever its sample count allows it. Classes with fewer samples than folds
keep the earliest folds (train first).

Never change a split after seeing a result: the same inputs always produce the
same manifest hash, and any input change produces a different one.
"""

from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..exceptions import SplitError


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stratified_split(
    sample_ids: Sequence[str],
    labels: Sequence[str],
    fractions: Sequence[float] = (0.8, 0.2),
    seed: int = 42,
    guarantee_all_classes: bool = True,
) -> List[np.ndarray]:
    """Return fold index arrays for a deterministic stratified split."""
    fractions = np.asarray(fractions, dtype=np.float64)
    if fractions.size < 2 or np.any(fractions <= 0.0):
        raise SplitError(f"fractions must be positive and have >= 2 folds, got {fractions}")
    fractions = fractions / fractions.sum()
    boundaries = np.cumsum(fractions)[:-1] * 1000

    sample_ids = np.asarray(sample_ids)
    labels = np.asarray(labels)
    n = len(sample_ids)
    if n == 0:
        raise SplitError("Cannot split an empty sample set.")
    if len(np.unique(labels)) < 2:
        raise SplitError(
            f"Need at least 2 classes to split, got {len(np.unique(labels))}. "
            "A single class cannot be stratified."
        )

    assignments = np.zeros(n, dtype=np.int64)
    for label in np.unique(labels):
        mask = labels == label
        ids = sample_ids[mask]
        buckets = np.array(
            [int(_sha256(f"{sid}|{seed}")[:8], 16) % 1000 for sid in ids],
            dtype=np.int64,
        )
        assignments[mask] = np.searchsorted(boundaries, buckets, side="right")

    if guarantee_all_classes:
        assignments = _guarantee_class_presence(assignments, sample_ids, labels, len(fractions))

    return [np.where(assignments == i)[0] for i in range(len(fractions))]


def _guarantee_class_presence(
    assignments: np.ndarray, sample_ids: Sequence[str], labels: Sequence[str], n_folds: int
) -> np.ndarray:
    """Deterministic post-pass: every class in every fold when possible.

    No RNG is used. For each class missing from a fold, a donor sample is
    moved from the class's most populated other fold (ties broken by the
    smallest sample ID).
    """
    assignments = assignments.copy()
    for label in np.unique(labels):
        idx_c = np.where(labels == label)[0]
        n_c = len(idx_c)
        if n_c < n_folds:
            ordered = sorted(idx_c, key=lambda i: str(sample_ids[i]))
            for k, i in enumerate(ordered):
                assignments[i] = k
            continue
        while True:
            counts = np.bincount(assignments[idx_c], minlength=n_folds)
            fold = next((f for f in range(n_folds) if counts[f] == 0), None)
            if fold is None:
                break
            extras = [f for f in range(n_folds) if counts[f] >= 2]
            if not extras:
                break
            donor_fold = max(extras, key=lambda f: (counts[f], -f))
            donor = min(
                (i for i in idx_c if int(assignments[i]) == donor_fold),
                key=lambda i: str(sample_ids[i]),
            )
            assignments[donor] = fold
    return assignments


def split_manifest(
    sample_ids: Sequence[str],
    labels: Sequence[str],
    fractions: Sequence[float] = (0.8, 0.2),
    seed: int = 42,
    dataset_identity: Optional[Dict[str, object]] = None,
    guarantee_all_classes: bool = True,
) -> Dict[str, object]:
    """Machine-readable record of a split with a content hash.

    Recomputing with the same inputs reproduces the identical manifest hash;
    changing any input (including the dataset identity) changes it.
    """
    folds = stratified_split(sample_ids, labels, fractions, seed, guarantee_all_classes)
    partition = np.zeros(len(sample_ids), dtype=np.int64)
    for fold_idx, idx in enumerate(folds):
        partition[idx] = fold_idx
    rows = [
        {"sample_id": str(sid), "partition": int(p)}
        for sid, p in zip(np.asarray(sample_ids), partition)
    ]
    return {
        "split_seed": int(seed),
        "fractions": [float(f) for f in fractions],
        "guarantee_all_classes": bool(guarantee_all_classes),
        "n_samples": int(len(sample_ids)),
        "n_folds": int(len(folds)),
        "fold_sizes": [int(len(f)) for f in folds],
        "dataset_identity": dataset_identity or {},
        "partitions": rows,
        "manifest_hash": _sha256(
            json.dumps(
                {"partitions": rows, "dataset_identity": dataset_identity or {}},
                sort_keys=True,
            )
        ),
    }

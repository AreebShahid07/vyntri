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
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

import numpy as np

from ..exceptions import SplitError

if TYPE_CHECKING:
    from .dataset import FolderDataset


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
    fractions_list = [float(f) for f in fractions]
    # Hash covers ALL split parameters for full provenance guarantee.
    hash_payload = {
        "split_seed": int(seed),
        "fractions": fractions_list,
        "guarantee_all_classes": bool(guarantee_all_classes),
        "partitions": rows,
        "dataset_identity": dataset_identity or {},
    }
    return {
        "split_seed": int(seed),
        "fractions": fractions_list,
        "guarantee_all_classes": bool(guarantee_all_classes),
        "n_samples": int(len(sample_ids)),
        "n_folds": int(len(folds)),
        "fold_sizes": [int(len(f)) for f in folds],
        "dataset_identity": dataset_identity or {},
        "partitions": rows,
        "manifest_hash": _sha256(json.dumps(hash_payload, sort_keys=True)),
    }


# ======================================================================
# Public split() API (v1.2.0)
# ======================================================================


@dataclass
class SplitResult:
    """Reusable result of :func:`split`.

    Attributes
    ----------
    train : FolderDataset
        Training subset (logical, no file copy).
    val : FolderDataset or None
        Validation subset.  ``None`` for a two-way (train/test) split.
    test : FolderDataset or None
        Test subset.  ``None`` when ``test=0`` was requested.
    seed : int
        Seed used for the deterministic split.
    fractions : dict
        ``{"train": ..., "val": ..., "test": ...}`` (val/test may be absent).
    counts : dict
        ``{"train": N, "val": N, "test": N}`` per-split sample counts.
    manifest : dict
        Full provenance record from :func:`split_manifest`.
    class_names : list[str]
        Sorted class names present in the dataset.
    """

    train: "FolderDataset"
    val: Optional["FolderDataset"] = None
    test: Optional["FolderDataset"] = None
    seed: int = 42
    fractions: Dict[str, float] = field(default_factory=dict)
    counts: Dict[str, int] = field(default_factory=dict)
    manifest: Dict[str, object] = field(default_factory=dict)
    class_names: List[str] = field(default_factory=list)


def split(
    dataset: str,
    *,
    train: float = 0.7,
    val: Optional[float] = None,
    test: float = 0.2,
    seed: int = 42,
) -> SplitResult:
    """Create an explicit train/val/test split from a folder-per-class dataset.

    Parameters
    ----------
    dataset : str
        Path to a folder-per-class dataset.  Raises :class:`SplitError` if
        the path already contains an explicit train/val/test layout.
    train : float
        Fraction for the training set (default 0.7).
    val : float or None
        Fraction for the validation set.  When ``None`` (default), computed
        as ``1.0 - train - test``.  If the result is 0, a two-way
        train/test split is created (no validation set).
    test : float
        Fraction for the test set (default 0.2).
    seed : int
        Deterministic seed for the hash-based stratified split.

    Returns
    -------
    SplitResult
        Object with ``.train``, ``.val``, ``.test`` as
        :class:`FolderDataset` subsets (no physical file copy).
    """
    # Lazy import to avoid circular dependency at module level.
    from .dataset import FolderDataset, detect_layout

    # Reject explicit layouts -- user should not re-split an already-split
    # dataset.
    layout = detect_layout(dataset)
    if layout.kind == "explicit":
        raise SplitError(
            f"Dataset at {dataset} already has an explicit train/val/test layout. "
            "Pass the root path (containing train/, val/, test/) directly to "
            "fit() or evaluate() instead of calling split()."
        )

    full_ds = layout.train  # the full folder-per-class dataset

    # Resolve val fraction.
    if val is None:
        val_resolved = round(1.0 - train - test, 10)
    else:
        val_resolved = val

    # Validate fractions.
    if train <= 0:
        raise SplitError(f"train fraction must be > 0, got {train}")
    if test < 0:
        raise SplitError(f"test fraction must be >= 0, got {test}")
    if val_resolved < 0:
        raise SplitError(
            f"Resulting val fraction is negative ({val_resolved:.4f}). "
            f"Adjust train/test/val so that train + val + test <= 1.0."
        )
    total = train + val_resolved + test
    if abs(total - 1.0) > 1e-9:
        raise SplitError(
            f"Fractions must sum to 1.0, got train={train} + "
            f"val={val_resolved:.4f} + test={test} = {total:.4f}"
        )

    # Build fractions tuple for stratified_split (requires all > 0).
    has_val = val_resolved > 1e-12
    has_test = test > 1e-12

    if has_val and has_test:
        fractions_list = [train, val_resolved, test]
    elif has_test:
        # Two-way: train + test
        fractions_list = [train, test]
    elif has_val:
        # train + val (no test)
        fractions_list = [train, val_resolved]
    else:
        raise SplitError("At least two of train/val/test must have positive fractions.")

    # Run the deterministic split.
    fold_indices = stratified_split(
        full_ds.sample_ids.tolist(),
        full_ds.labels.tolist(),
        fractions=fractions_list,
        seed=seed,
    )

    # Map fold indices to split names.
    if has_val and has_test:
        split_names = ["train", "val", "test"]
    elif has_test:
        split_names = ["train", "test"]
    elif has_val:
        split_names = ["train", "val"]
    else:
        split_names = ["train"]

    fold_map: Dict[str, np.ndarray] = {}
    for name, idx_array in zip(split_names, fold_indices):
        fold_map[name] = idx_array

    # Create FolderDataset subsets (logical, no file copy).
    train_ids = full_ds.sample_ids[fold_map["train"]].tolist()
    train_ds = FolderDataset.from_ids(str(full_ds.root), train_ids)

    val_ds = None
    if has_val and "val" in fold_map:
        val_ids = full_ds.sample_ids[fold_map["val"]].tolist()
        val_ds = FolderDataset.from_ids(str(full_ds.root), val_ids)

    test_ds = None
    if has_test and "test" in fold_map:
        test_ids = full_ds.sample_ids[fold_map["test"]].tolist()
        test_ds = FolderDataset.from_ids(str(full_ds.root), test_ids)

    # Build manifest with full provenance.
    manifest = split_manifest(
        full_ds.sample_ids.tolist(),
        full_ds.labels.tolist(),
        fractions=fractions_list,
        seed=seed,
        dataset_identity=full_ds.identity,
    )

    # Build fractions dict.
    fracs: Dict[str, float] = {"train": train}
    if has_val:
        fracs["val"] = val_resolved
    if has_test:
        fracs["test"] = test

    # Build counts dict.
    counts: Dict[str, int] = {"train": len(train_ds)}
    if val_ds is not None:
        counts["val"] = len(val_ds)
    if test_ds is not None:
        counts["test"] = len(test_ds)

    return SplitResult(
        train=train_ds,
        val=val_ds,
        test=test_ds,
        seed=seed,
        fractions=fracs,
        counts=counts,
        manifest=manifest,
        class_names=sorted(full_ds.class_names),
    )

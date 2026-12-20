"""Batched frozen-backbone feature extraction.

Extraction order is deterministic (datasets order samples by path), which
keeps cache keys stable and results reproducible. Preprocessing is owned by
the backbone (the extractor applies the registry transform to datasets built
without one). ``cache_key()`` provenance comes from
:mod:`vyntri.features.cache`.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..backbones import get_transform, transform_identity
from ..data.dataset import FolderDataset
from ..exceptions import FeatureExtractionError
from .cache import FeatureMatrix


class FeatureExtractor:
    """Extracts frozen-backbone features in batches.

    Parameters
    ----------
    backbone:
        Feature-extractor module (classification head removed), eval mode.
    device:
        Torch device. ``"auto"`` resolves to CUDA when available, else CPU.
    """

    def __init__(
        self,
        backbone: torch.nn.Module,
        device: str = "auto",
        input_size: int = 224,
        batch_size: int = 32,
        num_workers: int = 0,
        backbone_id: str = "",
    ) -> None:
        self.backbone = backbone
        self.device = _resolve_device(device)
        self.transform = get_transform(input_size)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.backbone_id = backbone_id
        self.transform_sig = transform_identity(input_size)

    # ------------------------------------------------------------------
    def extract(
        self,
        dataset: FolderDataset,
        *,
        dtype: str = "float32",
        progress: bool = False,
        desc: str = "Extracting features",
    ) -> FeatureMatrix:
        """Extract features for the whole dataset, returning a FeatureMatrix.

        When ``progress`` is true, a progress bar shows the completed and
        remaining batches, with elapsed time, ETA and speed.
        """
        if getattr(dataset, "transform", None) is None:
            dataset.transform = self.transform

        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            drop_last=False,
        )

        np_dtype = np.dtype(dtype)
        self.backbone.to(self.device)
        self.backbone.eval()

        acc_f: List[np.ndarray] = []
        acc_l: List[np.ndarray] = []
        acc_s: List[np.ndarray] = []
        try:
            iterator = loader
            if progress:
                iterator = tqdm(
                    loader,
                    total=len(loader),
                    desc=desc,
                    unit="batch",
                    dynamic_ncols=True,
                )
            with torch.no_grad():
                for images, labels, sample_ids in iterator:
                    images = images.to(self.device)
                    feats = self.backbone(images)
                    if feats.ndim > 2:
                        feats = feats.flatten(1)
                    acc_f.append(feats.cpu().numpy().astype(np_dtype))
                    acc_l.append(np.asarray(labels))
                    acc_s.append(np.asarray(sample_ids))
        except Exception as exc:
            raise FeatureExtractionError(
                f"Feature extraction failed: {exc}. Check the dataset images and "
                "available memory."
            ) from exc

        if not acc_f:
            raise FeatureExtractionError("Extraction produced no features (empty dataset).")

        features = np.concatenate(acc_f, axis=0)
        labels = np.concatenate(acc_l, axis=0)
        sample_ids = np.concatenate(acc_s, axis=0)

        if not np.all(np.isfinite(features)):
            raise FeatureExtractionError(
                "Extracted features contain NaN/Inf values. This indicates a broken "
                "image or backbone; refusing to continue."
            )

        class_names = np.asarray(sorted(set(labels.tolist())))
        return FeatureMatrix(
            features=features,
            labels=labels,
            class_names=class_names,
            sample_ids=sample_ids,
            backbone=self.backbone_id,
            transform=self.transform_sig,
            metadata={
                "n_samples": int(len(sample_ids)),
                "feature_dim": int(features.shape[1]),
                "dtype": np.dtype(dtype).name,
                "device": str(self.device),
                "dataset_identity": dataset.identity,
            },
        )


def _resolve_device(device: str) -> torch.device:
    if device == "cpu":
        return torch.device("cpu")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise FeatureExtractionError(
                "device='cuda' requested but CUDA is not available on this machine."
            )
        return torch.device("cuda")
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise FeatureExtractionError(f"Unknown device {device!r}.")  # pragma: no cover

#!/usr/bin/env python
"""Spec §81 benchmark: Vyntri default vs frozen-feature ridge vs fine-tuning.

Compares the three pipelines on the *same* dataset folder, deterministic
80/20 stratified split (per seed), backbone, pretrained weights, and
preprocessing, on one machine. Reports accuracy, macro F1, and per-phase
timing (extraction / projection+adaptation / training / validation /
evaluation / end-to-end) with explicit cache hit/miss accounting, plus peak
RSS where ``psutil`` is available (spec §46, §47, §68, §81).

Cache accounting (spec §10, §47): the feature cache is cleared first, so the
first Vyntri fit is a MISS and captures the true shared extraction cost; the
second (warm) fit is a HIT and measures adaptation alone; the frozen-ridge
baseline reuses the same cached features (identical backbone/preprocessing,
so the extraction work is provably shared); fine-tuning is a gradient loop
and never touches the feature cache. Every row is labeled with its cache
status -- cached and uncached numbers are never compared without stating it.

The test split is observational only: no method ever sees it during fitting
or selection (spec §4, §69).

Run (from the repository root):

    python benchmarks/benchmark_pipeline.py --dataset cifar10 --limit 200
    python benchmarks/benchmark_pipeline.py --dataset synthetic            # offline smoke
    python benchmarks/benchmark_pipeline.py --dataset folder --dataset-dir /path/to/data

Requires internet on first use (torchvision downloads CIFAR-10 and the
backbone weights). ``--dataset folder`` runs on any folder-per-class
directory, making a deterministic seeded train/test holdout copy first;
``--dataset synthetic`` is a no-download smoke run.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from vyntri import Vyntri
from vyntri.backbones.registry import available_backbones, backbone_identity, get_backbone
from vyntri.data.dataset import detect_layout
from vyntri.data.split import stratified_split
from vyntri.evaluation.metrics import evaluate_classification
from vyntri.features.cache import FeatureCache, cache_key
from vyntri.features.extractor import FeatureExtractor

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

SYNTH_COLORS = {
    "red": (200, 90, 40),
    "green": (40, 180, 70),
    "blue": (50, 80, 200),
    "yellow": (210, 200, 60),
    "purple": (150, 60, 200),
}

INPUT_SIZE = 224          # Vyntri default preprocessing
BATCH_SIZE = 32
RIDGE_LAMBDA = 1e-4       # same regularization as the Vyntri default


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def _sample_cifar(dataset, limit: int, seed: int, out_dir: Path, rng) -> None:
    """Write a per-class capped subset of a torchvision dataset as PNGs."""
    for ci, cls in enumerate(dataset.classes):
        idx = np.where(np.asarray(dataset.targets) == ci)[0]
        if limit > 0 and len(idx) > limit:
            idx = rng.choice(idx, size=limit, replace=False)
        cls_dir = out_dir / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for j, i in enumerate(sorted(idx)):
            dataset[i][0].save(cls_dir / f"{cls}_{j:05d}.png")


def build_cifar10(data_dir: Path, limit: int, seed: int) -> Tuple[Path, Path]:
    from torchvision import datasets

    tag = f"l{limit}_s{seed}"
    train_dir = data_dir / f"cifar10_train_{tag}"
    test_dir = data_dir / f"cifar10_test_{tag}"
    if train_dir.exists() and test_dir.exists() and any(train_dir.glob("*/*.png")):
        return train_dir, test_dir
    rng = np.random.default_rng(seed)
    root = data_dir / "torchvision"
    train = datasets.CIFAR10(root=str(root), train=True, download=True)
    test = datasets.CIFAR10(root=str(root), train=False, download=True)
    _sample_cifar(train, limit, seed, train_dir, rng)
    _sample_cifar(test, limit, seed, test_dir, rng)
    return train_dir, test_dir


def build_folder(data_dir: Path, src_root: Path, limit: int, seed: int, holdout: float = 0.2) -> Tuple[Path, Path]:
    """Deterministic seeded train/test holdout copy of a folder-per-class dir.

    Copies each class's images into ``<data_dir>/folder_train_<tag>`` and
    ``folder_test_<tag>`` (holdout fraction per class, seeded). The library
    then applies its own deterministic 80/20 train/validation split on the
    train folder, so the test holdout is observational only.
    """
    classes = sorted(p for p in src_root.iterdir() if p.is_dir())
    if not classes:
        raise SystemExit(f"--dataset-dir {src_root} has no class folders.")
    tag = f"l{limit}_s{seed}"
    train_dir = data_dir / f"folder_train_{tag}"
    test_dir = data_dir / f"folder_test_{tag}"
    if train_dir.exists() and test_dir.exists() and any(train_dir.glob("*/*.jpg")):
        return train_dir, test_dir
    import shutil

    rng = np.random.default_rng(seed)
    n_train = n_test = 0
    for cls_dir in classes:
        imgs = sorted(p for p in cls_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if limit > 0 and len(imgs) > limit:
            imgs = [imgs[i] for i in np.sort(rng.choice(len(imgs), size=limit, replace=False))]
        n_test_here = max(1, int(round(len(imgs) * holdout)))
        test_idx = set(np.sort(rng.choice(len(imgs), size=n_test_here, replace=False)).tolist())
        for i, src in enumerate(imgs):
            out = (test_dir if i in test_idx else train_dir) / cls_dir.name
            out.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out / src.name)
            if i in test_idx:
                n_test += 1
            else:
                n_train += 1
    print(f"folder dataset: {len(classes)} classes, {n_train} train / {n_test} test images")
    return train_dir, test_dir


def build_synthetic(data_dir: Path, limit: int, seed: int) -> Tuple[Path, Path]:
    """No-download smoke data: solid-color noise images (spec §60 style)."""
    from PIL import Image

    tag = f"l{limit}_s{seed}"
    train_dir = data_dir / f"synthetic_train_{tag}"
    test_dir = data_dir / f"synthetic_test_{tag}"
    if train_dir.exists() and test_dir.exists() and any(train_dir.glob("*/*.png")):
        return train_dir, test_dir
    rng = np.random.default_rng(seed)

    def write(base: Path, n_per_class: int, noise: float) -> None:
        for cls, color in SYNTH_COLORS.items():
            d = base / cls
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n_per_class):
                img = np.clip(
                    np.asarray(color, dtype=float)
                    + rng.normal(0.0, noise, (32, 32, 3)),
                    0.0, 255.0,
                ).astype(np.uint8)
                Image.fromarray(img).save(d / f"{cls}_{i:03d}.png")

    write(train_dir, limit if limit > 0 else 100, noise=12.0)
    write(test_dir, max(limit // 5, 10) if limit > 0 else 20, noise=12.0)
    return train_dir, test_dir


# --------------------------------------------------------------------------
# Shared cached extraction (same key the model's fit uses)
# --------------------------------------------------------------------------

def extract_cached(extractor, cache, dataset, dtype: str):
    key = cache_key(
        dataset.identity,
        extractor.backbone_id,
        extractor.transform_sig,
        dtype=dtype,
    )
    cached = cache.get(key)
    if cached is not None:
        return cached, True
    matrix = extractor.extract(dataset, dtype=dtype)
    cache.put(key, matrix)
    return matrix, False


# --------------------------------------------------------------------------
# Frozen-feature ridge baseline (plain numpy, no projection/shrinkage)
# --------------------------------------------------------------------------

def _ridge_fit(X: np.ndarray, y: np.ndarray, classes: List[str], lam: float) -> np.ndarray:
    """Closed-form ridge: solve (X^T X + lam I) W = X^T Y (spec §8, stable solve)."""
    X64 = X.astype(np.float64)
    Y = np.zeros((len(y), len(classes)), dtype=np.float64)
    for k, cls in enumerate(classes):
        Y[y == cls, k] = 1.0
    gram = X64.T @ X64
    gram.flat[:: gram.shape[0] + 1] += lam
    return np.linalg.solve(gram, X64.T @ Y)


def _ridge_predict(X: np.ndarray, W: np.ndarray, classes: List[str]) -> np.ndarray:
    scores = X.astype(np.float64) @ W
    return np.asarray([classes[i] for i in np.argmax(scores, axis=1)])


def run_ridge_baseline(
    train_dir: Path,
    test_dir: Path,
    backbone: str,
    cache_dir: str,
    val_fraction: float,
    seed: int,
    dtype: str,
) -> Dict[str, object]:
    layout = detect_layout(str(train_dir))
    full = layout.train
    model, _feature_dim = get_backbone(backbone)
    extractor = FeatureExtractor(
        model,
        device="auto",
        input_size=INPUT_SIZE,
        batch_size=BATCH_SIZE,
        num_workers=0,
        backbone_id=backbone_identity(backbone),
    )
    cache = FeatureCache(cache_dir)

    t0 = time.perf_counter()
    train_matrix, train_hit = extract_cached(extractor, cache, full, dtype)
    t_extract = time.perf_counter() - t0

    train_idx, val_idx = stratified_split(
        full.sample_ids,
        full.labels,
        fractions=(1.0 - val_fraction, val_fraction),
        seed=seed,
    )
    Xtr = train_matrix.features[train_idx]
    ytr = train_matrix.labels[train_idx]
    Xva = train_matrix.features[val_idx]
    yva = train_matrix.labels[val_idx]
    classes = sorted(set(ytr.tolist()))

    t0 = time.perf_counter()
    W = _ridge_fit(Xtr, ytr, classes, lam=RIDGE_LAMBDA)
    t_adapt = time.perf_counter() - t0
    val_acc = float(np.mean(_ridge_predict(Xva, W, classes) == yva))

    test_ds = detect_layout(str(test_dir)).train
    t0 = time.perf_counter()
    test_matrix, _test_hit = extract_cached(extractor, cache, test_ds, dtype)
    t_test_extract = time.perf_counter() - t0
    t0 = time.perf_counter()
    preds = _ridge_predict(test_matrix.features, W, classes)
    metrics = evaluate_classification(test_matrix.labels, preds, classes)
    t_eval = time.perf_counter() - t0

    return {
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "extract_s": t_extract,  # train extraction only (test extraction reported below)
        "adapt_s": t_adapt,
        "test_extract_s": t_test_extract,
        "eval_s": t_eval,
        "total_s": t_extract + t_adapt + t_test_extract + t_eval,
        "validation_accuracy": val_acc,
        "cache": "hit (shared with Vyntri)" if train_hit else "miss",
    }


# --------------------------------------------------------------------------
# Vyntri default (cold = full end-to-end; warm = adaptation only)
# --------------------------------------------------------------------------

def run_vyntri(
    train_dir: Path,
    test_dir: Path,
    backbone: str,
    cache_dir: str,
    seed: int,
    clear_first: bool,
) -> Dict[str, object]:
    if clear_first:
        FeatureCache(cache_dir).clear()
    m = Vyntri(backbone=backbone, seed=seed, cache_dir=cache_dir)
    t0 = time.perf_counter()
    m.fit(str(train_dir), progress=False)
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    r = m.evaluate(str(test_dir))
    t_eval = time.perf_counter() - t0
    timings = m.metadata_["timings"]
    return {
        "accuracy": r.accuracy,
        "macro_f1": r.macro_f1,
        "extract_s": timings.get("feature_extraction_s", 0.0),
        "adapt_s": timings.get("projection_s", 0.0) + timings.get("adaptation_s", 0.0),
        "validate_s": timings.get("validation_s", 0.0),
        "eval_s": t_eval,
        "fit_s": t_fit,
        "total_s": t_fit + t_eval,
        "validation_accuracy": m.validation_accuracy_,
        "cache": m.metadata_["feature_cache"],
        "model": m,
    }


# --------------------------------------------------------------------------
# Conventional fine-tuning baseline (library gradient path, §28/§52)
# --------------------------------------------------------------------------

def run_finetune(
    model: Vyntri,
    train_dir: Path,
    test_dir: Path,
    scope: str,
    epochs: int,
    seed: int,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    ft = model.fine_tune(str(train_dir), scope=scope, epochs=epochs, seed=seed, progress=False)
    t_train = time.perf_counter() - t0
    t0 = time.perf_counter()
    r = model.evaluate(str(test_dir))
    t_eval = time.perf_counter() - t0
    ft_timings = ft.timings
    return {
        "accuracy": r.accuracy,
        "macro_f1": r.macro_f1,
        "extract_s": 0.0,  # gradient loop: no feature extraction
        "train_s": ft_timings.get("training_s", t_train),
        "validate_s": ft_timings.get("validation_s", 0.0),
        "eval_s": t_eval,
        "total_s": t_train + t_eval,
        "validation_accuracy": ft.best_validation_accuracy,
        "cache": "n/a (gradient loop, no feature cache)",
        "trainable_parameters": ft.trainable_parameters,
        "gradient_steps": ft.gradient_steps,
        "scope": ft.scope,
    }


# --------------------------------------------------------------------------
# Memory + reporting
# --------------------------------------------------------------------------

def _rss_mb() -> Optional[float]:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1024.0 / 1024.0
    except Exception:
        return None


def _fmt(v: Optional[float], suffix: str = "") -> str:
    return f"{v:8.1f}{suffix}" if v is not None else "     n/a"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["cifar10", "synthetic", "folder"], default="cifar10")
    ap.add_argument("--dataset-dir", default=None, help="folder-per-class root (required with --dataset folder)")
    ap.add_argument("--data-dir", default="benchmark_data", help="root for dataset folders + torchvision download")
    ap.add_argument("--cache-dir", default=".vyntri_cache")
    ap.add_argument("--backbone", default="mobilenet_v3_small", choices=sorted(available_backbones()))
    ap.add_argument("--limit", type=int, default=200, help="per-class cap for train and test (0 = all)")
    ap.add_argument("--epochs", type=int, default=2, help="fine-tuning epochs")
    ap.add_argument("--scope", default="last_layer", choices=["last_layer", "last_block", "full"])
    ap.add_argument("--seeds", type=int, default=1, help="repeat the protocol for N seeds (report mean)")
    ap.add_argument("--output", default="benchmark_results.json")
    ap.add_argument("--skip-finetune", action="store_true")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building dataset {args.dataset} (limit={args.limit}, seeds={args.seeds}) ...")
    rows: List[Dict[str, object]] = []
    for seed in range(args.seeds):
        s = 42 + seed  # base seed, reproducible
        if args.dataset == "cifar10":
            train_dir, test_dir = build_cifar10(data_dir, args.limit, s)
        elif args.dataset == "synthetic":
            train_dir, test_dir = build_synthetic(data_dir, args.limit, s)
        else:
            if not args.dataset_dir:
                raise SystemExit("--dataset folder requires --dataset-dir <folder-per-class root>")
            train_dir, test_dir = build_folder(data_dir, Path(args.dataset_dir), args.limit, s)

        # 1) Vyntri default, COLD: cache cleared -> captures shared extraction
        cold = run_vyntri(train_dir, test_dir, args.backbone, args.cache_dir, s, clear_first=True)
        rss_cold = _rss_mb()
        # 2) Vyntri default, WARM: cache HIT -> adaptation-only accounting
        warm = run_vyntri(train_dir, test_dir, args.backbone, args.cache_dir, s, clear_first=False)
        rss_warm = _rss_mb()
        # 3) Frozen-feature ridge on the same cached features
        ridge = run_ridge_baseline(train_dir, test_dir, args.backbone, args.cache_dir, 0.2, s, args.dtype)
        rss_ridge = _rss_mb()
        # 4) Conventional fine-tuning (gradient loop, no cache)
        finetune = None
        if not args.skip_finetune:
            finetune = run_finetune(warm["model"], train_dir, test_dir, args.scope, args.epochs, s)
            rss_ft = _rss_mb()

        rows.append(
            {
                "seed": s,
                "dataset": args.dataset,
                "backbone": args.backbone,
                "vyntri_cold": {k: v for k, v in cold.items() if k != "model"},
                "vyntri_warm": {k: v for k, v in warm.items() if k != "model"},
                "frozen_ridge": ridge,
                "finetune": finetune,
                "rss_mb": {
                    "cold": rss_cold, "warm": rss_warm, "ridge": rss_ridge,
                    "finetune": rss_ft if finetune else None,
                },
            }
        )

    # ---- report ---------------------------------------------------------
    def mean(key: str, method: str, default: float = 0.0) -> float:
        vals = [r[method].get(key, default) for r in rows if r[method]]
        return float(np.mean(vals)) if vals else default

    torch = __import__("torch")
    n_cpu = torch.get_num_threads()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\n" + "=" * 82)
    print("Spec 81 benchmark: Vyntri default vs frozen-feature ridge vs fine-tuning")
    print("=" * 82)
    print(f"hardware     : {platform.system()} / {platform.processor() or '?'} / "
          f"{n_cpu} torch threads / device={device} / torch {torch.__version__}")
    print(f"data         : {args.dataset}, per-class limit={args.limit or 'all'}, "
          f"split 80/20 deterministic, seed(s)={[42 + i for i in range(args.seeds)]}")
    print(f"backbone     : {args.backbone} (frozen ImageNet weights, same for all methods)")
    print(f"accounting   : extraction is shared and cached; every row states its cache status")
    print("-" * 82)
    hdr = f"{'method':<26}{'acc':>8}{'macroF1':>9}{'extract':>9}{'adapt/train':>11}{'eval':>8}{'total(E2E)':>11}  cache"
    print(hdr)
    print("-" * 82)

    for label, method, is_ft in [
        ("Vyntri default (cold)", "vyntri_cold", False),
        ("Vyntri default (warm)", "vyntri_warm", False),
        ("Frozen-feature ridge", "frozen_ridge", False),
        ("Fine-tune (" + args.scope + ")", "finetune", True),
    ]:
        if is_ft and args.skip_finetune:
            continue
        adapt = mean("train_s" if is_ft else "adapt_s", method)
        total = mean("total_s", method)
        cache = rows[0][method]["cache"] if rows[0][method] else "-"
        print(
            f"{label:<26}{mean('accuracy', method):>8.4f}{mean('macro_f1', method):>9.4f}"
            f"{_fmt(mean('extract_s', method), 's'):>9}{_fmt(adapt, 's'):>11}"
            f"{_fmt(mean('eval_s', method), 's'):>8}{_fmt(total, 's'):>11}  {cache}"
        )
    print("-" * 82)
    print(f"shared cold extraction : {_fmt(rows[0]['vyntri_cold']['extract_s'], 's')}  "
          f"(same backbone/preprocessing/data for every method)")
    if rows[0]["rss_mb"]["finetune"]:
        print(f"peak RSS (MB)          : cold={rows[0]['rss_mb']['cold']:.0f} "
              f"warm={rows[0]['rss_mb']['warm']:.0f} "
              f"ridge={rows[0]['rss_mb']['ridge']:.0f} "
              f"finetune={rows[0]['rss_mb']['finetune']:.0f}")

    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "protocol": "spec81: same split/backbone/weights/preprocessing/hardware; "
                            "test observational only; cache status stated per row",
                "config": vars(args),
                "results": rows,
            },
            fh,
            indent=2,
        )
    print(f"\nJSON written to {args.output}")


if __name__ == "__main__":
    main()

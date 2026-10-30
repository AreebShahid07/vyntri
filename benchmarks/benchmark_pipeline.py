#!/usr/bin/env python
"""Benchmark: Vyntri default vs frozen-feature ridge vs fine-tuning.

Every method runs on the *same* explicit ``train/ val/ test/`` layout built
deterministically per seed, with the same backbone, pretrained weights,
preprocessing and machine. Reports accuracy, macro F1 and per-phase timing
(extraction / adaptation or training / evaluation / end-to-end) with explicit
cache hit/miss accounting, plus RSS where ``psutil`` is available.

Cache accounting: the feature cache is cleared first, so the first Vyntri fit
is a MISS and captures the true extraction cost; the second (warm) fit is a
HIT and measures adaptation alone; the frozen-ridge baseline reuses the same
cached features (identical backbone and preprocessing); fine-tuning is a
gradient loop and never touches the feature cache. Every row is labeled with
its cache status.

Train is used for fitting, val for validation and checkpoint selection, and
test is observational only: no method sees it during fitting or selection.

Run (from the repository root):

    python benchmarks/benchmark_pipeline.py --dataset cifar10 --limit 200
    python benchmarks/benchmark_pipeline.py --dataset synthetic            # offline smoke
    python benchmarks/benchmark_pipeline.py --dataset folder --dataset-dir /path/to/data

``--dataset cifar10`` needs internet on first use (torchvision downloads
CIFAR-10 and the backbone weights). ``--dataset folder`` accepts any
folder-per-class directory and copies a deterministic seeded
train/val/test holdout first. ``--dataset synthetic`` needs no dataset
download (backbone weights are still downloaded on first use).
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from vyntri import Vyntri
from vyntri.backbones.registry import available_backbones, backbone_identity, get_backbone
from vyntri.data.dataset import detect_layout
from vyntri.evaluation.metrics import evaluate_classification
from vyntri.features.cache import FeatureCache, cache_key
from vyntri.features.extractor import FeatureExtractor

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
TEST_FRACTION = 0.2
VAL_FRACTION = 0.2        # of the non-test remainder
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")
COMPLETE_MARKER = ".benchmark_complete.json"


# --------------------------------------------------------------------------
# Data: every builder returns a root containing train/, val/ and test/
# --------------------------------------------------------------------------

def _split_counts(root: Path) -> Dict[str, int]:
    return {s: sum(1 for p in (root / s).glob("*/*") if p.is_file()) for s in SPLITS}


def _is_built(root: Path) -> bool:
    """True only for a finished build whose files still match its marker."""
    try:
        recorded = json.loads((root / COMPLETE_MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(recorded, dict):
        return False
    counts = recorded.get("counts")
    return (
        isinstance(counts, dict)
        and all(isinstance(counts.get(s), int) and counts[s] > 0 for s in SPLITS)
        and counts == _split_counts(root)
    )


def _build_once(root: Path, populate: Callable[[Path], None]) -> Path:
    """Build into a staging dir and publish it only after it is complete.

    An interrupted or failed build never leaves a marker under ``root``, so the
    next run discards it and rebuilds instead of benchmarking partial data.
    """
    if _is_built(root):
        return root
    staging = root.with_name(root.name + ".partial")
    if staging.exists():
        shutil.rmtree(staging)
    populate(staging)
    counts = _split_counts(staging)
    empty = [s for s in SPLITS if counts[s] == 0]
    if empty:
        raise SystemExit(f"benchmark data build produced no images for: {', '.join(empty)}")
    (staging / COMPLETE_MARKER).write_text(json.dumps({"counts": counts}), encoding="utf-8")
    if root.exists():
        shutil.rmtree(root)
    staging.rename(root)
    return root


def _holdout(n: int, fraction: float, rng) -> set:
    k = max(1, int(round(n * fraction)))
    return set(rng.choice(n, size=k, replace=False).tolist())


def build_cifar10(data_dir: Path, limit: int, seed: int) -> Path:
    """CIFAR-10 train subset -> train/ + val/; CIFAR-10 test subset -> test/."""

    def populate(target: Path) -> None:
        from torchvision import datasets

        rng = np.random.default_rng(seed)
        tv_root = data_dir / "torchvision"
        train = datasets.CIFAR10(root=str(tv_root), train=True, download=True)
        test = datasets.CIFAR10(root=str(tv_root), train=False, download=True)

        def capped(dataset, ci: int) -> np.ndarray:
            idx = np.where(np.asarray(dataset.targets) == ci)[0]
            if limit > 0 and len(idx) > limit:
                idx = rng.choice(idx, size=limit, replace=False)
            return np.sort(idx)

        for ci, cls in enumerate(train.classes):
            idx = capped(train, ci)
            val_pos = _holdout(len(idx), VAL_FRACTION, rng)
            for j, i in enumerate(idx):
                split = "val" if j in val_pos else "train"
                out = target / split / cls
                out.mkdir(parents=True, exist_ok=True)
                train[int(i)][0].save(out / f"{cls}_{j:05d}.png")
            out = target / "test" / cls
            out.mkdir(parents=True, exist_ok=True)
            for j, i in enumerate(capped(test, ci)):
                test[int(i)][0].save(out / f"{cls}_{j:05d}.png")

    return _build_once(data_dir / f"cifar10_l{limit}_s{seed}", populate)


def build_folder(data_dir: Path, src_root: Path, limit: int, seed: int) -> Path:
    """Deterministic seeded per-class train/val/test copy of a folder-per-class dir."""
    classes = sorted(p for p in src_root.iterdir() if p.is_dir())
    if not classes:
        raise SystemExit(f"--dataset-dir {src_root} has no class folders.")

    def populate(target: Path) -> None:
        rng = np.random.default_rng(seed)
        counts = {"train": 0, "val": 0, "test": 0}
        for cls_dir in classes:
            imgs = sorted(p for p in cls_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
            if limit > 0 and len(imgs) > limit:
                imgs = [imgs[i] for i in np.sort(rng.choice(len(imgs), size=limit, replace=False))]
            if len(imgs) < 3:
                raise SystemExit(
                    f"class {cls_dir.name!r} needs at least 3 images for train/val/test."
                )
            test_pos = _holdout(len(imgs), TEST_FRACTION, rng)
            rest = [i for i in range(len(imgs)) if i not in test_pos]
            val_pos = {rest[i] for i in _holdout(len(rest), VAL_FRACTION, rng)}
            for i, src in enumerate(imgs):
                split = "test" if i in test_pos else "val" if i in val_pos else "train"
                out = target / split / cls_dir.name
                out.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, out / src.name)
                counts[split] += 1
        print(f"folder dataset: {len(classes)} classes, "
              f"{counts['train']} train / {counts['val']} val / {counts['test']} test images")

    return _build_once(data_dir / f"folder_l{limit}_s{seed}", populate)


def build_synthetic(data_dir: Path, limit: int, seed: int) -> Path:
    """Offline smoke data: solid-color images with Gaussian noise."""
    n_train = limit if limit > 0 else 100
    n_holdout = max(n_train // 4, 5)

    def populate(target: Path) -> None:
        from PIL import Image

        rng = np.random.default_rng(seed)
        for split, n_per_class in (("train", n_train), ("val", n_holdout), ("test", n_holdout)):
            for cls, color in SYNTH_COLORS.items():
                d = target / split / cls
                d.mkdir(parents=True, exist_ok=True)
                for i in range(n_per_class):
                    img = np.clip(
                        np.asarray(color, dtype=float) + rng.normal(0.0, 12.0, (32, 32, 3)),
                        0.0, 255.0,
                    ).astype(np.uint8)
                    Image.fromarray(img).save(d / f"{cls}_{i:03d}.png")

    return _build_once(data_dir / f"synthetic_l{limit}_s{seed}", populate)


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
# Frozen-feature ridge baseline (plain numpy, no adaptation/shrinkage)
# --------------------------------------------------------------------------

def _ridge_fit(X: np.ndarray, y: np.ndarray, classes: List[str], lam: float) -> np.ndarray:
    """Closed-form ridge: solve (X^T X + lam I) W = X^T Y without an explicit inverse."""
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


def run_ridge_baseline(root: Path, backbone: str, cache_dir: str, dtype: str) -> Dict[str, object]:
    layout = detect_layout(str(root))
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
    train_matrix, train_hit = extract_cached(extractor, cache, layout.train, dtype)
    val_matrix, val_hit = extract_cached(extractor, cache, layout.val, dtype)
    t_extract = time.perf_counter() - t0

    classes = sorted(set(train_matrix.labels.tolist()))
    t0 = time.perf_counter()
    W = _ridge_fit(train_matrix.features, train_matrix.labels, classes, lam=RIDGE_LAMBDA)
    t_adapt = time.perf_counter() - t0
    val_acc = float(np.mean(_ridge_predict(val_matrix.features, W, classes) == val_matrix.labels))

    t0 = time.perf_counter()
    test_matrix, _test_hit = extract_cached(extractor, cache, layout.test, dtype)
    t_test_extract = time.perf_counter() - t0
    t0 = time.perf_counter()
    preds = _ridge_predict(test_matrix.features, W, classes)
    metrics = evaluate_classification(test_matrix.labels, preds, classes)
    t_eval = time.perf_counter() - t0

    return {
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "extract_s": t_extract,  # train + val extraction; test extraction reported separately
        "adapt_s": t_adapt,
        "test_extract_s": t_test_extract,
        "eval_s": t_eval,
        "total_s": t_extract + t_adapt + t_test_extract + t_eval,
        "validation_accuracy": val_acc,
        "cache": "hit (shared with Vyntri)" if (train_hit and val_hit) else "miss",
    }


# --------------------------------------------------------------------------
# Vyntri default (cold = full end-to-end; warm = adaptation only)
# --------------------------------------------------------------------------

def run_vyntri(root: Path, backbone: str, cache_dir: str, seed: int, clear_first: bool) -> Dict[str, object]:
    if clear_first:
        FeatureCache(cache_dir).clear()
    m = Vyntri(backbone=backbone, seed=seed, cache_dir=cache_dir)
    t0 = time.perf_counter()
    m.fit(str(root), progress=False)       # explicit layout: trains on train/, validates on val/
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    r = m.evaluate(str(root))              # explicit layout: evaluates on test/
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
# Conventional fine-tuning baseline (library gradient path)
# --------------------------------------------------------------------------

def run_finetune(model: Vyntri, root: Path, scope: str, epochs: int, seed: int) -> Dict[str, object]:
    t0 = time.perf_counter()
    ft = model.fine_tune(str(root), scope=scope, epochs=epochs, seed=seed, progress=False)
    t_train = time.perf_counter() - t0
    t0 = time.perf_counter()
    r = model.evaluate(str(root))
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


def _fmt_mb(v: Optional[float]) -> str:
    return f"{v:.0f}" if v is not None else "n/a"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["cifar10", "synthetic", "folder"], default="cifar10")
    ap.add_argument("--dataset-dir", default=None, help="folder-per-class root (required with --dataset folder)")
    ap.add_argument("--data-dir", default="benchmark_data", help="root for dataset folders + torchvision download")
    ap.add_argument("--cache-dir", default=".vyntri_cache")
    ap.add_argument("--backbone", default="mobilenet_v3_small", choices=sorted(available_backbones()))
    ap.add_argument("--limit", type=int, default=200, help="per-class image cap (0 = all)")
    ap.add_argument("--epochs", type=int, default=2, help="fine-tuning epochs")
    ap.add_argument("--scope", default="last_layer", choices=["last_layer", "last_block", "full"])
    ap.add_argument("--seeds", type=int, default=1, help="repeat the protocol for N seeds (report mean)")
    ap.add_argument("--output", default="benchmark_results.json")
    ap.add_argument("--skip-finetune", action="store_true")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    args = ap.parse_args()

    if args.dataset == "folder" and not args.dataset_dir:
        raise SystemExit("--dataset folder requires --dataset-dir <folder-per-class root>")

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building dataset {args.dataset} (limit={args.limit}, seeds={args.seeds}) ...")
    rows: List[Dict[str, object]] = []
    for seed in range(args.seeds):
        s = 42 + seed
        if args.dataset == "cifar10":
            root = build_cifar10(data_dir, args.limit, s)
        elif args.dataset == "synthetic":
            root = build_synthetic(data_dir, args.limit, s)
        else:
            root = build_folder(data_dir, Path(args.dataset_dir), args.limit, s)

        # 1) Vyntri default, cold: cache cleared, so extraction cost is measured
        cold = run_vyntri(root, args.backbone, args.cache_dir, s, clear_first=True)
        rss_cold = _rss_mb()
        # 2) Vyntri default, warm: cache hit, adaptation-only accounting
        warm = run_vyntri(root, args.backbone, args.cache_dir, s, clear_first=False)
        rss_warm = _rss_mb()
        # 3) Frozen-feature ridge on the same cached features
        ridge = run_ridge_baseline(root, args.backbone, args.cache_dir, args.dtype)
        rss_ridge = _rss_mb()
        # 4) Conventional fine-tuning (gradient loop, no cache)
        finetune = None
        rss_ft = None
        if not args.skip_finetune:
            finetune = run_finetune(warm["model"], root, args.scope, args.epochs, s)
            rss_ft = _rss_mb()

        rows.append(
            {
                "seed": s,
                "dataset": args.dataset,
                "data_root": str(root),
                "backbone": args.backbone,
                "vyntri_cold": {k: v for k, v in cold.items() if k != "model"},
                "vyntri_warm": {k: v for k, v in warm.items() if k != "model"},
                "frozen_ridge": ridge,
                "finetune": finetune,
                "rss_mb": {"cold": rss_cold, "warm": rss_warm, "ridge": rss_ridge, "finetune": rss_ft},
            }
        )

    # ---- report ---------------------------------------------------------
    def mean(key: str, method: str, default: float = 0.0) -> float:
        vals = [r[method].get(key, default) for r in rows if r[method]]
        return float(np.mean(vals)) if vals else default

    import torch

    n_cpu = torch.get_num_threads()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("\n" + "=" * 82)
    print("Benchmark: Vyntri default vs frozen-feature ridge vs fine-tuning")
    print("=" * 82)
    print(f"hardware     : {platform.system()} / {platform.processor() or '?'} / "
          f"{n_cpu} torch threads / device={device} / torch {torch.__version__}")
    print(f"data         : {args.dataset}, per-class limit={args.limit or 'all'}, "
          f"explicit train/val/test, seed(s)={[42 + i for i in range(args.seeds)]}")
    print(f"backbone     : {args.backbone} (frozen ImageNet weights, same for all methods)")
    print("accounting   : extraction is shared and cached; every row states its cache status")
    print("-" * 82)
    hdr = f"{'method':<26}{'acc':>8}{'macroF1':>9}{'extract':>9}{'adapt/train':>12}{'eval':>8}{'total(E2E)':>11}  cache"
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
            f"{_fmt(mean('extract_s', method), 's'):>9}{_fmt(adapt, 's'):>12}"
            f"{_fmt(mean('eval_s', method), 's'):>8}{_fmt(total, 's'):>11}  {cache}"
        )
    print("-" * 82)
    print(f"shared cold extraction : {_fmt(rows[0]['vyntri_cold']['extract_s'], 's')}  "
          f"(same backbone/preprocessing/data for every method)")
    rss = rows[0]["rss_mb"]
    if rss["cold"] is not None:
        print(f"RSS after each method (MB): cold={_fmt_mb(rss['cold'])} warm={_fmt_mb(rss['warm'])} "
              f"ridge={_fmt_mb(rss['ridge'])} finetune={_fmt_mb(rss['finetune'])}")

    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "protocol": "same explicit train/val/test split, backbone, weights, preprocessing "
                            "and hardware for every method; test is observational only; "
                            "cache status stated per row",
                "config": vars(args),
                "results": rows,
            },
            fh,
            indent=2,
        )
    print(f"\nJSON written to {args.output}")


if __name__ == "__main__":
    main()

"""Continual learning tests (v0.2, Master spec §27, §49; V3 Stage 7).

The headline claim is *measured* equivalence: sequential sufficient-statistics
updates reproduce a joint refit over all data. At the component level (pure
float64 math) this is exact to ~1e-9, matching V3 Stage 7. Through the full
float32-storage pipeline the equivalence is at float32 roundoff scale with
identical predictions.

Model-level equality uses *explicit-layout* datasets on the fit side: the
sequential path (fit over A, update with B) accumulates 100% of A + 100% of
B, so the joint comparison must also fit over 100% of A + B (explicit
train/) rather than over an 80/20-split single folder.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vyntri import Vyntri
from vyntri.adaptation import AnalyticRidge, FKProjection
from vyntri.adaptation.shrinkage import shrink_within_class, shrink_within_class_from_stats
from vyntri.continual import SufficientStatistics
from vyntri.exceptions import ConfigurationError
from conftest import make_image_dataset, make_split_dataset


# ----------------------------------------------------------------------
# Component-level: stats path == raw-features path (float64, ~1e-9)
# ----------------------------------------------------------------------
def _separable(n_per_class=40, dims=8, seed=0):
    rng = np.random.default_rng(seed)
    X = []
    y = []
    for i in range(4):
        center = rng.normal(size=dims) * 3.0
        X.append(rng.normal(size=(n_per_class, dims)) + center)
        y += [f"c{i}"] * n_per_class
    return np.asarray(X).reshape(-1, dims).astype(np.float64), np.asarray(y)


def test_stats_path_matches_raw_projection():
    X, y = _separable()
    stats = SufficientStatistics.from_features(X, y)
    raw = FKProjection(projection_dim=8, shrinkage="diagonal", shrinkage_alpha=0.5).fit(X, y)
    stats_fit = FKProjection(projection_dim=8, shrinkage="diagonal", shrinkage_alpha=0.5).fit_from_statistics(
        stats.xtx, stats.class_sums, stats.class_counts, stats.n
    )
    assert np.allclose(raw.W, stats_fit.W, atol=1e-9)
    assert np.allclose(raw.mean_, stats_fit.mean_, atol=1e-12)
    # Transforms amplify through the inverse-square-root conditioning (V3
    # weight equivalence is ~1e-9; projections agree to ~1e-6).
    assert np.allclose(raw.transform(X), stats_fit.transform(X), atol=1e-6)


def test_stats_path_matches_raw_ridge():
    X, y = _separable()
    stats = SufficientStatistics.from_features(X, y)
    # whitening="none" means the classifier sees raw, uncentered features.
    gram = stats.xtx
    sums = stats.class_sums
    raw = AnalyticRidge(lambda_reg=1e-3).fit(X, y)
    stats_fit = AnalyticRidge(lambda_reg=1e-3).fit_from_statistics(gram, sums, stats.classes.tolist())
    assert np.allclose(raw.W, stats_fit.W, atol=1e-9)
    assert np.array_equal(raw.predict(X), stats_fit.predict(X))


def test_stats_path_matches_raw_ridge_with_projection():
    """With FK, the classifier sees centered projected features; the stats
    path must reproduce ``(X - mean) W`` gram/sums (model.update does this)."""
    X, y = _separable()
    stats = SufficientStatistics.from_features(X, y)
    proj = FKProjection(projection_dim=8, shrinkage="diagonal", shrinkage_alpha=0.5).fit_from_statistics(
        stats.xtx, stats.class_sums, stats.class_counts, stats.n
    )
    mean = proj.mean_
    W = proj.W
    raw = AnalyticRidge(lambda_reg=1e-3).fit(proj.transform(X), y)
    stats_fit = AnalyticRidge(lambda_reg=1e-3).fit_from_statistics(
        stats.projected_gram(W, mean), stats.projected_class_sums(W, mean), stats.classes.tolist()
    )
    assert np.allclose(raw.W, stats_fit.W, atol=1e-6)
    assert np.array_equal(raw.predict(proj.transform(X)), stats_fit.predict(proj.transform(X)))


def test_shrinkage_stats_matches_raw():
    X, y = _separable()
    stats = SufficientStatistics.from_features(X, y)
    raw = shrink_within_class(X, y, method="diagonal", alpha=0.5)
    stats_res = shrink_within_class_from_stats(
        stats.xtx, stats.class_sums, stats.class_counts, stats.n, method="diagonal", alpha=0.5
    )
    assert np.allclose(raw.covariance, stats_res.covariance, atol=1e-12)


def test_stats_accumulation_matches_one_shot():
    X, y = _separable()
    half = len(X) // 2
    stats = SufficientStatistics.from_features(X[:half], y[:half])
    stats.add(X[half:], y[half:])
    one_shot = SufficientStatistics.from_features(X, y)
    assert stats.n == one_shot.n
    assert np.allclose(stats.xtx, one_shot.xtx, atol=1e-9)
    for c in one_shot.class_sums:
        assert np.allclose(stats.class_sums[c], one_shot.class_sums[c], atol=1e-9)


# ----------------------------------------------------------------------
# Helpers for model-level equality (explicit-layout fit side)
# ----------------------------------------------------------------------
def _copy_images(src_root: Path, dst_root: Path, prefix: str = "") -> None:
    """Copy every image under src_root into dst_root, preserving class folders."""
    for p in sorted(Path(src_root).rglob("*.png")):
        rel = p.relative_to(src_root)
        target = Path(dst_root) / rel.parent.name / f"{prefix}{rel.name}"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(p.read_bytes())


def _merge_train_with(dst_train_root, *src_folders, prefix=""):
    """Add all images from src folders into an explicit layout's train/."""
    dst_train_root = Path(dst_train_root)
    for i, src in enumerate(src_folders):
        _copy_images(Path(src), dst_train_root, prefix=f"{prefix}{i}_")


def _fit_with_update(tmp_path, a_train_classes, b_classes, b_per_class=6, seed_b=5):
    """Sequential path: fit on explicit A (train only matters), update with B."""
    a = make_split_dataset(tmp_path / "A", classes=a_train_classes, per_class=8, seed=0)
    b = make_image_dataset(tmp_path / "B", classes=tuple(b_classes), per_class=b_per_class, seed=seed_b)
    model = Vyntri(seed=0, num_workers=0)
    model.fit(str(a))
    result = model.update(str(b))
    return model, result


def _joint_fit(tmp_path, merged_train_sources, all_classes, val_per_class=3, seed=0):
    """Joint path: one fit over an explicit dataset whose train = A + B."""
    root = tmp_path / "merged"
    make_split_dataset(root, classes=all_classes, per_class=val_per_class, seed=seed)
    # Replace the pre-created train split: it must contain EXACTLY the sources
    # the sequential path accumulated (fit() trains on train/ without splitting).
    train = root / "train"
    for p in train.rglob("*.png"):
        p.unlink()
    for i, src in enumerate(merged_train_sources):
        _copy_images(Path(src), train, prefix=f"m{i}_")
    return Vyntri(seed=0, num_workers=0).fit(str(root))


def _predictions_on(model, test_root):
    """Predicted labels for every test image (aligned with sorted filenames)."""
    from vyntri.data import FolderDataset
    from vyntri.features import FeatureExtractor
    from vyntri.backbones import backbone_identity

    cfg = model._fitted_config()
    ds = FolderDataset(str(test_root))
    extractor = FeatureExtractor(
        model.backbone_,
        device=cfg.device,
        input_size=cfg.input_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        backbone_id=backbone_identity(cfg.backbone),
    )
    matrix = extractor.extract(ds, dtype=cfg.dtype)
    return model.classifier_.predict(model._project(matrix.features))


def test_sequential_equals_joint_new_classes(tmp_path):
    model, result = _fit_with_update(tmp_path, ("red", "green"), ("green", "blue"))
    assert result.new_classes == ["blue"]
    assert set(result.classes_after) == {"blue", "green", "red"}

    joint = _joint_fit(
        tmp_path, [tmp_path / "A" / "train", tmp_path / "B"], ("red", "green", "blue")
    )
    # Classifier weights match a joint refit (float32 roundoff scale)
    assert np.allclose(model.classifier_.W, joint.classifier_.W, atol=1e-5, rtol=1e-4)
    # Predictions identical on a shared test set
    test = make_image_dataset(tmp_path / "test", classes=("red", "green", "blue"), per_class=5, seed=99)
    assert np.array_equal(_predictions_on(model, test), _predictions_on(joint, test))


def test_old_class_accuracy_preserved(tmp_path):
    batch_a = make_image_dataset(tmp_path / "a", classes=("red", "green"), per_class=10, seed=0)
    batch_b = make_image_dataset(tmp_path / "b", classes=("blue",), per_class=6, seed=5)
    test = make_image_dataset(tmp_path / "test", classes=("red", "green", "blue"), per_class=6, seed=99)

    model = Vyntri(seed=0, num_workers=0).fit(str(batch_a))
    model.update(str(batch_b))
    ev = model.evaluate(str(test))
    assert ev.accuracy >= 0.9
    assert ev.per_class["red"]["recall"] >= 0.8
    assert ev.per_class["green"]["recall"] >= 0.8
    assert ev.per_class["blue"]["recall"] >= 0.8


def test_update_mixed_old_new_batch(tmp_path):
    model, result = _fit_with_update(tmp_path, ("red", "green"), ("green", "yellow"))
    assert result.new_classes == ["yellow"]

    joint = _joint_fit(
        tmp_path, [tmp_path / "A" / "train", tmp_path / "B"], ("red", "green", "yellow")
    )
    assert np.allclose(model.classifier_.W, joint.classifier_.W, atol=1e-5, rtol=1e-4)


def test_multiple_updates_sequential_equals_joint(tmp_path):
    b1 = make_split_dataset(tmp_path / "m1", classes=("red", "green"), per_class=6, seed=1)
    b2 = make_image_dataset(tmp_path / "m2", classes=("green", "blue"), per_class=6, seed=2)
    b3 = make_image_dataset(tmp_path / "m3", classes=("blue", "yellow"), per_class=6, seed=3)

    model = Vyntri(seed=0, num_workers=0).fit(str(b1))
    model.update(str(b2))
    model.update(str(b3))

    joint = _joint_fit(
        tmp_path,
        [tmp_path / "m1" / "train", tmp_path / "m2", tmp_path / "m3"],
        ("red", "green", "blue", "yellow"),
    )
    assert np.allclose(model.classifier_.W, joint.classifier_.W, atol=1e-5, rtol=1e-4)
    assert set(model.classes_) == {"blue", "green", "red", "yellow"}


def test_update_order_invariance(tmp_path):
    # Both fits must be explicit-layout (no 80/20 split) so both paths
    # accumulate exactly the same total data in opposite orders.
    a = make_split_dataset(tmp_path / "oa", classes=("red", "green"), per_class=8, seed=0)
    b = make_split_dataset(tmp_path / "ob", classes=("blue", "yellow"), per_class=6, seed=5)
    m1 = Vyntri(seed=0, num_workers=0).fit(str(a))
    m1.update(str(b))
    m2 = Vyntri(seed=0, num_workers=0).fit(str(b))
    m2.update(str(a))
    # The final solution must not depend on task order (V3 17.4).
    assert np.allclose(m1.classifier_.W, m2.classifier_.W, atol=1e-5, rtol=1e-4)


def test_class_registry_grows_with_stable_ids(tmp_path):
    batch_a = make_image_dataset(tmp_path / "a", classes=("red", "green"), per_class=6, seed=0)
    model = Vyntri(seed=0, num_workers=0).fit(str(batch_a))
    ids_before = dict(model.class_to_idx_)
    # Registry is sorted at fit time: green=0, red=1.
    assert ids_before["green"] == 0 and ids_before["red"] == 1

    batch_b = make_image_dataset(tmp_path / "b", classes=("blue",), per_class=6, seed=5)
    model.update(str(batch_b))
    # Existing names keep their ids; new classes get new ids (arrival order).
    assert model.class_to_idx_["green"] == ids_before["green"]
    assert model.class_to_idx_["red"] == ids_before["red"]
    assert model.class_to_idx_["blue"] == max(ids_before.values()) + 1


def test_save_load_then_update(tmp_path):
    batch_a = make_image_dataset(tmp_path / "a", classes=("red", "green"), per_class=8, seed=0)
    batch_b = make_image_dataset(tmp_path / "b", classes=("blue",), per_class=6, seed=5)
    model = Vyntri(seed=0, num_workers=0).fit(str(batch_a))
    path = model.save(str(tmp_path / "m.vyntri"))
    loaded = Vyntri.load(path)
    assert loaded._stats is not None
    result = loaded.update(str(batch_b))
    assert result.new_classes == ["blue"]
    assert set(loaded.classes_) == {"blue", "green", "red"}


def test_update_before_fit_raises(tmp_path):
    model = Vyntri()
    with pytest.raises(ConfigurationError):
        model.update(str(tmp_path))


def test_update_requires_statistics(tmp_path):
    """A model without sufficient statistics (legacy artifact) must refuse update."""
    batch_a = make_image_dataset(tmp_path / "a", classes=("red", "green"), per_class=6, seed=0)
    model = Vyntri(seed=0, num_workers=0).fit(str(batch_a))
    model._stats = None  # simulate a pre-0.2 artifact
    with pytest.raises(ConfigurationError):
        model.update(str(tmp_path / "a"))


def test_update_does_not_retain_raw_features(tmp_path):
    batch_a = make_image_dataset(tmp_path / "a", classes=("red", "green"), per_class=8, seed=0)
    batch_b = make_image_dataset(tmp_path / "b", classes=("blue",), per_class=6, seed=5)
    model = Vyntri(seed=0, num_workers=0).fit(str(batch_a))
    model.update(str(batch_b))
    assert model._stats.n > 0
    assert model._stats.xtx.shape == (model.feature_dim_, model.feature_dim_)
    assert not any(
        attr.__class__.__name__ == "FeatureMatrix" for attr in vars(model).values()
    ), "model must not retain raw feature matrices"


def test_adaptation_none_update(tmp_path):
    batch_a = make_image_dataset(tmp_path / "a", classes=("red", "green"), per_class=8, seed=0)
    batch_b = make_image_dataset(tmp_path / "b", classes=("blue",), per_class=6, seed=5)
    model = Vyntri(adaptation="none", shrinkage="none", seed=0, num_workers=0).fit(str(batch_a))
    result = model.update(str(batch_b))
    assert result.new_classes == ["blue"]
    assert model.projection_ is None
    ev = model.evaluate(str(batch_a))
    assert ev.accuracy >= 0.9


def test_evaluate_does_not_change_continual_state(tmp_path):
    batch_a = make_image_dataset(tmp_path / "a", classes=("red", "green"), per_class=8, seed=0)
    batch_b = make_image_dataset(tmp_path / "b", classes=("blue",), per_class=6, seed=5)
    model = Vyntri(seed=0, num_workers=0).fit(str(batch_a))
    model.update(str(batch_b))
    n_before = model._stats.n
    w_before = model.classifier_.W.copy()
    model.evaluate(str(batch_a))
    assert model._stats.n == n_before
    assert np.array_equal(model.classifier_.W, w_before)
    assert model.state == "updated"

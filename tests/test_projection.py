"""FK projection tests (Master spec §6, §40, §80)."""

from __future__ import annotations

import numpy as np
import pytest

from vyntri.adaptation import FKProjection, make_projection
from vyntri.adaptation.shrinkage import shrink_within_class
from vyntri.exceptions import ProjectionError


def test_fk_needs_two_classes(classy_features):
    X, y = classy_features
    with pytest.raises(ProjectionError):
        FKProjection().fit(X, np.full(len(X), "only"))


def test_fk_dim_bounds():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 10)).astype(np.float32)
    y = np.asarray([f"c{i % 3}" for i in range(200)])
    proj = FKProjection(projection_dim=128).fit(X, y)
    # Effective rank = min(128, C-1, d) = 2
    assert proj.W.shape[1] == 2
    assert proj.effective_rank_ == 2


def test_fk_transform_shape_and_dtype(classy_features):
    X, y = classy_features
    proj = FKProjection(projection_dim=8).fit(X, y)
    out = proj.transform(X)
    assert out.shape == (X.shape[0], 2)  # C-1 = 2
    assert out.dtype == X.dtype  # float32 in -> float32 out
    assert np.all(np.isfinite(out))


def test_fk_separates_classes(classy_features):
    X, y = classy_features
    proj = FKProjection(projection_dim=8).fit(X, y)
    out = proj.transform(X)
    # Within-class spread must be much smaller than between-class spread.
    centers = {c: out[y == c].mean(axis=0) for c in np.unique(y)}
    within = np.mean([np.var(out[y == c], axis=0).sum() for c in np.unique(y)])
    between = np.var(np.array([centers[c] for c in np.unique(y)]), axis=0).sum()
    assert within < 0.5 * between


def test_fk_spectrum_positive_descending(classy_features):
    X, y = classy_features
    proj = FKProjection().fit(X, y)
    assert np.all(proj.spectrum_ >= 0.0)
    assert (np.diff(proj.spectrum_) <= 1e-12).all()


def test_fk_d_greater_than_n():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(12, 100)).astype(np.float32)  # d >> n
    y = np.asarray([f"c{i % 4}" for i in range(12)])
    proj = FKProjection(projection_dim=16).fit(X, y)
    assert proj.W.shape[1] == 3  # C-1
    assert np.all(np.isfinite(proj.transform(X)))


def test_fk_zero_variance_dimension():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 6)).astype(np.float32)
    X[:, 3] = 1.0  # zero variance (constant column)
    y = np.asarray([f"c{i % 3}" for i in range(60)])
    proj = FKProjection().fit(X, y)
    assert np.all(np.isfinite(proj.transform(X)))


def test_fk_duplicated_features():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(80, 5)).astype(np.float32)
    X = np.hstack([X, X])  # fully duplicated block -> singular S_W
    y = np.asarray([f"c{i % 4}" for i in range(80)])
    proj = FKProjection().fit(X, y)
    assert np.all(np.isfinite(proj.transform(X)))


def test_fk_float64_input():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(80, 6))
    y = np.asarray([f"c{i % 4}" for i in range(80)])
    proj = FKProjection().fit(X, y)
    assert proj.W.dtype == np.float64
    assert proj.transform(X).dtype == np.float64


def test_fk_state_roundtrip(classy_features):
    X, y = classy_features
    proj = FKProjection(projection_dim=8, shrinkage="diagonal", shrinkage_alpha=0.5).fit(X, y)
    clone = FKProjection()
    clone.load_state_dict(proj.state_dict())
    assert np.allclose(clone.transform(X), proj.transform(X))


def test_fk_effective_floor_diagnostic(classy_features):
    X, y = classy_features
    proj = FKProjection(floor_ratio=1e-4).fit(X, y)
    assert proj.effective_floor_ is not None
    eps = np.finfo(np.float64).eps
    lam_max = float(np.max(proj.within_spectrum_))
    assert proj.effective_floor_ >= eps * lam_max  # never below machine floor
    # Explicit absolute floor overrides the ratio.
    explicit = FKProjection(eigenvalue_floor=1e-6).fit(X, y)
    assert explicit.effective_floor_ == 1e-6
    # Survives state_dict round trip.
    clone = FKProjection()
    clone.load_state_dict(proj.state_dict())
    assert clone.effective_floor_ == proj.effective_floor_


def test_shrinkage_diagonal_lowers_condition():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(200, 20)).astype(np.float32)
    y = np.asarray([f"c{i % 5}" for i in range(200)])
    raw = shrink_within_class(X, y, method="none")
    shrunk = shrink_within_class(X, y, method="diagonal", alpha=0.5)
    assert shrunk.alpha == 0.5
    assert shrunk.condition_number <= raw.condition_number
    assert shrunk.covariance.shape == (20, 20)


def test_shrinkage_invalid_method():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(20, 4))
    y = np.asarray([f"c{i % 2}" for i in range(20)])
    with pytest.raises(ProjectionError):
        shrink_within_class(X, y, method="pooled")  # not in v0.1


def test_make_projection_none_is_noop():
    assert make_projection("none", 32, 1e-4, None, "diagonal", 0.5) is None

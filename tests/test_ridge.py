"""Analytic ridge tests (Master spec §8, §40, §80)."""

from __future__ import annotations

import numpy as np
import pytest

from vyntri.adaptation import AnalyticRidge
from vyntri.exceptions import AdaptationError


def test_ridge_learns_separable_data(classy_features):
    X, y = classy_features
    clf = AnalyticRidge(lambda_reg=1e-4).fit(X, y)
    assert clf.score(X, y) > 0.95
    assert np.array_equal(clf.classes_, np.asarray(["c0", "c1", "c2"]))


def test_ridge_d_much_greater_than_n():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 500)).astype(np.float32)
    y = np.asarray([f"c{i % 3}" for i in range(30)])
    clf = AnalyticRidge(lambda_reg=1e-2).fit(X, y)
    assert np.all(np.isfinite(clf.W))
    assert clf.W.shape == (500, 3)
    # In-sample fit should be near-perfect with enough regularization slack.
    assert clf.score(X, y) > 0.9


def test_ridge_d_equals_n():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 40)).astype(np.float32)
    y = np.asarray([f"c{i % 2}" for i in range(40)])
    clf = AnalyticRidge(lambda_reg=1e-2).fit(X, y)
    assert np.all(np.isfinite(clf.W))


def test_ridge_zero_variance_columns():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 6)).astype(np.float32)
    X[:, 2] = 0.0  # zero-variance column
    y = np.asarray([f"c{i % 3}" for i in range(60)])
    clf = AnalyticRidge(lambda_reg=1e-4).fit(X, y)
    assert np.all(np.isfinite(clf.W))


def test_ridge_duplicated_features():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(50, 4)).astype(np.float32)
    X = np.hstack([X, X])
    y = np.asarray([f"c{i % 2}" for i in range(50)])
    clf = AnalyticRidge(lambda_reg=1e-4).fit(X, y)
    assert np.all(np.isfinite(clf.W))


def test_ridge_float32_cached_features_do_not_degrade():
    """Regression for V3 EXP-STAGE5-002: float32 solve degrades at n < d.

    The public library must promote the solve to float64; a float32 cached
    feature matrix must therefore give the same weights as float64 input.
    """
    rng = np.random.default_rng(4)
    n, d = 200, 300  # n < d, the regime where float32 solve breaks
    X64 = rng.normal(size=(n, d))
    y = np.asarray([f"c{i % 4}" for i in range(n)])
    X32 = X64.astype(np.float32)

    clf32 = AnalyticRidge(lambda_reg=1e-4).fit(X32, y)
    clf64 = AnalyticRidge(lambda_reg=1e-4).fit(X64, y)
    assert np.allclose(clf32.W, clf64.W, atol=1e-4)


def test_ridge_float32_vs_naive_float32_solve():
    """Demonstrate why promotion matters: a naive float32 solve diverges."""
    rng = np.random.default_rng(5)
    n, d = 200, 300
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = np.asarray([f"c{i % 4}" for i in range(n)])
    Y = np.eye(4)[np.array([i % 4 for i in range(n)])]

    # Naive float32 solve (what the buggy research path did)
    G32 = X.T @ X + 1e-4 * np.eye(d, dtype=np.float32)
    W_naive = np.linalg.solve(G32, X.T @ Y)
    # Public-library path (float64 promotion)
    clf = AnalyticRidge(lambda_reg=1e-4).fit(X, y)
    assert not np.allclose(W_naive, clf.W, atol=1e-3), (
        "If the naive float32 solve matches the float64 solve, the test scenario "
        "no longer reproduces the V3 bug -- reconsider the n/d ratio."
    )


def test_ridge_errors():
    with pytest.raises(AdaptationError):
        AnalyticRidge().fit(np.zeros((5, 4)), np.full(5, "only"))
    clf = AnalyticRidge().fit(np.random.default_rng(0).normal(size=(30, 4)), np.asarray(["a"] * 15 + ["b"] * 15))
    with pytest.raises(AdaptationError):
        clf.predict(np.zeros((1, 99)))  # wrong feature dim
    with pytest.raises(AdaptationError):
        AnalyticRidge().predict(np.zeros((2, 4)))  # not fitted


def test_ridge_state_roundtrip(classy_features):
    X, y = classy_features
    clf = AnalyticRidge(lambda_reg=1e-3).fit(X, y)
    clone = AnalyticRidge()
    clone.load_state_dict(clf.state_dict())
    assert np.array_equal(clone.predict(X), clf.predict(X))

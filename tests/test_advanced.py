"""v0.8 advanced analytic methods tests (Master spec §31-32, §7, §55).

Covers the SLCE projection (Ghosh & Kirby 2024, faithful research port) and
the Ledoit-Wolf shrinkage target (Ledoit & Wolf 2004, faithful port of the
scikit-learn reference estimator), plus their resource limits, the clear
statistics-only-update errors, and model-level integration.
"""

from __future__ import annotations

import numpy as np
import pytest

from vyntri import Vyntri
from vyntri.adaptation import (
    AnalyticRidge,
    FKProjection,
    SLCEProjection,
    ledoit_wolf_covariance,
    make_projection,
)
from vyntri.adaptation.shrinkage import shrink_within_class, shrink_within_class_from_stats
from vyntri.exceptions import ConfigurationError, ProjectionError
from conftest import make_image_dataset


# ---------------------------------------------------------------------------
# SLCE projection
# ---------------------------------------------------------------------------
def _noncollinear_data(n=40, d=8, seed=0):
    """Three classes with non-collinear means: separable, rank-2 centroid."""
    rng = np.random.default_rng(seed)
    means = {"a": np.full(d, -2.0), "b": np.full(d, 2.0), "c": np.zeros(d)}
    means["c"][1] = 3.0  # break collinearity in feature 1
    parts, labels = [], []
    for c in ("a", "b", "c"):
        parts.append(rng.normal(means[c], 0.4, (n, d)))
        labels += [c] * n
    return np.vstack(parts), np.array(labels)


def _collinear_data(n=40, d=8, seed=0):
    """Three classes whose means lie on one line: rank-1 centroid."""
    rng = np.random.default_rng(seed)
    parts, labels = [], []
    for c, shift in (("a", -2.0), ("b", 2.0), ("c", 0.0)):
        mean = np.zeros(d)
        mean[0] = shift
        parts.append(rng.normal(mean, 0.4, (n, d)))
        labels += [c] * n
    return np.vstack(parts), np.array(labels)


def test_slce_effective_rank_and_separation():
    X, y = _noncollinear_data()
    proj = SLCEProjection(projection_dim=128)
    proj.fit(X, y)
    # Paper Properties 3/6: at most C-1 positive directions, all kept.
    assert proj.n_positive_ == 2
    assert proj.effective_rank_ == 2
    assert proj.W.shape == (8, 2)
    assert proj.spectrum_.shape == (8,)
    # The projected features separate the classes well enough for ridge.
    Z = proj.transform(X)
    clf = AnalyticRidge(lambda_reg=1e-4).fit(Z, y)
    assert np.mean(clf.predict(Z) == y) >= 0.95


def test_slce_rank_bound_with_collinear_means():
    X, y = _collinear_data()
    proj = SLCEProjection(projection_dim=128).fit(X, y)
    assert proj.n_positive_ == 1
    assert proj.effective_rank_ == 1


def test_slce_projection_dim_cap():
    X, y = _noncollinear_data()
    proj = SLCEProjection(projection_dim=1).fit(X, y)
    assert proj.W.shape == (8, 1)
    assert proj.effective_rank_ == 1


def test_slce_state_dict_roundtrip():
    X, y = _noncollinear_data()
    proj = SLCEProjection(projection_dim=16).fit(X, y)
    clone = SLCEProjection().load_state_dict(proj.state_dict())
    assert np.array_equal(clone.transform(X), proj.transform(X))
    assert clone.effective_rank_ == proj.effective_rank_
    assert clone.n_positive_ == proj.n_positive_


def test_slce_dtype_and_determinism():
    X64, y = _noncollinear_data()
    X32 = X64.astype(np.float32)
    p32 = SLCEProjection(16).fit(X32, y)
    p64 = SLCEProjection(16).fit(X64, y)
    assert p32.W.dtype == np.float32
    assert p64.W.dtype == np.float64
    assert np.array_equal(p32.W, p32.W)  # deterministic
    # Both dtypes produce the same effective rank on this data.
    assert p32.effective_rank_ == p64.effective_rank_


def test_slce_errors_and_memory_estimate():
    with pytest.raises(ProjectionError):
        SLCEProjection().fit(np.zeros((10, 4)), np.array(["a"] * 10))  # one class
    proj = SLCEProjection()
    with pytest.raises(ProjectionError):
        proj.transform(np.zeros((3, 4)))  # not fitted
    # Resource estimate: centroid (n x d) + M (d x d) + eigvecs (d x d), float64.
    assert SLCEProjection.estimate_memory(1000, 512) == 8 * (1000 * 512 + 2 * 512 * 512)


def test_make_projection_slce_and_unknown():
    proj = make_projection("slce", 32, 1e-4, None, "diagonal", 0.5)
    assert isinstance(proj, SLCEProjection)
    assert proj.projection_dim == 32
    assert make_projection("none", 32, 1e-4, None, "diagonal", 0.5) is None
    with pytest.raises(ProjectionError):
        make_projection("lda", 32, 1e-4, None, "diagonal", 0.5)


# ---------------------------------------------------------------------------
# Ledoit-Wolf shrinkage
# ---------------------------------------------------------------------------
def _correlated_data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    corr = np.array([[1.0, 0.99, 0.98], [0.99, 1.0, 0.99], [0.98, 0.99, 1.0]])
    X = rng.multivariate_normal(np.zeros(3), corr, size=n)
    return X - X.mean(axis=0)  # centered


def test_ledoit_wolf_matches_sklearn_reference():
    sklearn = pytest.importorskip("sklearn.covariance")
    Xc = _correlated_data()
    cov, alpha = ledoit_wolf_covariance(Xc)
    lw = sklearn.LedoitWolf(store_precision=False, assume_centered=True).fit(Xc)
    assert alpha == pytest.approx(float(lw.shrinkage_), abs=1e-12)
    assert np.allclose(cov, lw.covariance_, atol=1e-12)


def test_ledoit_wolf_properties():
    Xc = _correlated_data()
    cov, alpha = ledoit_wolf_covariance(Xc)
    assert 0.0 <= alpha <= 1.0
    # Structure: (1 - alpha) * S + alpha * mu * I with mu = trace(S)/d.
    S = Xc.T @ Xc / Xc.shape[0]
    mu = np.trace(S) / S.shape[0]
    expected = (1.0 - alpha) * S + alpha * mu * np.eye(S.shape[0])
    assert np.allclose(cov, expected, atol=1e-12)
    # Shrinkage toward scaled identity reduces the condition number.
    assert np.linalg.cond(cov) <= np.linalg.cond(S) + 1e-9
    # Single-feature edge case: no shrinkage, covariance = mean(x^2).
    x = np.asarray([[1.0], [2.0], [3.0]])
    cov1, a1 = ledoit_wolf_covariance(x - x.mean(axis=0))
    assert a1 == 0.0
    assert cov1.shape == (1, 1)


def test_ledoit_wolf_alpha_is_data_estimated():
    Xc = _correlated_data()
    res_default = shrink_within_class(Xc, np.array(["a"] * 100 + ["b"] * 100), method="ledoit_wolf")
    res_ignored = shrink_within_class(
        Xc, np.array(["a"] * 100 + ["b"] * 100), method="ledoit_wolf", alpha=0.9
    )
    # shrinkage_alpha is ignored: the intensity is estimated from the data.
    assert res_default.alpha == pytest.approx(res_ignored.alpha)
    assert res_default.target == "scaled_identity"
    assert np.allclose(res_default.covariance, res_ignored.covariance)


def test_ledoit_wolf_stats_only_path_raises():
    features = np.random.default_rng(0).normal(0, 1, (40, 8))
    labels = np.array(["a"] * 20 + ["b"] * 20)
    with pytest.raises(ProjectionError, match="raw features"):
        shrink_within_class_from_stats(
            features.T @ features, {"a": features[:20].sum(0), "b": features[20:].sum(0)},
            {"a": 20, "b": 20}, 40, method="ledoit_wolf",
        )


def test_fk_projection_with_ledoit_wolf():
    X, y = _noncollinear_data()
    proj = FKProjection(projection_dim=8, shrinkage="ledoit_wolf")
    proj.fit(X, y)
    assert 0.0 <= proj.shrinkage_alpha_ <= 1.0
    assert proj.W.shape == (8, 2)
    Z = proj.transform(X)
    clf = AnalyticRidge(1e-4).fit(Z, y)
    assert np.mean(clf.predict(Z) == y) >= 0.95


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def test_config_accepts_advanced_values():
    from vyntri import Config

    cfg = Config(adaptation="slce", shrinkage="ledoit_wolf")
    assert cfg.adaptation == "slce"
    assert cfg.shrinkage == "ledoit_wolf"
    with pytest.raises(ConfigurationError):
        Config(adaptation="lda")
    with pytest.raises(ConfigurationError):
        Config(shrinkage="pooled")
    notes = " ".join(cfg.interaction_notes())
    assert "ledoit_wolf" in notes and "slce" in notes
    # describe() documents the new values.
    assert "slce" in Config.describe()["adaptation"]["description"]
    assert "ledoit_wolf" in Config.describe()["shrinkage"]["description"]


# ---------------------------------------------------------------------------
# Model-level integration
# ---------------------------------------------------------------------------
def _fast_model(tmp_path, **kwargs):
    return Vyntri(seed=0, num_workers=0, **kwargs)


def test_slce_model_pipeline_and_save_load(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green", "blue"), per_class=8)
    from vyntri.data import split
    s = split(str(data), train=0.7, test=0.2, seed=42)
    model = _fast_model(tmp_path, adaptation="slce", shrinkage="none")
    model.fit(train=s.train, val=s.val, progress=False)
    assert type(model.projection_).__name__ == "SLCEProjection"
    assert model.validation_accuracy_ >= 0.9
    assert model.evaluate(s.test).accuracy >= 0.9

    saved = model.save(str(tmp_path / "slce.vyntri"))
    loaded = Vyntri.load(saved)
    assert type(loaded.projection_).__name__ == "SLCEProjection"
    img = str(data / "blue" / "blue_05.png")
    assert loaded.predict(img).label == model.predict(img).label


def test_slce_update_rejected_clearly(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green"), per_class=6)
    model = _fast_model(tmp_path, adaptation="slce", shrinkage="none").fit(str(data), progress=False)
    with pytest.raises(ConfigurationError, match="adaptation='slce'"):
        model.update(str(data))


def test_ledoit_wolf_model_pipeline(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green", "blue"), per_class=8)
    from vyntri.data import split
    s = split(str(data), train=0.7, test=0.2, seed=42)
    model = _fast_model(tmp_path, shrinkage="ledoit_wolf")
    model.fit(train=s.train, val=s.val, progress=False)
    assert model.projection_.shrinkage_alpha_ is not None
    assert 0.0 <= model.projection_.shrinkage_alpha_ <= 1.0
    assert model.validation_accuracy_ >= 0.9
    assert model.evaluate(s.test).accuracy >= 0.9

    saved = model.save(str(tmp_path / "lw.vyntri"))
    loaded = Vyntri.load(saved)
    img = str(data / "red" / "red_00.png")
    assert loaded.predict(img).label == model.predict(img).label
    with pytest.raises(ConfigurationError, match="ledoit_wolf"):
        loaded.update(str(data))

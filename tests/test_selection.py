"""v0.7 backbone auto-selection tests (Master spec §12, §54, §59).

Three layers: LogME scorer sanity, pure :class:`BackboneSelector` decision
logic with stubbed scoring/validation, and model-level integration of
``Vyntri(backbone="auto")``.
"""

from __future__ import annotations

import numpy as np
import pytest

from vyntri import Config, Vyntri
from vyntri.exceptions import ConfigurationError
from vyntri.selection import BackboneSelector, LogME, SelectionResult
from conftest import make_image_dataset


# ---------------------------------------------------------------------------
# LogME scorer (research port, V3 Stage-6 validated)
# ---------------------------------------------------------------------------
def _separable_features(n=40, d=8, gap=2.0, seed=0):
    rng = np.random.default_rng(seed)
    features = np.vstack(
        [rng.normal(-gap, 0.2, (n, d)), rng.normal(gap, 0.2, (n, d))]
    )
    labels = np.array(["a"] * n + ["b"] * n)
    return features, labels


def test_logme_separable_scores_higher_than_random():
    sep_f, sep_l = _separable_features(gap=2.0)
    rng = np.random.default_rng(1)
    rand_f, rand_l = rng.normal(0, 1, sep_f.shape), sep_l.copy()

    sep_score = LogME().score(sep_f, sep_l)
    rand_score = LogME().score(rand_f, rand_l)
    assert np.isfinite(sep_score) and np.isfinite(rand_score)
    assert sep_score > rand_score, f"{sep_score} vs {rand_score}"


def test_logme_deterministic_and_validates_input():
    f, l = _separable_features()
    assert LogME().score(f, l) == LogME().score(f, l)
    with pytest.raises(ValueError):
        LogME().score(f, np.array(["a"] * len(l)))  # one class
    with pytest.raises(ValueError):
        LogME().score(f.reshape(-1), l)  # not 2D


# ---------------------------------------------------------------------------
# Pure selector logic (stubbed score / validation)
# ---------------------------------------------------------------------------
class _StubSelector(BackboneSelector):
    """Deterministic stand-in: candidates identified by feature dimension."""

    def __init__(self, cfg, score_map, acc_map, top_k=2):
        super().__init__(cfg, top_k=top_k)
        self._score_map = score_map
        self._acc_map = acc_map

    def score(self, features, labels):
        return self._score_map[features.shape[1]]

    def _validate(self, train_f, train_l, val_f, val_l):
        return self._acc_map[train_f.shape[1]]


def _candidates():
    """Real registry names with synthetic feature dims 8/16/32."""
    n = 20
    out = {}
    for i, (name, dim) in enumerate(
        [("mobilenet_v3_small", 8), ("resnet18", 16), ("resnet50", 32)]
    ):
        rng = np.random.default_rng(i)
        out[name] = (
            rng.normal(0, 1, (n, dim)),
            np.array(["a"] * (n // 2) + ["b"] * (n // 2)),
            rng.normal(0, 1, (n, dim)),
            np.array(["a"] * (n // 2) + ["b"] * (n // 2)),
        )
    return out


def test_selector_ranks_by_score_and_validates_top_k():
    cfg = Config(adaptation="none", shrinkage="none")
    selector = _StubSelector(cfg, {8: 0.5, 16: 0.9, 32: 0.8}, {8: 0.7, 16: 0.95, 32: 0.95})
    result = selector.select(_candidates())
    assert result.ranked == ["resnet18", "resnet50", "mobilenet_v3_small"]
    # top-2 validated; equal validation -> cheaper backbone wins (CPU priority)
    assert result.validated == ["resnet18", "resnet50"]
    assert result.selected == "resnet18"
    assert result.selected_accuracy == 0.95
    assert result.metric == "logme"
    assert result.n_train == 20 and result.n_val == 20


def test_selector_prefers_higher_validation_accuracy():
    cfg = Config(adaptation="none", shrinkage="none")
    selector = _StubSelector(cfg, {8: 0.5, 16: 0.9, 32: 0.8}, {8: 0.7, 16: 0.9, 32: 0.98})
    result = selector.select(_candidates())
    # resnet50 validates best even though resnet18 scored higher
    assert result.selected == "resnet50"
    assert result.selected_accuracy == 0.98


def test_selector_validation_and_result_fields():
    cfg = Config()
    with pytest.raises(ConfigurationError):
        BackboneSelector(cfg, metric="leep")  # not research-validated for public use
    with pytest.raises(ConfigurationError):
        BackboneSelector(cfg, top_k=0)
    selector = _StubSelector(cfg, {8: 0.5, 16: 0.9, 32: 0.8}, {8: 0.7, 16: 0.95, 32: 0.95})
    result = selector.select(_candidates())
    d = result.to_dict()
    for key in ("candidates", "metric", "scores", "ranked", "top_k", "validated",
                "validation_accuracies", "selected", "selected_accuracy", "seed",
                "n_train", "n_val", "timings"):
        assert key in d
    assert d["selected"] == "resnet18"


# ---------------------------------------------------------------------------
# Model-level integration
# ---------------------------------------------------------------------------
def _fast_model(tmp_path, **kwargs):
    return Vyntri(seed=0, num_workers=0, **kwargs)


def test_config_accepts_auto_and_rejects_unknown(tmp_path):
    assert Config(backbone="auto").backbone == "auto"
    assert Vyntri(backbone="auto").config.backbone == "auto"
    with pytest.raises(ConfigurationError):
        Vyntri(backbone="efficientnet_b0")


def test_auto_fit_selects_fits_and_evaluates(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green", "blue"), per_class=8)
    test = make_image_dataset(tmp_path / "test", classes=("red", "green", "blue"), per_class=5, seed=99)
    from vyntri.data import split
    s = split(str(data), train=0.7, test=0.2, seed=42)

    model = _fast_model(tmp_path, backbone="auto")
    model.fit(train=s.train, val=s.val, progress=False)
    assert model.state == "fitted"
    assert model.backbone_name_ in ("mobilenet_v3_small", "resnet18", "resnet50")

    sel = model.metadata_["selection"]
    assert set(sel["scores"]) == {"mobilenet_v3_small", "resnet18", "resnet50"}
    assert len(sel["ranked"]) == 3
    assert len(sel["validated"]) == 2
    assert sel["selected"] == model.backbone_name_
    assert sel["refit_val_acc"] is not None
    assert model.selection_result_.selected == sel["selected"]
    # The stored resolved config carries the concrete winner; the user's
    # requested config still says "auto".
    assert model.metadata_["config"]["backbone"] == sel["selected"]
    assert model.config.backbone == "auto"
    # Refit on train + validation: sufficient statistics cover both splits.
    assert sum(model.sample_counts_.values()) == model.metadata_["n_train"] + model.metadata_["n_val"]

    result = model.evaluate(str(test))
    assert result.accuracy >= 0.8
    assert "Backbone selection" in model.summary()


def test_auto_fit_tie_breaks_to_cheaper_backbone(tmp_path):
    # Solid colors are trivially separable: the top-2 candidates both
    # validate at ~100%, so the cheaper backbone wins (CPU priority, §11).
    data = make_image_dataset(tmp_path / "data", classes=("red", "green", "blue"), per_class=8)
    from vyntri.data import split
    s = split(str(data), train=0.7, test=0.2, seed=42)
    model = _fast_model(tmp_path, backbone="auto")
    model.fit(train=s.train, val=s.val, progress=False)
    sel = model.metadata_["selection"]
    assert sel["validated"] == ["resnet50", "resnet18"]
    if sel["validation_accuracies"]["resnet50"] == sel["validation_accuracies"]["resnet18"]:
        assert sel["selected"] == "resnet18"


def test_auto_fit_with_scheduled_target(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green", "blue"), per_class=8)
    from vyntri.data import split
    s = split(str(data), train=0.7, test=0.2, seed=42)
    model = _fast_model(tmp_path, backbone="auto")
    model.fit(train=s.train, val=s.val, target_accuracy=0.99, progress=False)
    assert "schedule" in model.metadata_
    assert "selection" in model.metadata_
    assert model.metadata_["selection"]["selected"] == model.backbone_name_
    assert model.state == "fitted"


def test_select_backbone_advanced_api_does_not_fit(tmp_path):
    from conftest import make_split_dataset
    data = make_split_dataset(tmp_path / "data", classes=("red", "green"), per_class=6)
    model = Vyntri(seed=0, num_workers=0)
    result = model.select_backbone(str(data), top_k=2)
    assert isinstance(result, SelectionResult)
    assert result.selected in ("mobilenet_v3_small", "resnet18", "resnet50")
    assert model.state == "new"  # selection alone never fits


def test_auto_fit_explicit_split(tmp_path):
    from conftest import make_split_dataset

    root = make_split_dataset(tmp_path / "explicit", classes=("red", "green", "blue"), per_class=8)
    model = _fast_model(tmp_path, backbone="auto")
    model.fit(str(root), progress=False)
    assert model.metadata_["layout"] == "explicit"
    assert model.metadata_["selection"]["selected"] == model.backbone_name_
    assert model.evaluate(str(root / "test")).accuracy >= 0.8


def test_auto_fit_survives_save_load(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green", "blue"), per_class=8)
    from vyntri.data import split
    s = split(str(data), train=0.7, test=0.2, seed=42)
    model = _fast_model(tmp_path, backbone="auto")
    model.fit(train=s.train, val=s.val, progress=False)
    saved = model.save(str(tmp_path / "model.vyntri"))
    loaded = Vyntri.load(saved)
    assert loaded.metadata_["selection"] == model.metadata_["selection"]
    assert loaded.backbone_name_ == model.backbone_name_
    img = str(data / "blue" / "blue_05.png")
    assert loaded.predict(img).label == model.predict(img).label

"""Target-accuracy / time-budget scheduling tests.

Two layers: pure decision-logic tests of :class:`EscalationScheduler` with an
injectable clock (no torch), and model-level integration tests of
``model.fit(dataset, target_accuracy=..., max_time_seconds=...)``.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from vyntri import Vyntri
from vyntri.exceptions import ConfigurationError
from vyntri.scheduling import EscalationScheduler, build_ladder
from conftest import make_image_dataset


class FakeClock:
    """Deterministic time source for budget tests."""

    def __init__(self, t: float = 0.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


# ---------------------------------------------------------------------------
# Pure scheduler decision logic
# ---------------------------------------------------------------------------
def test_ladder_order_and_build():
    assert build_ladder("fk") == ["ridge", "fk", "refine_last_layer"]
    # whitening="none" would make the fk rung a duplicate of ridge -> dropped
    assert build_ladder("none") == ["ridge", "refine_last_layer"]

    clock = FakeClock()
    s = EscalationScheduler(clock=clock)
    assert s.propose() == "ridge"
    assert s.propose() == "fk"
    assert s.propose() == "refine_last_layer"
    assert s.propose() is None
    assert s.stop()


def test_stop_at_target_records_decision():
    clock = FakeClock()
    s = EscalationScheduler(target_accuracy=0.8, clock=clock)
    assert s.propose() == "ridge"
    s.observe("ridge", 0.9, 0.1)
    clock.t += 0.5
    # Target reached -> no further stages are proposed.
    assert s.propose() is None
    assert s.stop()
    result = s.finish(s.elapsed())
    assert result.target_reached is True
    assert result.best_name == "ridge"
    assert result.best_accuracy == 0.9
    assert len(result.stages) == 1
    stage = result.stages[0]
    assert stage.reached_target is True
    assert "Target reached" in stage.decision
    assert stage.expected_gain  # human-readable per-rung description


def test_best_selection_keeps_first_on_tie():
    """Deterministic selection: on equal validation accuracy the cheaper
    (earlier) stage wins, so escalation never makes things worse for free."""
    clock = FakeClock()
    s = EscalationScheduler(target_accuracy=0.99, clock=clock)
    s.observe("ridge", 0.7, 0.2)
    clock.t += 1.0
    s.observe("fk", 0.7, 0.5)
    clock.t += 1.0
    s.observe("refine_last_layer", 0.7, 2.0)
    clock.t += 1.0
    result = s.finish(s.elapsed())
    assert result.best_name == "ridge"
    assert result.best_accuracy == 0.7
    assert result.target_reached is False
    assert len(result.stages) == 3


def test_budget_exhausted_skips_remaining_but_first_stage_always_runs():
    clock = FakeClock()
    s = EscalationScheduler(max_time_s=10, clock=clock)
    # First stage always runs even if the budget is already blown: the caller
    # must always be able to produce a fitted model.
    clock.t = 99.0
    assert s.propose() == "ridge"
    s.observe("ridge", 0.5, 0.1)
    clock.t = 100.0  # budget (10s from start at t=99... 1s) exceeded
    assert s.propose() is None
    assert s.stop()
    result = s.finish(s.elapsed())
    names = [(st.name, st.skipped) for st in result.stages]
    assert names == [
        ("ridge", ""),
        ("fk", "budget_exhausted"),
        ("refine_last_layer", "budget_exhausted"),
    ]
    assert all("Budget" in st.decision for st in result.stages[1:])
    assert result.best_name == "ridge"
    assert result.target_reached is False


def test_scheduler_argument_validation():
    with pytest.raises(ConfigurationError):
        EscalationScheduler(target_accuracy=1.5)
    with pytest.raises(ConfigurationError):
        EscalationScheduler(target_accuracy=0.0)
    with pytest.raises(ConfigurationError):
        EscalationScheduler(max_time_s=0)
    with pytest.raises(ConfigurationError):
        EscalationScheduler(max_time_s=-1.0)


def test_schedule_result_records_every_decision():
    clock = FakeClock()
    s = EscalationScheduler(target_accuracy=0.8, max_time_s=60, seed=7, clock=clock)
    s.observe("ridge", 0.6, 0.2)
    clock.t += 0.2
    s.observe("fk", 0.85, 0.4)
    clock.t += 0.4
    result = s.finish(s.elapsed())
    d = result.to_dict()
    assert d["target_accuracy"] == 0.8
    assert d["max_time_s"] == 60
    assert d["seed"] == 7
    assert d["budget_scope"] == "adaptation_ladder_only"
    assert d["refit_on_train_val"] is True
    assert d["target_reached"] is True
    assert d["best_name"] == "fk"
    assert [st["name"] for st in d["stages"]] == ["ridge", "fk"]
    for st in d["stages"]:
        for key in ("name", "accuracy", "fit_s", "total_elapsed_s", "reached_target",
                    "skipped", "expected_gain", "decision"):
            assert key in st
    assert d["stages"][1]["reached_target"] is True


def test_scheduler_deterministic_given_same_outcomes():
    def run():
        clock = FakeClock()
        s = EscalationScheduler(target_accuracy=0.8, clock=clock)
        s.observe(s.propose(), 0.6, 0.2)
        clock.t += 0.2
        s.observe(s.propose(), 0.9, 0.4)
        clock.t += 0.4
        return s.finish(s.elapsed()).to_dict()

    assert run() == run()


# ---------------------------------------------------------------------------
# Model-level integration
# ---------------------------------------------------------------------------
def _fast_model(tmp_path, **kwargs):
    return Vyntri(seed=0, num_workers=0, **kwargs)


def _noise_dataset(root, classes=("cats", "dogs", "birds"), per_class=12, seed=0):
    """Per-class shifted Gaussian noise: separable in distribution but far
    from trivial, so the analytic stages do not immediately hit 100%."""
    rng = np.random.default_rng(seed)
    root = root / "noise"
    for i, name in enumerate(classes):
        d = root / name
        d.mkdir(parents=True)
        shift = i * 0.6
        for j in range(per_class):
            img = (rng.normal(shift, 1.0, (32, 32, 3)) * 40 + 128).clip(0, 255)
            Image.fromarray(img.astype(np.uint8)).save(d / f"{name}_{j:02d}.png")
    return root


def test_fit_target_reached_stops_at_first_stage(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green", "blue"), per_class=8)
    from vyntri.data import split
    s = split(str(data), train=0.7, test=0.2, seed=42)
    model = _fast_model(tmp_path)
    model.fit(train=s.train, val=s.val, target_accuracy=0.05)
    assert model.state == "fitted"
    schedule = model.metadata_["schedule"]
    # Solid colors are trivially separable: ridge alone reaches the target,
    # so no escalation happens.
    assert [s["name"] for s in schedule["stages"]] == ["ridge"]
    assert schedule["target_reached"] is True
    assert schedule["best_name"] == "ridge"
    assert model.validation_accuracy_ == schedule["best_accuracy"]
    # The analytic winner is refit on train + validation, so the
    # stored sufficient statistics cover both splits.
    assert sum(model.sample_counts_.values()) == model.metadata_["n_train"] + model.metadata_["n_val"]
    assert schedule["refit_s"] > 0
    assert schedule["refit_val_acc"] is not None
    # The schedule is also in the fit history.
    assert model.history_["fit"]["schedule"]["best_name"] == "ridge"
    # Observational evaluation still works and never touches the schedule.
    before = model.metadata_["schedule"]
    result = model.evaluate(str(data))
    assert result.accuracy >= 0.8
    assert model.metadata_["schedule"] == before


def test_fit_escalates_full_ladder_when_target_not_met(tmp_path):
    data = _noise_dataset(tmp_path)
    from vyntri.data import split
    s = split(str(data), train=0.7, test=0.2, seed=42)
    model = _fast_model(tmp_path)
    model.fit(train=s.train, val=s.val, target_accuracy=0.9999)
    schedule = model.metadata_["schedule"]
    assert [s["name"] for s in schedule["stages"]] == ["ridge", "fk", "refine_last_layer"]
    assert schedule["target_reached"] is False
    # Every stage that ran has a validation accuracy recorded.
    for s in schedule["stages"]:
        assert s["accuracy"] is not None
    assert model.state in ("fitted", "fine_tuned")
    result = model.evaluate(str(data))
    assert result.n_samples == 36
    assert result.accuracy >= 0.3  # loose bound on a deliberately hard set


def test_fit_refinement_stage_runs_on_cached_validation_features(tmp_path):
    # Second fit is a cache hit for train and val; refinement must still work.
    data = _noise_dataset(tmp_path)
    from vyntri.data import split
    for _ in range(2):
        s = split(str(data), train=0.7, test=0.2, seed=42)
        model = _fast_model(tmp_path)
        model.fit(train=s.train, val=s.val, target_accuracy=0.9999)
    assert model.metadata_["feature_cache"].startswith("hit")
    names = [st["name"] for st in model.metadata_["schedule"]["stages"]]
    assert names == ["ridge", "fk", "refine_last_layer"]


def test_fit_time_budget_skips_expensive_stages(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green", "blue"), per_class=8)
    from vyntri.data import split
    s = split(str(data), train=0.7, test=0.2, seed=42)
    model = _fast_model(tmp_path)
    # Tiny budget: the cheapest analytic stage always runs (a fitted model is
    # always produced), the rest are deterministically skipped.
    model.fit(train=s.train, val=s.val, max_time_seconds=1e-6)
    schedule = model.metadata_["schedule"]
    assert schedule["max_time_s"] == 1e-6
    assert [(s["name"], s["skipped"]) for s in schedule["stages"]] == [
        ("ridge", ""),
        ("fk", "budget_exhausted"),
        ("refine_last_layer", "budget_exhausted"),
    ]
    assert model.state == "fitted"
    assert model.validation_accuracy_ >= 0.9
    assert model.evaluate(str(data)).accuracy >= 0.8


def test_fit_rejects_invalid_target_and_budget(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green"), per_class=6)
    from vyntri.data import split
    s = split(str(data), train=0.7, test=0.2, seed=42)
    model = _fast_model(tmp_path)
    with pytest.raises(ConfigurationError):
        model.fit(train=s.train, val=s.val, target_accuracy=1.5)
    with pytest.raises(ConfigurationError):
        model.fit(train=s.train, val=s.val, target_accuracy=0.0)
    with pytest.raises(ConfigurationError):
        model.fit(train=s.train, val=s.val, max_time_seconds=-2.0)
    # Validation happens before any fitting work; model stays untouched.
    assert model.state == "new"


def _strip_times(schedule: dict) -> dict:
    """Decisions are deterministic; wall-clock timings are not."""
    import copy

    out = copy.deepcopy(schedule)
    for key in ("total_s", "refit_s"):
        out.pop(key, None)
    for st in out["stages"]:
        st.pop("fit_s", None)
        st.pop("total_elapsed_s", None)
    return out


def test_scheduled_fit_is_reproducible(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green", "blue"), per_class=8)
    from vyntri.data import split
    s1 = split(str(data), train=0.7, test=0.2, seed=42)
    s2 = split(str(data), train=0.7, test=0.2, seed=42)
    m1 = _fast_model(tmp_path)
    m1.fit(train=s1.train, val=s1.val, target_accuracy=0.05)
    m2 = _fast_model(tmp_path)
    m2.fit(train=s2.train, val=s2.val, target_accuracy=0.05)
    assert _strip_times(m1.metadata_["schedule"]) == _strip_times(m2.metadata_["schedule"])
    assert m1.validation_accuracy_ == m2.validation_accuracy_


def test_schedule_survives_save_load(tmp_path):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green", "blue"), per_class=8)
    from vyntri.data import split
    s = split(str(data), train=0.7, test=0.2, seed=42)
    model = _fast_model(tmp_path)
    model.fit(train=s.train, val=s.val, target_accuracy=0.05)
    saved = model.save(str(tmp_path / "model.vyntri"))
    loaded = Vyntri.load(saved)
    assert loaded.metadata_["schedule"] == model.metadata_["schedule"]
    assert "Scheduled fit" in loaded.summary()
    img = str(data / "blue" / "blue_05.png")
    assert loaded.predict(img).label == model.predict(img).label

"""Benchmark dataset builders must never reuse an incomplete or modified build."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from vyntri.data.dataset import detect_layout

SCRIPT = Path(__file__).parent.parent / "benchmarks" / "benchmark_pipeline.py"


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("benchmark_pipeline", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_partial_layout(root: Path) -> None:
    # Every split non-empty, but only one class: what an interrupted build leaves.
    for split in ("train", "val", "test"):
        d = root / split / "red"
        d.mkdir(parents=True)
        (d / "red_000.png").write_bytes(b"not a finished image")


def test_complete_build_is_marked_and_detected_as_explicit_layout(bench, tmp_path):
    root = bench.build_synthetic(tmp_path, limit=2, seed=0)

    assert bench._is_built(root)
    recorded = json.loads((root / bench.COMPLETE_MARKER).read_text(encoding="utf-8"))
    assert recorded["counts"] == {"train": 10, "val": 25, "test": 25}
    assert not root.with_name(root.name + ".partial").exists()

    layout = detect_layout(str(root))
    assert layout.kind == "explicit"
    assert len(layout.train.class_names) == len(bench.SYNTH_COLORS)


def test_complete_build_is_reused_without_rebuilding(bench, tmp_path):
    root = bench.build_synthetic(tmp_path, limit=2, seed=0)
    sentinel = root / "train" / "red" / "red_000.png"
    before = sentinel.stat().st_mtime_ns

    assert bench.build_synthetic(tmp_path, limit=2, seed=0) == root
    assert sentinel.stat().st_mtime_ns == before


def test_unmarked_partial_layout_is_not_treated_as_built(bench, tmp_path):
    root = tmp_path / "synthetic_l2_s0"
    _write_partial_layout(root)

    assert not bench._is_built(root)

    rebuilt = bench.build_synthetic(tmp_path, limit=2, seed=0)
    assert rebuilt == root
    assert bench._is_built(root)
    assert sorted(p.name for p in (root / "train").iterdir()) == sorted(bench.SYNTH_COLORS)
    assert (root / "train" / "red" / "red_000.png").read_bytes() != b"not a finished image"


def test_build_with_files_removed_after_marking_is_not_built(bench, tmp_path):
    root = bench.build_synthetic(tmp_path, limit=2, seed=0)
    next((root / "test" / "blue").iterdir()).unlink()

    assert not bench._is_built(root)


@pytest.mark.parametrize("marker", ["", "{not json", "[]", '{"counts": {"train": 1}}'])
def test_corrupt_or_incomplete_marker_is_not_built(bench, tmp_path, marker):
    root = tmp_path / "data"
    _write_partial_layout(root)
    (root / bench.COMPLETE_MARKER).write_text(marker, encoding="utf-8")

    assert not bench._is_built(root)


def test_failed_build_publishes_nothing_and_next_run_recovers(bench, tmp_path):
    root = tmp_path / "custom"

    def failing_populate(target: Path) -> None:
        _write_partial_layout(target)
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        bench._build_once(root, failing_populate)
    assert not root.exists()

    def good_populate(target: Path) -> None:
        for split in ("train", "val", "test"):
            for cls in ("a", "b"):
                d = target / split / cls
                d.mkdir(parents=True)
                (d / f"{cls}.png").write_bytes(b"x")

    assert bench._build_once(root, good_populate) == root
    assert bench._is_built(root)
    assert not root.with_name("custom.partial").exists()


def test_build_with_an_empty_split_is_rejected(bench, tmp_path):
    def no_test_split(target: Path) -> None:
        for split in ("train", "val"):
            d = target / split / "a"
            d.mkdir(parents=True)
            (d / "a.png").write_bytes(b"x")

    with pytest.raises(SystemExit, match="test"):
        bench._build_once(tmp_path / "data", no_test_split)
    assert not (tmp_path / "data").exists()

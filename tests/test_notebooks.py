"""Classroom notebook validation (v0.9, Master spec §60).

Checks that every notebook in ``notebooks/`` is a valid nbformat-4 notebook
whose code cells parse (no syntax errors) and that each covers its teaching
points. Notebooks are not executed here (they download backbone weights and
take minutes); execution is verified during development with nbconvert.
Skips gracefully when nbformat is not installed (it is not a package
dependency).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")

NOTEBOOKS = Path(__file__).parent.parent / "notebooks"

#: (filename, teaching points that must appear somewhere in the notebook)
EXPECTED = {
    "01_first_model.ipynb": ["model.fit", "model.evaluate", "model.predict", "save", "load"],
    "02_backbone_comparison.ipynb": ["backbone=", "resnet18", "resnet50", "auto", "timings"],
    "03_whitening_comparison.ipynb": ["whitening=", "shrinkage=", "slce", "ledoit_wolf", "seed="],
    "04_continual_update.ipynb": ["model.update", "classes_after", "new_classes", "joint"],
}


def test_notebook_folder_exists_and_has_all_four():
    assert NOTEBOOKS.is_dir()
    names = {p.name for p in NOTEBOOKS.glob("*.ipynb")}
    assert set(EXPECTED) <= names


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_notebook_is_valid_and_covers_teaching_points(name):
    nb = nbformat.read(NOTEBOOKS / name, as_version=4)
    assert nb.nbformat == 4
    cells = nb.cells
    assert cells, "notebook must have cells"
    # At least one markdown and one code cell.
    assert any(c.cell_type == "markdown" for c in cells)
    assert any(c.cell_type == "code" for c in cells)

    code_sources = []
    text = ""
    for cell in cells:
        src = "".join(cell.source)
        if cell.cell_type == "code":
            code_sources.append(src)
        else:
            text += src + "\n"

    # Code cells must at least parse (syntax errors would break the notebook).
    for src in code_sources:
        ast.parse(src)

    for point in EXPECTED[name]:
        assert point in text or any(point in src for src in code_sources), (
            f"teaching point {point!r} missing from {name}"
        )

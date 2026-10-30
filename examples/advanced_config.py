"""Vyntri advanced configuration.

    python examples/advanced_config.py ./dataset

where ./dataset is a folder-per-class image directory. Demonstrates the
configuration layer: validated constructor
parameters, structured documentation (describe), JSON export/import, and
interaction notes -- the "controlled experiment" workflow:

    Vyntri(backbone=..., adaptation=..., shrinkage=..., ...)
"""

from __future__ import annotations

import sys

from vyntri import Config, Vyntri
from vyntri.data import split


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    s = split(sys.argv[1], train=0.7, test=0.2, seed=42)

    # --- Layer 3: controlled experiment --------------------------------
    model = Vyntri(
        adaptation="fk",
        shrinkage="diagonal",
        shrinkage_alpha=0.25,
        regularization=1e-3,
        projection_dim=32,
        seed=42,
    )
    print("Config (non-default values):", repr(model.config))

    # --- Every public parameter is documented ---------------------------
    print("\nshrinkage_alpha:", model.config.describe_param("shrinkage_alpha"))
    print("\nParameters:", sorted(Config.describe()))

    # --- Cross-field interactions are surfaced, not hidden --------------
    print("\nInteraction notes:")
    for note in model.config.interaction_notes():
        print(" -", note)

    # --- Export / import -------------------------------------------------
    cfg_json = model.config.to_json()
    restored = Config.from_json(cfg_json)
    assert restored == model.config, "JSON round-trip must preserve config"

    model.fit(s.train, val=s.val)
    print(f"\nFit with {model.config.adaptation} adaptation, "
          f"{model.config.shrinkage} shrinkage (alpha={model.config.shrinkage_alpha})")

    result = model.evaluate(s.test)
    print(f"Test accuracy: {result.accuracy:.3f}")

    # --- What changes invalidate what ------------------------------------
    print("\nIf you changed dtype to float64:")
    print(" ", model.config.classify_changes(model.config.copy(dtype="float64")))


if __name__ == "__main__":
    main()

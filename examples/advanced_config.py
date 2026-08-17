"""Vyntri advanced configuration (Master spec §61, §64).

    python examples/advanced_config.py ./dataset ./test

Demonstrates the v0.3 configuration layer: validated constructor
parameters, structured documentation (describe), JSON export/import, and
interaction notes -- the "controlled experiment" workflow:

    Vyntri(backbone=..., whitening=..., shrinkage=..., ...)
"""

from __future__ import annotations

import sys

from vyntri import Config, Vyntri


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    dataset = sys.argv[1]
    test = sys.argv[2] if len(sys.argv) > 2 else None

    # --- Layer 3: controlled experiment --------------------------------
    model = Vyntri(
        whitening="fk",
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

    model.fit(dataset)
    print(f"\nFit with {model.config.whitening} whitening, "
          f"{model.config.shrinkage} shrinkage (alpha={model.config.shrinkage_alpha})")

    if test is not None:
        result = model.evaluate(test)
        print(f"Test accuracy: {result.accuracy:.3f}")

    # --- What changes invalidate what ------------------------------------
    print("\nIf you changed dtype to float64:")
    print(" ", model.config.classify_changes(model.config.copy(dtype="float64")))


if __name__ == "__main__":
    main()

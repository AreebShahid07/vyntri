"""Vyntri advanced analytic methods (v0.8, Master spec §31-32, §7, §55, §64).

    python examples/advanced_analytic.py ./dataset ./test

Demonstrates the two research-validated advanced controls:

    Vyntri(whitening="slce")         # SLCE projection (Ghosh & Kirby 2024)
    Vyntri(shrinkage="ledoit_wolf")  # Ledoit-Wolf shrinkage (Ledoit & Wolf 2004)

Both are faithful ports with attribution; both are advanced options, not the
default. Neither supports the statistics-only continual path -- model.update()
raises a clear error (re-fit or use the validated defaults).
"""

from __future__ import annotations

import sys

from vyntri import Vyntri
from vyntri.adaptation import SLCEProjection


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    dataset = sys.argv[1]
    test = sys.argv[2] if len(sys.argv) > 2 else None

    # --- SLCE projection -------------------------------------------------
    print("=== Vyntri(whitening='slce') ===")
    model = Vyntri(seed=42, whitening="slce", shrinkage="none")
    model.fit(dataset)
    proj = model.projection_
    print(f"Projection: SLCE | effective rank: {proj.effective_rank_} "
          f"| positive directions: {proj.n_positive_}")
    n, d = 1000, model.feature_dim_
    print(f"Fit memory estimate for n={n}, d={d}: "
          f"{SLCEProjection.estimate_memory(n, d) / 1e6:.1f} MB")

    # --- Ledoit-Wolf shrinkage -------------------------------------------
    print("\n=== Vyntri(shrinkage='ledoit_wolf') ===")
    model2 = Vyntri(seed=42, shrinkage="ledoit_wolf")
    model2.fit(dataset)
    print(f"Data-estimated shrinkage intensity alpha: "
          f"{model2.projection_.shrinkage_alpha_:.4f} (shrinkage_alpha ignored)")

    # --- Honest limits ---------------------------------------------------
    try:
        model.update(dataset)
    except Exception as exc:  # ConfigurationError
        print(f"\nmodel.update() with SLCE raises: {type(exc).__name__}: "
              f"{str(exc)[:100]}...")

    if test is not None:
        print(f"\nSLCE test accuracy: {model.evaluate(test).accuracy:.3f}")
        print(f"Ledoit-Wolf test accuracy: {model2.evaluate(test).accuracy:.3f}")


if __name__ == "__main__":
    main()

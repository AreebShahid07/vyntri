"""Vyntri advanced analytic methods.

    python examples/advanced_analytic.py ./dataset

where ./dataset is a folder-per-class image directory. Demonstrates the two
advanced analytic controls:

    Vyntri(adaptation="slce")        # SLCE projection (Ghosh & Kirby 2024)
    Vyntri(shrinkage="ledoit_wolf")  # Ledoit-Wolf shrinkage (Ledoit & Wolf 2004)

Both are implementations of published methods; both are advanced options,
not the default. Neither supports the statistics-only continual path -- model.update()
raises a clear error (re-fit or use the defaults).
"""

from __future__ import annotations

import sys

from vyntri import Vyntri
from vyntri.adaptation import SLCEProjection
from vyntri.data import split


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    s = split(sys.argv[1], train=0.7, test=0.2, seed=42)

    # --- SLCE projection -------------------------------------------------
    print("=== Vyntri(adaptation='slce') ===")
    model = Vyntri(seed=42, adaptation="slce", shrinkage="none")
    model.fit(s.train, val=s.val)
    proj = model.projection_
    print(f"Projection: SLCE | effective rank: {proj.effective_rank_} "
          f"| positive directions: {proj.n_positive_}")
    n, d = 1000, model.feature_dim_
    print(f"Fit memory estimate for n={n}, d={d}: "
          f"{SLCEProjection.estimate_memory(n, d) / 1e6:.1f} MB")

    # --- Ledoit-Wolf shrinkage -------------------------------------------
    print("\n=== Vyntri(shrinkage='ledoit_wolf') ===")
    model2 = Vyntri(seed=42, shrinkage="ledoit_wolf")
    model2.fit(s.train, val=s.val)
    print(f"Data-estimated shrinkage intensity alpha: "
          f"{model2.projection_.shrinkage_alpha_:.4f} (shrinkage_alpha ignored)")

    # --- Honest limits ---------------------------------------------------
    try:
        model.update(s.val)
    except Exception as exc:  # ConfigurationError
        print(f"\nmodel.update() with SLCE raises: {type(exc).__name__}: "
              f"{str(exc)[:100]}...")

    print(f"\nSLCE test accuracy: {model.evaluate(s.test).accuracy:.3f}")
    print(f"Ledoit-Wolf test accuracy: {model2.evaluate(s.test).accuracy:.3f}")


if __name__ == "__main__":
    main()

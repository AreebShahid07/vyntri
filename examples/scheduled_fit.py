"""Vyntri target accuracy & time budget.

    python examples/scheduled_fit.py ./dataset

where ./dataset is a folder-per-class image directory. Scheduled fitting
needs a validation split, so the script creates one with ``split()``.

Demonstrates the deterministic escalation scheduler: ridge on raw frozen
features -> the configured analytic pipeline (FK + shrinkage + ridge) ->
limited head-only gradient refinement. Each stage is validated on the
validation split only; the final test set is never used during fitting.
Every decision is recorded in ``model.metadata_["schedule"]``.
"""

from __future__ import annotations

import sys

from vyntri import Vyntri
from vyntri.data import split


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    s = split(sys.argv[1], train=0.7, test=0.2, seed=42)

    # --- Target accuracy: stop as soon as validation reaches 90% --------
    print("=== fit(target_accuracy=0.90) ===")
    model = Vyntri(seed=42)
    model.fit(s.train, val=s.val, target_accuracy=0.90)
    schedule = model.metadata_["schedule"]
    print(f"Best stage: {schedule['best_name']} "
          f"(validation {schedule['best_accuracy']:.1%}) | "
          f"target reached: {schedule['target_reached']}")
    for stage in schedule["stages"]:
        print(f"  - {stage['name']}: "
              f"acc={stage['accuracy']} skipped={stage['skipped']!r} | "
              f"{stage['decision']}")

    # --- Time budget: at most 30 seconds of adaptation/refinement -------
    print("\n=== fit(max_time_seconds=30) ===")
    model2 = Vyntri(seed=42)
    model2.fit(s.train, val=s.val, max_time_seconds=30)
    schedule2 = model2.metadata_["schedule"]
    print(f"Best stage: {schedule2['best_name']} "
          f"(validation {schedule2['best_accuracy']:.1%}) | "
          f"stages: {len(schedule2['stages'])}")

    # --- Both together --------------------------------------------------
    print("\n=== fit(target_accuracy=0.95, max_time_seconds=30) ===")
    model3 = Vyntri(seed=42)
    model3.fit(s.train, val=s.val, target_accuracy=0.95, max_time_seconds=30)
    schedule3 = model3.metadata_["schedule"]
    print(f"Best stage: {schedule3['best_name']} "
          f"(validation {schedule3['best_accuracy']:.1%}) | "
          f"target reached: {schedule3['target_reached']} | "
          f"ladder time: {schedule3['total_s']:.1f}s")

    # --- The decision log is part of the saved model --------------------
    model3.save("scheduled.vyntri")
    print("\nSaved scheduled.vyntri -- the schedule survives save/load.")


if __name__ == "__main__":
    main()

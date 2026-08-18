"""Vyntri backbone auto-selection (v0.7, Master spec §12, §54, §64).

    python examples/auto_backbone.py ./dataset

Demonstrates ``Vyntri(backbone="auto")``: every registered backbone is
scored cheaply with LogME on frozen features (cached), the top-k are
validated with the configured analytic pipeline on the validation split,
and the winner is selected validation-only (the final test split is never
inspected) and refit on train + validation.
"""

from __future__ import annotations

import sys

from vyntri import Vyntri


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    dataset = sys.argv[1]

    # --- One-call auto selection + fit -----------------------------------
    print("=== Vyntri(backbone='auto').fit(...) ===")
    model = Vyntri(seed=42, backbone="auto")
    model.fit(dataset)
    selection = model.metadata_["selection"]
    print(f"Selected: {selection['selected']} "
          f"(validation {selection['selected_accuracy']:.1%})")
    print(f"Ranked: {selection['ranked']}")
    print(f"Scores (LogME): {selection['scores']}")

    # --- Advanced mode: select without fitting ---------------------------
    print("\n=== model.select_backbone(...) ===")
    probe = Vyntri(seed=42)
    result = probe.select_backbone(dataset, top_k=2)
    print(f"Selected: {result.selected}")
    print(f"Validated top-{result.top_k}: {result.validation_accuracies}")
    print(f"Refit on train+val: acc={result.refit_val_acc} "
          f"({result.refit_s}s) [transparency, never used for selection]")
    print(f"Selection timing: {result.timings}")
    print("(select_backbone does not fit the model -- state is still "
          f"{probe.state!r})")


if __name__ == "__main__":
    main()

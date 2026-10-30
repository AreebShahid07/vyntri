"""Vyntri backbone auto-selection.

    python examples/auto_backbone.py ./dataset

where ./dataset is either a folder-per-class image directory or an explicit
layout with ``train/``, ``val/`` (and optionally ``test/``) subfolders.

Demonstrates ``Vyntri(backbone="auto")``: each candidate backbone is scored
cheaply with LogME on frozen features (cached), the top-k are validated with
the configured analytic pipeline on the validation split, and the winner is
selected validation-only (the final test split is never inspected) and refit
on train + validation.

``candidates`` limits the search; omit it to consider every registered
backbone (each one's pretrained weights are downloaded on first use).
"""

from __future__ import annotations

import sys

from vyntri import Vyntri
from vyntri.data import detect_layout, split

CANDIDATES = ["mobilenet_v3_small", "resnet18"]


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    dataset = sys.argv[1]
    explicit = detect_layout(dataset).kind == "explicit"

    # --- One-call auto selection + fit -----------------------------------
    print("=== Vyntri(backbone='auto').fit(...) ===")
    model = Vyntri(seed=42, backbone="auto", candidates=CANDIDATES)
    if explicit:
        model.fit(dataset)  # uses train/ and val/ automatically
    else:
        s = split(dataset, train=0.7, test=0.2, seed=42)
        model.fit(s.train, val=s.val)
    selection = model.metadata_["selection"]
    print(f"Selected: {selection['selected']} "
          f"(validation {selection['selected_accuracy']:.1%})")
    print(f"Ranked: {selection['ranked']}")
    print(f"Scores (LogME): {selection['scores']}")

    # --- Advanced mode: select without fitting ---------------------------
    # select_backbone() reads an explicit layout with train/ and val/ folders.
    if not explicit:
        print("\nSkipping model.select_backbone(): it needs an explicit "
              "train/ + val/ layout on disk.")
        return
    print("\n=== model.select_backbone(...) ===")
    probe = Vyntri(seed=42, backbone="auto", candidates=CANDIDATES)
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

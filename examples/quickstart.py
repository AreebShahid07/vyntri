"""Vyntri quickstart.

    python examples/quickstart.py ./dataset

where ./dataset is a folder-per-class image directory (``dataset/cat/``,
``dataset/dog/``, ...). The script makes a deterministic train/val/test
split, fits on train (validating on val), evaluates on the held-out test
split, and saves the model.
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
    print(f"train={len(s.train)}  val={len(s.val)}  test={len(s.test)}")

    model = Vyntri(seed=42)
    model.fit(s.train, val=s.val)

    result = model.evaluate(s.test)
    print(f"Test accuracy: {result.accuracy:.3f}")
    print(f"Macro F1:      {result.macro_f1:.3f}")

    model.save("model.vyntri")
    print("Saved model.vyntri")


if __name__ == "__main__":
    main()

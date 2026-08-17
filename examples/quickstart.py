"""Vyntri quickstart (Master spec §64).

    python examples/quickstart.py ./dataset ./test

where ./dataset and ./test are folder-per-class image directories.
"""

from __future__ import annotations

import sys

from vyntri import Vyntri


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    dataset = sys.argv[1]
    test = sys.argv[2] if len(sys.argv) > 2 else None

    model = Vyntri()
    model.fit(dataset)

    if test is not None:
        result = model.evaluate(test)
        print(f"Test accuracy: {result.accuracy:.3f}")
        print(f"Macro F1:      {result.macro_f1:.3f}")

    model.save("model.vyntri")
    print("Saved model.vyntri")


if __name__ == "__main__":
    main()

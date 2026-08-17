"""Vyntri continual learning example (v0.2, Master spec §25).

    python examples/continual.py ./initial ./new_data ./test

- fit on ./initial (folder-per-class)
- update with ./new_data (existing and/or new classes)
- evaluate on ./test
"""

from __future__ import annotations

import sys

from vyntri import Vyntri


def main() -> None:
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    initial, new_data = sys.argv[1], sys.argv[2]
    test = sys.argv[3] if len(sys.argv) > 3 else None

    model = Vyntri()
    model.fit(initial)

    result = model.update(new_data)
    print(f"New classes added: {result.new_classes}")
    print(f"Classes now: {result.classes_after}")
    print(f"In-sample accuracy on update batch: {result.in_sample_accuracy:.3f}")

    if test is not None:
        ev = model.evaluate(test)
        print(f"Test accuracy after update: {ev.accuracy:.3f}")

    model.save("model.vyntri")
    print("Saved model.vyntri (with sufficient statistics)")


if __name__ == "__main__":
    main()

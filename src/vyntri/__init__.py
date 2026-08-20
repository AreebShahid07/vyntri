"""Vyntri public library.

Rapid analytic adaptation of pretrained vision representations, CPU-first.

    from vyntri import Vyntri

    model = Vyntri()
    model.fit("./dataset")
    print(model.evaluate("./test").accuracy)
    pred = model.predict("./image.jpg")
    print(pred.label, pred.confidence)

Research foundation lives in the separate ``vyntri-research`` repository.
"""

from .model import Vyntri
from .config import Config
from ._version import __version__

__all__ = ["Vyntri", "Config", "__version__"]

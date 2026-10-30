"""Vyntri public library.

Rapid analytic adaptation of pretrained vision representations, CPU-first.

    from vyntri import Vyntri
    from vyntri.data import split

    s = split("./dataset", train=0.7, test=0.2, seed=42)
    model = Vyntri()
    model.fit(s.train, val=s.val)
    print(model.evaluate(s.test).accuracy)
    pred = model.predict("./image.jpg")
    print(pred.label, pred.confidence)
"""

from .model import Vyntri
from .config import Config
from ._version import __version__

__all__ = ["Vyntri", "Config", "__version__"]

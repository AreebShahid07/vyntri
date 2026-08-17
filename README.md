# Vyntri

**Rapid analytic adaptation of pretrained vision representations, CPU-first.**

Vyntri adapts pretrained image backbones to your classification task in
seconds — without gradient training loops. It extracts frozen features,
applies FK discriminative whitening with diagonal covariance shrinkage, and
solves an analytic ridge classifier in closed form.

```python
from vyntri import Vyntri

model = Vyntri()
model.fit("./dataset")          # folder-per-class, ~1-2 s on a laptop CPU
print(model.evaluate("./test").accuracy)
model.predict("./image.jpg")
```

## Why Vyntri

- **No training loop.** Adaptation is linear algebra — milliseconds to a few
  seconds on CPU, no GPU required.
- **Simple by default, configurable by design.**

```python
model = Vyntri()                              # validated defaults

model = Vyntri(                               # controlled experiment
    backbone="mobilenet_v3_small",
    whitening="fk",
    shrinkage="diagonal",
    shrinkage_alpha=0.25,
    regularization=1e-3,
    projection_dim=32,
    seed=42,
)
```

- **Honest about trade-offs.** Vyntri seeks a better
  accuracy/computation trade-off, not guaranteed maximum accuracy. In the
  reduced-sample regimes it targets, analytic adaptation beats last-layer
  fine-tuning in both speed and accuracy (research evidence, below); in
  regimes where fine-tuning wins, that result is reported, not hidden.

## Installation

```bash
pip install vyntri
```

Requires Python ≥ 3.9. Dependencies: `numpy`, `torch`, `torchvision`,
`pillow`. CPU works out of the box; `device="auto"` uses CUDA when available.
The MobileNetV3-Small pretrained weights download on first use.

## Quick start

**Dataset layout** — one folder per class:

```
dataset/
  cat/
    img1.jpg
    img2.jpg
  dog/
    img1.jpg
```

Or explicit splits:

```
dataset/
  train/cat/...
  val/cat/...
  test/cat/...
```

**Fit, evaluate, predict:**

```python
from vyntri import Vyntri

model = Vyntri()
model.fit("./dataset")          # single folder -> deterministic 80/20 split
result = model.evaluate("./test")
print(result.accuracy, result.macro_f1, result.confusion_matrix)

model.predict("./cat.jpg")      # -> PredictionResult(label, confidence)
model.predict_batch("./images") # -> BatchPredictionResult (CSV/JSON export)
model.analyze("./dataset")      # cheap dataset inspection, no extraction

model.save("model.vyntri")
model = Vyntri.load("model.vyntri")
```

`fit()` prints a concise summary; `model.summary()` returns the same
information with full timing breakdown. Feature extraction is cached on disk
(keyed by dataset fingerprint + backbone + preprocessing + dtype) — the
second fit of the same data is much faster, and `model.clear_cache()` resets
it. A cache hit/miss is always reported.

**Continual learning (v0.2):**

```python
model.fit("./initial")            # classes: cat, dog
result = model.update("./new_data")  # adds dog examples + a new class: bird
print(result.new_classes)         # -> ["bird"]
```

`update()` maintains sufficient statistics (`X^T X`, per-class sums/counts)
in the raw feature space and re-solves the FK projection and ridge classifier
from them — old raw features are never retained. The result matches a joint
refit over all data (measured, V3 Stage 7); updates are order-invariant and
handle mixed old/new class batches. It does *not* claim "zero forgetting":
per-task accuracy can shift because the joint solution legitimately
re-allocates boundaries as classes arrive. Memory note: the statistics are
`O(d²)`, so they beat raw features when `n >> d` and are larger at `n < d`.

## Features (v0.1)

| Area | What |
|---|---|
| Data | folder-per-class and explicit train/val/test layouts, deterministic hash-based stratified split, tiny-class handling |
| Backbone | MobileNetV3-Small (frozen, ImageNet pretrained) |
| Whitening | FK/discriminative whitening with eigenvalue flooring (float64-stable) |
| Shrinkage | diagonal covariance shrinkage (`shrinkage_alpha`) |
| Classifier | analytic ridge, float64 solve, condition diagnostics |
| Evaluation | accuracy, macro/weighted F1, balanced accuracy, confusion matrix |
| Persistence | `.vyntri` zip (JSON + npy) — schema-versioned, no pickle on load |
| Continual | `update()` via sufficient statistics; stable class registry; sequential == joint (measured) |
| Reproducibility | `seed`, resolved config stored with the model |

**Not in v0.2 (roadmap):** advanced configuration layer (v0.3), ResNet18/50
(v0.4), gradient fine-tuning (`fine_tune`, v0.5), target/time scheduling
(v0.6), automatic backbone selection (v0.7), advanced analytic methods
(v0.8). Calling these raises a clear error stating the planned version.

## Configuration

All defaults are documented with provenance:

- `backbone="mobilenet_v3_small"` — chosen for the ordinary-laptop classroom
  use case (V3 research environment: CPU-only).
- `whitening="fk"` + `shrinkage="diagonal"` — the configuration that won the
  V3 research matrix (fk+diag best in 14/20 dataset × backbone cells).
- `regularization=1e-4` — the V3 baseline lambda; a λ sweep is not yet part
  of the research archive, so this is a documented baseline, not a claimed
  optimum.
- `val_fraction=0.2` — deterministic 80/20 train/validation split; V3 used
  60/20/20 including a research test fold.

Advanced controls: `projection_dim`, `dtype`, `eigenvalue_floor`,
`floor_ratio`, `device`, `cache_dir`, `batch_size`, `seed`.

## Research foundation

Vyntri's defaults and design are backed by the experiments in the separate
research repository — **`github.com/AreebShahid07/vyntri-research`** (V3
protocol, 1,571 result rows): the FK + diagonal-shrinkage + analytic-ridge
pipeline, the float32 numerical-stability fixes, the n≈d ridge-collapse
regime, and the fine-tuning comparison are all measured there. The public
library is a clean rebuild around stable interfaces; research-only
algorithms (DS-AL, pooled shrinkage, SLCE, intrinsic-dimension diagnostics,
zero-cost proxies) intentionally stay in the research repository.

## Limitations

- Image classification on folder-per-class data only (no detection /
  segmentation).
- v0.1 ships one backbone; more arrive in v0.4.
- CPU timings are single-machine; relative cost ratios are robust, absolute
  times vary.
- In regimes the research did not cover (very large per-class sample counts,
  distribution shift), fine-tuning may be competitive or better — measured,
  not assumed.

## License

MIT

# Classroom notebooks

Hands-on tutorials for the classroom use case (Master spec §60): a student
trains real classifiers on a personal laptop without writing a training
loop.

| Notebook | Teaches |
|---|---|
| [`01_first_model.ipynb`](01_first_model.ipynb) | the whole workflow: `fit` → `evaluate` → `predict` → `save`/`load` |
| [`02_backbone_comparison.ipynb`](02_backbone_comparison.ipynb) | how the backbone changes the accuracy/time trade-off; `backbone="auto"` |
| [`03_whitening_comparison.ipynb`](03_whitening_comparison.ipynb) | controlled experiments: whitening and shrinkage knobs, same seed |
| [`04_continual_update.ipynb`](04_continual_update.ipynb) | continual learning: `update()` with old + new classes, sequential == joint |

## Prerequisites

```bash
pip install vyntri jupyter
```

Torch and torchvision come with Vyntri; the pretrained backbone weights
download on first use and are then cached. Every notebook runs on CPU.

## Running

```bash
jupyter notebook  # or: jupyter lab
```

Each notebook creates its own small synthetic dataset in the working
directory so it runs end-to-end anywhere — replace it with your own
folder-per-class data (`dataset/cats/...`, `dataset/dogs/...`) to repeat the
lesson on real images.

These notebooks were executed against the released package and are stored
with their outputs. To re-execute them from a source checkout:

```bash
pip install -e ".[dev]" jupyter
PYTHONPATH=$PWD/src jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

Use an absolute `PYTHONPATH` — the kernel's working directory differs from
the repo root, so a relative `src` will not resolve.

## Honest notes for teaching

- Feature extraction is cached: the first run of a notebook extracts
  features (MISS), re-runs hit the cache and are much faster. Comparisons
  that mix cached and uncached runs must say so (spec §10, §47).
- The defaults (`mobilenet_v3_small` + `fk` + `diagonal`) have benchmark
  provenance (V3 research), which is why they are the defaults — not because
  they always win. The comparison notebooks teach *measuring* on your data.
- Vyntri's honest position: it seeks a better accuracy/computation
  trade-off, not guaranteed maximum accuracy (spec §82).

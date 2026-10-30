# Tutorial notebooks

Hands-on tutorials: fit real image classifiers on a laptop CPU without
writing a training loop.

| Notebook | Teaches |
|---|---|
| [`01_first_model.ipynb`](01_first_model.ipynb) | the whole workflow: `split` → `fit` → `evaluate` → `predict` → `save`/`load` |
| [`02_backbone_comparison.ipynb`](02_backbone_comparison.ipynb) | how the backbone changes the accuracy/time trade-off; `backbone="auto"` |
| [`03_whitening_comparison.ipynb`](03_whitening_comparison.ipynb) | controlled experiments: `adaptation` and `shrinkage` settings, same seed |
| [`04_continual_update.ipynb`](04_continual_update.ipynb) | continual learning: `update()` with old + new classes, compared with a joint fit |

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

The notebooks are stored without outputs. To execute them from a source
checkout:

```bash
pip install -e ".[dev]" jupyter
jupyter nbconvert --to notebook --execute --output-dir /tmp/executed notebooks/*.ipynb
```

With an editable install the kernel imports the checkout directly. Without
one, set an absolute `PYTHONPATH` to the repository's `src` directory — the
kernel's working directory differs from the repo root, so a relative path
will not resolve.

## Notes for teaching

- Feature extraction is cached: the first run of a notebook extracts
  features (miss), re-runs hit the cache and are much faster. Comparisons
  that mix cached and uncached runs should say so.
- The defaults (`mobilenet_v3_small` + `fk` + `diagonal`) are a starting
  point, not a guarantee. The comparison notebooks teach *measuring* on your
  own data with a validation split, keeping the test split for the final
  check.
- The tiny synthetic datasets are for learning the API; their accuracy
  numbers say nothing about performance on real images.

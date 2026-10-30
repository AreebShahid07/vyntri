# Benchmarks

One stable benchmark: the default analytic pipeline vs two baselines on
identical data.

## `benchmark_pipeline.py`

Builds one deterministic, seeded `train/ val/ test/` layout per seed and runs
every method on it, with the same backbone, pretrained weights,
preprocessing, and hardware:

| Method | What it is |
|---|---|
| Vyntri default (cold) | full `fit()` with a cleared feature cache — the true end-to-end cost (extraction MISS) |
| Vyntri default (warm) | the same fit with a warm cache — adaptation-only accounting (extraction HIT) |
| Frozen-feature ridge | plain NumPy ridge (`solve((XᵀX + λI), XᵀY)`, λ = 1e-4) on raw frozen features — no adaptation, no shrinkage |
| Fine-tune | conventional gradient fine-tuning via `model.fine_tune(scope="last_layer", ...)` — Adam, validation checkpoint selection, same split |

Reports accuracy, macro F1, and per-phase timing (feature extraction /
adaptation / training / evaluation / end-to-end), plus process RSS where
`psutil` is installed.

### Data layout

| `--dataset` | `train/` + `val/` | `test/` |
|---|---|---|
| `cifar10` | per-class subset of the CIFAR-10 training set, 20% held out as `val/` | per-class subset of the CIFAR-10 test set |
| `folder` | copy of `--dataset-dir` (folder-per-class), seeded per-class holdout | seeded 20% per-class holdout |
| `synthetic` | generated solid-color noise images | generated, disjoint |

Built layouts are written under `--data-dir` (default `benchmark_data/`) and
reused on later runs. A layout is reused only if it carries a completion
marker whose per-split file counts still match the files on disk; an
interrupted or modified build is discarded and rebuilt.

### Fairness rules

- Same split: every method reads the same explicit `train/`, `val/` and
  `test/` folders. `fit()` and `fine_tune()` train on `train/` and validate on
  `val/`; the ridge baseline does the same.
- Same backbone and pretrained weights for every method.
- Cache accounting is explicit: the cache is cleared first (cold Vyntri run
  captures the extraction cost), the warm run is a HIT, the ridge baseline
  reuses the same cached features (identical backbone and preprocessing),
  and fine-tuning is a gradient loop that never touches the feature cache.
  Every row is labeled with its cache status.
- The test split is observational only — no method sees it during fitting or
  selection.
- Fine-tuning timing is reported separately from analytic adaptation
  (gradient steps vs closed-form solve).

### Run

```bash
# Representative public data (CIFAR-10, downloads ~170 MB on first use)
python benchmarks/benchmark_pipeline.py --dataset cifar10 --limit 200

# Offline smoke (no dataset download; backbone weights download on first use)
python benchmarks/benchmark_pipeline.py --dataset synthetic --limit 50 --epochs 1

# Multiple seeds + last-block fine-tuning
python benchmarks/benchmark_pipeline.py --dataset cifar10 --limit 500 --seeds 3 --scope last_block
```

`--limit` caps images per class; `--limit 0` uses the full dataset. Results
are printed as a table and written to `benchmark_results.json` with the full
protocol record (config, per-seed results, cache status).

## What this is not

This suite exists to detect regressions, compare default configurations, and
check CPU behavior. Numbers here are indicative for the hardware and data you
run on; they are not state-of-the-art claims.

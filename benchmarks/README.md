# Benchmarks

One stable benchmark (Master spec §46, §74, §81): the default analytic
pipeline vs two baselines on identical data.

## `benchmark_pipeline.py`

Compares, on the **same** dataset folder, deterministic 80/20 stratified
split, backbone, pretrained weights, preprocessing, and hardware:

| Method | What it is |
|---|---|
| Vyntri default (cold) | full `fit()` with a cleared feature cache — the true end-to-end cost (extraction MISS) |
| Vyntri default (warm) | the same fit with a warm cache — adaptation-only accounting (extraction HIT) |
| Frozen-feature ridge | plain NumPy ridge (`solve((XᵀX + λI), XᵀY)`, λ = 1e-4) on raw frozen features — no projection, no shrinkage |
| Fine-tune | conventional gradient fine-tuning via `model.fine_tune(scope="last_layer", ...)` — Adam, validation checkpoint selection, same split |

Reports accuracy, macro F1, and per-phase timing (feature extraction /
projection+adaptation / training / validation / evaluation / end-to-end),
plus peak RSS where `psutil` is installed.

### Fairness rules (§47, §68)

- Same split: all methods use the library's deterministic `stratified_split`
  with the same seed — `fine_tune()` re-derives the identical split.
- Same backbone and pretrained weights for every method.
- Cache accounting is explicit: the cache is cleared first (cold Vyntri run
  captures the shared extraction cost), the warm run is a HIT, the ridge
  baseline reuses the same cached features (identical backbone and
  preprocessing, so the extraction work is provably shared), and
  fine-tuning is a gradient loop that never touches the feature cache.
  Cached and uncached numbers are never compared without labeling them.
- The test split is observational only — no method sees it during fitting or
  selection (§4, §69).
- Fine-tuning timing is reported separately from analytic adaptation
  (gradient steps vs closed-form solve).

### Run

```bash
# Representative public data (CIFAR-10, downloads ~170 MB on first use)
python benchmarks/benchmark_pipeline.py --dataset cifar10 --limit 200

# Offline classroom smoke (no download)
python benchmarks/benchmark_pipeline.py --dataset synthetic --limit 50 --epochs 1

# Serious comparison: multiple seeds + last-block fine-tuning
python benchmarks/benchmark_pipeline.py --dataset cifar10 --limit 500 --seeds 3 --scope last_block
```

`--limit` caps samples per class (train and test); `--limit 0` uses the full
dataset. Results are printed as a table and written to
`benchmark_results.json` with the full protocol record (config, per-seed
results, cache status).

## What this is not

The full five-dataset, four-backbone, multi-seed research campaigns live in
`vyntri-research`. This suite exists to detect regressions, compare default
versions, and verify the classroom/CPU story — numbers here are indicative,
not state-of-the-art claims (§46, §82).

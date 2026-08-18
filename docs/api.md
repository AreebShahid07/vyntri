# API Reference

Complete reference for the Vyntri public API (spec §63).

```python
from vyntri import Vyntri
```

## `Vyntri`

The main user-facing class. Every method is documented with its parameters,
return type, example, and any warnings.

---

### `state` (property)

```python
model.state  # -> str
```

One of `"new"` (no fit yet), `"fitted"`, `"saved"`, or `"loaded"`.

---

### `analyze(dataset)`

```python
model.analyze("./dataset")  # -> AnalysisResult
```

Inspect a dataset folder without fitting. Cheap — no feature extraction,
no pretrained weights loaded.

| Parameter | Type | Description |
|---|---|---|
| `dataset` | `str` | Folder-per-class root or explicit train/val/test root. |

**Returns** `AnalysisResult` with fields:

| Field | Type | Description |
|---|---|---|
| `path` | `str` | Resolved absolute path. |
| `layout` | `str` | `"single"` (folder-per-class) or `"explicit"` (train/val/test). |
| `n_images` | `int` | Total images in the train split (or full single-folder). |
| `n_classes` | `int` | Number of distinct classes. |
| `classes` | `List[str]` | Sorted class names. |
| `class_distribution` | `Dict[str, int]` | Class → image count. |
| `min_class_size` | `int` | Fewest images in any class. |
| `max_class_size` | `int` | Most images in any class. |
| `backbone` | `str` | Currently configured backbone. |
| `split` | `Dict[str, int]` | Resolved train/val (or train/val/test) counts. |
| `image_size_sample` | `List[List[int]]` | `[width, height]` of up to 3 sample images. |
| `warnings` | `List[str]` | Human-readable warnings (tiny classes, missing val folder). |
| `timings` | `Dict[str, float]` | `{"analyze_s": ...}`. |

**Example:**

```python
result = model.analyze("./cats_dogs")
print(f"{result.n_images} images, {result.n_classes} classes")
print(f"backbone: {result.backbone}")
for w in result.warnings:
    print(f"warning: {w}")
```

---

### `fit(dataset, *, target_accuracy, max_time_seconds, progress)`

```python
model.fit("./dataset")                                          # basic
model.fit("./dataset", target_accuracy=0.90)                    # escalate until 90%
model.fit("./dataset", max_time_seconds=60)                     # 60s budget
model.fit("./dataset", target_accuracy=0.90, max_time_seconds=60)  # both
```

Adapt to a folder-per-class dataset (spec §19). The core workflow:

1. Validate dataset → resolve train/val split → load backbone.
2. Extract frozen pretrained features (cached).
3. Fit projection (FK/SLCE/none) → apply shrinkage → fit analytic classifier.
4. Validate on the held-out validation split.
5. Store state.

**No gradient training** unless the escalation scheduler's refinement rung
runs.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `dataset` | `str` | required | Folder-per-class root or explicit train/val/test root. |
| `target_accuracy` | `Optional[float]` | `None` | Stop escalation as soon as a stage reaches this validation accuracy. Must be in `(0, 1]`. |
| `max_time_seconds` | `Optional[float]` | `None` | Budget for the adaptation/refinement ladder (after cached feature extraction). Must be `> 0`. |
| `progress` | `bool` | `True` | Whether to print progress output. |

**Returns** `self` (the fitted `Vyntri` instance).

**Warnings:**

- If `target_accuracy` is given, the cheapest analytic stage always runs so
  a fitted model is always produced.
- `max_time_seconds` budgets the adaptation ladder, not the full
  end-to-end time (feature extraction is reported separately).
- The test split is never used during fitting (spec §4, §69).
- If `backbone="auto"`, selection runs before fitting and the winner is
  validated on the validation split only (spec §12, §54).
- After `fine_tune()`, calling `fit()` again restores the pretrained
  backbone weights and analytic state.

**Example:**

```python
model = Vyntri()
model.fit("./cats_dogs")
print(model.summary())
# Vyntri
# State: fitted
# Backbone: mobilenet_v3_small
# ...
# Validation accuracy: 88.4%
```

---

### `evaluate(test_dataset)`

```python
model.evaluate("./test")  # -> EvaluationResult
```

Evaluate on a test folder. **Never changes model state** (spec §21, §69).
The test split is observational only.

| Parameter | Type | Description |
|---|---|---|
| `test_dataset` | `str` | Test folder-per-class root, or explicit `test/` subfolder. |

**Returns** `EvaluationResult` with fields:

| Field | Type | Description |
|---|---|---|
| `accuracy` | `float` | Overall accuracy in [0, 1]. |
| `macro_f1` | `float` | Macro-averaged F1 score. |
| `weighted_f1` | `float` | Weighted-averaged F1 score. |
| `balanced_accuracy` | `float` | Balanced accuracy (mean recall per class). |
| `confusion_matrix` | `np.ndarray` | Confusion matrix (C × C). |
| `class_names` | `List[str]` | Class names in column/row order. |
| `per_class` | `Dict[str, Dict[str, float]]` | Per-class precision, recall, F1. |
| `n_samples` | `int` | Number of test samples. |
| `timings` | `Dict[str, float]` | `{"evaluate_s": ..., "inference_s": ...}`. |

**Warnings:**

- Raises `EvaluationError` if the test data contains classes the model
  does not know. Do not pass training data here.

**Example:**

```python
result = model.evaluate("./test")
print(f"accuracy: {result.accuracy:.3f}")
print(f"macro F1: {result.macro_f1:.3f}")
print(f"per-class: {result.per_class['cats']}")
```

---

### `predict(image)`

```python
model.predict("./cat.jpg")  # -> PredictionResult
```

Predict the class of a single image (path or PIL image).

| Parameter | Type | Description |
|---|---|---|
| `image` | `str \| Path \| PIL.Image` | Image file path or an already-opened PIL image. |

**Returns** `PredictionResult` with fields:

| Field | Type | Description |
|---|---|---|
| `path` | `str` | File path (or `"<PIL image>"` if given a PIL image). |
| `label` | `str` | Predicted class name. |
| `confidence` | `float` | Confidence in [0, 1]. |

**Warnings:**

- Raises `DatasetError` if the file does not exist.

**Example:**

```python
pred = model.predict("./cat.jpg")
print(f"{pred.label} ({pred.confidence:.2%})")
```

---

### `predict_batch(images, *, out_path)`

```python
model.predict_batch("./images")             # folder of images
model.predict_batch("./images", out_path="predictions.csv")
model.predict_batch(["./a.jpg", "./b.jpg"]) # list of paths
```

Predict a whole folder or list of image paths. Preserves filenames.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `images` | `str \| Path \| List[str \| Path]` | required | Folder path or list of image paths. |
| `out_path` | `Optional[str]` | `None` | Write results to `.csv` or `.json`. |

**Returns** `BatchPredictionResult` with fields:

| Field | Type | Description |
|---|---|---|
| `paths` | `List[str]` | Image paths, sorted. |
| `labels` | `List[str]` | Predicted class per image. |
| `confidences` | `List[float]` | Confidence per image. |
| `timings` | `Dict[str, float]` | `{"predict_batch_s": ...}`. |

Also has `to_csv(path)` and `to_json(path)` convenience methods.

**Warnings:**

- Raises `DatasetError` if no images are found, or if any path does not exist.
- Raises `ConfigurationError` if `out_path` is not `.csv` or `.json`.

**Example:**

```python
batch = model.predict_batch("./test")
for path, label in zip(batch.paths, batch.labels):
    print(f"{path}: {label}")
```

---

### `update(dataset)`

```python
model.update("./new_data")  # -> UpdateResult
```

Add new training data analytically via sufficient statistics (spec §25-27).
Supports existing classes, new classes, and mixed batches. The result
matches a joint refit over all data without retaining old raw features.

| Parameter | Type | Description |
|---|---|---|
| `dataset` | `str` | Folder-per-class root with new training images. |

**Returns** `UpdateResult` with fields:

| Field | Type | Description |
|---|---|---|
| `classes_before` | `List[str]` | Class names before the update. |
| `classes_after` | `List[str]` | Class names after the update. |
| `new_classes` | `List[str]` | Newly added class names (empty if none). |
| `n_samples` | `int` | Number of images processed. |
| `samples_per_class` | `Dict[str, int]` | Class → image count in the update batch. |
| `in_sample_accuracy` | `Optional[float]` | Accuracy on the update batch itself (not held-out — use `evaluate()` for that). |
| `timings` | `Dict[str, float]` | `{"update_s": ..., "adaptation_s": ...}`. |

**Warnings:**

- Raises `FineTuneError` if the model was fine-tuned (sufficient statistics
  describe the original frozen features). Call `fit()` first to restore
  the analytic path.
- Raises `ConfigurationError` if the model has no sufficient statistics.
- Raises `ConfigurationError` if using `whitening="slce"` or
  `shrinkage="ledoit_wolf"` (these methods need data beyond the
  sufficient statistics). Re-fit instead.
- `in_sample_accuracy` is **not** a held-out evaluation.

**Example:**

```python
result = model.update("./new_cats")
print(f"{result.classes_before} -> {result.classes_after}")
print(f"new: {result.new_classes}")
```

---

### `fine_tune(dataset, *, scope, epochs, lr, weight_decay, batch_size, seed, progress)`

```python
model.fine_tune("./dataset")                          # defaults
model.fine_tune("./dataset", scope="last_block", epochs=5)
```

Gradient fine-tuning (v0.5, spec §28, §52). Trains a head (and optionally
part or all of the backbone) using Adam, validating on a held-out split
every epoch and restoring the best-on-validation checkpoint.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `dataset` | `str` | required | Folder-per-class root (same classes as fitted). |
| `scope` | `str` | `"last_layer"` | `"last_layer"`, `"last_block"`, or `"full"`. |
| `epochs` | `int` | `3` | Number of training epochs. Must be ≥ 1. |
| `lr` | `float` | `1e-3` | Adam learning rate. Must be > 0. |
| `weight_decay` | `float` | `1e-4` | Adam weight decay. Must be ≥ 0. |
| `batch_size` | `Optional[int]` | `None` | Override batch size (default from config). |
| `seed` | `Optional[int]` | `None` | Override seed (default from config). |
| `progress` | `bool` | `True` | Whether to print progress output. |

**Returns** `FineTuneResult` with fields:

| Field | Type | Description |
|---|---|---|
| `scope` | `str` | The scope that was used. |
| `epochs` | `int` | Epochs requested. |
| `gradient_steps` | `int` | Total gradient steps taken. |
| `trainable_parameters` | `int` | Number of trainable parameters. |
| `optimizer` | `str` | `"adam"`. |
| `learning_rate` | `float` | The learning rate used. |
| `weight_decay` | `float` | The weight decay used. |
| `best_validation_accuracy` | `Optional[float]` | Best validation accuracy (checkpoint selected). |
| `history` | `List[Dict]` | Per-epoch loss, val accuracy, steps. |
| `timings` | `Dict[str, float]` | `{"training_s": ..., "validation_s": ...}`. |
| `n_train` | `int` | Training samples. |
| `n_val` | `int` | Validation samples. |

**Warnings:**

- After fine-tuning, the analytic projection/classifier state is replaced.
  Call `fit()` to restore the analytic path before `update()`.
- The test split is never used during fine-tuning (spec §4, §69).
- `scope="full"` is expensive and may overfit on small datasets.

**Scopes:**

- `last_layer` — new linear head only, backbone frozen (default).
- `last_block` — head + backbone's last feature block.
- `full` — head + the entire backbone.

**Example:**

```python
ft = model.fine_tune("./train", scope="last_layer", epochs=3)
print(f"trainable params: {ft.trainable_parameters}")
print(f"best val acc: {ft.best_validation_accuracy:.1%}")
result = model.evaluate("./test")  # evaluate the fine-tuned model
```

---

### `save(path)`

```python
model.save("model.vyntri")  # -> str
```

Persist the fitted model to a `.vyntri` zip file (JSON + npy, no pickle
on load). Returns the path written.

| Parameter | Type | Description |
|---|---|---|
| `path` | `str` | File path to write. |

**Returns** `str` — the path written.

**Warnings:**

- Raises an error if the model is not fitted.

**Example:**

```python
model.save("cats_dogs.vyntri")
```

---

### `load(path)` (classmethod)

```python
Vyntri.load("model.vyntri")  # -> Vyntri
```

Load a model saved with `save()`. Reconstructs the backbone, projection,
classifier, and (if present) fine-tuned weights.

| Parameter | Type | Description |
|---|---|---|
| `path` | `str` | Path to a `.vyntri` file. |

**Returns** a new `Vyntri` instance in the `"loaded"` state.

**Warnings:**

- Raises `SerializationError` if the file is corrupt or schema-incompatible.
- The loaded model uses the config it was *fitted* with (spec §18).
  Mutating `model.config` after `load()` affects only the next `fit()`.

**Example:**

```python
model = Vyntri.load("cats_dogs.vyntri")
print(model.predict("./new_cat.jpg"))
```

---

### `clear_cache()`

```python
model.clear_cache()  # -> int
```

Delete all cached features for this model's cache directory.

**Returns** `int` — number of cache entries deleted.

**Example:**

```python
n = model.clear_cache()
print(f"cleared {n} cached entries")
```

---

### `select_backbone(dataset, *, top_k)`

```python
model.select_backbone("./dataset")           # -> SelectionResult
model.select_backbone("./dataset", top_k=3)  # top-3 validation
```

Score, rank, and select a backbone for a dataset (advanced mode, spec §12).
Does **not** fit the model — use `Vyntri(backbone="auto")` with `fit()`
to select and fit in one call.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `dataset` | `str` | required | Folder-per-class dataset to evaluate against. |
| `top_k` | `int` | `2` | Number of top-scored candidates to validate. |

**Returns** `SelectionResult` with fields:

| Field | Type | Description |
|---|---|---|
| `selected` | `str` | The winning backbone name. |
| `scores` | `Dict[str, float]` | LogME score per candidate. |
| `ranked` | `List[str]` | Candidates ranked by LogME (descending). |
| `validated` | `List[Dict]` | Top-k validation results (name, accuracy, validation accuracy). |
| `timings` | `Dict[str, float]` | Extraction and validation times. |

**Warnings:**

- First run extracts features for every candidate (cached after).
- Selection is validation-only: the test split is never inspected (§12, §54).

**Example:**

```python
result = model.select_backbone("./dataset", top_k=2)
print(f"winner: {result.selected}")
for name, score in result.scores.items():
    print(f"  {name}: LogME={score:.3f}")
```

---

### `summary()`

```python
model.summary()  # -> str
```

Human-readable summary of configuration, fitted state, timings, and
metadata. Prints automatically after `fit()`.

**Returns** `str` — multi-line summary.

**Example:**

```python
print(model.summary())
# Vyntri
# State: fitted
# Backbone: mobilenet_v3_small
# ...
```

---

## `Config`

Validated configuration for a Vyntri model. All fields are keyword-only
in the `Vyntri()` constructor (layer 3/4 control).

```python
from vyntri import Vyntri, Config

# Via the constructor (layer 3):
model = Vyntri(backbone="resnet18", whitening="fk", seed=42)

# Direct inspection:
print(model.config)            # shows only non-default values
Config.describe()              # all parameters with docs
model.config.describe_param("shrinkage_alpha")  # one parameter

# JSON round-trip:
cfg_json = model.config.to_json()
restored = Config.from_json(cfg_json)
```

### Configuration fields

| Field | Type | Default | Description |
|---|---|---|---|
| `backbone` | `str` | `"mobilenet_v3_small"` | Backbone name or `"auto"` (v0.7). Options: `"mobilenet_v3_small"`, `"resnet18"`, `"resnet50"`, `"auto"`. |
| `whitening` | `str` | `"fk"` | `"fk"`, `"slce"` (v0.8), or `"none"`. |
| `shrinkage` | `str` | `"diagonal"` | `"diagonal"`, `"ledoit_wolf"` (v0.8), or `"none"`. |
| `shrinkage_alpha` | `float` | `0.5` | Shrinkage intensity in [0, 1]. Ignored when `"ledoit_wolf"`. |
| `regularization` | `float` | `1e-4` | Ridge lambda (> 0). |
| `projection_dim` | `Optional[int]` | `None` | Max discriminative directions. `None` → `min(128, d, C-1)`. |
| `seed` | `int` | `42` | Determinism seed. |
| `device` | `str` | `"auto"` | `"auto"`, `"cpu"`, or `"cuda"`. |
| `dtype` | `str` | `"float32"` | Feature storage dtype (`"float32"` or `"float64"`). |
| `eigenvalue_floor` | `Optional[float]` | `None` | Absolute FK eigenvalue floor. `None` → `floor_ratio * max`. |
| `floor_ratio` | `float` | `1e-4` | Relative FK eigenvalue floor. |
| `cache_dir` | `str` | `".vyntri_cache"` | Feature cache directory. |
| `cache_enabled` | `bool` | `True` | Enable/disable feature caching. |
| `batch_size` | `int` | `32` | Extraction/inference batch size. |
| `num_workers` | `int` | `0` | DataLoader workers. |
| `val_fraction` | `float` | `0.2` | Validation holdout fraction for single-folder layouts. |
| `input_size` | `int` | `224` | Center-crop size for the backbone. |

### Interaction notes

- `shrinkage` applies to the within-class covariance used by FK. With
  `whitening="none"` it has no effect.
- `projection_dim=None` resolves at fit time to `min(128, feature_dim, C-1)`.
- `dtype` is the feature *storage* dtype. Internal solves always promote
  to float64 for numerical stability.
- Changing critical configuration after `fit()` affects only the next
  `fit()`, never the interpretation of the current model (spec §18).

---

## Result dataclasses

All result objects have a `to_dict()` method for JSON serialization.

### `AnalysisResult`

See `analyze()` above.

### `EvaluationResult`

See `evaluate()` above.

### `PredictionResult`

See `predict()` above.

### `BatchPredictionResult`

See `predict_batch()` above. Also has `to_csv(path)` and `to_json(path)`.

### `UpdateResult`

See `update()` above.

### `FineTuneResult`

See `fine_tune()` above.

### `SelectionResult`

See `select_backbone()` above.

---

## Exceptions

All exceptions inherit from `VyntriError` and explain what failed, why it
likely failed, and what the user can change (spec §41).

| Exception | When |
|---|---|
| `VyntriError` | Base class for all Vyntri exceptions. |
| `DatasetError` | Invalid dataset layout, missing images, corrupt files. |
| `SplitError` | Impossible stratified split, invalid fractions. |
| `BackboneError` | Unknown backbone name, failed weight download. |
| `FeatureExtractionError` | Feature extraction failed (corrupt image, OOM). |
| `CacheError` | Cache read/write failure. |
| `ProjectionError` | Projection fitting failed (too few classes, singular matrix). |
| `NumericalError` | Numerical instability detected. |
| `AdaptationError` | Classifier fitting failed. |
| `EvaluationError` | Evaluation failed (unknown classes, empty test set). |
| `SerializationError` | Save/load file corrupt or schema-incompatible. |
| `FineTuneError` | Fine-tuning failed (invalid scope, invalid params). |
| `ConfigurationError` | Invalid or conflicting configuration values. |

**Example:**

```python
from vyntri import Vyntri
from vyntri.exceptions import DatasetError

try:
    model = Vyntri()
    model.fit("./nonexistent")
except DatasetError as e:
    print(f"dataset problem: {e}")
```

---

## Module exports

```python
from vyntri import Vyntri, Config, __version__
```

| Name | Description |
|---|---|
| `Vyntri` | Main model class. |
| `Config` | Validated configuration dataclass. |
| `__version__` | Package version string (e.g., `"1.0.0"`). |

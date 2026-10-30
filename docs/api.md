# API Reference

Reference for the Vyntri public API.

```python
from vyntri import Vyntri, Config
from vyntri.data import split
```

## Dataset layouts

Vyntri reads two on-disk layouts:

- **Folder-per-class**: `root/<class>/<image>`. Passing such a folder to
  `fit()` trains on every image with no validation split. Use
  `vyntri.data.split()` to carve deterministic train/val/test subsets from it.
- **Explicit**: `root/train/<class>/...`, `root/val/<class>/...`,
  `root/test/<class>/...`. `fit()` trains on `train/` and validates on
  `val/`; `evaluate()` reads `test/`.

### `split(dataset, *, train, val, test, seed)`

```python
s = split("./dataset", train=0.7, test=0.2, seed=42)   # val = remainder (0.1)
s.train, s.val, s.test     # FolderDataset subsets
s.counts                   # per-split image counts
```

Deterministic, hash-based stratified split of a folder-per-class dataset.
`val` defaults to `1 - train - test`. Raises `SplitError` if the path is
already an explicit layout or the fractions are invalid.

**Returns** `SplitResult` with fields `train`, `val`, `test`, `seed`,
`fractions`, `counts`, `manifest`, `class_names`. Pass its members to the
model methods (`fit(s.train, val=s.val)`, `evaluate(s.test)`); `fit()` does
not accept the `SplitResult` object itself.

---

## `Vyntri`

The main user-facing class.

---

### `state` (property)

```python
model.state  # -> str
```

One of `"new"` (no fit yet), `"fitted"`, `"updated"`, `"fine_tuned"`,
`"saved"`, or `"loaded"`. A loaded model reports the state it had when it
was saved (`"loaded"` is used when that is unknown).

---

### `analyze(dataset)`

```python
model.analyze("./dataset")  # -> AnalysisResult
```

Inspect a dataset without fitting. Cheap — no feature extraction, no
pretrained weights loaded.

| Parameter | Type | Description |
|---|---|---|
| `dataset` | `str \| Path \| FolderDataset` | Folder-per-class root, explicit train/val/test root, or a dataset object. |

**Returns** `AnalysisResult` with fields:

| Field | Type | Description |
|---|---|---|
| `path` | `str` | Resolved absolute path. |
| `layout` | `str` | `"folder_per_class"` or `"explicit"` (train/val/test). |
| `n_images` | `int` | Total images in the train split (or the whole folder-per-class set). |
| `n_classes` | `int` | Number of distinct classes. |
| `classes` | `List[str]` | Sorted class names. |
| `class_distribution` | `Dict[str, int]` | Class → image count. |
| `min_class_size` | `int` | Fewest images in any class. |
| `max_class_size` | `int` | Most images in any class. |
| `backbone` | `str` | Currently configured backbone. |
| `split` | `Dict[str, int]` | Resolved split counts. |
| `image_size_sample` | `List[List[int]]` | `[width, height]` of up to 3 sample images. |
| `warnings` | `List[str]` | Human-readable warnings (tiny classes, missing val folder). |
| `timings` | `Dict[str, float]` | `{"analyze_s": ...}`. |

**Example:**

```python
result = model.analyze("./cats_dogs")
print(f"{result.n_images} images, {result.n_classes} classes")
for w in result.warnings:
    print(f"warning: {w}")
```

---

### `fit(train, *, val, target_accuracy, max_time_seconds, progress)`

```python
s = split("./dataset", train=0.7, test=0.2, seed=42)
model.fit(s.train, val=s.val)                                    # basic
model.fit(s.train, val=s.val, target_accuracy=0.90)              # escalate until 90%
model.fit(s.train, val=s.val, max_time_seconds=60)               # 60 s budget
model.fit("./explicit_root")                                     # uses train/ and val/
model.fit("./folder_per_class")                                  # all images, no validation
```

Adapt to a labeled image dataset. The core workflow:

1. Resolve the train (and validation) data → load the backbone.
2. Extract frozen pretrained features (cached).
3. Fit the adaptation (FK / SLCE / none) → apply shrinkage → fit the
   closed-form ridge classifier.
4. Measure accuracy on the validation data, if any.
5. Store state.

**No gradient training** unless the escalation scheduler's refinement stage
runs.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `train` | `str \| Path \| FolderDataset` | required | Training data: a folder-per-class root, an explicit train/val/test root, or a dataset (e.g. `split(...).train`). |
| `val` | `str \| Path \| FolderDataset \| None` | `None` | Validation data. With an explicit-layout root, `val/` is used automatically. |
| `target_accuracy` | `Optional[float]` | `None` | Escalate through the scheduler until a stage reaches this validation accuracy. Must be in `(0, 1]`. Requires validation data. |
| `max_time_seconds` | `Optional[float]` | `None` | Budget for the adaptation/refinement ladder (after feature extraction). Must be `> 0`. Has no effect without validation data. |
| `progress` | `bool` | `True` | Whether to print progress output. |

**Returns** `self` (the fitted `Vyntri` instance).

**Notes:**

- Passing a `SplitResult` directly raises an error; pass `s.train` and
  `val=s.val`.
- Without validation data `validation_accuracy_` is `None`,
  `target_accuracy` and `backbone="auto"` raise `DatasetError`, and
  `max_time_seconds` has no effect (the scheduler needs validation data).
- With the scheduler, the cheapest analytic stage always runs, so a fitted
  model is always produced. `max_time_seconds` budgets the ladder, not the
  full end-to-end time (feature extraction is reported separately).
- The test split is never used during fitting.
- If `backbone="auto"`, selection runs before fitting and the winner is
  chosen on the validation data only.
- After `fine_tune()`, calling `fit()` again restores the pretrained
  backbone weights and analytic state.

**Example:**

```python
model = Vyntri()
s = split("./cats_dogs", train=0.7, test=0.2, seed=42)
model.fit(s.train, val=s.val)
print(model.summary())
```

---

### `evaluate(test_dataset)`

```python
model.evaluate(s.test)              # -> EvaluationResult
model.evaluate("./explicit_root")   # uses test/
model.evaluate("./test_folder")     # folder-per-class test set
```

Evaluate on held-out test data. **Never changes model state.**

| Parameter | Type | Description |
|---|---|---|
| `test_dataset` | `str \| Path \| FolderDataset` | Folder-per-class test set, explicit root (its `test/` is used), or a dataset object. |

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
| `timings` | `Dict[str, float]` | Evaluation timings. |

**Warnings:**

- Raises `EvaluationError` if the test data contains classes the model
  does not know.
- Raises `DatasetError` for an explicit root without `test/`.

**Example:**

```python
result = model.evaluate(s.test)
print(f"accuracy: {result.accuracy:.3f}")
print(f"macro F1: {result.macro_f1:.3f}")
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

### `predict_batch(images, out_path=None)`

```python
model.predict_batch("./images")                          # folder of images
model.predict_batch("./images", out_path="predictions.csv")
model.predict_batch(["./a.jpg", "./b.jpg"])              # list of paths
```

Predict a folder or a list of image paths. Preserves filenames.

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
| `timings` | `Dict[str, float]` | Prediction timings. |

Also has `to_csv(path)` and `to_json(path)` convenience methods.

**Warnings:**

- Raises `DatasetError` if no images are found, or if any path does not exist.
- Raises `ConfigurationError` if `out_path` is not `.csv` or `.json`.
- To predict the images of a `split()` subset, build a list of paths:
  `[str(s.test.root / sid) for sid in s.test.sample_ids]`.

---

### `update(dataset)`

```python
model.update("./new_data")  # -> UpdateResult
```

Add new training data analytically via sufficient statistics. Supports
existing classes, new classes, and mixed batches. The result matches a joint
refit over all data without retaining old raw features.

| Parameter | Type | Description |
|---|---|---|
| `dataset` | `str \| Path \| FolderDataset` | New labeled training images (folder-per-class). |

**Returns** `UpdateResult` with fields:

| Field | Type | Description |
|---|---|---|
| `classes_before` | `List[str]` | Class names before the update. |
| `classes_after` | `List[str]` | Class names after the update. |
| `new_classes` | `List[str]` | Newly added class names (empty if none). |
| `n_samples` | `int` | Number of images processed. |
| `samples_per_class` | `Dict[str, int]` | Class → image count in the update batch. |
| `in_sample_accuracy` | `Optional[float]` | Accuracy on the update batch itself (not held-out — use `evaluate()` for that). |
| `timings` | `Dict[str, float]` | Update timings. |

**Warnings:**

- Raises `FineTuneError` if the model was fine-tuned (sufficient statistics
  describe the original frozen features). Call `fit()` first to restore
  the analytic path.
- Raises `ConfigurationError` if the model has no sufficient statistics.
- Raises `ConfigurationError` with `adaptation="slce"` or
  `shrinkage="ledoit_wolf"` (these need data beyond the sufficient
  statistics). Re-fit instead.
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
model.fine_tune(s)                                     # SplitResult with val
model.fine_tune("./explicit_root", scope="last_block", epochs=5)
```

Gradient fine-tuning. Trains a linear head (and optionally part or all of
the backbone) with Adam, validating every epoch and restoring the
best-on-validation checkpoint.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `dataset` | `SplitResult \| str \| Path` | required | A `SplitResult` with a val subset, or an explicit root with `train/` and `val/`. Classes must match the fitted model. |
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

- Raises `DatasetError` without validation data (a folder-per-class path or
  a bare `FolderDataset` is rejected).
- After fine-tuning, the analytic projection/classifier state is replaced.
  Call `fit()` to restore the analytic path before `update()`.
- The test split is never used during fine-tuning.
- `scope="full"` is expensive and may overfit on small datasets.

**Scopes:**

- `last_layer` — new linear head only, backbone frozen (default).
- `last_block` — head + backbone's last feature block.
- `full` — head + the entire backbone.

**Example:**

```python
ft = model.fine_tune(s, scope="last_layer", epochs=3)
print(f"trainable params: {ft.trainable_parameters}")
print(f"best val acc: {ft.best_validation_accuracy:.1%}")
result = model.evaluate(s.test)
```

---

### `save(path)`

```python
model.save("model.vyntri")  # -> str
```

Persist the fitted model to a `.vyntri` zip file (JSON + `.npy` arrays,
loaded without pickle). Returns the path written. Pretrained backbone
weights are not stored; they are re-created from torchvision on load.
Fine-tuned weights are stored.

**Warnings:**

- Raises an error if the model is not fitted.

---

### `load(path)` (classmethod)

```python
Vyntri.load("model.vyntri")  # -> Vyntri
```

Load a model saved with `save()`. Reconstructs the backbone, projection,
classifier, and (if present) fine-tuned weights.

**Warnings:**

- Raises `SerializationError` if the file is corrupt or schema-incompatible.
- The loaded model uses the config it was *fitted* with. Mutating
  `model.config` after `load()` affects only the next `fit()`.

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

Delete all cached features in this model's cache directory. Returns the
number of cache entries deleted.

---

### `select_backbone(dataset, top_k=2)`

```python
model.select_backbone("./explicit_root")           # -> SelectionResult
model.select_backbone("./explicit_root", top_k=3)
```

Score, rank, and select a backbone (advanced mode). Does **not** fit the
model — use `Vyntri(backbone="auto")` with `fit()` to select and fit in one
call.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `dataset` | `str` | required | Explicit-layout root with `train/` and `val/`. |
| `top_k` | `int` | `2` | Number of top-scored candidates to validate. |

Candidates are `config.candidates` when set (requires `backbone="auto"`),
otherwise all registered backbones.

**Returns** `SelectionResult` with fields:

| Field | Type | Description |
|---|---|---|
| `candidates` | `List[str]` | Backbones considered. |
| `metric` | `str` | Scoring metric (`"logme"`). |
| `scores` | `Dict[str, float]` | LogME score per candidate. |
| `ranked` | `List[str]` | Candidates ranked by LogME (descending). |
| `top_k` | `int` | Number of candidates validated. |
| `validated` | `List[str]` | The top-k candidates that were validated. |
| `validation_accuracies` | `Dict[str, float]` | Validation accuracy per validated candidate. |
| `selected` | `str` | The winning backbone name. |
| `selected_accuracy` | `float` | The winner's validation accuracy. |
| `seed`, `n_train`, `n_val` | | Provenance. |
| `refit_val_acc`, `refit_s` | | Filled when selection runs inside `fit()`. |

**Warnings:**

- Raises `DatasetError` for a folder-per-class path or an explicit root
  without `val/`.
- The first run extracts features for every candidate (cached after).
- Selection is validation-only: the test split is never inspected.

**Example:**

```python
result = model.select_backbone("./explicit_root", top_k=2)
print(f"winner: {result.selected}")
for name, score in result.scores.items():
    print(f"  {name}: LogME={score:.3f}")
```

---

### `summary()`

```python
print(model.summary())  # -> str
```

Human-readable summary of configuration, fitted state, timings, and
metadata. Printed automatically after `fit()`.

---

## `Config`

Validated configuration for a Vyntri model. All fields are keyword
arguments of the `Vyntri()` constructor.

```python
from vyntri import Vyntri, Config

model = Vyntri(backbone="resnet18", adaptation="fk", seed=42)

print(model.config)                               # shows only non-default values
Config.describe()                                 # all parameters with docs
model.config.describe_param("shrinkage_alpha")    # one parameter

cfg_json = model.config.to_json()
restored = Config.from_json(cfg_json)
```

### Configuration fields

| Field | Type | Default | Description |
|---|---|---|---|
| `backbone` | `str` | `"mobilenet_v3_small"` | `"mobilenet_v3_small"`, `"resnet18"`, `"resnet50"`, `"efficientnet_b0"`, `"convnext_tiny"`, or `"auto"`. |
| `adaptation` | `str` | `"fk"` | `"fk"`, `"slce"`, or `"none"`. |
| `shrinkage` | `str` | `"diagonal"` | `"diagonal"`, `"ledoit_wolf"`, or `"none"`. |
| `shrinkage_alpha` | `float` | `0.5` | Shrinkage intensity in [0, 1]. Ignored with `"ledoit_wolf"`. |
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
| `candidates` | `Optional[List[str]]` | `None` | Backbones to consider when `backbone="auto"` (only valid with `"auto"`). |
| `input_size` | `int` | `224` | Center-crop size for the backbone. |

### Interaction notes

- `shrinkage` applies to the within-class covariance used by FK. With
  `adaptation="none"` it has no effect.
- `projection_dim=None` resolves at fit time to `min(128, feature_dim, C-1)`.
- `dtype` is the feature *storage* dtype. Internal solves promote to
  float64 for numerical stability.
- Changing configuration after `fit()` affects only the next `fit()`, never
  the interpretation of the current model.

---

## Result dataclasses

All result objects have a `to_dict()` method for JSON serialization:
`AnalysisResult`, `EvaluationResult`, `PredictionResult`,
`BatchPredictionResult` (also `to_csv` / `to_json`), `UpdateResult`,
`FineTuneResult`, and `SelectionResult`. See the corresponding methods above.

---

## Exceptions

All exceptions live in `vyntri.exceptions`, inherit from `VyntriError`, and
explain what failed, why, and what to change.

| Exception | When |
|---|---|
| `VyntriError` | Base class for all Vyntri exceptions. |
| `DatasetError` | Invalid dataset layout, missing images, missing validation data. |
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
    Vyntri().fit("./nonexistent")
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
| `__version__` | Package version string. |

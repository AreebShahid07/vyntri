# Vyntri

**Classify images without training.** Extract features from a pretrained backbone, project them analytically, and classify -- all in 4 lines of Python.

```python
from vyntri import Vyntri

model = Vyntri()
model.fit("./my-dataset")
model.predict("./image.jpg")  # Prediction(label=cat, confidence=0.94)
```

No GPU required. No training loops. No hyperparameters. **~4 seconds** on warm cache.

---

## Table of Contents

- [Why Vyntri?](#why-vyntri)
- [Quick Start](#quick-start)
- [How It Works](#how-it-works)
- [After Fitting](#after-fitting)
- [Configuration](#configuration)
- [Custom Backbones](#custom-backbones)
- [Fine-Tuning](#fine-tuning)
- [API Reference](#api-reference)
- [Examples](#examples)
- [Installation](#installation)

---

## Why Vyntri?

| | Training-based | Vyntri |
|---|---|---|
| **Time to first prediction** | Minutes to hours | ~4 seconds |
| **Data needed** | Hundreds+ per class | Works with 10-50 per class |
| **GPU required** | Essentially yes | No |
| **Hyperparameters to tune** | Dozens | None |
| **Overfitting risk** | High on small data | Mathematically bounded |

Vyntri replaces the training loop with analytic (closed-form) projection and classification. The result is **fast to fit**, **impossible to overfit**, and **works on small datasets** where traditional training fails.

---

## Quick Start

### 1. Prepare your dataset

Organize images into folders by class name:

```
my-dataset/
  cats/
    cat_001.jpg
    cat_002.jpg
  dogs/
    dog_001.jpg
  birds/
    bird_001.jpg
```

**Recommended:** At least 10 images per class for good results.

### 2. Fit and predict

```python
from vyntri import Vyntri

model = Vyntri()
model.fit("./my-dataset")

result = model.predict("./test-photo.jpg")
print(result.label)       # cats
print(result.confidence)  # 0.94
```

### 3. Evaluate on a test set

```python
result = model.evaluate("./my-dataset")
print(result.accuracy)    # 0.91
print(result.report)      # Per-class precision/recall/F1
```

### 4. Save and reload

```python
model.save("./my-model.vyntri")
model = Vyntri.load("./my-model.vyntri")
model.predict("./new-image.jpg")
```

---

## How It Works

```
Image
  |
Pretrained backbone (frozen)    <- extracts features, no training
  |
Analytic projection              <- closed-form dim reduction
  |
Shrinkage estimation             <- stabilizes covariance
  |
Analytic Ridge classifier        <- closed-form weights
  |
Prediction
```

Every step is **analytic** -- mathematically derived, not learned through gradient descent:

- **No overfitting** -- mathematically bounded
- **No GPU needed** -- CPU matrix ops are fast enough
- **No hyperparameters** -- math determines optimal settings
- **Deterministic** -- same data always produces the same model

The pretrained backbone provides general visual features. Vyntri never modifies it -- it only learns the projection and classifier on top.

---

## After Fitting

### Model info

```python
model.classes_           # ["cats", "dogs", "birds"]
model.class_to_idx_      # {"cats": 0, "dogs": 1, "birds": 2}
model.feature_dim_       # 576 (backbone feature dimension)
model.state              # "fitted", "fine_tuned", etc.
```

### Predictions

```python
result = model.predict("./image.jpg")
result.label            # cats
result.confidence       # 0.94
result.all_scores       # {"cats": 0.94, "dogs": 0.04, "birds": 0.02}
```

### Batch predictions

```python
results = model.predict_batch(["./img1.jpg", "./img2.jpg", "./img3.jpg"])
for r in results:
    print(r.label, r.confidence)
```

### Inspect internals

```python
model.config             # Current configuration
model.fitted_config      # Config that produced this fit
model.projection_        # Learned projection matrix
model.classifier_        # Learned classifier weights
model.validation_accuracy_
```

---

## Configuration

```python
from vyntri import Vyntri, Config

config = Config(
    backbone="auto",
    projection="auto",
    target_accuracy=0.85,
    cache_dir="./vyntri-cache",
)
model = Vyntri(config=config)
model.fit("./dataset")
```

```python
Config.describe()  # Prints all available options with descriptions
```

### Key configuration groups

| Group | Options | What they control |
|---|---|---|
| **Backbone** | backbone, backbone_batch_size | Feature extraction model |
| **Projection** | projection, projection_dim, shrinkage | Dim reduction |
| **Classifier** | classifier, lambda_reg | Classification |
| **Validation** | val_fraction, target_accuracy | Validation and early stopping |
| **Cache** | cache_dir, cache_enabled | Feature caching |

---

## Custom Backbones

```python
from torchvision import models
from vyntri import Vyntri, Config

# Use a larger backbone
model = Vyntri(config=Config(backbone=models.resnet50(weights="IMAGENET1K_V1")))
model.fit("./dataset")
```

---

## Fine-Tuning

For the highest accuracy on your specific domain:

```python
model.fit("./dataset")
model.fine_tune(epochs=10, lr=1e-3, scope="last_layer")
```

| Scope | What unfreezes | When to use |
|---|---|---|
| last_layer | Final classification head | Default -- safe, fast |
| last_block | Final feature extraction block | 50+ images/class |
| full | Entire backbone | 1000+ images/class |

**Note:** Fine-tuning requires a GPU for reasonable speed.

---

## API Reference

| Method | Description |
|---|---|
| Vyntri(config=None) | Create model instance |
| model.fit(dataset_path, test_path=None) | Fit on dataset |
| model.predict(image_path) | Classify single image |
| model.predict_batch(image_paths) | Batch classify |
| model.evaluate(dataset_path) | Evaluate on test set |
| model.save(path) / Vyntri.load(path) | Serialize/deserialize |
| model.fine_tune(epochs, lr, scope) | Optional fine-tuning |
| model.analyze() | Report on model state |
| model.clear_cache() | Remove feature cache |

| Property | Description |
|---|---|
| model.classes_ | Class names list |
| model.class_to_idx_ | Class to index mapping |
| model.state | Current model state |
| model.config | Current configuration |
| model.fitted_config | Config used for last fit |
| model.feature_dim_ | Backbone feature dimension |
| model.validation_accuracy_ | Validation accuracy from fit |

---

## Examples

### Image classification

```python
from vyntri import Vyntri

model = Vyntri()
model.fit("./flowers")
print(model.classes_)  # ["daisy", "rose", "sunflower", "tulip"]

result = model.predict("./test-rose.jpg")
print(result.label, result.confidence)
```

### Incremental learning

```python
model = Vyntri()
model.fit("./dataset-v1")
model.update("./dataset-v2")  # Adds new data without forgetting
```

### Comparing backbones

```python
from vyntri import Vyntri, Config

for name, bb in [("mobile", "mobilenet_v3_small"), ("resnet", "resnet50")]:
    model = Vyntri(config=Config(backbone=bb))
    model.fit("./dataset")
    print(name, model.validation_accuracy_)
```

---

## Installation

```bash
pip install vyntri
```

**Requirements:** Python 3.9+, PyTorch, torchvision

**Optional for fine-tuning:** CUDA-capable GPU

---

*Vyntri -- classify images without training.*

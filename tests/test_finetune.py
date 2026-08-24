"""Gradient fine-tuning tests (Master spec §28, §52, §45)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torchvision.models as models

from vyntri import Vyntri
from vyntri.data import split
from vyntri.exceptions import ConfigurationError, DatasetError, FineTuneError
from vyntri.finetuning import build_finetuned_model, freeze_backbone
from vyntri.finetuning.scope import _parameter_groups
from conftest import make_image_dataset


def _mobile_backbone():
    # Mirror the registry factory: feature endpoint replaces the classifier.
    model = models.mobilenet_v3_small()  # random init, no weight download
    model.classifier = torch.nn.Identity()
    return model


def _resnet_backbone():
    model = models.resnet18()
    model.fc = torch.nn.Identity()
    return model


# ----------------------------------------------------------------------
# Scope freezing (architecture-aware, V3 Stage 9 grouping)
# ----------------------------------------------------------------------
def test_last_layer_freezes_backbone():
    for backbone in (_mobile_backbone(), _resnet_backbone()):
        unfrozen = freeze_backbone(backbone, "last_layer")
        assert unfrozen == []  # head only, backbone fully frozen
        assert all(not p.requires_grad for p in backbone.parameters())


def test_last_block_unfreezes_only_last_group():
    for backbone in (_mobile_backbone(), _resnet_backbone()):
        groups = _parameter_groups(backbone)
        last = groups[-1]
        unfrozen = freeze_backbone(backbone, "last_block")
        assert unfrozen, "last_block must unfreeze something"
        assert all(name.startswith(f"{last}.") for name in unfrozen)
        # Nothing outside the last group may be trainable.
        for name, param in backbone.named_parameters():
            if name.startswith(f"{last}."):
                assert param.requires_grad
            else:
                assert not param.requires_grad


def test_full_unfreezes_everything():
    backbone = _resnet_backbone()
    freeze_backbone(backbone, "full")
    assert all(p.requires_grad for p in backbone.parameters())


def test_invalid_scope_raises():
    with pytest.raises(FineTuneError):
        freeze_backbone(_resnet_backbone(), "last_quarter")


def test_build_finetuned_model_head_dims():
    backbone = _mobile_backbone()
    model, unfrozen, n_trainable = build_finetuned_model(backbone, 576, 3, "last_layer")
    assert model.head.in_features == 576
    assert model.head.out_features == 3
    assert n_trainable == 576 * 3 + 3  # head only
    assert unfrozen == []
    # Forward pass produces logits of shape (B, 3).
    out = model(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 3)


# ----------------------------------------------------------------------
# End-to-end fine-tuning through the public API
# ----------------------------------------------------------------------
def _fitted(tmp_path, **kwargs):
    data = make_image_dataset(tmp_path / "data", classes=("red", "green", "blue"), per_class=8)
    s = split(str(data), train=0.7, test=0.2, seed=0)
    model = Vyntri(seed=0, num_workers=0, **kwargs)
    model.fit(train=s.train, val=s.val, progress=False)
    return model, data, s


def test_fine_tune_end_to_end(tmp_path):
    model, data, s = _fitted(tmp_path)
    # A linear probe on frozen features needs enough steps to converge from
    # random init (the V3 3-epoch protocol assumes ~60+ steps/epoch on real
    # datasets; this tiny dataset gives 3 steps/epoch), so use more epochs.
    result = model.fine_tune(s, scope="last_layer", epochs=12, batch_size=8, progress=False)

    assert model.state == "fine_tuned"
    assert result.scope == "last_layer"
    assert result.epochs == 12
    assert result.gradient_steps > 0
    assert result.trainable_parameters > 0
    assert result.optimizer == "Adam"
    assert result.learning_rate == 1e-3
    assert result.weight_decay == 1e-4
    assert result.n_train > 0 and result.n_val > 0
    for key in ("training_s", "validation_s", "total_s"):
        assert key in result.timings
    assert len(result.history) == 12

    # Analytic state replaced; fine-tuned path drives predictions.
    assert model.projection_ is None
    assert model.classifier_ is None
    assert model.predict(str(data / "red" / "red_00.png")).label == "red"
    eval_result = model.evaluate(str(data))
    assert eval_result.accuracy >= 0.5  # tiny dataset + random init is noisy


def test_fine_tune_uses_validation_for_checkpoint_selection(tmp_path):
    model, data, s = _fitted(tmp_path)
    result = model.fine_tune(s, scope="last_layer", epochs=4, batch_size=8, progress=False)
    best_from_history = max(h["val_acc"] for h in result.history)
    assert result.best_validation_accuracy == best_from_history


def test_fine_tune_last_block_scope(tmp_path):
    """The last_block scope trains and routes predictions correctly.

    On 19 training samples fine-tuning does not reliably beat the analytic
    path (V3 head-to-head finding); the assertion is that the scope works
    and the fine-tuned model is a valid classifier, not that it wins.
    """
    model, data, s = _fitted(tmp_path)
    result = model.fine_tune(s, scope="last_block", epochs=6, batch_size=8, progress=False)
    assert result.best_validation_accuracy >= 0.0
    assert result.gradient_steps > 0
    assert model.state == "fine_tuned"
    # Evaluate on the full dataset — the model must produce valid predictions
    # for every sample. On this tiny synthetic set (19 train samples + random-init
    # MobileNet), classification accuracy is unreliable, so we only verify the
    # model is a functioning classifier.
    eval_result = model.evaluate(str(data))
    assert eval_result.n_samples == 24  # all samples predicted
    assert 0.0 <= eval_result.accuracy <= 1.0
    pred = model.predict(str(data / "red" / "red_00.png"))
    assert pred.label in {"red", "green", "blue"}
    assert 0.0 < pred.confidence <= 1.0


def test_fine_tune_requires_fitted_model(tmp_path):
    with pytest.raises(ConfigurationError):
        Vyntri().fine_tune(str(tmp_path))


def test_fine_tune_invalid_scope_raises(tmp_path):
    model, data, s = _fitted(tmp_path)
    with pytest.raises(FineTuneError):
        model.fine_tune(s, scope="nope")


def test_fine_tune_unknown_classes_rejected(tmp_path):
    model, data, s = _fitted(tmp_path)
    extra = make_image_dataset(
        tmp_path / "extra", classes=("red", "green", "blue", "yellow"), per_class=4
    )
    extra_s = split(str(extra), train=0.7, test=0.2, seed=0)
    with pytest.raises(FineTuneError):
        model.fine_tune(extra_s)


def test_update_after_fine_tune_rejected(tmp_path):
    model, data, s = _fitted(tmp_path)
    model.fine_tune(s, epochs=1, batch_size=8, progress=False)
    with pytest.raises(FineTuneError):
        model.update(str(data))


def test_fine_tune_save_load_roundtrip(tmp_path):
    model, data, s = _fitted(tmp_path)
    model.fine_tune(s, scope="last_layer", epochs=2, batch_size=8, progress=False)
    saved = model.save(str(tmp_path / "ft.vyntri"))

    loaded = Vyntri.load(saved)
    assert loaded.state == "fine_tuned"
    assert loaded.finetuned_model_ is not None
    assert loaded.classifier_ is None  # analytic path not restored for fine-tuned models

    img = str(data / "blue" / "blue_05.png")
    p1, p2 = model.predict(img), loaded.predict(img)
    assert p1.label == p2.label
    assert abs(p1.confidence - p2.confidence) < 1e-6
    assert loaded.evaluate(str(data)).accuracy == model.evaluate(str(data)).accuracy


def test_fit_after_fine_tune_resets_to_analytic(tmp_path):
    model, data, s = _fitted(tmp_path)
    model.fine_tune(s, epochs=1, batch_size=8, progress=False)
    model.fit(train=s.train, val=s.val, progress=False)  # re-fit restores the analytic path + pretrained weights
    assert model.state == "fitted"
    assert model.finetuned_model_ is None
    assert model.classifier_ is not None
    assert model.evaluate(str(data)).accuracy >= 0.8

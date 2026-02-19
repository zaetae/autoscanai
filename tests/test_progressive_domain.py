#!/usr/bin/env python3
"""
Tests for Progressive Domain Training Components
==================================================

Model-free tests using tiny synthetic data to verify:
- DiverseModel architecture
- DiverseDataset loading from mixed directory layouts
- Heavy augmentation config validity
- Stage checkpoint save/load
- Evaluation and ECE computation
- Temperature optimization
- Stratified split balance

Author: AutoScanAI Team
"""

import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_progressive_domain import (
    DiverseModel,
    DiverseDataset,
    NumpyEncoder,
    AUGMENTATION_HEAVY,
    NUM_CLASSES,
    CLASS_NAMES,
    compute_ece,
    evaluate,
    optimize_temperature,
    stratified_split,
    train_one_epoch,
    save_checkpoint,
)
from transforms_config import get_train_transforms, get_val_transforms, get_transforms
from dataset import BrainTumorJPEGRaw


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def tiny_model():
    """Create a small DiverseModel for testing."""
    model = DiverseModel(num_classes=NUM_CLASSES)
    return model


@pytest.fixture
def dummy_batch():
    """Create a dummy batch of images and labels."""
    imgs = torch.randn(8, 1, 224, 224)
    labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    return imgs, labels


@pytest.fixture
def temp_image_dir(tmp_path):
    """Create a temporary directory with class folders and dummy images."""
    for cls_name in CLASS_NAMES:
        cls_dir = tmp_path / cls_name
        cls_dir.mkdir()
        for i in range(10):
            img = Image.fromarray(
                np.random.randint(0, 255, (64, 64), dtype=np.uint8), mode="L"
            )
            img.save(cls_dir / f"{cls_name}_{i:03d}.jpg")
    return tmp_path


@pytest.fixture
def temp_diverse_dir(tmp_path):
    """Create a temp dir mimicking data/diverse/ layout."""
    for folder, cls in [
        ("glioma_skulls", 0),
        ("meningioma_skulls", 1),
        ("notumor_diverse", 2),
        ("notumor_skulls", 2),
        ("pituitary_skulls", 3),
    ]:
        d = tmp_path / folder
        d.mkdir()
        for i in range(5):
            img = Image.fromarray(
                np.random.randint(0, 255, (64, 64), dtype=np.uint8), mode="L"
            )
            img.save(d / f"img_{i:03d}.jpg")
    return tmp_path


@pytest.fixture
def temp_class_dir(tmp_path):
    """Create a temp dir mimicking data/diverse_training/train/ layout."""
    root = tmp_path / "class_layout"
    root.mkdir()
    for cls_name in CLASS_NAMES:
        cls_dir = root / cls_name
        cls_dir.mkdir()
        for i in range(8):
            img = Image.fromarray(
                np.random.randint(0, 255, (64, 64), dtype=np.uint8), mode="L"
            )
            img.save(cls_dir / f"{cls_name}_{i:03d}.png")
    return root


# =============================================================================
# TestDiverseModel
# =============================================================================

class TestDiverseModel:
    def test_output_shape(self, tiny_model, dummy_batch):
        imgs, _ = dummy_batch
        with torch.no_grad():
            logits = tiny_model(imgs)
        assert logits.shape == (8, NUM_CLASSES)

    def test_temperature_parameter(self, tiny_model):
        assert hasattr(tiny_model, "temperature")
        assert tiny_model.temperature.requires_grad
        assert tiny_model.temperature.shape == (1,)

    def test_single_channel_input(self, tiny_model):
        """Model accepts 1-channel grayscale input."""
        x = torch.randn(2, 1, 224, 224)
        with torch.no_grad():
            out = tiny_model(x)
        assert out.shape == (2, NUM_CLASSES)

    def test_temperature_scaling_effect(self, tiny_model, dummy_batch):
        """Higher temperature → softer probabilities."""
        imgs, _ = dummy_batch
        tiny_model.eval()
        with torch.no_grad():
            tiny_model.temperature.data.fill_(0.5)
            logits_low_T = tiny_model(imgs)
            probs_low_T = F.softmax(logits_low_T, dim=1)

            tiny_model.temperature.data.fill_(5.0)
            logits_high_T = tiny_model(imgs)
            probs_high_T = F.softmax(logits_high_T, dim=1)

        # Higher T → more uniform → higher entropy
        entropy_low = -(probs_low_T * torch.log(probs_low_T + 1e-8)).sum(dim=1).mean()
        entropy_high = -(probs_high_T * torch.log(probs_high_T + 1e-8)).sum(dim=1).mean()
        assert entropy_high > entropy_low

    def test_gradient_flow(self, tiny_model, dummy_batch):
        """Gradients flow through temperature and backbone."""
        imgs, labels = dummy_batch
        logits = tiny_model(imgs)
        loss = F.cross_entropy(logits, labels)
        loss.backward()

        assert tiny_model.temperature.grad is not None
        assert tiny_model.backbone.conv1.weight.grad is not None


# =============================================================================
# TestDiverseDataset
# =============================================================================

class TestDiverseDataset:
    def test_diverse_dir_layout(self, temp_diverse_dir):
        """Loads from {class}_suffix/ folder layout."""
        ds = DiverseDataset([temp_diverse_dir])
        assert len(ds) == 25  # 5 folders × 5 images

    def test_class_dir_layout(self, temp_class_dir):
        """Loads from standard {class}/ folder layout."""
        ds = DiverseDataset([temp_class_dir])
        assert len(ds) == 32  # 4 classes × 8 images

    def test_mixed_sources(self, temp_diverse_dir, temp_class_dir):
        """Loads from multiple directories."""
        ds = DiverseDataset([temp_diverse_dir, temp_class_dir])
        assert len(ds) == 25 + 32

    def test_correct_labels(self, temp_diverse_dir):
        """Labels map correctly from folder names."""
        ds = DiverseDataset([temp_diverse_dir])
        labels = [l for _, l in ds.samples]
        assert 0 in labels  # glioma
        assert 1 in labels  # meningioma
        assert 2 in labels  # notumor
        assert 3 in labels  # pituitary

    def test_notumor_merges_folders(self, temp_diverse_dir):
        """Both notumor_diverse and notumor_skulls map to label 2."""
        ds = DiverseDataset([temp_diverse_dir])
        notumor_count = sum(1 for _, l in ds.samples if l == 2)
        assert notumor_count == 10  # 5 from notumor_diverse + 5 from notumor_skulls

    def test_with_transform(self, temp_diverse_dir):
        """Transform is applied to loaded images."""
        transform = get_val_transforms()
        ds = DiverseDataset([temp_diverse_dir], transform=transform)
        img, label = ds[0]
        assert isinstance(img, torch.Tensor)
        assert img.shape == (1, 224, 224)
        assert label in range(NUM_CLASSES)

    def test_empty_dir(self, tmp_path):
        """Empty directory produces empty dataset."""
        ds = DiverseDataset([tmp_path])
        assert len(ds) == 0

    def test_nonexistent_dir(self, tmp_path):
        """Non-existent directory is skipped gracefully."""
        ds = DiverseDataset([tmp_path / "doesnt_exist"])
        assert len(ds) == 0


# =============================================================================
# TestStratifiedSplit
# =============================================================================

class TestStratifiedSplit:
    def test_split_sizes(self, temp_image_dir):
        ds = BrainTumorJPEGRaw(str(temp_image_dir))
        train_idx, val_idx = stratified_split(ds, val_fraction=0.2, seed=42)
        assert len(train_idx) + len(val_idx) == len(ds)

    def test_no_overlap(self, temp_image_dir):
        ds = BrainTumorJPEGRaw(str(temp_image_dir))
        train_idx, val_idx = stratified_split(ds, val_fraction=0.2, seed=42)
        assert len(set(train_idx) & set(val_idx)) == 0

    def test_class_balance(self, temp_image_dir):
        """Each class has approximately the right val fraction."""
        ds = BrainTumorJPEGRaw(str(temp_image_dir))
        train_idx, val_idx = stratified_split(ds, val_fraction=0.2, seed=42)

        val_set = set(val_idx)
        for ci in range(NUM_CLASSES):
            class_indices = [i for i, (_, l) in enumerate(ds.samples) if l == ci]
            n_val = sum(1 for i in class_indices if i in val_set)
            # With 10 images per class and 0.2 fraction, expect 2 val each
            assert n_val >= 1

    def test_deterministic(self, temp_image_dir):
        ds = BrainTumorJPEGRaw(str(temp_image_dir))
        t1, v1 = stratified_split(ds, val_fraction=0.2, seed=42)
        t2, v2 = stratified_split(ds, val_fraction=0.2, seed=42)
        assert t1 == t2 and v1 == v2


# =============================================================================
# TestAugmentation
# =============================================================================

class TestAugmentation:
    def test_heavy_augmentation_config_valid(self):
        """AUGMENTATION_HEAVY config produces a valid transform."""
        transform = get_transforms(mode="train", augmentation_config=AUGMENTATION_HEAVY)
        img = Image.fromarray(np.random.randint(0, 255, (256, 256), dtype=np.uint8), mode="L")
        tensor = transform(img)
        assert tensor.shape == (1, 224, 224)

    def test_heavy_augmentation_varies_output(self):
        """Heavy augmentation produces different outputs each call."""
        transform = get_transforms(mode="train", augmentation_config=AUGMENTATION_HEAVY)
        img = Image.fromarray(np.ones((256, 256), dtype=np.uint8) * 128, mode="L")
        results = [transform(img) for _ in range(10)]
        # At least some should differ
        diffs = sum(1 for i in range(1, 10) if not torch.allclose(results[0], results[i]))
        assert diffs >= 5, "Heavy augmentation should produce varied outputs"

    def test_heavy_config_has_all_keys(self):
        """AUGMENTATION_HEAVY has blur, noise, contrast settings."""
        assert AUGMENTATION_HEAVY["motion_blur"]
        assert AUGMENTATION_HEAVY["gaussian_noise"]
        assert AUGMENTATION_HEAVY["color_jitter"]
        assert AUGMENTATION_HEAVY["noise_std"] > 0.05
        assert AUGMENTATION_HEAVY["contrast"] > 0.2


# =============================================================================
# TestEvaluation
# =============================================================================

class TestEvaluation:
    def test_compute_ece_perfect(self):
        """Perfect predictions with matching confidence → ECE ≈ 0."""
        n = 100
        probs = np.zeros((n, NUM_CLASSES))
        labels = np.random.randint(0, NUM_CLASSES, n)
        for i in range(n):
            probs[i, labels[i]] = 0.99
            for j in range(NUM_CLASSES):
                if j != labels[i]:
                    probs[i, j] = 0.01 / (NUM_CLASSES - 1)
        ece = compute_ece(probs, labels)
        assert ece < 0.05

    def test_compute_ece_range(self):
        """ECE is in [0, 1]."""
        n = 100
        probs = np.random.dirichlet(np.ones(NUM_CLASSES), n)
        labels = np.random.randint(0, NUM_CLASSES, n)
        ece = compute_ece(probs, labels)
        assert 0.0 <= ece <= 1.0

    def test_evaluate_returns_all_keys(self, tiny_model, temp_image_dir):
        transform = get_val_transforms()
        ds = BrainTumorJPEGRaw(str(temp_image_dir), transform=transform)
        loader = torch.utils.data.DataLoader(ds, batch_size=8)
        metrics = evaluate(tiny_model, loader, "cpu")
        assert "accuracy" in metrics
        assert "per_class_accuracy" in metrics
        assert "ece" in metrics
        assert "n_samples" in metrics
        assert metrics["n_samples"] == len(ds)


# =============================================================================
# TestTemperatureOptimization
# =============================================================================

class TestTemperatureOptimization:
    def test_returns_positive_T(self, tiny_model, temp_image_dir):
        transform = get_val_transforms()
        ds = BrainTumorJPEGRaw(str(temp_image_dir), transform=transform)
        loader = torch.utils.data.DataLoader(ds, batch_size=8)
        opt_T, nll = optimize_temperature(tiny_model, loader, "cpu")
        assert opt_T > 0
        assert np.isfinite(nll)

    def test_temperature_in_range(self, tiny_model, temp_image_dir):
        transform = get_val_transforms()
        ds = BrainTumorJPEGRaw(str(temp_image_dir), transform=transform)
        loader = torch.utils.data.DataLoader(ds, batch_size=8)
        opt_T, _ = optimize_temperature(tiny_model, loader, "cpu", T_range=(0.1, 5.0))
        assert 0.1 <= opt_T <= 5.0


# =============================================================================
# TestTraining
# =============================================================================

class TestTraining:
    def test_train_one_epoch(self, tiny_model, temp_image_dir):
        transform = get_train_transforms(preset="minimal")
        ds = BrainTumorJPEGRaw(str(temp_image_dir), transform=transform)
        loader = torch.utils.data.DataLoader(ds, batch_size=8)
        optimizer = torch.optim.Adam(tiny_model.parameters(), lr=1e-3)
        loss, acc = train_one_epoch(tiny_model, loader, optimizer, "cpu")
        assert loss > 0
        assert 0.0 <= acc <= 1.0

    def test_loss_decreases_over_epochs(self, tiny_model, temp_image_dir):
        """Loss should generally decrease over a few epochs."""
        transform = get_train_transforms(preset="minimal")
        ds = BrainTumorJPEGRaw(str(temp_image_dir), transform=transform)
        loader = torch.utils.data.DataLoader(ds, batch_size=16)
        optimizer = torch.optim.Adam(tiny_model.parameters(), lr=1e-2)

        losses = []
        for _ in range(5):
            loss, _ = train_one_epoch(tiny_model, loader, optimizer, "cpu")
            losses.append(loss)

        # Last loss should be lower than first (on this tiny overfitting task)
        assert losses[-1] < losses[0]


# =============================================================================
# TestCheckpoint
# =============================================================================

class TestCheckpoint:
    def test_save_and_load(self, tiny_model, tmp_path):
        ckpt_path = tmp_path / "test_ckpt.pth"
        save_checkpoint(tiny_model, ckpt_path, epoch=10, val_acc=0.85, stage=1)
        assert ckpt_path.exists()

        ckpt = torch.load(str(ckpt_path), weights_only=False)
        assert ckpt["epoch"] == 10
        assert ckpt["val_accuracy"] == 0.85
        assert ckpt["stage"] == 1
        assert "model_state_dict" in ckpt
        assert "temperature" in ckpt
        assert "timestamp" in ckpt

    def test_load_into_model(self, tiny_model, tmp_path):
        """Checkpoint can be loaded back into a fresh model."""
        # Modify model weights
        with torch.no_grad():
            tiny_model.temperature.fill_(2.5)

        ckpt_path = tmp_path / "test_ckpt.pth"
        save_checkpoint(tiny_model, ckpt_path, epoch=5, val_acc=0.9, stage=2)

        # Load into fresh model
        new_model = DiverseModel(NUM_CLASSES)
        ckpt = torch.load(str(ckpt_path), weights_only=False)
        new_model.load_state_dict(ckpt["model_state_dict"])
        assert abs(new_model.temperature.item() - 2.5) < 1e-6


# =============================================================================
# TestNumpyEncoder
# =============================================================================

class TestNumpyEncoder:
    def test_numpy_int(self):
        data = {"val": np.int64(42)}
        result = json.dumps(data, cls=NumpyEncoder)
        assert '"val": 42' in result

    def test_numpy_float(self):
        data = {"val": np.float32(3.14)}
        result = json.dumps(data, cls=NumpyEncoder)
        assert "3.14" in result

    def test_numpy_array(self):
        data = {"val": np.array([1, 2, 3])}
        result = json.dumps(data, cls=NumpyEncoder)
        assert "[1, 2, 3]" in result


# =============================================================================
# TestRealData (smoke tests with actual project data)
# =============================================================================

class TestRealData:
    @pytest.mark.skipif(
        not (ROOT / "data" / "Training" / "glioma").exists(),
        reason="Training data not available",
    )
    def test_training_dir_has_all_classes(self):
        ds = BrainTumorJPEGRaw(str(ROOT / "data" / "Training"))
        labels = set(l for _, l in ds.samples)
        assert labels == {0, 1, 2, 3}

    @pytest.mark.skipif(
        not (ROOT / "data" / "diverse" / "glioma_skulls").exists(),
        reason="Diverse data not available",
    )
    def test_diverse_dir_loads(self):
        ds = DiverseDataset([ROOT / "data" / "diverse"])
        assert len(ds) > 0
        labels = set(l for _, l in ds.samples)
        assert len(labels) >= 3  # At least 3 classes

    @pytest.mark.skipif(
        not (ROOT / "data" / "diverse_training" / "train" / "glioma").exists(),
        reason="Diverse training data not available",
    )
    def test_diverse_training_dir_loads(self):
        ds = DiverseDataset([ROOT / "data" / "diverse_training" / "train"])
        assert len(ds) > 0
        labels = set(l for _, l in ds.samples)
        assert labels == {0, 1, 2, 3}

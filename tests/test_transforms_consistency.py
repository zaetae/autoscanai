#!/usr/bin/env python3
"""
Unit Tests for Transform Consistency
=====================================

Ensures that normalization mean/std match exactly across all transform modes
and that training/inference transforms are consistent where they should be.

Run with:
    pytest tests/test_transforms_consistency.py -v

Author: AutoScanAI Team
Date: January 2025
"""

import sys
from pathlib import Path
import pytest
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as T

# Add src to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transforms_config import (
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    NORMALIZE_MEAN_GRAY,
    NORMALIZE_STD_GRAY,
    NORMALIZE_MEAN_RGB,
    NORMALIZE_STD_RGB,
    IMG_SIZE,
    get_transforms,
    get_train_transforms,
    get_val_transforms,
    get_inference_transforms,
    validate_normalization_consistency,
    RandomGaussianNoise,
    AUGMENTATION_STANDARD,
    AUGMENTATION_STRONG,
)


class TestNormalizationConstants:
    """Test normalization constants are correctly defined."""

    def test_grayscale_mean_is_list(self):
        """Mean should be a list for torchvision compatibility."""
        assert isinstance(NORMALIZE_MEAN_GRAY, list)
        assert len(NORMALIZE_MEAN_GRAY) == 1

    def test_grayscale_std_is_list(self):
        """Std should be a list for torchvision compatibility."""
        assert isinstance(NORMALIZE_STD_GRAY, list)
        assert len(NORMALIZE_STD_GRAY) == 1

    def test_grayscale_mean_value(self):
        """Grayscale mean should be 0.485 (ImageNet approximation)."""
        assert NORMALIZE_MEAN_GRAY[0] == pytest.approx(0.485, abs=1e-6)

    def test_grayscale_std_value(self):
        """Grayscale std should be 0.229 (ImageNet approximation)."""
        assert NORMALIZE_STD_GRAY[0] == pytest.approx(0.229, abs=1e-6)

    def test_rgb_mean_values(self):
        """RGB mean should match ImageNet values."""
        expected = [0.485, 0.456, 0.406]
        for actual, exp in zip(NORMALIZE_MEAN_RGB, expected):
            assert actual == pytest.approx(exp, abs=1e-6)

    def test_rgb_std_values(self):
        """RGB std should match ImageNet values."""
        expected = [0.229, 0.224, 0.225]
        for actual, exp in zip(NORMALIZE_STD_RGB, expected):
            assert actual == pytest.approx(exp, abs=1e-6)

    def test_default_uses_grayscale(self):
        """Default NORMALIZE_MEAN/STD should use grayscale values."""
        assert NORMALIZE_MEAN == NORMALIZE_MEAN_GRAY
        assert NORMALIZE_STD == NORMALIZE_STD_GRAY


class TestNormalizationConsistency:
    """Test that all transform modes use consistent normalization."""

    def test_validation_function_passes(self):
        """validate_normalization_consistency should return consistent=True."""
        result = validate_normalization_consistency()
        assert result['consistent'], f"Normalization inconsistent: {result['errors']}"

    def test_inference_normalization(self):
        """Inference transforms should use correct normalization."""
        transforms = get_inference_transforms()
        normalize = self._find_normalize(transforms)

        assert normalize is not None, "Normalize transform not found in inference"
        assert list(normalize.mean) == NORMALIZE_MEAN_GRAY
        assert list(normalize.std) == NORMALIZE_STD_GRAY

    def test_val_normalization(self):
        """Validation transforms should use correct normalization."""
        transforms = get_val_transforms()
        normalize = self._find_normalize(transforms)

        assert normalize is not None, "Normalize transform not found in val"
        assert list(normalize.mean) == NORMALIZE_MEAN_GRAY
        assert list(normalize.std) == NORMALIZE_STD_GRAY

    def test_train_normalization(self):
        """Training transforms should use correct normalization."""
        transforms = get_train_transforms(preset='standard')
        normalize = self._find_normalize(transforms)

        assert normalize is not None, "Normalize transform not found in train"
        assert list(normalize.mean) == NORMALIZE_MEAN_GRAY
        assert list(normalize.std) == NORMALIZE_STD_GRAY

    def test_train_strong_normalization(self):
        """Strong training transforms should use correct normalization."""
        transforms = get_train_transforms(preset='strong')
        normalize = self._find_normalize(transforms)

        assert normalize is not None, "Normalize transform not found in train (strong)"
        assert list(normalize.mean) == NORMALIZE_MEAN_GRAY
        assert list(normalize.std) == NORMALIZE_STD_GRAY

    def test_all_modes_same_normalization(self):
        """All modes should produce same normalization values."""
        modes = ['train', 'val', 'inference', 'test']
        normalizations = []

        for mode in modes:
            aug_config = AUGMENTATION_STANDARD if mode == 'train' else None
            transforms = get_transforms(mode=mode, augmentation_config=aug_config)
            normalize = self._find_normalize(transforms)
            normalizations.append((mode, list(normalize.mean), list(normalize.std)))

        # All should match the first
        expected_mean, expected_std = normalizations[0][1], normalizations[0][2]
        for mode, mean, std in normalizations:
            assert mean == expected_mean, f"Mode '{mode}' has different mean: {mean}"
            assert std == expected_std, f"Mode '{mode}' has different std: {std}"

    def _find_normalize(self, transforms):
        """Find Normalize transform in a Compose."""
        for t in transforms.transforms:
            if isinstance(t, T.Normalize):
                return t
        return None


class TestTransformStructure:
    """Test transform pipeline structure."""

    def test_inference_has_grayscale(self):
        """Inference should convert to grayscale."""
        transforms = get_inference_transforms()
        has_grayscale = any(isinstance(t, T.Grayscale) for t in transforms.transforms)
        assert has_grayscale, "Inference transforms should include Grayscale"

    def test_inference_has_resize(self):
        """Inference should resize to IMG_SIZE."""
        transforms = get_inference_transforms()
        resize = None
        for t in transforms.transforms:
            if isinstance(t, T.Resize):
                resize = t
                break
        assert resize is not None, "Inference transforms should include Resize"
        assert resize.size == (IMG_SIZE, IMG_SIZE)

    def test_inference_has_totensor(self):
        """Inference should convert to tensor."""
        transforms = get_inference_transforms()
        has_totensor = any(isinstance(t, T.ToTensor) for t in transforms.transforms)
        assert has_totensor, "Inference transforms should include ToTensor"

    def test_normalize_is_last(self):
        """Normalize should be the last transform."""
        for mode in ['train', 'val', 'inference']:
            aug_config = AUGMENTATION_STANDARD if mode == 'train' else None
            transforms = get_transforms(mode=mode, augmentation_config=aug_config)
            last_transform = transforms.transforms[-1]
            assert isinstance(last_transform, T.Normalize), \
                f"Mode '{mode}': Last transform should be Normalize, got {type(last_transform)}"

    def test_train_has_augmentations(self):
        """Training with augmentation config should have augmentations."""
        transforms = get_train_transforms(preset='strong')

        # Should have RandomHorizontalFlip
        has_flip = any(isinstance(t, T.RandomHorizontalFlip) for t in transforms.transforms)
        assert has_flip, "Strong training should include RandomHorizontalFlip"

        # Should have RandomResizedCrop
        has_crop = any(isinstance(t, T.RandomResizedCrop) for t in transforms.transforms)
        assert has_crop, "Strong training should include RandomResizedCrop"

        # Should have RandomRotation
        has_rotation = any(isinstance(t, T.RandomRotation) for t in transforms.transforms)
        assert has_rotation, "Strong training should include RandomRotation"

    def test_val_no_augmentations(self):
        """Validation should not have augmentations."""
        transforms = get_val_transforms()

        # Should NOT have RandomHorizontalFlip
        has_flip = any(isinstance(t, T.RandomHorizontalFlip) for t in transforms.transforms)
        assert not has_flip, "Validation should NOT include RandomHorizontalFlip"

        # Should NOT have RandomResizedCrop
        has_crop = any(isinstance(t, T.RandomResizedCrop) for t in transforms.transforms)
        assert not has_crop, "Validation should NOT include RandomResizedCrop"


class TestTransformOutput:
    """Test actual transform output."""

    @pytest.fixture
    def sample_image(self):
        """Create a sample grayscale image."""
        # Create a 256x256 grayscale image with known values
        arr = np.ones((256, 256), dtype=np.uint8) * 128  # mid-gray
        return Image.fromarray(arr, mode='L')

    def test_inference_output_shape(self, sample_image):
        """Inference should produce correct output shape."""
        transforms = get_inference_transforms()
        output = transforms(sample_image)

        assert isinstance(output, torch.Tensor)
        assert output.shape == (1, IMG_SIZE, IMG_SIZE), f"Expected (1, {IMG_SIZE}, {IMG_SIZE}), got {output.shape}"

    def test_train_output_shape(self, sample_image):
        """Training should produce correct output shape."""
        transforms = get_train_transforms(preset='standard')
        output = transforms(sample_image)

        assert isinstance(output, torch.Tensor)
        assert output.shape == (1, IMG_SIZE, IMG_SIZE), f"Expected (1, {IMG_SIZE}, {IMG_SIZE}), got {output.shape}"

    def test_normalized_value_range(self, sample_image):
        """After normalization, values should be reasonable."""
        transforms = get_inference_transforms()
        output = transforms(sample_image)

        # Mid-gray (128/255 = 0.502) normalized with mean=0.485, std=0.229
        # Expected: (0.502 - 0.485) / 0.229 ≈ 0.074
        expected_value = (128/255 - 0.485) / 0.229

        # Allow some tolerance due to resize interpolation
        assert output.mean().item() == pytest.approx(expected_value, abs=0.1), \
            f"Normalized value {output.mean().item()} far from expected {expected_value}"

    def test_train_val_same_normalized_output(self, sample_image):
        """Train and val should produce same normalized output for same image (no augmentation)."""
        # Use minimal augmentation to avoid randomness
        train_transforms = get_transforms(
            mode='train',
            augmentation_config={'horizontal_flip': False}
        )
        val_transforms = get_val_transforms()

        # Set seed for reproducibility
        torch.manual_seed(42)
        train_output = train_transforms(sample_image)

        torch.manual_seed(42)
        val_output = val_transforms(sample_image)

        # Should be identical
        assert torch.allclose(train_output, val_output, atol=1e-5), \
            "Train and val should produce identical output with no augmentation"


class TestRandomGaussianNoise:
    """Test custom RandomGaussianNoise transform."""

    def test_noise_shape_preserved(self):
        """Noise should not change tensor shape."""
        noise = RandomGaussianNoise(p=1.0, std=0.1)
        x = torch.rand(1, 224, 224)
        y = noise(x)
        assert y.shape == x.shape

    def test_noise_changes_values(self):
        """Noise with p=1 should change values."""
        noise = RandomGaussianNoise(p=1.0, std=0.1)
        x = torch.ones(1, 224, 224) * 0.5
        y = noise(x)
        assert not torch.allclose(x, y), "Noise should change values"

    def test_noise_clamped(self):
        """Noisy values should be clamped to [0, 1]."""
        noise = RandomGaussianNoise(p=1.0, std=0.5)  # High std
        x = torch.ones(1, 224, 224) * 0.5
        y = noise(x)
        assert y.min() >= 0, "Values should be >= 0"
        assert y.max() <= 1, "Values should be <= 1"

    def test_noise_probability(self):
        """Noise with p=0 should not change values."""
        noise = RandomGaussianNoise(p=0.0, std=0.1)
        x = torch.ones(1, 224, 224) * 0.5
        y = noise(x)
        assert torch.allclose(x, y), "Noise with p=0 should not change values"


class TestImageSizeConfiguration:
    """Test image size configuration."""

    def test_default_img_size(self):
        """Default image size should be 224."""
        assert IMG_SIZE == 224

    def test_custom_img_size(self):
        """get_transforms should accept custom image size."""
        custom_size = 299
        transforms = get_transforms(mode='inference', img_size=custom_size)

        # Find Resize transform
        resize = None
        for t in transforms.transforms:
            if isinstance(t, T.Resize):
                resize = t
                break

        assert resize is not None
        assert resize.size == (custom_size, custom_size)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

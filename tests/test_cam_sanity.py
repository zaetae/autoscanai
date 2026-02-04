#!/usr/bin/env python3
"""
CAM Sanity Tests
=================

Tests to verify that GradCAM is producing meaningful, class-specific activations:

1. CAM before vs after randomizing final layer weights → correlation must DROP
   - If CAM doesn't change when weights are randomized, it's not using learned features

2. CAM for predicted class vs runner-up class → correlation must be LOW
   - If CAMs are identical for different classes, GradCAM is not class-specific

These tests catch bugs where GradCAM might be returning constant or non-discriminative heatmaps.

Run with:
    pytest tests/test_cam_sanity.py -v

Author: AutoScanAI Team
Date: January 2025
"""

import sys
from pathlib import Path
import copy
import pytest
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import torchvision.transforms as T

# Add src to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model_factory import get_model, load_model, MODELS_DIR
from transforms_config import get_inference_transforms, NORMALIZE_MEAN_GRAY, NORMALIZE_STD_GRAY

# Try to import pytorch_grad_cam
try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    HAS_GRADCAM = True
except ImportError:
    HAS_GRADCAM = False
    GradCAM = None
    ClassifierOutputTarget = None


def compute_correlation(cam1: np.ndarray, cam2: np.ndarray) -> float:
    """
    Compute Pearson correlation between two CAM heatmaps.

    Args:
        cam1: First heatmap (H, W), values in [0, 1]
        cam2: Second heatmap (H, W), values in [0, 1]

    Returns:
        Correlation coefficient in [-1, 1]
    """
    # Flatten
    x = cam1.flatten()
    y = cam2.flatten()

    # Handle constant arrays
    if np.std(x) < 1e-8 or np.std(y) < 1e-8:
        return 0.0  # No correlation if one is constant

    # Pearson correlation
    correlation = np.corrcoef(x, y)[0, 1]

    # Handle NaN (can happen with zero variance)
    if np.isnan(correlation):
        return 0.0

    return correlation


def generate_cam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
    device: str = 'cpu',
) -> np.ndarray:
    """
    Generate GradCAM heatmap for a specific class.

    Args:
        model: PyTorch model
        input_tensor: Input image tensor (1, C, H, W)
        target_class: Target class index for CAM
        device: Device to run on

    Returns:
        CAM heatmap (H, W) with values in [0, 1]
    """
    model = model.to(device)
    model.eval()

    # Enable gradients for CAM
    for p in model.parameters():
        p.requires_grad_(True)

    input_tensor = input_tensor.to(device).requires_grad_(True)

    # Get target layer (last block of layer4 for ResNet)
    target_layers = [model.layer4[-1]]
    targets = [ClassifierOutputTarget(target_class)]

    with GradCAM(model=model, target_layers=target_layers) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]

    return grayscale_cam


def create_test_image(size: int = 224) -> torch.Tensor:
    """Create a synthetic test image tensor."""
    # Create a grayscale image with some structure
    np.random.seed(42)
    arr = np.random.rand(size, size).astype(np.float32)

    # Add a circular pattern in the center (simulating tumor-like structure)
    y, x = np.ogrid[:size, :size]
    center = size // 2
    mask = ((x - center) ** 2 + (y - center) ** 2) < (size // 4) ** 2
    arr[mask] = arr[mask] * 0.5 + 0.5  # Brighter in center

    # Convert to PIL and apply transforms
    arr_uint8 = (arr * 255).astype(np.uint8)
    img = Image.fromarray(arr_uint8, mode='L')

    transform = get_inference_transforms()
    tensor = transform(img).unsqueeze(0)  # Add batch dimension

    return tensor


def randomize_fc_weights(model: nn.Module) -> nn.Module:
    """
    Randomize the final fully-connected layer weights.

    Args:
        model: PyTorch model (ResNet-like with .fc attribute)

    Returns:
        Model with randomized FC weights (modified in place)
    """
    def randomize_linear(module: nn.Module):
        """Recursively find and randomize Linear layers."""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
            return True
        elif isinstance(module, nn.Sequential):
            # Handle Sequential containing Linear (e.g., Dropout + Linear)
            for submodule in module.modules():
                if isinstance(submodule, nn.Linear):
                    nn.init.xavier_uniform_(submodule.weight)
                    if submodule.bias is not None:
                        nn.init.zeros_(submodule.bias)
                    return True
        return False

    if hasattr(model, 'fc'):
        randomize_linear(model.fc)
    elif hasattr(model, 'classifier'):
        randomize_linear(model.classifier)

    return model


@pytest.fixture
def device():
    """Get available device."""
    if torch.cuda.is_available():
        return 'cuda'
    elif torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


@pytest.fixture
def test_model(device):
    """Load or create a test model."""
    # Try to load existing model
    model_path = MODELS_DIR / "autoscanai_resnet18_maxwell_aug_ft_calibrated.pth"

    if model_path.exists():
        model, _, _ = load_model(model_path, num_classes=4, device=device)
    else:
        # Create a fresh model for testing
        model = get_model(backbone='resnet18', num_classes=4, in_channels=1)
        model = model.to(device)

    model.eval()
    return model


@pytest.fixture
def test_image():
    """Create a test image tensor."""
    return create_test_image()


@pytest.mark.skipif(not HAS_GRADCAM, reason="pytorch-grad-cam not installed")
class TestCAMWeightSensitivity:
    """Test that CAM is sensitive to model weights."""

    def test_cam_changes_after_randomizing_fc(self, test_model, test_image, device):
        """
        CAM should change significantly when final layer weights are randomized.

        This verifies that GradCAM is actually using the learned features,
        not just producing a constant or input-dependent-only heatmap.
        """
        # Get prediction with original model
        test_image = test_image.to(device)
        with torch.no_grad():
            output = test_model(test_image)
            pred_class = output.argmax(dim=1).item()

        # Generate CAM with original weights
        cam_original = generate_cam(test_model, test_image, pred_class, device)

        # Make a deep copy and randomize FC weights
        model_randomized = copy.deepcopy(test_model)
        randomize_fc_weights(model_randomized)

        # Generate CAM with randomized weights (same target class)
        cam_randomized = generate_cam(model_randomized, test_image, pred_class, device)

        # Compute correlation
        correlation = compute_correlation(cam_original, cam_randomized)

        # Correlation should DROP significantly (be low)
        # A high correlation would indicate CAM is not using the FC layer properly
        MAX_ALLOWED_CORRELATION = 0.7

        assert correlation < MAX_ALLOWED_CORRELATION, (
            f"CAM correlation after randomizing FC weights is too high: {correlation:.4f}. "
            f"Expected < {MAX_ALLOWED_CORRELATION}. "
            f"This suggests GradCAM is not properly using learned features."
        )

        print(f"\n[PASS] CAM correlation after FC randomization: {correlation:.4f} (< {MAX_ALLOWED_CORRELATION})")

    def test_cam_changes_after_randomizing_conv(self, test_model, test_image, device):
        """
        CAM should change when the target conv layer weights are randomized.
        """
        # Get prediction
        test_image = test_image.to(device)
        with torch.no_grad():
            output = test_model(test_image)
            pred_class = output.argmax(dim=1).item()

        # Generate CAM with original weights
        cam_original = generate_cam(test_model, test_image, pred_class, device)

        # Make a deep copy and randomize layer4 weights
        model_randomized = copy.deepcopy(test_model)
        for module in model_randomized.layer4.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        # Generate CAM with randomized conv weights
        cam_randomized = generate_cam(model_randomized, test_image, pred_class, device)

        # Correlation should be low
        correlation = compute_correlation(cam_original, cam_randomized)

        MAX_ALLOWED_CORRELATION = 0.5  # Even stricter for conv randomization

        assert correlation < MAX_ALLOWED_CORRELATION, (
            f"CAM correlation after randomizing conv weights is too high: {correlation:.4f}. "
            f"Expected < {MAX_ALLOWED_CORRELATION}."
        )

        print(f"\n[PASS] CAM correlation after conv randomization: {correlation:.4f} (< {MAX_ALLOWED_CORRELATION})")


@pytest.mark.skipif(not HAS_GRADCAM, reason="pytorch-grad-cam not installed")
class TestCAMClassSpecificity:
    """Test that CAM is specific to the target class."""

    def test_cam_differs_for_predicted_vs_runnerup(self, test_model, test_image, device):
        """
        CAM for predicted class vs runner-up class should have LOW correlation.

        This verifies that GradCAM is class-specific, not just highlighting
        the same regions regardless of which class we're asking about.
        """
        # Get prediction and probabilities
        test_image = test_image.to(device)
        with torch.no_grad():
            output = test_model(test_image)
            probs = torch.softmax(output, dim=1)[0]

            # Get predicted class and runner-up
            sorted_indices = probs.argsort(descending=True)
            pred_class = sorted_indices[0].item()
            runnerup_class = sorted_indices[1].item()

            pred_prob = probs[pred_class].item()
            runnerup_prob = probs[runnerup_class].item()

        print(f"\n  Predicted class: {pred_class} ({pred_prob:.2%})")
        print(f"  Runner-up class: {runnerup_class} ({runnerup_prob:.2%})")

        # Generate CAM for predicted class
        cam_predicted = generate_cam(test_model, test_image, pred_class, device)

        # Generate CAM for runner-up class
        cam_runnerup = generate_cam(test_model, test_image, runnerup_class, device)

        # Compute correlation
        correlation = compute_correlation(cam_predicted, cam_runnerup)

        # Correlation should be LOW (classes should have different attention patterns)
        MAX_ALLOWED_CORRELATION = 0.85

        assert correlation < MAX_ALLOWED_CORRELATION, (
            f"CAM correlation between predicted ({pred_class}) and runner-up ({runnerup_class}) "
            f"classes is too high: {correlation:.4f}. "
            f"Expected < {MAX_ALLOWED_CORRELATION}. "
            f"This suggests GradCAM is not class-specific."
        )

        print(f"  [PASS] CAM correlation (pred vs runner-up): {correlation:.4f} (< {MAX_ALLOWED_CORRELATION})")

    def test_cam_differs_for_opposite_classes(self, test_model, test_image, device):
        """
        CAM for predicted class vs least likely class should have LOW correlation.
        """
        # Get prediction and probabilities
        test_image = test_image.to(device)
        with torch.no_grad():
            output = test_model(test_image)
            probs = torch.softmax(output, dim=1)[0]

            # Get predicted class and least likely class
            sorted_indices = probs.argsort(descending=True)
            pred_class = sorted_indices[0].item()
            least_likely_class = sorted_indices[-1].item()

            pred_prob = probs[pred_class].item()
            least_prob = probs[least_likely_class].item()

        print(f"\n  Predicted class: {pred_class} ({pred_prob:.2%})")
        print(f"  Least likely class: {least_likely_class} ({least_prob:.2%})")

        # Generate CAMs
        cam_predicted = generate_cam(test_model, test_image, pred_class, device)
        cam_least_likely = generate_cam(test_model, test_image, least_likely_class, device)

        # Compute correlation
        correlation = compute_correlation(cam_predicted, cam_least_likely)

        # Correlation should be very low for opposite classes
        MAX_ALLOWED_CORRELATION = 0.8

        assert correlation < MAX_ALLOWED_CORRELATION, (
            f"CAM correlation between predicted ({pred_class}) and least likely ({least_likely_class}) "
            f"classes is too high: {correlation:.4f}. "
            f"Expected < {MAX_ALLOWED_CORRELATION}."
        )

        print(f"  [PASS] CAM correlation (pred vs least likely): {correlation:.4f} (< {MAX_ALLOWED_CORRELATION})")


@pytest.mark.skipif(not HAS_GRADCAM, reason="pytorch-grad-cam not installed")
class TestCAMNonConstant:
    """Test that CAM produces non-constant outputs."""

    def test_cam_has_variance(self, test_model, test_image, device):
        """
        CAM should have non-trivial variance (not constant).
        """
        test_image = test_image.to(device)
        with torch.no_grad():
            output = test_model(test_image)
            pred_class = output.argmax(dim=1).item()

        cam = generate_cam(test_model, test_image, pred_class, device)

        # CAM should have meaningful variance
        cam_std = cam.std()
        MIN_STD = 0.05

        assert cam_std > MIN_STD, (
            f"CAM has too little variance (std={cam_std:.6f}). "
            f"Expected std > {MIN_STD}. "
            f"This suggests GradCAM is returning near-constant heatmaps."
        )

        print(f"\n[PASS] CAM std: {cam_std:.4f} (> {MIN_STD})")

    def test_cam_not_uniform(self, test_model, test_image, device):
        """
        CAM should not be uniform (should have distinct high/low regions).
        """
        test_image = test_image.to(device)
        with torch.no_grad():
            output = test_model(test_image)
            pred_class = output.argmax(dim=1).item()

        cam = generate_cam(test_model, test_image, pred_class, device)

        # Check that CAM has distinct high and low regions
        # A good CAM should have some pixels near 0 and some near 1
        has_low_values = (cam < 0.3).sum() > 0.1 * cam.size  # At least 10% low
        has_high_values = (cam > 0.7).sum() > 0.05 * cam.size  # At least 5% high

        assert has_low_values, (
            f"CAM has no low-intensity regions. "
            f"Min value: {cam.min():.4f}, fraction < 0.3: {(cam < 0.3).mean():.2%}"
        )

        assert has_high_values, (
            f"CAM has no high-intensity regions. "
            f"Max value: {cam.max():.4f}, fraction > 0.7: {(cam > 0.7).mean():.2%}"
        )

        print(f"\n[PASS] CAM range: [{cam.min():.4f}, {cam.max():.4f}]")
        print(f"  Fraction < 0.3: {(cam < 0.3).mean():.2%}")
        print(f"  Fraction > 0.7: {(cam > 0.7).mean():.2%}")


@pytest.mark.skipif(not HAS_GRADCAM, reason="pytorch-grad-cam not installed")
class TestCAMDeterminism:
    """Test that CAM is deterministic."""

    def test_cam_reproducible(self, test_model, test_image, device):
        """
        Same input should produce same CAM (no randomness in inference).
        """
        test_image = test_image.to(device)
        with torch.no_grad():
            output = test_model(test_image)
            pred_class = output.argmax(dim=1).item()

        # Generate CAM twice
        torch.manual_seed(42)
        cam1 = generate_cam(test_model, test_image, pred_class, device)

        torch.manual_seed(42)
        cam2 = generate_cam(test_model, test_image, pred_class, device)

        # Should be identical
        correlation = compute_correlation(cam1, cam2)

        assert correlation > 0.999, (
            f"CAM is not reproducible. Correlation between runs: {correlation:.6f}. "
            f"Expected > 0.999."
        )

        print(f"\n[PASS] CAM reproducibility correlation: {correlation:.6f}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])

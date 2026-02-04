"""
Regression test for Stage 1 ResNet-50 with real image.
Ensures Stage 1 produces valid, non-random predictions on actual MRI images.
"""

import sys
from pathlib import Path
import numpy as np
from PIL import Image

import torch
import pytest

# Add src to path
ROOT = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(ROOT / "src"))

from stage1_loader import (
    load_stage1_models,
    get_stage1_preprocessing,
    get_class_names,
)


@pytest.fixture(scope="module")
def models():
    """Load Stage 1 models once for all tests."""
    models_dir = ROOT / "models"
    device = torch.device("cpu")
    return load_stage1_models(models_dir, device, verbose=False)


@pytest.fixture(scope="module")
def preprocess():
    """Get preprocessing pipeline."""
    return get_stage1_preprocessing()


@pytest.fixture(scope="module")
def test_image():
    """Load a real test image from uploads."""
    # Try multiple possible test images
    test_paths = [
        ROOT / "uploads" / "BT-MRI_Test_GL_2.jpg",
        ROOT / "uploads" / "BT-MRI_Test_GL_8.jpg",
        ROOT / "uploads" / "BT-MRI_Test_GL_1.jpg",
    ]
    
    for path in test_paths:
        if path.exists():
            return Image.open(path).convert("L")
    
    pytest.skip("No test image found in uploads/")


def run_ensemble_prediction(models, preprocess, image):
    """Run ensemble prediction on an image."""
    device = torch.device("cpu")
    
    # Preprocess
    x = preprocess(image).unsqueeze(0).to(device)
    
    # Ensemble weights
    weights = torch.tensor([2.0, 2.0, 1.0], dtype=torch.float32, device=device)
    weights = weights / weights.sum()
    
    # Run ensemble
    with torch.inference_mode():
        logits_list = []
        for name in ["Maxwell", "Multidomain", "Motion"]:
            model = models[name]["model"]
            T_val = models[name]["T"]
            
            logits = model(x)
            probs_model = torch.softmax(logits / T_val, dim=1)
            logits_list.append(probs_model)
        
        all_probs = torch.stack(logits_list, dim=0)
        w = weights.view(-1, 1, 1)
        ensemble_probs = (all_probs * w).sum(dim=0)[0]
    
    return ensemble_probs.cpu().numpy(), x


def test_output_shape(models, preprocess, test_image):
    """Test that output has correct shape."""
    probs, _ = run_ensemble_prediction(models, preprocess, test_image)
    assert probs.shape == (4,), f"Expected shape (4,), got {probs.shape}"


def test_no_nans(models, preprocess, test_image):
    """Test that output contains no NaN values."""
    probs, _ = run_ensemble_prediction(models, preprocess, test_image)
    assert not np.isnan(probs).any(), "Output contains NaN values"


def test_probabilities_sum_to_one(models, preprocess, test_image):
    """Test that probabilities sum to approximately 1.0."""
    probs, _ = run_ensemble_prediction(models, preprocess, test_image)
    prob_sum = probs.sum()
    assert abs(prob_sum - 1.0) < 0.01, f"Probabilities sum to {prob_sum}, expected ~1.0"


def test_probabilities_in_valid_range(models, preprocess, test_image):
    """Test that all probabilities are in [0, 1] range."""
    probs, _ = run_ensemble_prediction(models, preprocess, test_image)
    assert (probs >= 0).all(), "Some probabilities are negative"
    assert (probs <= 1).all(), "Some probabilities exceed 1.0"


def test_not_uniform_distribution(models, preprocess, test_image):
    """Test that prediction is not uniform (not random)."""
    probs, _ = run_ensemble_prediction(models, preprocess, test_image)
    
    # Calculate entropy
    entropy = -np.sum(probs * np.log(probs + 1e-10))
    max_entropy = -np.log(1.0 / 4)  # Maximum entropy for 4 classes
    
    # Entropy should be less than 90% of maximum (not nearly uniform)
    assert entropy < 0.9 * max_entropy, (
        f"Prediction is too uniform (entropy={entropy:.4f}, max={max_entropy:.4f}). "
        "Model may be producing random predictions."
    )


def test_top_confidence_threshold(models, preprocess, test_image):
    """Test that top prediction has reasonable confidence (>35%)."""
    probs, _ = run_ensemble_prediction(models, preprocess, test_image)
    max_prob = probs.max()
    
    assert max_prob > 0.35, (
        f"Top prediction confidence is {max_prob:.2%}, expected >35%. "
        "Model may not be making confident predictions."
    )


def test_preprocessing_produces_valid_tensor(models, preprocess, test_image):
    """Test that preprocessing produces valid tensor."""
    _, x = run_ensemble_prediction(models, preprocess, test_image)
    
    # Check shape
    assert x.shape == (1, 1, 224, 224), f"Expected shape [1, 1, 224, 224], got {x.shape}"
    
    # Check that tensor is not all zeros or all ones
    assert x.min() < x.max(), "Preprocessed tensor has no variation"
    
    # Check that values are in reasonable range after normalization
    assert -10 < x.min() < 10, f"Tensor min {x.min()} is out of reasonable range"
    assert -10 < x.max() < 10, f"Tensor max {x.max()} is out of reasonable range"


def test_deterministic_prediction(models, preprocess, test_image):
    """Test that running inference twice gives same result."""
    probs1, _ = run_ensemble_prediction(models, preprocess, test_image)
    probs2, _ = run_ensemble_prediction(models, preprocess, test_image)
    
    # Should be exactly the same (deterministic)
    np.testing.assert_array_almost_equal(
        probs1, probs2, decimal=6,
        err_msg="Predictions are not deterministic"
    )


def test_class_names_match_output(models, preprocess, test_image):
    """Test that class names list matches output dimension."""
    class_names = get_class_names()
    probs, _ = run_ensemble_prediction(models, preprocess, test_image)
    
    assert len(class_names) == len(probs), (
        f"Class names has {len(class_names)} entries but output has {len(probs)} dimensions"
    )


def test_prediction_is_valid_class(models, preprocess, test_image):
    """Test that predicted class index is valid."""
    probs, _ = run_ensemble_prediction(models, preprocess, test_image)
    class_names = get_class_names()
    
    pred_idx = int(probs.argmax())
    assert 0 <= pred_idx < len(class_names), (
        f"Predicted index {pred_idx} is out of range [0, {len(class_names)})"
    )


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v", "-s"])

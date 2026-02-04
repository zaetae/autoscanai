"""
Regression test for Stage 1 ResNet-50 model loading and inference.
Ensures models load correctly and produce valid outputs.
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


@pytest.fixture
def models():
    """Load Stage 1 models once for all tests."""
    models_dir = ROOT / "models"
    device = torch.device("cpu")
    return load_stage1_models(models_dir, device, verbose=False)


@pytest.fixture
def preprocess():
    """Get preprocessing pipeline."""
    return get_stage1_preprocessing()


@pytest.fixture
def test_image():
    """Load a test image."""
    test_img_path = ROOT / "uploads" / "BT-MRI_Test_GL_2.jpg"
    if not test_img_path.exists():
        test_img_path = ROOT / "uploads" / "BT-MRI_Test_GL_8.jpg"
    
    if not test_img_path.exists():
        pytest.skip("No test image found")
    
    return Image.open(test_img_path).convert("L")


def test_models_load_successfully(models):
    """Test that all 3 models load without errors."""
    assert "Maxwell" in models
    assert "Multidomain" in models
    assert "Motion" in models
    
    for name, info in models.items():
        assert "model" in info
        assert "T" in info
        assert "sha256" in info
        assert info["model"] is not None
        assert isinstance(info["T"], float)
        assert info["T"] > 0


def test_model_output_shape(models):
    """Test that models produce correct output shape."""
    device = torch.device("cpu")
    dummy_input = torch.randn(1, 1, 224, 224, device=device)
    
    for name, info in models.items():
        model = info["model"]
        with torch.inference_mode():
            output = model(dummy_input)
        
        assert output.shape == (1, 4), f"{name}: Expected shape [1, 4], got {output.shape}"


def test_model_output_no_nan(models):
    """Test that models don't produce NaN values."""
    device = torch.device("cpu")
    dummy_input = torch.randn(1, 1, 224, 224, device=device)
    
    for name, info in models.items():
        model = info["model"]
        with torch.inference_mode():
            output = model(dummy_input)
        
        assert not torch.isnan(output).any(), f"{name}: Output contains NaN values"


def test_temperature_scaling(models):
    """Test that temperature values are reasonable."""
    for name, info in models.items():
        T = info["T"]
        assert 0.1 < T < 5.0, f"{name}: Temperature {T} is outside reasonable range [0.1, 5.0]"


def test_preprocessing_pipeline(preprocess):
    """Test that preprocessing pipeline is configured correctly."""
    # Create a dummy image
    dummy_img = Image.new("L", (256, 256), color=128)
    
    # Apply preprocessing
    tensor = preprocess(dummy_img)
    
    # Check output shape
    assert tensor.shape == (1, 224, 224), f"Expected shape [1, 224, 224], got {tensor.shape}"
    
    # Check that values are normalized (with mean=0.485, std=0.229, gray value 128/255=0.5 becomes ~0.065)
    # For a mid-gray image (128), normalized value = (0.5 - 0.485) / 0.229 ≈ 0.065
    assert -5.0 < tensor.min() < 5.0, f"Normalized values outside expected range: min={tensor.min()}"
    assert -5.0 < tensor.max() < 5.0, f"Normalized values outside expected range: max={tensor.max()}"


def test_class_names_order():
    """Test that class names are in the correct order."""
    class_names = get_class_names()
    
    assert len(class_names) == 4
    assert class_names == ["glioma", "meningioma", "notumor", "pituitary"]


def test_ensemble_prediction(models, preprocess, test_image):
    """Test ensemble prediction on a real image."""
    device = torch.device("cpu")
    
    # Preprocess image
    x = preprocess(test_image).unsqueeze(0).to(device)
    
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
    
    probs = ensemble_probs.cpu().numpy()
    
    # Sanity checks
    assert probs.shape == (4,), f"Expected shape (4,), got {probs.shape}"
    assert not np.isnan(probs).any(), "Probabilities contain NaN"
    assert np.abs(probs.sum() - 1.0) < 0.01, f"Probabilities don't sum to 1.0: {probs.sum()}"
    assert (probs >= 0).all() and (probs <= 1).all(), "Probabilities outside [0, 1] range"


def test_prediction_not_uniform(models, preprocess, test_image):
    """Test that prediction is not uniform (not random)."""
    device = torch.device("cpu")
    
    # Preprocess image
    x = preprocess(test_image).unsqueeze(0).to(device)
    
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
    
    probs = ensemble_probs.cpu().numpy()
    
    # Calculate entropy
    entropy = -np.sum(probs * np.log(probs + 1e-10))
    max_entropy = -np.log(1.0 / 4)  # Maximum entropy for 4 classes
    
    # Prediction should not be nearly uniform (entropy should be < 90% of max)
    assert entropy < 0.9 * max_entropy, f"Prediction is too uniform (entropy={entropy:.4f}, max={max_entropy:.4f})"


def test_prediction_confidence_threshold(models, preprocess, test_image):
    """Test that top prediction has reasonable confidence."""
    device = torch.device("cpu")
    
    # Preprocess image
    x = preprocess(test_image).unsqueeze(0).to(device)
    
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
    
    probs = ensemble_probs.cpu().numpy()
    max_prob = probs.max()
    
    # Top prediction should have at least 30% confidence (not random)
    assert max_prob > 0.30, f"Top prediction confidence too low: {max_prob:.2%}"


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])

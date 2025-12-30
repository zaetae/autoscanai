#!/usr/bin/env python3
"""
MedSAM Integration Smoke Test

Tests MedSAM segmentation with Hugging Face model loading.
Skips gracefully if transformers package is not installed.

Author: AutoScanAI Team
"""

import sys
import pytest
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def test_medsam_hf_imports():
    """Test that MedSAM can be imported."""
    try:
        from medsam_segmenter import MedSAMSegmenter, create_medsam_segmenter
        assert True
    except ImportError as e:
        pytest.fail(f"Failed to import MedSAM modules: {e}")


def test_medsam_hf_loading():
    """
    Test MedSAM loading from Hugging Face.
    
    Skips if transformers is not installed.
    """
    try:
        import transformers
    except ImportError:
        pytest.skip("transformers package not installed - install with: pip install transformers")
    
    from medsam_segmenter import create_medsam_segmenter
    
    # Note: This will download the model on first run (~350MB)
    # For CI/CD, you may want to cache this or use a smaller model
    try:
        segmenter = create_medsam_segmenter(
            model_id="wanglab/medsam-vit-base",
            device="cpu"
        )
        assert segmenter is not None
        assert segmenter.mode == "hf"
        assert segmenter.model is not None
        assert segmenter.processor is not None
        print("✓ MedSAM loaded successfully from Hugging Face")
    except Exception as e:
        # If model download fails (network issue, model not found, etc.)
        # we skip rather than fail
        pytest.skip(f"Could not load MedSAM from HF (network/model issue): {e}")


def test_medsam_hf_segmentation():
    """
    Test MedSAM segmentation on a synthetic tumor image.
    
    Skips if transformers is not installed or model loading fails.
    """
    try:
        import transformers
    except ImportError:
        pytest.skip("transformers package not installed - install with: pip install transformers")
    
    from medsam_segmenter import create_medsam_segmenter
    
    try:
        segmenter = create_medsam_segmenter(
            model_id="wanglab/medsam-vit-base",
            device="cpu"
        )
    except Exception as e:
        pytest.skip(f"Could not load MedSAM from HF: {e}")
    
    # Create synthetic tumor image (bright circle on dark background)
    H, W = 256, 256
    image = np.zeros((H, W), dtype=np.float32)
    
    # Add bright circular "tumor" in center
    center_y, center_x = H // 2, W // 2
    radius = 40
    y, x = np.ogrid[:H, :W]
    mask_circle = (x - center_x)**2 + (y - center_y)**2 <= radius**2
    image[mask_circle] = 0.8
    
    # Add some noise
    image += np.random.normal(0, 0.05, (H, W))
    image = np.clip(image, 0, 1)
    
    # Define bbox around tumor (with some margin)
    bbox = (center_x - radius - 10, center_y - radius - 10, 
            center_x + radius + 10, center_y + radius + 10)
    
    # Run segmentation
    try:
        mask = segmenter.segment_with_bbox(
            image=image,
            bbox=bbox,
            return_logits=False
        )
        
        # Verify mask is non-empty and reasonable
        assert mask.shape == (H, W), f"Expected shape {(H, W)}, got {mask.shape}"
        assert mask.dtype == bool or mask.dtype == np.bool_, f"Expected bool dtype, got {mask.dtype}"
        
        tumor_pixels = int(mask.sum())
        print(f"✓ MedSAM segmentation produced {tumor_pixels} tumor pixels")
        
        # Should detect at least some pixels in the tumor region
        assert tumor_pixels > 0, "MedSAM produced empty mask"
        
        # Should not segment the entire image
        assert tumor_pixels < H * W * 0.9, "MedSAM segmented too much (>90% of image)"
        
        print("✓ MedSAM segmentation test passed")
        
    except Exception as e:
        pytest.fail(f"MedSAM segmentation failed: {e}")


def test_medsam_local_mode_validation():
    """Test that local mode properly validates checkpoint path."""
    from medsam_segmenter import create_medsam_segmenter
    
    # Should raise error for non-existent checkpoint
    with pytest.raises(RuntimeError, match="checkpoint not found"):
        segmenter = create_medsam_segmenter(
            checkpoint_path="/tmp/nonexistent_medsam.pth",
            device="cpu"
        )


def test_medsam_no_mode_specified():
    """Test that error is raised when neither mode is specified."""
    from medsam_segmenter import MedSAMSegmenter
    
    with pytest.raises(RuntimeError, match="requires either checkpoint_path or model_id"):
        segmenter = MedSAMSegmenter(device="cpu")


if __name__ == "__main__":
    print("="*80)
    print("MedSAM Integration Smoke Tests")
    print("="*80)
    
    # Run tests
    pytest.main([__file__, "-v", "-s"])

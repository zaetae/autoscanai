"""
IDH Mutation Predictor

Radiogenomics model for predicting IDH mutation status from MRI imaging.
Optional inference-time predictor with graceful failure handling.
"""

import torch
import torch.nn as nn
import numpy as np
import nibabel as nib
from pathlib import Path
from typing import Optional, Dict, Tuple
import cv2
import logging

from model_factory import get_model, BACKBONE

logger = logging.getLogger(__name__)

# IDH model always uses resnet18 for consistency
IDH_BACKBONE = 'resnet18'


def load_idh_model(checkpoint_path: Optional[str] = None, device: str = "cpu") -> Optional[nn.Module]:
    """
    Load IDH mutation predictor model from checkpoint.

    Args:
        checkpoint_path: Path to model checkpoint file (.pth or .pt)
        device: Device to load model on ("cpu" or "cuda")

    Returns:
        Loaded model if successful, None if checkpoint missing or loading fails

    Never crashes - returns None with graceful failure.
    """
    if checkpoint_path is None or checkpoint_path == "":
        return None

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        return None

    try:
        # Load checkpoint (weights_only=False for PyTorch 2.6+ compatibility with numpy objects)
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

        # Create model architecture using centralized factory
        # IDH is binary classification (2 classes: mutant vs wildtype)
        logger.info(f"Loading IDH model: backbone={IDH_BACKBONE}, num_classes=2")
        model = get_model(backbone=IDH_BACKBONE, num_classes=2, in_channels=1)

        # Load state dict
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)

        model.to(device)
        model.eval()

        logger.info(f"IDH model loaded successfully on {device}")
        return model

    except Exception as e:
        # Graceful failure - return None
        logger.warning(f"Failed to load IDH model: {e}")
        return None


def _extract_tumor_roi(
    image_data: np.ndarray,
    tumor_mask: Optional[np.ndarray] = None,
    target_size: int = 224,
    margin: int = 10
) -> np.ndarray:
    """
    Extract tumor region of interest from image.
    
    Args:
        image_data: 3D MRI volume (H, W, D)
        tumor_mask: Optional 3D tumor mask (H, W, D)
        target_size: Target size for resizing (default 224)
        margin: Margin around bounding box in pixels (default 10)
        
    Returns:
        2D slice with tumor ROI, resized to (target_size, target_size)
    """
    if tumor_mask is not None and np.any(tumor_mask > 0):
        # Find tumor bounding box
        tumor_indices = np.argwhere(tumor_mask > 0)
        
        if len(tumor_indices) > 0:
            min_coords = tumor_indices.min(axis=0)
            max_coords = tumor_indices.max(axis=0)
            
            # Extract central slice (middle of z-axis)
            z_center = (min_coords[2] + max_coords[2]) // 2
            z_center = max(0, min(z_center, image_data.shape[2] - 1))
            
            slice_2d = image_data[:, :, z_center]
            
            # Apply bounding box with margin
            x_min = max(0, min_coords[0] - margin)
            x_max = min(image_data.shape[0], max_coords[0] + margin)
            y_min = max(0, min_coords[1] - margin)
            y_max = min(image_data.shape[1], max_coords[1] + margin)
            
            roi = slice_2d[x_min:x_max, y_min:y_max]
            
            # Resize to target size
            if roi.size > 0:
                roi_resized = cv2.resize(roi, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
                return roi_resized
    
    # Fallback: use central slice of entire image
    z_center = image_data.shape[2] // 2
    slice_2d = image_data[:, :, z_center]
    slice_resized = cv2.resize(slice_2d, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    
    return slice_resized


def predict_idh(
    image_tensor: torch.Tensor,
    tumor_mask: Optional[np.ndarray] = None,
    model: Optional[nn.Module] = None,
    device: str = "cpu"
) -> Dict:
    """
    Predict IDH mutation status from MRI image.
    
    Args:
        image_tensor: Input image tensor (can be 3D volume or 2D slice)
        tumor_mask: Optional tumor mask for ROI extraction
        model: Loaded IDH predictor model (from load_idh_model)
        device: Device for inference ("cpu" or "cuda")
        
    Returns:
        Dictionary containing:
        - idh: "mutant" | "wildtype" | "unknown"
        - idh_prob: float | None (probability of mutant class)
        - supported: bool
        - reason: str
        
    Never crashes - returns safe defaults if model missing or inference fails.
    """
    result = {
        "idh": "unknown",
        "idh_prob": None,
        "supported": False,
        "reason": "No IDH model loaded"
    }
    
    # Check if model is loaded
    if model is None:
        return result
    
    try:
        # Convert tensor to numpy for ROI extraction if needed
        if isinstance(image_tensor, torch.Tensor):
            image_np = image_tensor.cpu().numpy()
        else:
            image_np = np.array(image_tensor)
        
        # Handle different input shapes
        if image_np.ndim == 4:  # (B, C, H, W)
            image_np = image_np[0, 0]  # Take first batch, first channel
        elif image_np.ndim == 3:  # (C, H, W) or (H, W, D)
            if image_np.shape[0] <= 3:  # Likely (C, H, W)
                image_np = image_np[0]
            # else: (H, W, D) volume - keep as is
        
        # Extract ROI
        roi = _extract_tumor_roi(image_np, tumor_mask, target_size=224, margin=10)
        
        # Normalize (same as Stage-1: ImageNet normalization)
        roi_normalized = (roi - roi.mean()) / (roi.std() + 1e-8)
        roi_normalized = (roi_normalized - 0.485) / 0.229
        
        # Convert to tensor (1, 1, 224, 224)
        roi_tensor = torch.from_numpy(roi_normalized).float().unsqueeze(0).unsqueeze(0)
        roi_tensor = roi_tensor.to(device)
        
        # Run inference
        with torch.no_grad():
            outputs = model(roi_tensor)
            probs = torch.softmax(outputs, dim=1)
            
            # Assuming class 0 = wildtype, class 1 = mutant
            mutant_prob = probs[0, 1].item()
            wildtype_prob = probs[0, 0].item()
            
            # Determine prediction (threshold = 0.5)
            if mutant_prob > 0.5:
                idh_status = "mutant"
                confidence = mutant_prob
            else:
                idh_status = "wildtype"
                confidence = wildtype_prob
        
        result = {
            "idh": idh_status,
            "idh_prob": float(mutant_prob),  # Always report mutant probability
            "supported": True,
            "reason": f"IDH prediction successful (confidence: {confidence:.2%})"
        }
        
        return result
        
    except Exception as e:
        result["reason"] = f"IDH prediction failed: {str(e)}"
        return result


def predict_idh_from_nifti(
    image_path: Path,
    tumor_mask_path: Optional[Path] = None,
    model: Optional[nn.Module] = None,
    device: str = "cpu"
) -> Dict:
    """
    Predict IDH mutation status from NIfTI files.
    
    Args:
        image_path: Path to input MRI NIfTI file
        tumor_mask_path: Optional path to tumor mask NIfTI file
        model: Loaded IDH predictor model
        device: Device for inference
        
    Returns:
        Dictionary with IDH prediction results
        
    Convenience wrapper around predict_idh for NIfTI inputs.
    """
    result = {
        "idh": "unknown",
        "idh_prob": None,
        "supported": False,
        "reason": "No IDH model loaded"
    }
    
    if model is None:
        return result
    
    try:
        # Load image
        image_nii = nib.load(str(image_path))
        image_data = image_nii.get_fdata()
        
        # Load tumor mask if provided
        tumor_mask = None
        if tumor_mask_path and tumor_mask_path.exists():
            mask_nii = nib.load(str(tumor_mask_path))
            tumor_mask = mask_nii.get_fdata()
        
        # Run prediction
        result = predict_idh(image_data, tumor_mask, model, device)
        
        return result
        
    except Exception as e:
        result["reason"] = f"Failed to load NIfTI files: {str(e)}"
        return result

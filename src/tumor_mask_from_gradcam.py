#!/usr/bin/env python3
"""
Tumor Mask Generation from GradCAM

Uses GradCAM attention from the trained classifier to localize tumors
in 2D MRI slices. This replaces naive intensity-based thresholding.

Supports:
- Single model GradCAM (ResNet18 or ResNet50)
- Consensus GradCAM (combine multiple models with AND/AVERAGE fusion)

Author: AutoScanAI
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from skimage import filters, morphology
from scipy.ndimage import gaussian_filter, binary_fill_holes, binary_erosion, binary_dilation
import torchvision.transforms as transforms
import logging
import hashlib
import traceback
from typing import Optional, Literal, List, Tuple, Dict, TypedDict, Union
from dataclasses import dataclass, field

from src.model_factory import load_model, get_checkpoint_path, BACKBONE, SUPPORTED_BACKBONES, CAM_TARGET_LAYER, CAM_TARGET_LAYERS
from src.cam_layer_utils import get_cam_target_layer, get_cam_layer_info, auto_pick_last_conv
from src.transform_bookkeeping import (
    TransformRecord,
    create_simple_resize_record,
    inverse_transform_cam,
    verify_cam_alignment
)
from src.cam_methods import compute_cam, compute_cam_metrics, CAM_METHODS, CAMMethod


# =============================================================================
# EDGE-AWARE GUIDED UPSAMPLING
# =============================================================================

def guided_upsample_cam(
    cam_low: np.ndarray,
    guide_image: np.ndarray,
    target_size: Tuple[int, int],
    sigma_spatial: float = 8.0,
    sigma_intensity: float = 0.1
) -> np.ndarray:
    """
    Edge-aware guided upsampling of CAM heatmap using original image as guide.

    This function produces better alignment by:
    1. Upsampling CAM to target size with bicubic interpolation
    2. Applying edge-aware filtering using original image edges as guide
    3. The filter smooths within homogeneous regions but preserves edges

    The approach is similar to guided filtering / joint bilateral filtering.

    Args:
        cam_low: Low-resolution CAM heatmap (e.g., 7x7)
        guide_image: Original grayscale image at target resolution
        target_size: Target (H, W) size
        sigma_spatial: Spatial standard deviation for edge-aware filter
        sigma_intensity: Intensity standard deviation (edge sensitivity)

    Returns:
        cam_refined: Refined CAM at target resolution with better edge alignment
    """
    from skimage.transform import resize as sk_resize
    from scipy.ndimage import gaussian_filter

    # Step 1: Bicubic upsample to target size
    cam_up = sk_resize(cam_low, target_size, order=3, mode='constant',
                       preserve_range=True, anti_aliasing=True)
    cam_up = np.clip(cam_up, 0, None).astype(np.float32)

    # Normalize guide image to [0, 1]
    guide = guide_image.astype(np.float32)
    if guide.ndim == 3:
        guide = np.mean(guide, axis=2)  # Convert to grayscale
    guide_min, guide_max = guide.min(), guide.max()
    if guide_max > guide_min:
        guide = (guide - guide_min) / (guide_max - guide_min)
    else:
        guide = np.zeros_like(guide)

    # Step 2: Compute edge map from guide image using gradient magnitude
    from scipy.ndimage import sobel
    edge_x = sobel(guide, axis=1)
    edge_y = sobel(guide, axis=0)
    edge_mag = np.sqrt(edge_x**2 + edge_y**2)

    # Normalize edge magnitude
    edge_max = edge_mag.max()
    if edge_max > 0:
        edge_mag = edge_mag / edge_max

    # Step 3: Edge-aware smoothing
    # Apply stronger smoothing in flat regions (low edge_mag)
    # Apply weaker smoothing near edges (high edge_mag)

    # Create adaptive smoothing kernel
    # smoothing_weight[y,x] = 1 / (1 + edge_mag[y,x] / sigma_intensity)
    # Higher edge_mag -> lower smoothing weight -> preserve edges
    smoothing_weight = 1.0 / (1.0 + (edge_mag / sigma_intensity) ** 2)

    # Apply Gaussian blur to CAM
    cam_smooth = gaussian_filter(cam_up, sigma=sigma_spatial)

    # Blend original and smoothed based on edge proximity
    # Near edges: keep original upsampled values
    # In flat regions: use smoothed values
    cam_refined = smoothing_weight * cam_smooth + (1 - smoothing_weight) * cam_up

    # Step 4: Normalize result
    cam_refined = np.clip(cam_refined, 0, 1).astype(np.float32)
    if cam_refined.max() > 0:
        cam_refined = cam_refined / cam_refined.max()

    return cam_refined


def map_cam_to_original(
    cam_raw: np.ndarray,
    original_size: Tuple[int, int],
    model_input_size: Tuple[int, int] = (224, 224),
    guide_image: Optional[np.ndarray] = None,
    use_guided_upsample: bool = True,
    sigma_spatial: float = 8.0,
    sigma_intensity: float = 0.1
) -> Tuple[np.ndarray, Dict]:
    """
    Map CAM from feature map resolution to original image resolution with bookkeeping.

    This is the primary function for CAM-to-original mapping that:
    1. Records the transform chain for debugging
    2. Uses inverse transform mapping for accurate alignment
    3. Optionally applies edge-aware guided upsampling

    Args:
        cam_raw: Raw CAM at feature map resolution (e.g., 7x7)
        original_size: (H, W) of original image
        model_input_size: (H, W) of model input (default: (224, 224))
        guide_image: Original image for guided upsampling (optional)
        use_guided_upsample: Use edge-aware guided upsampling (default: True)
        sigma_spatial: Spatial sigma for guided filter
        sigma_intensity: Intensity sigma for guided filter

    Returns:
        (cam_original, mapping_info) where:
            - cam_original: CAM at original image resolution
            - mapping_info: Dict with transform chain info for debugging
    """
    from skimage.transform import resize as sk_resize

    # Record transform chain
    mapping_info = {
        'cam_raw_size': list(cam_raw.shape),
        'model_input_size': list(model_input_size),
        'original_size': list(original_size),
        'method': 'guided_upsample' if use_guided_upsample and guide_image is not None else 'bicubic',
        'steps': []
    }

    # Step 1: Upsample CAM from feature map to model input size (e.g., 7x7 -> 224x224)
    if cam_raw.shape != tuple(model_input_size):
        cam_model = sk_resize(
            cam_raw, model_input_size,
            order=3, preserve_range=True, anti_aliasing=True
        )
        # Normalize
        if cam_model.max() > 0:
            cam_model = cam_model / cam_model.max()
        mapping_info['steps'].append({
            'op': 'upsample_to_model_size',
            'from': list(cam_raw.shape),
            'to': list(model_input_size),
            'interpolation': 'bicubic'
        })
    else:
        cam_model = cam_raw.copy()

    # Step 2: Create transform record for inverse mapping
    transform_record = create_simple_resize_record(original_size, model_input_size)
    mapping_info['transform_record'] = transform_record.to_dict()

    # Step 3: Map from model input size to original size
    if use_guided_upsample and guide_image is not None:
        # Use edge-aware guided upsampling
        cam_original = guided_upsample_cam(
            cam_low=cam_model,
            guide_image=guide_image,
            target_size=original_size,
            sigma_spatial=sigma_spatial,
            sigma_intensity=sigma_intensity
        )
        mapping_info['steps'].append({
            'op': 'guided_upsample_to_original',
            'from': list(model_input_size),
            'to': list(original_size),
            'sigma_spatial': sigma_spatial,
            'sigma_intensity': sigma_intensity
        })
    else:
        # Use standard inverse transform (bicubic resize)
        cam_original = inverse_transform_cam(cam_model, transform_record, interpolation='bicubic')
        mapping_info['steps'].append({
            'op': 'inverse_transform_to_original',
            'from': list(model_input_size),
            'to': list(original_size),
            'interpolation': 'bicubic'
        })

    # Normalize final result
    cam_original = np.clip(cam_original, 0, 1).astype(np.float32)
    if cam_original.max() > 0:
        cam_original = cam_original / cam_original.max()

    # Verify alignment
    mapping_info['final_cam_size'] = list(cam_original.shape)
    mapping_info['aligned'] = (cam_original.shape == tuple(original_size))

    return cam_original, mapping_info


logger = logging.getLogger(__name__)


# =============================================================================
# CAM STATUS - Structured return type for CAM generation
# =============================================================================

class CAMStatus(TypedDict, total=False):
    """
    Status information returned alongside CAM heatmap.

    Always present:
        status: 'ok', 'failed', or 'skipped'
        target_layer: Name of the layer used for GradCAM

    Present when status='ok':
        pred_class: Predicted class index (0-3)
        confidence: Model confidence (0.0-1.0)
        preprocess_hash: SHA256 hash of preprocessed tensor (for reproducibility)

    Present when status='failed':
        error: Error message string
        error_type: Exception class name
        traceback: Full traceback string (for debugging)

    Present when status='skipped':
        reason: Why CAM generation was skipped
    """
    status: Literal['ok', 'failed', 'skipped']
    target_layer: str
    pred_class: int
    confidence: float
    preprocess_hash: str
    error: str
    error_type: str
    traceback: str
    reason: str


def compute_preprocess_hash(tensor: torch.Tensor) -> str:
    """
    Compute SHA256 hash of preprocessed tensor for reproducibility tracking.

    Args:
        tensor: Preprocessed image tensor

    Returns:
        Hex string of first 16 chars of SHA256 hash
    """
    # Convert to numpy and compute hash
    arr = tensor.detach().cpu().numpy()
    # Use tobytes for consistent hashing
    h = hashlib.sha256(arr.tobytes())
    return h.hexdigest()[:16]


def create_cam_status_ok(
    target_layer: str,
    pred_class: int,
    confidence: float,
    preprocess_hash: str
) -> CAMStatus:
    """Create a successful CAMStatus."""
    return CAMStatus(
        status='ok',
        target_layer=target_layer,
        pred_class=pred_class,
        confidence=confidence,
        preprocess_hash=preprocess_hash
    )


def create_cam_status_failed(
    target_layer: str,
    error: Exception,
    include_traceback: bool = True
) -> CAMStatus:
    """Create a failed CAMStatus from an exception."""
    status: CAMStatus = {
        'status': 'failed',
        'target_layer': target_layer,
        'error': str(error),
        'error_type': type(error).__name__,
    }
    if include_traceback:
        status['traceback'] = traceback.format_exc()
    return status


def create_cam_status_skipped(
    target_layer: str,
    reason: str
) -> CAMStatus:
    """Create a skipped CAMStatus."""
    return CAMStatus(
        status='skipped',
        target_layer=target_layer,
        reason=reason
    )

# =============================================================================
# CAM SOURCE OPTIONS
# =============================================================================

CAM_SOURCES = ('resnet18', 'resnet50', 'consensus')
CONSENSUS_MODES = ('and', 'average')  # AND = multiply normalized CAMs, AVERAGE = average then threshold


class GradCAMTumorMask:
    """Generate tumor masks using GradCAM from trained classifier."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        device: str = 'cpu',
        backbone: Optional[str] = None,
        target_layer: Optional[str] = None,
    ):
        """
        Initialize with trained model.

        Args:
            model_path: Path to model checkpoint (.pth). If None, uses default for backbone.
            device: 'cuda', 'mps', or 'cpu'
            backbone: 'resnet18' or 'resnet50'. If None, auto-detects from checkpoint.
            target_layer: Layer name for GradCAM (e.g., 'layer4.1.conv2').
                         If None, uses CAM_TARGET_LAYER config or auto-detects.
        """
        self.device = device

        # Resolve checkpoint path
        if model_path is None:
            # Use default checkpoint for the specified backbone
            backbone = backbone or BACKBONE
            model_path = get_checkpoint_path(purpose='tumor_4class', backbone=backbone)
            logger.info(f"Using default checkpoint for {backbone}: {model_path.name}")

        model_path = Path(model_path)

        # Load model
        self.model, self.temperature, self.backbone = load_model(
            checkpoint_path=model_path,
            num_classes=4,
            backbone=backbone,
            device=device,
        )
        self.model.eval()
        self.model_path = model_path

        # Resolve target layer for GradCAM
        self._target_layer_module, self._target_layer_name = get_cam_target_layer(
            self.model,
            backbone=self.backbone,
            layer_name=target_layer,
            use_block=True,
        )
        self.target_layer_info = get_cam_layer_info(self.model, self._target_layer_name)

        logger.info(f"GradCAMTumorMask initialized:")
        logger.info(f"  Backbone: {self.backbone}")
        logger.info(f"  CAM target layer: {self._target_layer_name}")
        logger.info(f"  Device: {device}")

        # Check if model uses grayscale
        self.is_grayscale = (self.model.conv1.in_channels == 1)

        # Image preprocessing
        if self.is_grayscale:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.Grayscale(num_output_channels=1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5], std=[0.5])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
            ])
    
    def generate_gradcam(
        self,
        image_path,
        debug: bool = True,
        use_guided_upsample: bool = True,
        cam_method: CAMMethod = 'gradcam',
        brain_mask: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[np.ndarray], CAMStatus]:
        """
        Generate CAM heatmap for the predicted class.

        Supports multiple CAM methods: gradcam, gradcampp, layercam.

        Args:
            image_path: Path to input MRI image
            debug: Enable detailed debug logging
            use_guided_upsample: Use edge-aware guided upsampling (default: True)
            cam_method: CAM method - 'gradcam', 'gradcampp', or 'layercam' (default: 'gradcam')
            brain_mask: Optional binary brain mask (H, W) at original image
                resolution.  If provided, the final heatmap is multiplied
                by this mask so that activations outside the brain are
                zeroed.  The mask is resized to match the heatmap if shapes
                differ.

        Returns:
            Tuple of (heatmap, cam_status) where:
                - heatmap: numpy array (H, W) with values 0-1, or None if failed
                - cam_status: CAMStatus dict with status info:
                    - status: 'ok', 'failed', or 'skipped'
                    - target_layer: Name of the target layer
                    - pred_class: Predicted class (if ok)
                    - confidence: Model confidence (if ok)
                    - preprocess_hash: Hash of preprocessed tensor (if ok)
                    - cam_method: CAM method used (if ok)
                    - error: Error message (if failed)
                    - error_type: Exception type (if failed)
                    - traceback: Full traceback (if failed)
        """
        import logging
        logger = logging.getLogger(__name__)

        target_layer_name = self._target_layer_name
        forward_handle = None
        backward_handle = None

        try:
            if debug:
                logger.info("=" * 60)
                logger.info(f"CAM DEBUG: Starting generation (method={cam_method})")
                logger.info("=" * 60)

            # Load and preprocess image
            img = Image.open(image_path).convert('RGB')
            original_size = img.size  # (W, H)

            if debug:
                logger.info(f"[INPUT] Original image size (W×H): {original_size}")
                img_array = np.array(img)
                logger.info(f"[INPUT] Raw image stats - shape: {img_array.shape}, "
                           f"min: {img_array.min()}, max: {img_array.max()}, "
                           f"mean: {img_array.mean():.2f}")

            img_tensor = self.transform(img).unsqueeze(0).to(self.device)

            # Compute preprocess hash for reproducibility tracking
            preprocess_hash = compute_preprocess_hash(img_tensor)

            if debug:
                logger.info(f"[INPUT] Tensor shape: {img_tensor.shape}")
                logger.info(f"[INPUT] Tensor stats - min: {img_tensor.min().item():.4f}, "
                           f"max: {img_tensor.max().item():.4f}, "
                           f"mean: {img_tensor.mean().item():.4f}, "
                           f"std: {img_tensor.std().item():.4f}")
                logger.info(f"[INPUT] Preprocess hash: {preprocess_hash}")
                logger.info(f"[INPUT] Preprocessing - grayscale: {self.is_grayscale}")
                if self.is_grayscale:
                    logger.info(f"[INPUT] Normalization: mean=[0.5], std=[0.5]")
                else:
                    logger.info(f"[INPUT] Normalization: mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]")

            # Forward pass to get prediction
            with torch.no_grad():
                output = self.model(img_tensor)

                if debug:
                    logger.info(f"[LOGITS] Raw logits: {output[0].cpu().numpy()}")
                    logger.info(f"[LOGITS] Logits shape: {output.shape}")

                probs = torch.softmax(output, dim=1)

                if debug:
                    class_names = ['glioma', 'meningioma', 'pituitary', 'notumor']
                    probs_np = probs[0].cpu().numpy()
                    logger.info(f"[PROBS] Softmax probabilities:")
                    for i, (name, prob) in enumerate(zip(class_names, probs_np)):
                        logger.info(f"        [{i}] {name}: {prob:.4f} ({prob*100:.2f}%)")

                confidence, predicted = torch.max(probs, 1)
                predicted_class = predicted.item()
                confidence = confidence.item()

            if debug:
                logger.info(f"[CLASS] Selected class index: {predicted_class}")
                logger.info(f"[CLASS] Selected class name: {class_names[predicted_class]}")
                logger.info(f"[CLASS] Confidence: {confidence:.4f} ({confidence*100:.2f}%)")

            # Generate GradCAM using configured target layer
            target_layer = self._target_layer_module

            if debug:
                logger.info(f"[LAYER] Target layer: {target_layer_name}")
                logger.info(f"[LAYER] Layer type: {type(target_layer).__name__}")
                if 'out_channels' in self.target_layer_info:
                    logger.info(f"[LAYER] Output channels: {self.target_layer_info['out_channels']}")

            # Register hooks
            activations = []
            gradients = []

            def forward_hook(module, input, output):
                activations.append(output)

            def backward_hook(module, grad_input, grad_output):
                gradients.append(grad_output[0])

            forward_handle = target_layer.register_forward_hook(forward_hook)
            backward_handle = target_layer.register_full_backward_hook(backward_hook)

            # Forward pass
            output = self.model(img_tensor)

            # Backward pass for predicted class
            self.model.zero_grad()
            class_loss = output[0, predicted_class]
            class_loss.backward()

            # Remove hooks
            forward_handle.remove()
            backward_handle.remove()
            forward_handle = None
            backward_handle = None

            # Compute GradCAM
            if not activations or not gradients:
                raise RuntimeError("No activations or gradients captured - hooks may have failed")

            activation = activations[0].detach().cpu().numpy()[0]  # (C, H, W)
            gradient = gradients[0].detach().cpu().numpy()[0]  # (C, H, W)

            if debug:
                logger.info(f"[ACTIVATION] Shape: {activation.shape}")
                logger.info(f"[ACTIVATION] Stats - min: {activation.min():.4f}, "
                           f"max: {activation.max():.4f}, mean: {activation.mean():.4f}")
                logger.info(f"[GRADIENT] Shape: {gradient.shape}")
                logger.info(f"[GRADIENT] Stats - min: {gradient.min():.6f}, "
                           f"max: {gradient.max():.6f}, mean: {gradient.mean():.6f}")

            # Compute CAM using selected method (gradcam, gradcampp, or layercam)
            cam, cam_info = compute_cam(
                activation=activation,
                gradient=gradient,
                method=cam_method,
                debug=debug
            )

            if debug:
                logger.info(f"[CAM] Method: {cam_method}")
                logger.info(f"[CAM] Shape: {cam.shape}")
                if 'weights_stats' in cam_info:
                    ws = cam_info['weights_stats']
                    logger.info(f"[CAM] Weights stats - min: {ws['min']:.6f}, "
                               f"max: {ws['max']:.6f}, mean: {ws['mean']:.6f}")
                logger.info(f"[CAM] Normalized stats - min: {cam.min():.4f}, "
                           f"max: {cam.max():.4f}, mean: {cam.mean():.4f}")
                # Histogram summary
                hist, bins = np.histogram(cam.flatten(), bins=10, range=(0, 1))
                logger.info(f"[CAM] Intensity distribution:")
                for i in range(len(hist)):
                    bar = '█' * int(hist[i] / cam.size * 100)
                    logger.info(f"          {bins[i]:.1f}-{bins[i+1]:.1f}: {hist[i]:4d} ({hist[i]/cam.size*100:5.1f}%) {bar}")

            # Resize to original image size using transform bookkeeping
            # This ensures accurate CAM-to-original mapping with full traceability
            target_size = (original_size[1], original_size[0])  # (H, W)

            # Prepare guide image for edge-aware upsampling
            guide_img = None
            if use_guided_upsample:
                guide_img = np.array(img.convert('L')).astype(np.float32)

            # Use map_cam_to_original for proper transform bookkeeping
            heatmap, mapping_info = map_cam_to_original(
                cam_raw=cam,
                original_size=target_size,
                model_input_size=(224, 224),
                guide_image=guide_img,
                use_guided_upsample=use_guided_upsample,
                sigma_spatial=8.0,
                sigma_intensity=0.1
            )

            if debug:
                logger.info(f"[MAPPING] CAM mapping with transform bookkeeping:")
                logger.info(f"[MAPPING]   cam_raw_size: {mapping_info['cam_raw_size']}")
                logger.info(f"[MAPPING]   model_input_size: {mapping_info['model_input_size']}")
                logger.info(f"[MAPPING]   original_size: {mapping_info['original_size']}")
                logger.info(f"[MAPPING]   method: {mapping_info['method']}")
                logger.info(f"[MAPPING]   steps: {len(mapping_info['steps'])} operations")
                for i, step in enumerate(mapping_info['steps']):
                    logger.info(f"[MAPPING]     Step {i+1}: {step['op']} "
                               f"({step['from']} -> {step['to']})")
                logger.info(f"[FINAL] Resized heatmap shape: {heatmap.shape}")
                logger.info(f"[FINAL] Resized heatmap stats - min: {heatmap.min():.4f}, "
                           f"max: {heatmap.max():.4f}, mean: {heatmap.mean():.4f}")
                logger.info("=" * 60)
                logger.info(f"CAM DEBUG: Generation complete (method={cam_method})")
                logger.info("=" * 60)

            # Apply brain mask: zero out activations outside brain
            if brain_mask is not None:
                from skimage.transform import resize as _sk_resize
                if brain_mask.shape != heatmap.shape:
                    bm_resized = _sk_resize(
                        brain_mask.astype(np.float32),
                        heatmap.shape,
                        order=0,
                        preserve_range=True,
                        anti_aliasing=False,
                    ) > 0.5
                else:
                    bm_resized = brain_mask.astype(bool)
                pre_mask_sum = float(heatmap.sum())
                heatmap = heatmap * bm_resized.astype(np.float32)
                # Re-normalize to [0, 1] after masking
                if heatmap.max() > 0:
                    heatmap = heatmap / heatmap.max()
                post_mask_sum = float(heatmap.sum())
                if debug:
                    logger.info(f"[BRAIN_MASK] Applied brain mask to CAM: "
                               f"sum {pre_mask_sum:.1f} → {post_mask_sum:.1f}, "
                               f"mask coverage={bm_resized.sum()/bm_resized.size:.1%}")

            # Create success status
            cam_status = create_cam_status_ok(
                target_layer=target_layer_name,
                pred_class=predicted_class,
                confidence=confidence,
                preprocess_hash=preprocess_hash
            )
            # Add CAM method to status
            cam_status['cam_method'] = cam_method

            return heatmap, cam_status

        except Exception as e:
            # Log the error
            logger.error(f"GradCAM generation failed: {e}")
            if debug:
                logger.error(traceback.format_exc())

            # Create failed status with full error details
            cam_status = create_cam_status_failed(
                target_layer=target_layer_name,
                error=e,
                include_traceback=True
            )

            return None, cam_status

        finally:
            # Ensure hooks are always removed
            if forward_handle is not None:
                forward_handle.remove()
            if backward_handle is not None:
                backward_handle.remove()
    
    def heatmap_to_mask(
        self,
        heatmap: np.ndarray,
        threshold_method: str = 'otsu',
        percentile: int = 85,
        fixed_threshold: float = 0.5,
        keep_largest_cc: bool = True,
        fill_holes: bool = True,
        morphological_closing: bool = True,
        min_object_size: int = 100,
        image_path: Optional[Path] = None,
        original_image: Optional[np.ndarray] = None,
        apply_brain_mask: bool = False,
        brain_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Convert GradCAM heatmap to binary tumor mask.

        Args:
            heatmap: numpy array (H, W) with values 0-1
            threshold_method: Thresholding mode:
                - 'otsu': Automatic Otsu threshold on non-zero values
                - 'percentile': Use percentile of heatmap values (default 85th = top 15%)
                - 'fixed': Use fixed threshold value
            percentile: Percentile value for 'percentile' mode (default: 85)
            fixed_threshold: Threshold value for 'fixed' mode (default: 0.5)
            keep_largest_cc: Keep only largest connected component (default: True)
            fill_holes: Fill holes in mask (default: True)
            morphological_closing: Apply morphological closing (default: True)
            min_object_size: Minimum object size to keep (default: 100 pixels)
            image_path: Optional path to original image (for debug saving)
            original_image: Optional original image array (for debug saving)
            apply_brain_mask: Apply brain region mask to filter skull/background (default: False)
            brain_mask: Pre-computed brain mask. If None and apply_brain_mask=True,
                        will compute from original_image.

        Returns:
            mask: binary numpy array (H, W)
        """
        from skimage.measure import label as sk_label

        # =========================================================================
        # BRAIN MASK APPLICATION (filters out skull/background)
        # =========================================================================
        heatmap_masked = heatmap.copy()
        brain_mask_applied = None

        if apply_brain_mask:
            if brain_mask is not None:
                # Use provided brain mask
                brain_mask_applied = brain_mask
            elif original_image is not None:
                # Compute brain mask from original image
                brain_mask_applied = self.create_brain_mask(original_image)
            elif image_path is not None:
                # Load image and compute brain mask
                try:
                    img = np.array(Image.open(image_path).convert('L'))
                    # Resize if needed to match heatmap
                    if img.shape != heatmap.shape:
                        from skimage.transform import resize
                        img = resize(img, heatmap.shape, preserve_range=True).astype(np.uint8)
                    brain_mask_applied = self.create_brain_mask(img)
                except Exception as e:
                    logger.warning(f"Failed to create brain mask: {e}. Proceeding without.")
                    brain_mask_applied = None

            if brain_mask_applied is not None:
                # Resize brain mask to match heatmap if needed
                if brain_mask_applied.shape != heatmap.shape:
                    from skimage.transform import resize
                    brain_mask_applied = resize(
                        brain_mask_applied.astype(float),
                        heatmap.shape,
                        preserve_range=True
                    ) > 0.5
                    brain_mask_applied = brain_mask_applied.astype(np.uint8)

                # Multiply heatmap by brain mask (zeros out skull/background)
                heatmap_masked = heatmap * brain_mask_applied
                logger.debug(
                    f"[BRAIN_MASK] Applied brain mask. "
                    f"Heatmap coverage: {(heatmap > 0.1).sum()} -> {(heatmap_masked > 0.1).sum()} pixels"
                )

        # =========================================================================
        # THRESHOLDING (on masked heatmap if brain mask applied)
        # =========================================================================
        if threshold_method == 'otsu':
            # Automatic Otsu threshold on non-zero values
            nonzero = heatmap_masked[heatmap_masked > 0]
            if len(nonzero) > 0:
                threshold = filters.threshold_otsu(nonzero)
                mask = heatmap_masked > threshold
            else:
                mask = np.zeros_like(heatmap_masked, dtype=bool)
                threshold = 0.0

        elif threshold_method == 'percentile':
            # Percentile-based threshold (e.g., 85 = keep top 15%)
            threshold = np.percentile(heatmap_masked, percentile)
            mask = heatmap_masked > threshold

        elif threshold_method == 'fixed':
            # Fixed threshold value
            threshold = fixed_threshold
            mask = heatmap_masked > threshold

        else:
            raise ValueError(f"Unknown threshold_method: {threshold_method}. "
                           f"Use 'otsu', 'percentile', or 'fixed'")

        # Compute pre-cleanup stats for comparison
        pre_cleanup_pixels = mask.sum()

        # =========================================================================
        # MASK CLEANUP (configurable)
        # =========================================================================
        mask = self.clean_mask_2d(
            mask,
            keep_largest_cc=keep_largest_cc,
            fill_holes=fill_holes,
            morphological_closing=morphological_closing,
            min_object_size=min_object_size,
        )

        # =========================================================================
        # INSTRUMENTATION: Detect edge cases and warn
        # =========================================================================
        mask_uint8 = mask.astype(np.uint8)
        total_pixels = mask_uint8.size
        mask_pixels = mask_uint8.sum()
        mask_area_pct = (mask_pixels / total_pixels) * 100

        # Compute largest connected component stats
        labeled = sk_label(mask_uint8)
        warnings_list = []
        largest_cc_pct_of_mask = 100.0  # Default if only one component

        if labeled.max() > 0:
            component_sizes = np.bincount(labeled.flat)[1:]  # Skip background
            if len(component_sizes) > 0:
                largest_cc = component_sizes.max()
                if mask_pixels > 0:
                    largest_cc_pct_of_mask = (largest_cc / mask_pixels) * 100
        else:
            largest_cc = 0

        # Check warning conditions
        should_save_debug = False

        # Condition 1: Mask area < 0.5% of image
        if mask_area_pct < 0.5:
            warnings_list.append(f"TINY_MASK: mask_area={mask_area_pct:.3f}% (<0.5%)")
            should_save_debug = True
            logger.warning(
                f"[MASK_WARNING] Tiny mask detected: area={mask_area_pct:.3f}% of image "
                f"(threshold={threshold:.4f}, method={threshold_method})"
            )

        # Condition 2: Largest component < 50% of mask (fragmented)
        if mask_pixels > 0 and largest_cc_pct_of_mask < 50:
            n_components = labeled.max()
            warnings_list.append(
                f"FRAGMENTED_MASK: largest_cc={largest_cc_pct_of_mask:.1f}% of mask "
                f"(n_components={n_components})"
            )
            should_save_debug = True
            logger.warning(
                f"[MASK_WARNING] Fragmented mask: largest_cc={largest_cc_pct_of_mask:.1f}% of mask, "
                f"n_components={n_components}"
            )

        # Auto-save debug tile for edge cases
        if should_save_debug:
            self._save_edge_case_debug_tile(
                heatmap=heatmap,
                mask=mask_uint8,
                threshold=threshold,
                threshold_method=threshold_method,
                warnings_list=warnings_list,
                mask_area_pct=mask_area_pct,
                largest_cc_pct=largest_cc_pct_of_mask,
                image_path=image_path,
                original_image=original_image,
            )

        return mask_uint8

    def _save_edge_case_debug_tile(
        self,
        heatmap: np.ndarray,
        mask: np.ndarray,
        threshold: float,
        threshold_method: str,
        warnings_list: List[str],
        mask_area_pct: float,
        largest_cc_pct: float,
        image_path: Optional[Path] = None,
        original_image: Optional[np.ndarray] = None,
    ):
        """
        Save debug 2x2 tile for edge case masks.

        Saves to: logs/mask_edge_cases/<timestamp>_<imagename>.png
        """
        from datetime import datetime

        # Determine output directory
        output_dir = Path(__file__).resolve().parents[1] / 'logs' / 'mask_edge_cases'
        output_dir.mkdir(parents=True, exist_ok=True)

        # Generate filename
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        if image_path:
            image_name = Path(image_path).stem
        else:
            image_name = 'unknown'
        output_path = output_dir / f'{timestamp}_{image_name}.png'

        # Load original image if not provided
        if original_image is None:
            if image_path and Path(image_path).exists():
                try:
                    original_image = np.array(Image.open(image_path).convert('L'))
                except Exception as e:
                    logger.warning(f"Could not load image for debug tile: {e}")
                    # Create placeholder
                    original_image = np.zeros_like(heatmap)
            else:
                original_image = np.zeros_like(heatmap)

        # Resize original to match heatmap if needed
        if original_image.shape != heatmap.shape:
            from skimage.transform import resize
            original_image = resize(original_image, heatmap.shape, preserve_range=True).astype(np.uint8)

        try:
            # Create 2x2 grid
            fig, axes = plt.subplots(2, 2, figsize=(10, 10))

            # 1. Original MRI (top-left)
            axes[0, 0].imshow(original_image, cmap='gray')
            axes[0, 0].set_title('Original MRI', fontsize=11, fontweight='bold')
            axes[0, 0].axis('off')

            # 2. GradCAM Heatmap (top-right)
            axes[0, 1].imshow(original_image, cmap='gray')
            im = axes[0, 1].imshow(heatmap, cmap='jet', alpha=0.5, vmin=0, vmax=1)
            axes[0, 1].set_title(f'GradCAM (thr={threshold:.4f})', fontsize=11, fontweight='bold')
            axes[0, 1].axis('off')
            plt.colorbar(im, ax=axes[0, 1], fraction=0.046, pad=0.04)

            # 3. Binary Mask (bottom-left)
            axes[1, 0].imshow(mask, cmap='Reds', vmin=0, vmax=1)
            axes[1, 0].set_title(f'Mask (area={mask_area_pct:.2f}%)', fontsize=11, fontweight='bold')
            axes[1, 0].axis('off')

            # 4. Overlay with contour (bottom-right)
            axes[1, 1].imshow(original_image, cmap='gray')
            if mask.sum() > 0:
                axes[1, 1].contour(mask, colors='lime', linewidths=2, levels=[0.5])
            axes[1, 1].set_title(f'Overlay (CC={largest_cc_pct:.1f}%)', fontsize=11, fontweight='bold')
            axes[1, 1].axis('off')

            # Title with warnings
            warning_text = ' | '.join(warnings_list)
            fig.suptitle(
                f'EDGE CASE: {image_name}\n{warning_text}',
                fontsize=10, fontweight='bold', color='red', y=0.98
            )

            plt.tight_layout(rect=[0, 0, 1, 0.94])
            plt.savefig(output_path, dpi=100, bbox_inches='tight', facecolor='white')
            plt.close()

            logger.info(f"[MASK_WARNING] Debug tile saved: {output_path}")

        except Exception as e:
            logger.warning(f"Failed to save edge case debug tile: {e}")
            plt.close('all')

    def create_brain_mask(
        self,
        image: np.ndarray,
        intensity_percentile_low: int = 5,
        intensity_percentile_high: int = 98,
        min_brain_size_ratio: float = 0.05,
        closing_iterations: int = 5,
        opening_iterations: int = 2,
    ) -> np.ndarray:
        """
        Create brain region mask from MRI using intensity thresholding.

        This simple approach works well for most brain MRI:
        1. Threshold to remove dark background (below low percentile)
        2. Threshold to remove very bright skull/artifacts (above high percentile)
        3. Keep largest connected component (should be brain)
        4. Morphological closing to fill gaps
        5. Morphological opening to remove small protrusions

        Args:
            image: Grayscale MRI image (H, W), values 0-255 or 0-1
            intensity_percentile_low: Low percentile threshold (default: 5)
            intensity_percentile_high: High percentile threshold (default: 98)
            min_brain_size_ratio: Minimum brain area as fraction of image (default: 0.05)
            closing_iterations: Morphological closing iterations (default: 5)
            opening_iterations: Morphological opening iterations (default: 2)

        Returns:
            brain_mask: Binary mask (H, W) where 1 = brain region
        """
        from skimage.measure import label as sk_label

        # Normalize to 0-1 if needed
        img = image.astype(np.float32)
        if img.max() > 1.0:
            img = img / 255.0

        # Compute intensity thresholds
        low_thresh = np.percentile(img, intensity_percentile_low)
        high_thresh = np.percentile(img, intensity_percentile_high)

        # Create initial mask: brain tissue is between low and high intensity
        # This removes dark background AND very bright skull
        mask = (img > low_thresh) & (img < high_thresh)

        # Remove small objects
        min_size = int(mask.size * 0.001)  # At least 0.1% of image
        if min_size > 0:
            mask = morphology.remove_small_objects(mask, min_size=min_size)

        # Keep largest connected component (should be brain)
        labeled = sk_label(mask)
        if labeled.max() > 0:
            component_sizes = np.bincount(labeled.flat)[1:]  # Skip background
            if len(component_sizes) > 0:
                largest_component = component_sizes.argmax() + 1
                mask = (labeled == largest_component)

        # Check if mask is too small (might have failed)
        brain_ratio = mask.sum() / mask.size
        if brain_ratio < min_brain_size_ratio:
            logger.warning(
                f"[BRAIN_MASK] Brain mask too small ({brain_ratio*100:.1f}% of image). "
                f"Returning full image mask."
            )
            return np.ones_like(image, dtype=np.uint8)

        # Morphological closing - fill holes and gaps
        if closing_iterations > 0:
            mask = binary_dilation(mask, iterations=closing_iterations)
            mask = binary_erosion(mask, iterations=closing_iterations)

        # Fill any remaining holes
        mask = binary_fill_holes(mask)

        # Morphological opening - remove small protrusions
        if opening_iterations > 0:
            mask = binary_erosion(mask, iterations=opening_iterations)
            mask = binary_dilation(mask, iterations=opening_iterations)

        return mask.astype(np.uint8)

    def clean_mask_2d(
        self,
        mask: np.ndarray,
        keep_largest_cc: bool = True,
        fill_holes: bool = True,
        morphological_closing: bool = True,
        min_object_size: int = 100,
        smooth_sigma: float = 1.5,
    ) -> np.ndarray:
        """
        Clean binary mask with configurable post-processing.

        Post-processing steps (all optional):
        1. Remove small objects (< min_object_size pixels)
        2. Keep only largest connected component
        3. Fill holes
        4. Morphological opening (remove small protrusions)
        5. Morphological closing (fill small gaps)
        6. Gaussian smoothing for smooth edges

        Args:
            mask: binary numpy array
            keep_largest_cc: Keep only largest connected component (default: True)
            fill_holes: Fill holes in mask (default: True)
            morphological_closing: Apply morphological opening/closing (default: True)
            min_object_size: Minimum object size to keep (default: 100)
            smooth_sigma: Gaussian sigma for edge smoothing (default: 1.5)

        Returns:
            cleaned_mask: binary numpy array
        """
        if mask.sum() == 0:
            return mask

        # Remove small objects
        if min_object_size > 0:
            mask = morphology.remove_small_objects(mask, min_size=min_object_size)

        # Keep only largest connected component
        if keep_largest_cc:
            from skimage.measure import label
            labeled = label(mask)
            if labeled.max() > 0:
                # Find largest component
                component_sizes = np.bincount(labeled.flat)[1:]  # Skip background
                if len(component_sizes) > 0:
                    largest_component = component_sizes.argmax() + 1
                    mask = (labeled == largest_component)

        # Fill holes
        if fill_holes:
            mask = binary_fill_holes(mask)

        # Morphological operations
        if morphological_closing:
            # Morphological opening (erosion then dilation) - removes small protrusions
            mask = binary_erosion(mask, iterations=2)
            mask = binary_dilation(mask, iterations=2)

            # Morphological closing (dilation then erosion) - fills small gaps
            mask = binary_dilation(mask, iterations=1)
            mask = binary_erosion(mask, iterations=1)

        # Final smoothing with Gaussian for smooth edges
        if smooth_sigma > 0:
            mask_float = gaussian_filter(mask.astype(float), sigma=smooth_sigma)
            mask = mask_float > 0.5

        return mask

    def get_mask(
        self,
        image_path: Path,
        threshold_method: str = 'percentile',
        percentile: int = 88,
        fixed_threshold: float = 0.5,
        keep_largest_cc: bool = True,
        fill_holes: bool = True,
        morphological_closing: bool = True,
        return_heatmap: bool = False,
        return_stats: bool = False,
        apply_brain_mask: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, ...], Dict]:
        """
        High-level API: Get tumor mask from image path.

        This is a convenience method that combines GradCAM generation and mask
        extraction into a single call with sensible defaults.

        Args:
            image_path: Path to input MRI image
            threshold_method: 'otsu', 'percentile', or 'fixed' (default: 'percentile')
            percentile: Percentile for percentile mode (default: 88, = top 12%)
            fixed_threshold: Threshold for fixed mode (default: 0.5)
            keep_largest_cc: Keep only largest connected component (default: True)
            fill_holes: Fill holes in mask (default: True)
            morphological_closing: Apply morphological closing (default: True)
            return_heatmap: Also return GradCAM heatmap (default: False)
            return_stats: Return dict with stats instead of just mask (default: False)
            apply_brain_mask: Apply brain mask to filter skull/background (default: False)

        Returns:
            If return_stats=False and return_heatmap=False:
                mask: Binary numpy array (H, W)
            If return_stats=False and return_heatmap=True:
                (mask, heatmap): Tuple of binary mask and GradCAM heatmap
            If return_stats=True:
                dict with keys: mask, heatmap, threshold, mask_area_pct,
                               predicted_class, confidence, cam_status
        """
        from skimage.measure import label as sk_label

        # Compute brain mask if requested — passed to generate_gradcam so
        # the CAM heatmap is zeroed outside the brain region.
        bm = None
        if apply_brain_mask:
            try:
                from brain_mask import get_brain_mask as _get_brain_mask
                img_for_mask = np.array(Image.open(image_path).convert('L'))
                bm = _get_brain_mask(img_for_mask, method="auto")
                logger.info(f"[BRAIN_MASK] coverage={bm.sum()/bm.size:.1%}")
            except Exception as exc:
                logger.warning(f"Brain mask extraction failed: {exc}")

        # Generate GradCAM (with optional brain mask)
        heatmap, cam_status = self.generate_gradcam(
            image_path, debug=False, brain_mask=bm,
        )

        if cam_status['status'] != 'ok':
            logger.warning(f"GradCAM generation failed: {cam_status.get('error', 'unknown')}")
            empty_mask = np.zeros((224, 224), dtype=np.uint8)
            if return_stats:
                return {
                    'mask': empty_mask,
                    'heatmap': None,
                    'threshold': 0.0,
                    'mask_area_pct': 0.0,
                    'predicted_class': None,
                    'confidence': None,
                    'cam_status': cam_status,
                }
            elif return_heatmap:
                return empty_mask, None
            else:
                return empty_mask

        # Compute threshold
        if threshold_method == 'otsu':
            nonzero = heatmap[heatmap > 0]
            threshold = filters.threshold_otsu(nonzero) if len(nonzero) > 0 else 0.0
        elif threshold_method == 'percentile':
            threshold = np.percentile(heatmap, percentile)
        elif threshold_method == 'fixed':
            threshold = fixed_threshold
        else:
            raise ValueError(f"Unknown threshold_method: {threshold_method}")

        # Get mask
        mask = self.heatmap_to_mask(
            heatmap,
            threshold_method=threshold_method,
            percentile=percentile,
            fixed_threshold=fixed_threshold,
            keep_largest_cc=keep_largest_cc,
            fill_holes=fill_holes,
            morphological_closing=morphological_closing,
            image_path=image_path,
            apply_brain_mask=apply_brain_mask,
        )

        # Compute stats
        total_pixels = mask.size
        mask_pixels = mask.sum()
        mask_area_pct = (mask_pixels / total_pixels) * 100

        if return_stats:
            # Compute additional stats
            labeled = sk_label(mask)
            n_components = labeled.max()
            if n_components > 0:
                component_sizes = np.bincount(labeled.flat)[1:]
                largest_cc = component_sizes.max() if len(component_sizes) > 0 else 0
                largest_cc_pct = (largest_cc / mask_pixels * 100) if mask_pixels > 0 else 0
            else:
                largest_cc_pct = 0
                n_components = 0

            return {
                'mask': mask,
                'heatmap': heatmap,
                'threshold': float(threshold),
                'threshold_method': threshold_method,
                'mask_area_pct': float(mask_area_pct),
                'largest_cc_pct': float(largest_cc_pct),
                'n_components': n_components,
                'predicted_class': cam_status['pred_class'],
                'predicted_class_name': ['glioma', 'meningioma', 'pituitary', 'notumor'][cam_status['pred_class']],
                'confidence': cam_status['confidence'],
                'cam_status': cam_status,
            }
        elif return_heatmap:
            return mask, heatmap
        else:
            return mask

    def generate_tumor_mask(self, image_path, output_dir=None,
                           threshold_method='otsu', percentile=85,
                           save_debug=True,
                           apply_brain_mask: bool = False):
        """
        Complete pipeline: image -> GradCAM -> mask.

        Args:
            image_path: Path to input MRI
            output_dir: Where to save outputs (optional)
            threshold_method: 'otsu' or 'percentile'
            percentile: for percentile thresholding
            save_debug: Save intermediate visualizations
            apply_brain_mask: Compute brain mask and zero CAM outside brain

        Returns:
            dict with:
                - mask_2d: binary mask (H, W)
                - heatmap: GradCAM heatmap (H, W)
                - predicted_class: int
                - confidence: float
                - paths: dict of saved file paths
                - cam_status: CAMStatus with generation details
        """
        image_path = Path(image_path)

        print(f"\n{'='*60}")
        print(f"GENERATING TUMOR MASK FROM GRADCAM")
        print(f"{'='*60}")
        print(f"Input: {image_path.name}")

        # Optionally compute brain mask
        bm = None
        if apply_brain_mask:
            try:
                from brain_mask import get_brain_mask as _get_brain_mask
                img_for_mask = np.array(Image.open(image_path).convert('L'))
                bm = _get_brain_mask(img_for_mask, method="auto")
                print(f"  Brain mask: {bm.sum()/bm.size:.1%} coverage")
            except Exception as exc:
                print(f"  Brain mask failed: {exc}")

        # Generate GradCAM
        print("\n[1/3] Generating GradCAM heatmap...")
        heatmap, cam_status = self.generate_gradcam(
            image_path, brain_mask=bm,
        )

        # Check if CAM generation failed
        if cam_status['status'] != 'ok':
            print(f"  ✗ GradCAM generation {cam_status['status']}")
            if 'error' in cam_status:
                print(f"    Error: {cam_status['error']}")
            return {
                'mask_2d': None,
                'heatmap': None,
                'predicted_class': None,
                'confidence': None,
                'class_name': None,
                'paths': {},
                'cam_status': cam_status,
                'cam_layer_info': {
                    'layer_name': self._target_layer_name,
                    'backbone': self.backbone,
                    **self.target_layer_info,
                },
            }

        # Extract values from cam_status
        predicted_class = cam_status['pred_class']
        confidence = cam_status['confidence']

        class_names = ['glioma', 'meningioma', 'pituitary', 'notumor']
        print(f"  Predicted: {class_names[predicted_class]} ({confidence*100:.1f}%)")
        print(f"  Heatmap range: {heatmap.min():.3f} to {heatmap.max():.3f}")
        print(f"  Preprocess hash: {cam_status['preprocess_hash']}")
        
        # Convert to mask
        print(f"\n[2/3] Converting to binary mask ({threshold_method})...")
        mask_2d = self.heatmap_to_mask(
            heatmap,
            threshold_method,
            percentile,
            image_path=image_path,  # Pass for edge case debug tiles
        )
        
        tumor_pixels = mask_2d.sum()
        total_pixels = mask_2d.size
        print(f"  Tumor pixels: {tumor_pixels:,} / {total_pixels:,} ({tumor_pixels/total_pixels*100:.2f}%)")
        
        # Save outputs
        paths = {}
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            print(f"\n[3/3] Saving outputs to {output_dir}...")
            
            # Save mask
            mask_path = output_dir / "tumor_mask.npy"
            np.save(mask_path, mask_2d)
            paths['mask'] = mask_path
            print(f"  ✓ Mask: {mask_path.name}")
            
            # Save heatmap
            heatmap_path = output_dir / "gradcam_heatmap.npy"
            np.save(heatmap_path, heatmap)
            paths['heatmap'] = heatmap_path
            print(f"  ✓ Heatmap: {heatmap_path.name}")
            
            if save_debug:
                # Create visualization
                viz_path = output_dir / "tumor_mask_visualization.png"
                self._save_visualization(image_path, heatmap, mask_2d, 
                                        predicted_class, confidence, viz_path)
                paths['visualization'] = viz_path
                print(f"  ✓ Visualization: {viz_path.name}")
        
        print(f"\n{'='*60}")
        print(f"✓ TUMOR MASK GENERATION COMPLETE")
        print(f"{'='*60}\n")
        
        return {
            'mask_2d': mask_2d,
            'heatmap': heatmap,
            'predicted_class': predicted_class,
            'confidence': confidence,
            'class_name': class_names[predicted_class],
            'paths': paths,
            'cam_status': cam_status,
            'cam_layer_info': {
                'layer_name': self._target_layer_name,
                'backbone': self.backbone,
                **self.target_layer_info,
            },
        }
    
    def _save_visualization(self, image_path, heatmap, mask, 
                           predicted_class, confidence, output_path):
        """Save debug visualization."""
        class_names = ['Glioma', 'Meningioma', 'Pituitary', 'No Tumor']
        
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        # Original image
        img = Image.open(image_path).convert('L')
        axes[0].imshow(img, cmap='gray')
        axes[0].set_title('Original MRI', fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        # GradCAM heatmap
        axes[1].imshow(img, cmap='gray')
        axes[1].imshow(heatmap, cmap='jet', alpha=0.5)
        axes[1].set_title('GradCAM Heatmap', fontsize=12, fontweight='bold')
        axes[1].axis('off')
        
        # Binary mask
        axes[2].imshow(img, cmap='gray')
        axes[2].contour(mask, colors='red', linewidths=2)
        axes[2].set_title('Tumor Mask', fontsize=12, fontweight='bold')
        axes[2].axis('off')
        
        # Mask only
        axes[3].imshow(mask, cmap='Reds')
        axes[3].set_title('Mask Only', fontsize=12, fontweight='bold')
        axes[3].axis('off')
        
        fig.suptitle(f'Tumor Localization: {class_names[predicted_class]} ({confidence*100:.1f}%)',
                    fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()


# =============================================================================
# CONSENSUS GRADCAM - Combine CAMs from multiple models
# =============================================================================

class ConsensusGradCAM:
    """
    Generate consensus GradCAM by combining multiple models.

    Supports two fusion modes:
    - 'and': Multiply normalized CAMs (intersection - high attention from ALL models)
    - 'average': Average CAMs then threshold (union - high attention from ANY model)

    Usage:
        consensus = ConsensusGradCAM(device='cpu')
        result = consensus.generate_consensus_cam(
            image_path,
            mode='and',  # or 'average'
        )
    """

    def __init__(
        self,
        device: str = 'cpu',
        checkpoints: Optional[Dict[str, Path]] = None,
    ):
        """
        Initialize consensus GradCAM with multiple models.

        Args:
            device: 'cuda', 'mps', or 'cpu'
            checkpoints: Dict mapping backbone name to checkpoint path.
                         If None, uses default checkpoints for resnet18 and resnet50.
        """
        self.device = device
        self.models: Dict[str, GradCAMTumorMask] = {}

        # Resolve checkpoints
        if checkpoints is None:
            checkpoints = {}
            for bb in ['resnet18', 'resnet50']:
                try:
                    ckpt = get_checkpoint_path(purpose='tumor_4class', backbone=bb)
                    if ckpt.exists():
                        checkpoints[bb] = ckpt
                except (ValueError, FileNotFoundError):
                    pass

        if not checkpoints:
            raise ValueError("No checkpoints found for consensus GradCAM")

        # Load models
        logger.info("=" * 60)
        logger.info("Initializing ConsensusGradCAM")
        logger.info("=" * 60)

        for backbone, ckpt_path in checkpoints.items():
            if not Path(ckpt_path).exists():
                logger.warning(f"Checkpoint not found for {backbone}: {ckpt_path}")
                continue

            try:
                self.models[backbone] = GradCAMTumorMask(
                    model_path=ckpt_path,
                    device=device,
                    backbone=backbone,
                )
                logger.info(f"  ✓ Loaded {backbone}")
            except Exception as e:
                logger.warning(f"  ✗ Failed to load {backbone}: {e}")

        if not self.models:
            raise ValueError("No models loaded successfully for consensus")

        logger.info(f"ConsensusGradCAM ready with {len(self.models)} models: {list(self.models.keys())}")
        logger.info("=" * 60)

    def generate_consensus_cam(
        self,
        image_path: Path,
        mode: Literal['and', 'average'] = 'and',
        threshold: float = 0.5,
        debug: bool = False,
    ) -> Dict:
        """
        Generate consensus GradCAM from all loaded models.

        Args:
            image_path: Path to input MRI image
            mode: 'and' (multiply normalized CAMs) or 'average' (average then threshold)
            threshold: Threshold for AND mode (default 0.5)
            debug: Enable debug logging

        Returns:
            dict with:
                - heatmap: Consensus heatmap (H, W)
                - individual_heatmaps: Dict of backbone -> heatmap
                - individual_cam_status: Dict of backbone -> CAMStatus
                - predictions: Dict of backbone -> (class, confidence)
                - consensus_prediction: Weighted prediction from all models
                - mode: Fusion mode used
                - consensus_cam_status: Overall status ('ok', 'partial', 'failed')
        """
        image_path = Path(image_path)

        if debug:
            logger.info(f"[CONSENSUS] Generating {mode.upper()} consensus from {len(self.models)} models")

        individual_heatmaps = {}
        individual_cam_status = {}
        predictions = {}
        failed_models = []

        # Generate CAM from each model
        for backbone, model in self.models.items():
            if debug:
                logger.info(f"[CONSENSUS] Processing {backbone}...")

            heatmap, cam_status = model.generate_gradcam(image_path, debug=False)
            individual_cam_status[backbone] = cam_status

            # Check if this model's CAM generation failed
            if cam_status['status'] != 'ok':
                failed_models.append(backbone)
                logger.warning(f"[CONSENSUS] {backbone} CAM generation {cam_status['status']}: "
                             f"{cam_status.get('error', cam_status.get('reason', 'unknown'))}")
                continue

            individual_heatmaps[backbone] = heatmap
            predictions[backbone] = {
                'class': cam_status['pred_class'],
                'confidence': cam_status['confidence'],
                'class_name': ['glioma', 'meningioma', 'pituitary', 'notumor'][cam_status['pred_class']],
                'preprocess_hash': cam_status['preprocess_hash']
            }

            if debug:
                logger.info(f"[CONSENSUS]   {backbone}: {predictions[backbone]['class_name']} "
                          f"({cam_status['confidence']:.2%})")

        # Check if we have enough successful models for consensus
        if not individual_heatmaps:
            # All models failed
            return {
                'heatmap': None,
                'individual_heatmaps': {},
                'individual_cam_status': individual_cam_status,
                'predictions': {},
                'consensus_prediction': None,
                'mode': mode,
                'consensus_cam_status': 'failed',
                'failed_models': failed_models,
                'cam_layer_info': {
                    backbone: {
                        'layer_name': self.models[backbone]._target_layer_name,
                        **self.models[backbone].target_layer_info,
                    }
                    for backbone in self.models
                },
            }

        # Combine heatmaps
        heatmaps_list = list(individual_heatmaps.values())

        if mode == 'and':
            # AND mode: multiply normalized heatmaps
            # This produces intersection - areas that ALL models attend to
            consensus_heatmap = np.ones_like(heatmaps_list[0])
            for hmap in heatmaps_list:
                # Normalize each to 0-1
                hmap_norm = (hmap - hmap.min()) / (hmap.max() - hmap.min() + 1e-8)
                consensus_heatmap *= hmap_norm

            # Re-normalize result
            if consensus_heatmap.max() > 0:
                consensus_heatmap = consensus_heatmap / consensus_heatmap.max()

        elif mode == 'average':
            # AVERAGE mode: average heatmaps
            # This produces union-like behavior - areas that ANY model attends to
            consensus_heatmap = np.mean(heatmaps_list, axis=0)

            # Normalize
            if consensus_heatmap.max() > 0:
                consensus_heatmap = (consensus_heatmap - consensus_heatmap.min()) / \
                                   (consensus_heatmap.max() - consensus_heatmap.min() + 1e-8)
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'and' or 'average'")

        # Compute consensus prediction (weighted by confidence)
        total_conf = sum(p['confidence'] for p in predictions.values())
        weighted_votes = {}
        for bb, pred in predictions.items():
            cls = pred['class']
            weight = pred['confidence'] / total_conf
            weighted_votes[cls] = weighted_votes.get(cls, 0) + weight

        consensus_class = max(weighted_votes, key=weighted_votes.get)
        consensus_confidence = weighted_votes[consensus_class]

        if debug:
            logger.info(f"[CONSENSUS] Mode: {mode}")
            logger.info(f"[CONSENSUS] Consensus prediction: {['glioma', 'meningioma', 'pituitary', 'notumor'][consensus_class]} ({consensus_confidence:.2%})")
            logger.info(f"[CONSENSUS] Heatmap stats: min={consensus_heatmap.min():.4f}, max={consensus_heatmap.max():.4f}, mean={consensus_heatmap.mean():.4f}")

        # Determine overall consensus status
        if failed_models:
            consensus_cam_status = 'partial'  # Some models failed but we have results
        else:
            consensus_cam_status = 'ok'

        return {
            'heatmap': consensus_heatmap,
            'individual_heatmaps': individual_heatmaps,
            'individual_cam_status': individual_cam_status,
            'predictions': predictions,
            'consensus_prediction': {
                'class': consensus_class,
                'confidence': consensus_confidence,
                'class_name': ['glioma', 'meningioma', 'pituitary', 'notumor'][consensus_class]
            },
            'mode': mode,
            'consensus_cam_status': consensus_cam_status,
            'failed_models': failed_models if failed_models else None,
            'cam_layer_info': {
                backbone: {
                    'layer_name': self.models[backbone]._target_layer_name,
                    **self.models[backbone].target_layer_info,
                }
                for backbone in self.models
            },
        }

    def generate_consensus_mask(
        self,
        image_path: Path,
        mode: Literal['and', 'average'] = 'and',
        threshold_method: str = 'otsu',
        percentile: int = 85,
        output_dir: Optional[Path] = None,
        save_debug: bool = True,
        debug: bool = False,
    ) -> Dict:
        """
        Complete pipeline: image -> consensus CAM -> mask.

        Args:
            image_path: Path to input MRI
            mode: Consensus mode ('and' or 'average')
            threshold_method: 'otsu' or 'percentile'
            percentile: For percentile thresholding
            output_dir: Where to save outputs
            save_debug: Save intermediate visualizations
            debug: Enable debug logging

        Returns:
            dict with consensus results and mask
        """
        image_path = Path(image_path)

        print(f"\n{'='*60}")
        print(f"GENERATING CONSENSUS TUMOR MASK ({mode.upper()} mode)")
        print(f"{'='*60}")
        print(f"Input: {image_path.name}")
        print(f"Models: {list(self.models.keys())}")

        # Generate consensus CAM
        print(f"\n[1/3] Generating consensus GradCAM ({mode} mode)...")
        result = self.generate_consensus_cam(image_path, mode=mode, debug=debug)

        consensus_heatmap = result['heatmap']
        print(f"  Consensus heatmap range: {consensus_heatmap.min():.3f} to {consensus_heatmap.max():.3f}")

        # Show individual predictions
        for bb, pred in result['predictions'].items():
            print(f"  {bb}: {pred['class_name']} ({pred['confidence']*100:.1f}%)")
        print(f"  → Consensus: {result['consensus_prediction']['class_name']} ({result['consensus_prediction']['confidence']*100:.1f}%)")

        # Convert to mask using first model's method
        print(f"\n[2/3] Converting to binary mask ({threshold_method})...")
        first_model = next(iter(self.models.values()))
        mask_2d = first_model.heatmap_to_mask(
            consensus_heatmap,
            threshold_method,
            percentile,
            image_path=image_path,  # Pass for edge case debug tiles
        )

        tumor_pixels = mask_2d.sum()
        total_pixels = mask_2d.size
        print(f"  Tumor pixels: {tumor_pixels:,} / {total_pixels:,} ({tumor_pixels/total_pixels*100:.2f}%)")

        # Save outputs
        paths = {}
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            print(f"\n[3/3] Saving outputs to {output_dir}...")

            # Save mask
            mask_path = output_dir / f"tumor_mask_consensus_{mode}.npy"
            np.save(mask_path, mask_2d)
            paths['mask'] = mask_path
            print(f"  ✓ Mask: {mask_path.name}")

            # Save consensus heatmap
            heatmap_path = output_dir / f"gradcam_consensus_{mode}.npy"
            np.save(heatmap_path, consensus_heatmap)
            paths['heatmap'] = heatmap_path
            print(f"  ✓ Heatmap: {heatmap_path.name}")

            # Save individual heatmaps
            for bb, hmap in result['individual_heatmaps'].items():
                hmap_path = output_dir / f"gradcam_{bb}.npy"
                np.save(hmap_path, hmap)
                paths[f'heatmap_{bb}'] = hmap_path

            if save_debug:
                # Create visualization
                viz_path = output_dir / f"consensus_visualization_{mode}.png"
                self._save_consensus_visualization(
                    image_path, result, mask_2d, mode, viz_path
                )
                paths['visualization'] = viz_path
                print(f"  ✓ Visualization: {viz_path.name}")

        print(f"\n{'='*60}")
        print(f"✓ CONSENSUS MASK GENERATION COMPLETE")
        print(f"{'='*60}\n")

        return {
            'mask_2d': mask_2d,
            'heatmap': consensus_heatmap,
            'individual_heatmaps': result['individual_heatmaps'],
            'predictions': result['predictions'],
            'consensus_prediction': result['consensus_prediction'],
            'mode': mode,
            'paths': paths,
        }

    def _save_consensus_visualization(
        self,
        image_path: Path,
        result: Dict,
        mask: np.ndarray,
        mode: str,
        output_path: Path,
    ):
        """Save consensus visualization with all individual CAMs."""
        num_models = len(result['individual_heatmaps'])
        fig, axes = plt.subplots(2, num_models + 2, figsize=(5 * (num_models + 2), 10))

        # Load original image
        img = Image.open(image_path).convert('L')
        img_array = np.array(img)

        # Row 1: Original + Individual CAMs + Consensus CAM
        axes[0, 0].imshow(img_array, cmap='gray')
        axes[0, 0].set_title('Original MRI', fontsize=11, fontweight='bold')
        axes[0, 0].axis('off')

        for i, (bb, hmap) in enumerate(result['individual_heatmaps'].items()):
            pred = result['predictions'][bb]
            axes[0, i + 1].imshow(img_array, cmap='gray')
            axes[0, i + 1].imshow(hmap, cmap='jet', alpha=0.5)
            axes[0, i + 1].set_title(f'{bb.upper()}\n{pred["class_name"]} ({pred["confidence"]*100:.0f}%)',
                                     fontsize=10)
            axes[0, i + 1].axis('off')

        # Consensus CAM
        axes[0, -1].imshow(img_array, cmap='gray')
        axes[0, -1].imshow(result['heatmap'], cmap='jet', alpha=0.5)
        cons_pred = result['consensus_prediction']
        axes[0, -1].set_title(f'CONSENSUS ({mode.upper()})\n{cons_pred["class_name"]} ({cons_pred["confidence"]*100:.0f}%)',
                              fontsize=10, fontweight='bold')
        axes[0, -1].axis('off')

        # Row 2: Heatmaps only + Mask
        axes[1, 0].imshow(img_array, cmap='gray')
        axes[1, 0].contour(mask, colors='red', linewidths=2)
        axes[1, 0].set_title('Tumor Contour', fontsize=11, fontweight='bold')
        axes[1, 0].axis('off')

        for i, (bb, hmap) in enumerate(result['individual_heatmaps'].items()):
            axes[1, i + 1].imshow(hmap, cmap='hot')
            axes[1, i + 1].set_title(f'{bb} heatmap', fontsize=10)
            axes[1, i + 1].axis('off')

        # Consensus heatmap only
        axes[1, -1].imshow(result['heatmap'], cmap='hot')
        axes[1, -1].set_title(f'Consensus heatmap', fontsize=10)
        axes[1, -1].axis('off')

        plt.suptitle(f'Consensus GradCAM Analysis ({mode.upper()} fusion)',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()


# =============================================================================
# FACTORY FUNCTION - Easy creation of GradCAM with source selection
# =============================================================================

def create_gradcam(
    source: Literal['resnet18', 'resnet50', 'consensus'] = 'resnet18',
    device: str = 'cpu',
    checkpoint_path: Optional[Path] = None,
    consensus_mode: Literal['and', 'average'] = 'and',
) -> Tuple:
    """
    Factory function to create GradCAM generator.

    Args:
        source: 'resnet18', 'resnet50', or 'consensus'
        device: 'cuda', 'mps', or 'cpu'
        checkpoint_path: Override default checkpoint (only for single model)
        consensus_mode: For consensus, 'and' or 'average'

    Returns:
        Tuple of (generator, source_name, is_consensus)

    Usage:
        # Single model
        cam, name, is_cons = create_gradcam('resnet18')
        result = cam.generate_tumor_mask(image_path)

        # Consensus
        cam, name, is_cons = create_gradcam('consensus')
        result = cam.generate_consensus_mask(image_path, mode='and')
    """
    if source in ('resnet18', 'resnet50'):
        generator = GradCAMTumorMask(
            model_path=checkpoint_path,
            device=device,
            backbone=source,
        )
        return generator, source, False

    elif source == 'consensus':
        generator = ConsensusGradCAM(device=device)
        return generator, f'consensus_{consensus_mode}', True

    else:
        raise ValueError(f"Unknown source: {source}. Use one of {CAM_SOURCES}")


if __name__ == "__main__":
    # Test
    import sys
    import logging

    # Configure logging to show debug output
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s',
        datefmt='%H:%M:%S'
    )

    # Paths
    model_path = Path("models/resnet18_fold1_best.pth")
    test_image = Path("data/Testing/meningioma/Te-me_0304.jpg")
    output_dir = Path("test_tumor_mask")

    # Try alternative paths if defaults don't exist
    if not test_image.exists():
        alt_paths = [
            Path("data/Testing_noisy/meningioma/Te-me_0094.jpg"),
            Path("data/maxwell_brain_tumor/multi_class_dataset/glioma/Orvile_glioma_882.jpg"),
        ]
        for alt in alt_paths:
            if alt.exists():
                test_image = alt
                break

    if not model_path.exists():
        print(f"Model not found: {model_path}")
        print("Please provide correct model path")
        sys.exit(1)

    if not test_image.exists():
        print(f"Test image not found: {test_image}")
        sys.exit(1)

    # Generate mask
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    print(f"Test image: {test_image}")

    masker = GradCAMTumorMask(model_path, device=device)
    result = masker.generate_tumor_mask(
        test_image,
        output_dir=output_dir,
        threshold_method='percentile',
        percentile=85,
        save_debug=True
    )

    print(f"\n✓ Test complete!")
    print(f"Check outputs in: {output_dir}/")

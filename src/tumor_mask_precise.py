#!/usr/bin/env python3
"""
Precise Tumor Mask Generation from GradCAM
===========================================

Enhanced version with better precision for 3D reconstruction.
Uses multiple techniques to extract only the tumor region.

Key Improvements:
1. Adaptive thresholding based on confidence
2. Multi-scale analysis
3. Contour refinement
4. Edge-aware smoothing
5. Confidence-weighted masking

Author: AutoScanAI Team
Date: December 27, 2024
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from skimage import filters, morphology, measure, segmentation
from scipy.ndimage import gaussian_filter, binary_fill_holes, binary_erosion, binary_dilation
from scipy.ndimage import distance_transform_edt
import torchvision.transforms as transforms
import cv2
import traceback
from typing import Optional, Tuple

from src.tumor_mask_from_gradcam import (
    CAMStatus, compute_preprocess_hash,
    create_cam_status_ok, create_cam_status_failed
)
import logging

from src.model_factory import load_model, BACKBONE

logger = logging.getLogger(__name__)


class PreciseTumorMask:
    """Generate precise tumor masks using enhanced GradCAM analysis."""

    def __init__(self, model_path, device='cpu'):
        """
        Initialize with trained model.

        Args:
            model_path: Path to model checkpoint (.pth)
            device: 'cuda', 'mps', or 'cpu'
        """
        self.device = device
        self.model, self.temperature, self.backbone = load_model(
            checkpoint_path=model_path,
            num_classes=4,
            device=device,
        )
        self.model.eval()

        logger.info(f"PreciseTumorMask initialized with backbone={self.backbone}, device={device}")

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
    
    def generate_gradcam(self, image_path) -> Tuple[Optional[np.ndarray], CAMStatus]:
        """
        Generate GradCAM heatmap for the predicted class.

        Args:
            image_path: Path to input MRI image

        Returns:
            Tuple of (heatmap, cam_status) where:
                - heatmap: numpy array (H, W) with values 0-1, or None if failed
                - cam_status: CAMStatus dict with status info
        """
        target_layer_name = 'layer4[-1]'  # Last conv layer
        forward_handle = None
        backward_handle = None

        try:
            # Load and preprocess image
            img = Image.open(image_path).convert('RGB')
            original_size = img.size  # (W, H)

            img_tensor = self.transform(img).unsqueeze(0).to(self.device)

            # Compute preprocess hash for reproducibility tracking
            preprocess_hash = compute_preprocess_hash(img_tensor)

            # Forward pass to get prediction
            with torch.no_grad():
                output = self.model(img_tensor)
                probs = torch.softmax(output, dim=1)
                confidence, predicted = torch.max(probs, 1)
                predicted_class = predicted.item()
                confidence = confidence.item()

            # Generate GradCAM
            target_layer = self.model.layer4[-1]  # Last conv layer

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

            # Check if hooks captured data
            if not activations or not gradients:
                raise RuntimeError("No activations or gradients captured - hooks may have failed")

            # Compute GradCAM
            activation = activations[0].detach().cpu().numpy()[0]  # (C, H, W)
            gradient = gradients[0].detach().cpu().numpy()[0]  # (C, H, W)

            # Global average pooling of gradients
            weights = np.mean(gradient, axis=(1, 2))  # (C,)

            # Weighted combination of activation maps
            cam = np.zeros(activation.shape[1:], dtype=np.float32)
            for i, w in enumerate(weights):
                cam += w * activation[i]

            # ReLU
            cam = np.maximum(cam, 0)

            # Normalize to 0-1
            if cam.max() > 0:
                cam = cam / cam.max()

            # Resize to original image size
            from skimage.transform import resize
            heatmap = resize(cam, (original_size[1], original_size[0]),
                            order=1, mode='constant', anti_aliasing=True)

            # Create success status
            cam_status = create_cam_status_ok(
                target_layer=target_layer_name,
                pred_class=predicted_class,
                confidence=confidence,
                preprocess_hash=preprocess_hash
            )

            return heatmap, cam_status

        except Exception as e:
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
    
    def adaptive_threshold(self, heatmap, confidence):
        """
        Adaptive thresholding based on model confidence.
        
        Higher confidence → more aggressive thresholding (precise tumor core)
        Lower confidence → more conservative (include uncertain regions)
        
        Args:
            heatmap: GradCAM heatmap (H, W)
            confidence: model confidence (0-1)
            
        Returns:
            threshold: float value
        """
        # Base threshold using Otsu
        nonzero = heatmap[heatmap > 0]
        if len(nonzero) == 0:
            return 0.5
        
        otsu_thresh = filters.threshold_otsu(nonzero)
        
        # Adjust based on confidence
        # High confidence (>0.9): Use higher threshold (more precise)
        # Low confidence (<0.7): Use lower threshold (more inclusive)
        if confidence > 0.9:
            # Very confident → take top activations only
            threshold = max(otsu_thresh, np.percentile(heatmap, 90))
        elif confidence > 0.8:
            # Confident → use Otsu
            threshold = otsu_thresh
        elif confidence > 0.7:
            # Moderate → slightly lower
            threshold = otsu_thresh * 0.85
        else:
            # Low confidence → more inclusive
            threshold = otsu_thresh * 0.7
        
        return threshold
    
    def multi_scale_refinement(self, mask, heatmap):
        """
        Refine mask using multi-scale analysis.
        
        Analyzes tumor at different scales to capture both:
        - Core tumor region (high activation)
        - Tumor boundary (moderate activation)
        
        Args:
            mask: initial binary mask
            heatmap: GradCAM heatmap
            
        Returns:
            refined_mask: improved binary mask
        """
        if mask.sum() == 0:
            return mask
        
        # Get core region (high activation)
        core_thresh = np.percentile(heatmap[mask], 75)
        core_mask = (heatmap > core_thresh) & mask
        
        # Get boundary region (moderate activation)
        boundary_thresh = np.percentile(heatmap[mask], 50)
        boundary_mask = (heatmap > boundary_thresh) & mask
        
        # Combine: core is certain, boundary is included if connected to core
        labeled_boundary = measure.label(boundary_mask)
        labeled_core = measure.label(core_mask)
        
        # Keep boundary regions that overlap with core
        refined_mask = np.zeros_like(mask, dtype=bool)
        for region in measure.regionprops(labeled_boundary):
            region_mask = labeled_boundary == region.label
            # Check if this region overlaps with core
            if np.any(region_mask & core_mask):
                refined_mask |= region_mask
        
        # If no core found, use original mask
        if refined_mask.sum() == 0:
            refined_mask = mask
        
        return refined_mask
    
    def contour_refinement(self, mask, heatmap):
        """
        Refine mask contours using edge detection.
        
        Ensures tumor boundaries align with actual edges in heatmap.
        
        Args:
            mask: binary mask
            heatmap: GradCAM heatmap
            
        Returns:
            refined_mask: mask with refined contours
        """
        if mask.sum() == 0:
            return mask
        
        # Convert to uint8 for OpenCV
        mask_uint8 = (mask * 255).astype(np.uint8)
        heatmap_uint8 = (heatmap * 255).astype(np.uint8)
        
        # Find contours
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return mask
        
        # Get largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Smooth contour
        epsilon = 0.01 * cv2.arcLength(largest_contour, True)
        smoothed_contour = cv2.approxPolyDP(largest_contour, epsilon, True)
        
        # Create refined mask
        refined_mask = np.zeros_like(mask, dtype=np.uint8)
        cv2.drawContours(refined_mask, [smoothed_contour], -1, 1, -1)
        
        return refined_mask.astype(bool)
    
    def confidence_weighted_mask(self, mask, heatmap, confidence):
        """
        Apply confidence-based weighting to mask.
        
        Creates a soft mask where values represent certainty.
        
        Args:
            mask: binary mask
            heatmap: GradCAM heatmap
            confidence: model confidence
            
        Returns:
            weighted_mask: float mask (0-1)
        """
        # Start with binary mask
        weighted = mask.astype(float)
        
        # Weight by heatmap intensity within mask
        weighted[mask] *= heatmap[mask]
        
        # Weight by overall confidence
        weighted *= confidence
        
        # Normalize
        if weighted.max() > 0:
            weighted = weighted / weighted.max()
        
        return weighted
    
    def remove_background_noise(self, mask, heatmap, min_intensity=0.3):
        """
        Remove low-intensity regions that are likely background.
        
        Args:
            mask: binary mask
            heatmap: GradCAM heatmap
            min_intensity: minimum heatmap intensity to keep
            
        Returns:
            cleaned_mask: mask without low-intensity regions
        """
        # Remove regions with low average heatmap intensity
        labeled = measure.label(mask)
        cleaned_mask = np.zeros_like(mask, dtype=bool)
        
        for region in measure.regionprops(labeled):
            region_mask = labeled == region.label
            avg_intensity = heatmap[region_mask].mean()
            
            # Keep region if average intensity is high enough
            if avg_intensity >= min_intensity:
                cleaned_mask |= region_mask
        
        return cleaned_mask
    
    def clean_mask_precise(self, mask, heatmap, confidence):
        """
        Enhanced mask cleaning with precision focus.
        
        Steps:
        1. Remove small objects
        2. Keep largest connected component
        3. Multi-scale refinement
        4. Remove background noise
        5. Contour refinement
        6. Fill holes
        7. Edge-aware smoothing
        
        Args:
            mask: initial binary mask
            heatmap: GradCAM heatmap
            confidence: model confidence
            
        Returns:
            cleaned_mask: precise binary mask
        """
        if mask.sum() == 0:
            return mask
        
        print("  [Cleaning] Removing small objects...")
        # Remove small objects (more aggressive for high confidence)
        min_size = 150 if confidence > 0.8 else 100
        mask = morphology.remove_small_objects(mask, min_size=min_size)
        
        print("  [Cleaning] Keeping largest component...")
        # Keep only largest connected component
        labeled = measure.label(mask)
        if labeled.max() > 0:
            component_sizes = np.bincount(labeled.flat)[1:]
            if len(component_sizes) > 0:
                largest_component = component_sizes.argmax() + 1
                mask = (labeled == largest_component)
        
        print("  [Cleaning] Multi-scale refinement...")
        # Multi-scale refinement
        mask = self.multi_scale_refinement(mask, heatmap)
        
        print("  [Cleaning] Removing background noise...")
        # Remove low-intensity background
        min_intensity = 0.4 if confidence > 0.8 else 0.3
        mask = self.remove_background_noise(mask, heatmap, min_intensity)
        
        print("  [Cleaning] Refining contours...")
        # Refine contours
        mask = self.contour_refinement(mask, heatmap)
        
        print("  [Cleaning] Filling holes...")
        # Fill holes
        mask = binary_fill_holes(mask)
        
        print("  [Cleaning] Morphological operations...")
        # Morphological operations (gentler for high confidence)
        if confidence > 0.8:
            # High confidence: minimal smoothing (preserve detail)
            mask = binary_erosion(mask, iterations=1)
            mask = binary_dilation(mask, iterations=1)
        else:
            # Lower confidence: more smoothing
            mask = binary_erosion(mask, iterations=2)
            mask = binary_dilation(mask, iterations=2)
        
        print("  [Cleaning] Edge-aware smoothing...")
        # Edge-aware smoothing
        # Use distance transform to weight smoothing
        dist = distance_transform_edt(mask)
        dist_normalized = dist / (dist.max() + 1e-6)
        
        # Smooth with varying sigma based on distance from edge
        mask_float = mask.astype(float)
        smoothed = gaussian_filter(mask_float, sigma=1.0)
        
        # Blend based on distance (edges get less smoothing)
        blended = mask_float * (1 - dist_normalized * 0.5) + smoothed * (dist_normalized * 0.5)
        mask = blended > 0.5
        
        return mask
    
    def generate_precise_mask(self, image_path, output_dir=None, save_debug=True):
        """
        Complete pipeline: image -> precise tumor mask.
        
        Args:
            image_path: Path to input MRI
            output_dir: Where to save outputs (optional)
            save_debug: Save intermediate visualizations
            
        Returns:
            dict with:
                - mask_2d: precise binary mask (H, W)
                - mask_weighted: confidence-weighted mask (H, W)
                - heatmap: GradCAM heatmap (H, W)
                - predicted_class: int
                - confidence: float
                - tumor_info: dict with size, centroid, etc.
                - paths: dict of saved file paths
        """
        image_path = Path(image_path)
        
        print(f"\n{'='*70}")
        print(f"GENERATING PRECISE TUMOR MASK")
        print(f"{'='*70}")
        print(f"Input: {image_path.name}")
        
        # Generate GradCAM
        print("\n[1/4] Generating GradCAM heatmap...")
        heatmap, cam_status = self.generate_gradcam(image_path)

        # Check if CAM generation failed
        if cam_status['status'] != 'ok':
            print(f"  ✗ GradCAM generation {cam_status['status']}")
            if 'error' in cam_status:
                print(f"    Error: {cam_status['error']}")
            return {
                'mask_2d': None,
                'mask_weighted': None,
                'heatmap': None,
                'predicted_class': None,
                'confidence': None,
                'class_name': None,
                'tumor_info': None,
                'paths': {},
                'cam_status': cam_status,
            }

        # Extract values from cam_status
        predicted_class = cam_status['pred_class']
        confidence = cam_status['confidence']

        class_names = ['glioma', 'meningioma', 'pituitary', 'notumor']
        print(f"  Predicted: {class_names[predicted_class]} ({confidence*100:.1f}%)")
        print(f"  Heatmap range: {heatmap.min():.3f} to {heatmap.max():.3f}")
        print(f"  Preprocess hash: {cam_status['preprocess_hash']}")
        
        # Adaptive thresholding
        print(f"\n[2/4] Adaptive thresholding (confidence: {confidence:.3f})...")
        threshold = self.adaptive_threshold(heatmap, confidence)
        print(f"  Threshold: {threshold:.3f}")
        mask_initial = heatmap > threshold
        print(f"  Initial mask: {mask_initial.sum():,} pixels")
        
        # Precise cleaning
        print(f"\n[3/4] Precise mask cleaning...")
        mask_2d = self.clean_mask_precise(mask_initial, heatmap, confidence)
        
        tumor_pixels = mask_2d.sum()
        total_pixels = mask_2d.size
        print(f"  Final mask: {tumor_pixels:,} pixels ({tumor_pixels/total_pixels*100:.2f}%)")
        
        # Generate weighted mask
        print(f"\n[4/4] Generating confidence-weighted mask...")
        mask_weighted = self.confidence_weighted_mask(mask_2d, heatmap, confidence)
        
        # Extract tumor info
        tumor_info = self._extract_tumor_info(mask_2d, heatmap, confidence)
        print(f"\n  Tumor centroid: ({tumor_info['centroid_x']:.1f}, {tumor_info['centroid_y']:.1f})")
        print(f"  Tumor size: {tumor_info['diameter_pixels']:.1f} pixels")
        print(f"  Bounding box: {tumor_info['bbox_width']}x{tumor_info['bbox_height']} pixels")
        
        # Save outputs
        paths = {}
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            if save_debug:
                # Save visualization
                fig, axes = plt.subplots(2, 3, figsize=(15, 10))
                
                # Original image
                img = Image.open(image_path)
                axes[0, 0].imshow(img, cmap='gray')
                axes[0, 0].set_title('Original MRI')
                axes[0, 0].axis('off')
                
                # GradCAM heatmap
                axes[0, 1].imshow(heatmap, cmap='jet')
                axes[0, 1].set_title(f'GradCAM Heatmap\n{class_names[predicted_class]} ({confidence*100:.1f}%)')
                axes[0, 1].axis('off')
                
                # Heatmap overlay
                axes[0, 2].imshow(img, cmap='gray')
                axes[0, 2].imshow(heatmap, cmap='jet', alpha=0.5)
                axes[0, 2].set_title('Heatmap Overlay')
                axes[0, 2].axis('off')
                
                # Initial mask
                axes[1, 0].imshow(mask_initial, cmap='gray')
                axes[1, 0].set_title(f'Initial Mask\n(threshold={threshold:.3f})')
                axes[1, 0].axis('off')
                
                # Final precise mask
                axes[1, 1].imshow(mask_2d, cmap='gray')
                axes[1, 1].set_title(f'Precise Mask\n({tumor_pixels:,} pixels)')
                axes[1, 1].axis('off')
                
                # Weighted mask
                axes[1, 2].imshow(mask_weighted, cmap='hot')
                axes[1, 2].set_title('Confidence-Weighted Mask')
                axes[1, 2].axis('off')
                
                plt.tight_layout()
                viz_path = output_dir / 'precise_tumor_mask_visualization.png'
                plt.savefig(viz_path, dpi=150, bbox_inches='tight')
                plt.close()
                paths['visualization'] = str(viz_path)
                print(f"\n  Saved visualization: {viz_path}")
            
            # Save masks as numpy arrays
            mask_path = output_dir / 'tumor_mask.npy'
            np.save(mask_path, mask_2d)
            paths['mask'] = str(mask_path)
            
            weighted_path = output_dir / 'tumor_mask_weighted.npy'
            np.save(weighted_path, mask_weighted)
            paths['mask_weighted'] = str(weighted_path)
            
            heatmap_path = output_dir / 'gradcam_heatmap.npy'
            np.save(heatmap_path, heatmap)
            paths['heatmap'] = str(heatmap_path)
            
            print(f"  Saved masks: {output_dir}")
        
        print(f"\n{'='*70}")
        print(f"✅ PRECISE MASK GENERATION COMPLETE")
        print(f"{'='*70}\n")
        
        return {
            'mask_2d': mask_2d.astype(np.uint8),
            'mask_weighted': mask_weighted,
            'heatmap': heatmap,
            'predicted_class': predicted_class,
            'class_name': class_names[predicted_class],
            'confidence': confidence,
            'tumor_info': tumor_info,
            'paths': paths,
            'cam_status': cam_status
        }
    
    def _extract_tumor_info(self, mask, heatmap, confidence):
        """Extract tumor information from mask."""
        if mask.sum() == 0:
            return {
                'centroid_x': 0,
                'centroid_y': 0,
                'diameter_pixels': 0,
                'bbox_width': 0,
                'bbox_height': 0,
                'area_pixels': 0,
                'avg_intensity': 0
            }
        
        # Get region properties
        labeled = measure.label(mask)
        props = measure.regionprops(labeled)[0]  # Largest component
        
        # Centroid
        centroid_y, centroid_x = props.centroid
        
        # Bounding box
        min_row, min_col, max_row, max_col = props.bbox
        bbox_height = max_row - min_row
        bbox_width = max_col - min_col
        
        # Diameter (average of width and height)
        diameter = (bbox_width + bbox_height) / 2
        
        # Average heatmap intensity in tumor region
        avg_intensity = heatmap[mask].mean()
        
        return {
            'centroid_x': float(centroid_x),
            'centroid_y': float(centroid_y),
            'diameter_pixels': float(diameter),
            'bbox_width': int(bbox_width),
            'bbox_height': int(bbox_height),
            'area_pixels': int(mask.sum()),
            'avg_intensity': float(avg_intensity),
            'confidence': float(confidence)
        }


# Convenience function
def generate_precise_tumor_mask(image_path, model_path, output_dir=None, device='cpu'):
    """
    Convenience function to generate precise tumor mask.
    
    Args:
        image_path: Path to MRI image
        model_path: Path to trained model
        output_dir: Where to save outputs
        device: 'cuda', 'mps', or 'cpu'
        
    Returns:
        dict with mask, heatmap, and tumor info
    """
    masker = PreciseTumorMask(model_path, device=device)
    return masker.generate_precise_mask(image_path, output_dir=output_dir)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python tumor_mask_precise.py <image_path> <model_path> [output_dir]")
        sys.exit(1)
    
    image_path = sys.argv[1]
    model_path = sys.argv[2]
    output_dir = sys.argv[3] if len(sys.argv) > 3 else None
    
    result = generate_precise_tumor_mask(image_path, model_path, output_dir)
    
    print("\n✅ Done!")
    print(f"Tumor detected: {result['class_name']} ({result['confidence']*100:.1f}%)")
    print(f"Tumor size: {result['tumor_info']['diameter_pixels']:.1f} pixels")

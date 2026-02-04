"""
Advanced 3D Brain and Tumor Reconstruction from Single MRI Slice

This module provides state-of-the-art 3D reconstruction capabilities:
1. Deep learning-based depth estimation
2. Anatomically-aware brain structure modeling
3. Accurate tumor segmentation and localization
4. High-quality mesh generation with smoothing
5. Multi-resolution processing for detail preservation

Author: AutoScanAI Team
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
from PIL import Image
import nibabel as nib
from scipy.ndimage import gaussian_filter, binary_closing, binary_opening
from skimage.measure import marching_cubes
from skimage.morphology import remove_small_objects, remove_small_holes
import warnings

warnings.filterwarnings('ignore')

# Try to import advanced localization modules
try:
    from localization_integration import (
        LocalizationConfig,
        PipelineLocalizer
    )
    from stage1_loader import build_resnet50_gray4, load_resnet50_checkpoint
    from stage2_robustness import RobustBrainMaskExtractor
    ADVANCED_LOCALIZATION_AVAILABLE = True
except ImportError:
    ADVANCED_LOCALIZATION_AVAILABLE = False


# ============================================================================
# NEURAL NETWORK MODULES FOR 3D RECONSTRUCTION
# ============================================================================

class DepthEstimationNetwork(nn.Module):
    """
    U-Net style network for estimating depth information from 2D MRI slice.
    Predicts a depth map that helps reconstruct 3D volume structure.
    """
    def __init__(self, in_channels=1, base_features=64):
        super().__init__()
        
        # Encoder
        self.enc1 = self._conv_block(in_channels, base_features)
        self.enc2 = self._conv_block(base_features, base_features * 2)
        self.enc3 = self._conv_block(base_features * 2, base_features * 4)
        self.enc4 = self._conv_block(base_features * 4, base_features * 8)
        
        # Bottleneck
        self.bottleneck = self._conv_block(base_features * 8, base_features * 16)
        
        # Decoder
        self.dec4 = self._upconv_block(base_features * 16, base_features * 8)
        self.dec3 = self._upconv_block(base_features * 8, base_features * 4)
        self.dec2 = self._upconv_block(base_features * 4, base_features * 2)
        self.dec1 = self._upconv_block(base_features * 2, base_features)
        
        # Output: depth map (single channel)
        self.out = nn.Conv2d(base_features, 1, kernel_size=1)
        
        self.pool = nn.MaxPool2d(2, 2)
        
    def _conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def _upconv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        
        # Bottleneck
        b = self.bottleneck(self.pool(e4))
        
        # Decoder with skip connections
        d4 = self.dec4(b) + e4
        d3 = self.dec3(d4) + e3
        d2 = self.dec2(d3) + e2
        d1 = self.dec1(d2) + e1
        
        # Output depth map
        depth = torch.sigmoid(self.out(d1))
        return depth


class TumorSegmentationNetwork(nn.Module):
    """
    Advanced segmentation network with attention mechanisms for precise tumor boundary detection.
    """
    def __init__(self, in_channels=1, base_features=64):
        super().__init__()
        
        # Encoder with attention
        self.enc1 = self._conv_block(in_channels, base_features)
        self.att1 = self._attention_block(base_features)
        
        self.enc2 = self._conv_block(base_features, base_features * 2)
        self.att2 = self._attention_block(base_features * 2)
        
        self.enc3 = self._conv_block(base_features * 2, base_features * 4)
        self.att3 = self._attention_block(base_features * 4)
        
        self.enc4 = self._conv_block(base_features * 4, base_features * 8)
        
        # Bottleneck
        self.bottleneck = self._conv_block(base_features * 8, base_features * 16)
        
        # Decoder
        self.dec4 = self._upconv_block(base_features * 16, base_features * 8)
        self.dec3 = self._upconv_block(base_features * 8, base_features * 4)
        self.dec2 = self._upconv_block(base_features * 4, base_features * 2)
        self.dec1 = self._upconv_block(base_features * 2, base_features)
        
        # Output: tumor mask (single channel)
        self.out = nn.Conv2d(base_features, 1, kernel_size=1)
        
        self.pool = nn.MaxPool2d(2, 2)
        
    def _conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def _upconv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def _attention_block(self, channels):
        """Spatial attention mechanism"""
        return nn.Sequential(
            nn.Conv2d(channels, channels // 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 8, channels, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # Encoder with attention
        e1 = self.enc1(x)
        e1 = e1 * self.att1(e1)
        
        e2 = self.enc2(self.pool(e1))
        e2 = e2 * self.att2(e2)
        
        e3 = self.enc3(self.pool(e2))
        e3 = e3 * self.att3(e3)
        
        e4 = self.enc4(self.pool(e3))
        
        # Bottleneck
        b = self.bottleneck(self.pool(e4))
        
        # Decoder with skip connections
        d4 = self.dec4(b) + e4
        d3 = self.dec3(d4) + e3
        d2 = self.dec2(d3) + e2
        d1 = self.dec1(d2) + e1
        
        # Output segmentation mask
        mask = torch.sigmoid(self.out(d1))
        return mask


# ============================================================================
# 3D RECONSTRUCTION ENGINE
# ============================================================================

class Brain3DReconstructor:
    """
    Main class for reconstructing accurate 3D brain and tumor models from single MRI slice.
    """
    
    def __init__(self, device='cpu', use_pretrained=False):
        """
        Initialize the 3D reconstructor.
        
        Args:
            device: 'cpu' or 'cuda'
            use_pretrained: Load pretrained weights if available
        """
        self.device = torch.device(device)
        
        # Initialize networks
        self.depth_net = DepthEstimationNetwork().to(self.device)
        self.segment_net = TumorSegmentationNetwork().to(self.device)
        
        # Set to eval mode
        self.depth_net.eval()
        self.segment_net.eval()
        
        # Load pretrained weights if available
        if use_pretrained:
            self._load_pretrained_weights()
    
    def _load_pretrained_weights(self):
        """Load pretrained model weights if they exist"""
        root = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")
        depth_path = root / "models" / "depth_estimator.pth"
        segment_path = root / "models" / "tumor_segmentor.pth"
        
        if depth_path.exists():
            self.depth_net.load_state_dict(torch.load(depth_path, map_location=self.device))
            print(f"[INFO] Loaded depth estimation weights from {depth_path}")
        
        if segment_path.exists():
            self.segment_net.load_state_dict(torch.load(segment_path, map_location=self.device))
            print(f"[INFO] Loaded segmentation weights from {segment_path}")
    
    def load_and_preprocess_image(self, image_path: Path, target_size=(256, 256)) -> Tuple[np.ndarray, torch.Tensor]:
        """
        Load and preprocess MRI image.
        
        Returns:
            original_array: Original image as numpy array (H, W)
            tensor: Preprocessed tensor for neural networks (1, 1, H, W)
        """
        # Load image
        img = Image.open(image_path).convert('L')
        img_array = np.array(img).astype(np.float32)
        
        # Normalize to [0, 1]
        img_array = (img_array - img_array.min()) / (img_array.max() - img_array.min() + 1e-8)
        
        # Resize for network input
        img_resized = Image.fromarray((img_array * 255).astype(np.uint8))
        img_resized = img_resized.resize(target_size, Image.BILINEAR)
        img_resized = np.array(img_resized).astype(np.float32) / 255.0
        
        # Convert to tensor
        tensor = torch.from_numpy(img_resized).unsqueeze(0).unsqueeze(0).to(self.device)
        
        return img_array, tensor
    
    def estimate_depth_map(self, image_tensor: torch.Tensor, use_heuristic: bool = True) -> np.ndarray:
        """
        Estimate depth map from 2D MRI slice.

        By default uses heuristic depth estimation based on brain structure,
        which produces better results than the untrained neural network.

        Args:
            image_tensor: Input tensor (1, 1, H, W)
            use_heuristic: If True, use structure-based heuristic instead of network

        Returns:
            depth_map: Depth values (H, W) in range [0, 1]
        """
        if use_heuristic:
            # Use heuristic depth estimation based on brain structure
            return self._estimate_depth_heuristic(image_tensor)

        # Neural network depth estimation (requires trained weights)
        with torch.no_grad():
            depth = self.depth_net(image_tensor)

        depth_map = depth.squeeze().cpu().numpy()

        # Apply Gaussian smoothing for better continuity
        depth_map = gaussian_filter(depth_map, sigma=2.0)

        return depth_map

    def _estimate_depth_heuristic(self, image_tensor: torch.Tensor) -> np.ndarray:
        """
        Heuristic depth estimation based on brain structure.

        Creates a depth map where:
        - Brain center (based on intensity centroid) is at depth 0.5
        - Depth varies smoothly from center to edges (ellipsoidal model)
        - High-intensity regions (potential tumors) get slight depth bias

        This produces much better 3D reconstruction than untrained network.

        Args:
            image_tensor: Input tensor (1, 1, H, W)

        Returns:
            depth_map: Depth values (H, W) in range [0, 1]
        """
        # Extract image array
        img = image_tensor.squeeze().cpu().numpy()
        H, W = img.shape

        # Normalize to [0, 1]
        img_min, img_max = img.min(), img.max()
        if img_max > img_min:
            img_norm = (img - img_min) / (img_max - img_min)
        else:
            img_norm = np.zeros_like(img)

        # Create brain mask using Otsu threshold
        from skimage.filters import threshold_otsu
        try:
            thresh = threshold_otsu(img_norm)
        except ValueError:
            thresh = 0.1
        brain_mask = img_norm > thresh

        # Find brain centroid (intensity-weighted)
        if brain_mask.any():
            y_coords, x_coords = np.mgrid[0:H, 0:W]
            masked_intensity = img_norm * brain_mask

            total_intensity = masked_intensity.sum()
            if total_intensity > 0:
                cy = (y_coords * masked_intensity).sum() / total_intensity
                cx = (x_coords * masked_intensity).sum() / total_intensity
            else:
                cy, cx = H / 2, W / 2
        else:
            cy, cx = H / 2, W / 2

        # Create ellipsoidal depth model centered on brain
        # Depth = 0.5 at center, decreases toward edges
        y_grid, x_grid = np.ogrid[0:H, 0:W]

        # Compute normalized distance from center
        # Use ellipsoidal model where axial (y) has different scaling than horizontal (x)
        # This mimics brain's shape (wider than tall in axial view)
        dy = (y_grid - cy) / (H / 2)
        dx = (x_grid - cx) / (W / 2)

        # Ellipsoidal distance (brain is roughly ellipsoidal)
        dist = np.sqrt(dx**2 + (dy * 0.8)**2)  # 0.8 accounts for brain shape

        # Convert distance to depth: center = 0.5, edges = 0 or 1
        # Use cosine profile for smooth transition
        depth_map = 0.5 + 0.4 * np.cos(np.clip(dist, 0, 1) * np.pi)

        # Modulate by intensity: brighter regions are slightly "deeper" (more central)
        # This helps place tumors (often brighter) toward center
        intensity_bias = 0.1 * (img_norm - 0.5)
        depth_map = depth_map + intensity_bias

        # Ensure depth is in [0, 1]
        depth_map = np.clip(depth_map, 0, 1).astype(np.float32)

        # Apply smoothing for continuity
        depth_map = gaussian_filter(depth_map, sigma=3.0)

        # Final normalization
        d_min, d_max = depth_map.min(), depth_map.max()
        if d_max > d_min:
            depth_map = (depth_map - d_min) / (d_max - d_min)

        return depth_map
    
    def compute_tumor_depth_from_gradcam(
        self,
        gradcam_heatmap: np.ndarray,
        depth_map: np.ndarray,
        tumor_mask: np.ndarray
    ) -> float:
        """
        Compute optimal tumor depth using GradCAM intensity-weighted centroid.

        Uses the GradCAM heatmap to weight the depth estimation, so the tumor
        is placed at the depth where the model's attention is strongest.

        Args:
            gradcam_heatmap: GradCAM heatmap (H, W), values 0-1
            depth_map: Estimated depth map (H, W), values 0-1
            tumor_mask: Binary tumor mask (H, W)

        Returns:
            tumor_depth: Depth value 0-1 where tumor should be centered
        """
        if not tumor_mask.any():
            return 0.5  # Default to center

        # Use GradCAM intensity as weights for depth estimation
        # This places tumor at depth where model attention is highest
        masked_cam = gradcam_heatmap * tumor_mask
        masked_depth = depth_map * tumor_mask

        # Intensity-weighted depth
        cam_sum = masked_cam.sum()
        if cam_sum > 0:
            # Weight depth by CAM intensity within tumor region
            weighted_depth = (masked_depth * masked_cam).sum() / cam_sum
        else:
            # Fallback: simple mean depth within tumor
            weighted_depth = masked_depth[tumor_mask].mean()

        return float(np.clip(weighted_depth, 0.1, 0.9))

    def segment_tumor(self, image_tensor: torch.Tensor, threshold=0.5) -> np.ndarray:
        """
        Segment tumor region using neural network.
        
        Args:
            image_tensor: Input tensor (1, 1, H, W)
            threshold: Probability threshold for tumor detection
            
        Returns:
            tumor_mask: Binary mask (H, W)
        """
        with torch.no_grad():
            mask_prob = self.segment_net(image_tensor)
        
        mask = (mask_prob.squeeze().cpu().numpy() > threshold).astype(bool)
        
        # Post-processing: remove small artifacts
        mask = remove_small_objects(mask, min_size=50)
        mask = remove_small_holes(mask, area_threshold=50)
        
        # Morphological operations for smoother boundaries
        mask = binary_closing(mask, iterations=2)
        mask = binary_opening(mask, iterations=1)
        
        return mask
    
    def segment_tumor_with_medsam(
        self,
        image_array: np.ndarray,
        image_tensor: torch.Tensor,
        medsam_segmenter,
        bbox_thresh: float = 0.5,
        bbox_padding: int = 10
    ) -> np.ndarray:
        """
        Segment tumor using MedSAM with GradCAM-based bbox prompting and auto-retry.
        
        Bbox extraction priority (GUARANTEED to produce a valid bbox):
        1. GradCAM heatmap from classifier (PREFERRED - most accurate)
        2. Initial mask bbox if non-empty
        3. Center bbox fallback (0.25W to 0.75W, 0.25H to 0.75H)
        
        Auto-retry logic:
        - If coverage > 0.35, retry up to 2 times with tighter bbox:
          * Increase bbox_thresh by +0.15 each retry (cap at 0.8)
          * Decrease bbox_padding by -5 each retry (floor at 0)
        
        Args:
            image_array: Original image array (H, W)
            image_tensor: Preprocessed tensor (1, 1, H_net, W_net)
            medsam_segmenter: MedSAM segmenter instance
            bbox_thresh: Initial threshold for bbox extraction from heatmap
            bbox_padding: Initial padding around bbox in pixels
            
        Returns:
            tumor_mask: Binary mask (H, W) at original resolution
        """
        from prompt_utils import bbox_from_mask, bbox_from_heatmap
        from skimage.measure import label
        
        H, W = image_array.shape[:2]
        
        # Get initial segmentation and heatmap from base network
        initial_mask = self.segment_tumor(image_tensor, threshold=0.5)
        
        # Generate GradCAM heatmap (use segmentation logits as proxy)
        with torch.no_grad():
            logits = self.segment_net(image_tensor)
            heatmap = torch.sigmoid(logits[0, 0]).cpu().numpy()
        
        # Resize heatmap to original image size
        if heatmap.shape != (H, W):
            from PIL import Image as PILImage
            heatmap_img = PILImage.fromarray((heatmap * 255).astype(np.uint8))
            heatmap_img = heatmap_img.resize((W, H), PILImage.BILINEAR)
            heatmap_resized = np.array(heatmap_img).astype(np.float32) / 255.0
        else:
            heatmap_resized = heatmap
        
        # Resize initial mask to original size if needed
        if initial_mask.shape != (H, W):
            from PIL import Image as PILImage
            mask_img = PILImage.fromarray((initial_mask * 255).astype(np.uint8))
            mask_img = mask_img.resize((W, H), PILImage.NEAREST)
            initial_mask_resized = (np.array(mask_img) > 127).astype(bool)
        else:
            initial_mask_resized = initial_mask
        
        # Auto-retry loop
        max_attempts = 3
        current_thresh = bbox_thresh
        current_padding = bbox_padding
        best_mask = None
        best_coverage = 1.0
        
        for attempt in range(max_attempts):
            print(f"\n  [MedSAM] Attempt {attempt + 1}/{max_attempts}")
            print(f"  [MedSAM] Parameters: thresh={current_thresh:.2f}, padding={current_padding}")
            
            # Step 1: Extract bbox using priority order
            bbox = None
            bbox_source = "unknown"
            
            # Priority 1: Try GradCAM heatmap (PREFERRED)
            try:
                # Use percentile-based thresholding for better bbox extraction
                # Convert thresh (0-1) to percentile (0-100)
                percentile = current_thresh * 100
                adaptive_thresh = np.percentile(heatmap_resized, percentile)
                
                # Ensure we get a reasonable bbox by using the higher of fixed or adaptive thresh
                effective_thresh = max(current_thresh, adaptive_thresh)
                
                bbox = bbox_from_heatmap(heatmap_resized, thresh=effective_thresh, padding=current_padding)
                bbox_source = "gradcam"
                print(f"  [MedSAM] ✓ Bbox source: GRADCAM-HEATMAP (adaptive thresh={effective_thresh:.3f})")
            except (ValueError, Exception) as e:
                # Priority 2: Try initial mask
                try:
                    bbox = bbox_from_mask(initial_mask_resized, padding=current_padding)
                    bbox_source = "mask"
                    print(f"  [MedSAM] ✓ Bbox source: INITIAL-MASK")
                except (ValueError, Exception):
                    # Priority 3: Center fallback
                    x0 = int(0.25 * W)
                    y0 = int(0.25 * H)
                    x1 = int(0.75 * W)
                    y1 = int(0.75 * H)
                    
                    # Apply padding and clamp
                    x0 = max(0, x0 - current_padding)
                    y0 = max(0, y0 - current_padding)
                    x1 = min(W - 1, x1 + current_padding)
                    y1 = min(H - 1, y1 + current_padding)
                    
                    bbox = (x0, y0, x1, y1)
                    bbox_source = "center"
                    print(f"  [MedSAM] ✓ Bbox source: CENTER-FALLBACK")
            
            if bbox is None:
                raise RuntimeError("[MedSAM] CRITICAL: Failed to generate bbox")
            
            print(f"  [MedSAM] ✓ Bbox coords: x0={bbox[0]}, y0={bbox[1]}, x1={bbox[2]}, y1={bbox[3]}")
            
            # Step 2: Run MedSAM with bbox prompt
            try:
                medsam_mask = medsam_segmenter.segment_with_bbox(
                    image=image_array,
                    bbox=bbox,
                    return_logits=False
                )
                
                # Calculate coverage
                tumor_pixels = int(medsam_mask.sum())
                coverage = tumor_pixels / (H * W)
                tumor_percent = coverage * 100
                
                print(f"  [MedSAM] ✓ Segmentation: {tumor_pixels:,} pixels ({tumor_percent:.2f}% coverage)")
                
                # Keep track of best result
                if coverage < best_coverage:
                    best_mask = medsam_mask.copy()
                    best_coverage = coverage
                
                # Check if coverage is acceptable
                if coverage <= 0.35:
                    print(f"  [MedSAM] ✓ Coverage acceptable (<= 35%), using this mask")
                    break
                else:
                    print(f"  [MedSAM] ⚠ Coverage too high ({tumor_percent:.1f}% > 35%)")
                    
                    if attempt < max_attempts - 1:
                        # Tighten bbox for next attempt
                        current_thresh = min(0.8, current_thresh + 0.15)
                        current_padding = max(0, current_padding - 5)
                        print(f"  [MedSAM] → Retrying with tighter bbox...")
                    else:
                        print(f"  [MedSAM] → Max attempts reached, using best result")
                        medsam_mask = best_mask
                        
            except Exception as e:
                print(f"  [MedSAM] ✗ Segmentation failed: {e}")
                if attempt == max_attempts - 1:
                    print(f"  [MedSAM] → Falling back to initial mask")
                    return initial_mask_resized
                continue
        
        # Step 3: Post-processing
        print(f"\n  [MedSAM] Post-processing mask...")
        
        # Keep only largest connected component
        labeled_mask = label(medsam_mask)
        if labeled_mask.max() > 0:
            component_sizes = np.bincount(labeled_mask.ravel())[1:]  # Skip background
            if len(component_sizes) > 0:
                largest_component = component_sizes.argmax() + 1
                medsam_mask = (labeled_mask == largest_component)
                print(f"  [MedSAM] ✓ Kept largest component ({component_sizes.max()} pixels)")
        
        # Remove small objects and holes
        medsam_mask = remove_small_objects(medsam_mask, min_size=50)
        medsam_mask = remove_small_holes(medsam_mask, area_threshold=50)
        
        final_pixels = int(medsam_mask.sum())
        final_coverage = (final_pixels / (H * W)) * 100
        print(f"  [MedSAM] ✓ Final mask: {final_pixels:,} pixels ({final_coverage:.2f}% coverage)")

        return medsam_mask

    def segment_tumor_with_advanced_localization(
        self,
        image_array: np.ndarray,
        image_tensor: torch.Tensor,
        localization_config: Optional[Dict[str, Any]] = None,
        output_dir: Optional[Path] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Segment tumor using advanced localization pipeline with GradCAM++ and fallback.

        This method provides:
        1. GradCAM++ based localization (better than plain GradCAM)
        2. Optional preprocessing enhancement (CLAHE, median filter)
        3. Automatic fallback segmentation when CAM fails
        4. Reliability scoring and metadata

        Args:
            image_array: Original image as numpy array (H, W)
            image_tensor: Preprocessed tensor (1, 1, H, W)
            localization_config: Configuration dict with keys:
                - enable_enhancement: bool (default: False)
                - clahe_clip_limit: float (default: 2.0)
                - clahe_tile_grid: tuple (default: (8, 8))
                - median_kernel: int (default: 0)
                - fallback_enable: bool (default: True)
                - fallback_method: str (default: 'otsu_morph')
                - cam_method: str (default: 'gradcam++')
            output_dir: Optional directory for debug outputs

        Returns:
            tumor_mask: 2D binary mask (H, W)
            metadata: Dict with localization metadata including:
                - method, reliability, bbox, centroid, area_px
                - fallback_used, fallback_method
                - enhancement_applied
        """
        if not ADVANCED_LOCALIZATION_AVAILABLE:
            print("  [WARNING] Advanced localization not available, using default segmentation")
            return self.segment_tumor(image_tensor), {'method': 'network', 'fallback_used': False}

        # Build config
        config = LocalizationConfig()
        if localization_config:
            # Preprocessing settings
            config.preprocess_enable_enhancement = localization_config.get('enable_enhancement', False)
            config.preprocess_clahe_clip_limit = localization_config.get('clahe_clip_limit', 2.0)
            config.preprocess_clahe_tile_grid = localization_config.get('clahe_tile_grid', (8, 8))
            config.preprocess_median_kernel = localization_config.get('median_kernel', 0)
            # Fallback settings
            config.fallback_enable = localization_config.get('fallback_enable', True)
            config.fallback_method = localization_config.get('fallback_method', 'otsu_morph')
            config.fallback_min_reliability_threshold = localization_config.get('fallback_reliability_threshold', 0.3)
            # CAM settings
            config.cam_method = localization_config.get('cam_method', 'gradcam++')

        # Load classifier model if not already loaded
        if not hasattr(self, '_classifier_model') or self._classifier_model is None:
            print("  [LOCALIZATION] Loading ResNet-50 classifier...")
            models_dir = Path(__file__).parent.parent / "models"
            ckpt_path = models_dir / "autoscanai_resnet50_multidomain_aug_ft_calibrated.pth"

            if not ckpt_path.exists():
                # Try alternate paths
                for alt_name in ["autoscanai_resnet50_maxwell_aug_ft_calibrated.pth",
                                "autoscanai_resnet50_kaggle_best.pth"]:
                    alt_path = models_dir / alt_name
                    if alt_path.exists():
                        ckpt_path = alt_path
                        break

            if not ckpt_path.exists():
                print(f"  [WARNING] No classifier checkpoint found at {ckpt_path}")
                print("  [WARNING] Falling back to default segmentation")
                return self.segment_tumor(image_tensor), {'method': 'network', 'fallback_used': False}

            try:
                self._classifier_model, _, _, _, _, _ = load_resnet50_checkpoint(
                    ckpt_path, self.device, "classifier", verbose=False
                )
                self._classifier_model.eval()
                print(f"  [LOCALIZATION] ✓ Loaded classifier from {ckpt_path.name}")
            except Exception as e:
                print(f"  [WARNING] Failed to load classifier: {e}")
                return self.segment_tumor(image_tensor), {'method': 'network', 'fallback_used': False}

        # Create pipeline localizer
        class_names = ["glioma", "meningioma", "notumor", "pituitary"]
        localizer = PipelineLocalizer(
            model=self._classifier_model,
            class_names=class_names,
            device=str(self.device),
            config=config,
            verbose=True
        )

        # Convert image to RGB for localization (expects 3-channel)
        if len(image_array.shape) == 2:
            # Normalize to [0, 255] uint8
            if image_array.max() <= 1.0:
                image_rgb = (image_array * 255).astype(np.uint8)
            else:
                image_rgb = image_array.astype(np.uint8)
            image_rgb = np.stack([image_rgb] * 3, axis=-1)
        else:
            image_rgb = image_array

        # Run localization
        result, tumor_mask, metadata = localizer.run(
            input_tensor=image_tensor,
            original_image=image_rgb,
            output_dir=output_dir,
            method=config.cam_method
        )

        # Resize mask to match original image if needed
        H, W = image_array.shape[:2]
        if tumor_mask.shape != (H, W):
            from PIL import Image as PILImage
            mask_img = PILImage.fromarray((tumor_mask * 255).astype(np.uint8))
            mask_img = mask_img.resize((W, H), PILImage.NEAREST)
            tumor_mask = (np.array(mask_img) > 127).astype(bool)

        return tumor_mask, metadata

    def reconstruct_3d_volume(
        self,
        slice_2d: np.ndarray,
        depth_map: np.ndarray,
        num_slices: int = 64,
        depth_scale: float = 1.0
    ) -> np.ndarray:
        """
        Reconstruct 3D volume from 2D slice and depth map.
        
        Args:
            slice_2d: Original 2D MRI slice (H, W)
            depth_map: Estimated depth map (H_depth, W_depth)
            num_slices: Number of slices in 3D volume
            depth_scale: Scale factor for depth variation
            
        Returns:
            volume_3d: Reconstructed 3D volume (H, W, D)
        """
        H, W = slice_2d.shape
        
        # Resize depth map to match slice dimensions if needed
        if depth_map.shape != (H, W):
            depth_img = Image.fromarray((depth_map * 255).astype(np.uint8))
            depth_img = depth_img.resize((W, H), Image.BILINEAR)
            depth_map = np.array(depth_img).astype(np.float32) / 255.0
        
        volume = np.zeros((H, W, num_slices), dtype=np.float32)
        
        # Create depth-aware 3D volume
        for z in range(num_slices):
            # Normalized depth position
            z_norm = z / (num_slices - 1)
            
            # Calculate intensity variation based on depth
            # Use depth map to modulate intensity across slices
            depth_factor = np.abs(depth_map - z_norm)
            depth_factor = 1.0 - depth_factor * depth_scale
            depth_factor = np.clip(depth_factor, 0.3, 1.0)
            
            # Apply depth-based intensity modulation
            volume[:, :, z] = slice_2d * depth_factor
            
            # Add smooth Gaussian envelope in Z direction
            z_center = num_slices // 2
            z_sigma = num_slices / 4
            z_weight = np.exp(-((z - z_center) ** 2) / (2 * z_sigma ** 2))
            volume[:, :, z] *= (0.5 + 0.5 * z_weight)
        
        # Apply 3D Gaussian smoothing for continuity
        volume = gaussian_filter(volume, sigma=[1.0, 1.0, 1.5])
        
        return volume
    
    def extrude_tumor_mask_3d(
        self,
        tumor_mask_2d: np.ndarray,
        depth_map: np.ndarray,
        num_slices: int = 64,
        tumor_depth_ratio: float = 0.4,
        use_sdf: bool = True,
        use_perpixel_depth: bool = False,
        brain_volume: Optional[np.ndarray] = None,
        enforce_brain_containment: bool = False,
        brain_iso_threshold: float = 0.3,
        regularize_tumor: bool = False,
        regularization_strength: str = "medium",
        spacing: Optional[Tuple[float, float, float]] = None,
        slice_index: Optional[int] = None
    ) -> np.ndarray:
        """
        Create 3D tumor mask from 2D segmentation using depth information.

        CHANGE (Phase 1): Added SDF-based extrusion option (default: True).
        The old Gaussian approach produces axis-aligned ellipsoids regardless
        of the actual tumor shape. An irregular 2D boundary becomes a smooth
        3D blob, losing clinically relevant shape features.

        The SDF approach:
        1. Computes signed distance field from tumor boundary
        2. Erodes contour based on Z-distance, preserving shape
        3. Irregular shapes produce irregular 3D volumes

        CHANGE (Phase 2): Added per-pixel depth anchoring option.
        When use_perpixel_depth=True, each pixel gets its own z-center from
        the depth map instead of collapsing to a single scalar z0. This makes
        the 3D tumor follow depth contours (tilt/curvature).

        CHANGE (Phase 2, Commit 2): Added cross-slice regularization and
        brain containment. When regularize_tumor=True, applies post-processing
        to reduce slice-to-slice discontinuities. When enforce_brain_containment=True
        and brain_volume is provided, clips tumor to stay inside brain tissue.

        Args:
            tumor_mask_2d: 2D tumor mask (H, W)
            depth_map: Depth map (H_depth, W_depth)
            num_slices: Number of slices in 3D volume
            tumor_depth_ratio: Ratio of volume depth occupied by tumor
            use_sdf: Use SDF-based extrusion (default: True)
                    Set to False for legacy Gaussian behavior.
            use_perpixel_depth: Use per-pixel depth anchoring (default: False)
                    When True, tumor follows depth map contours.
            brain_volume: Optional 3D brain volume for deriving brain mask.
                    Required if enforce_brain_containment=True.
            enforce_brain_containment: Clip tumor to brain interior (default: False)
            brain_iso_threshold: Threshold for brain mask derivation (default: 0.3)
            regularize_tumor: Apply cross-slice regularization (default: False)
            regularization_strength: Regularization strength: "light", "medium",
                    or "strong" (default: "medium")
            spacing: Voxel spacing (sx, sy, sz) in mm. Required for clinically
                    correct physical extent. If None, uses heuristic with warning.
            slice_index: Explicit Z-slice index for tumor center. If provided,
                    overrides depth_map-based estimation. Use this with GradCAM-based
                    depth estimation for better tumor placement.

        Returns:
            tumor_mask_3d: 3D tumor mask (H, W, D)
        """
        H, W = tumor_mask_2d.shape

        # Resize depth map to match tumor mask dimensions if needed
        if depth_map.shape != (H, W):
            depth_img = Image.fromarray((depth_map * 255).astype(np.uint8))
            depth_img = depth_img.resize((W, H), Image.BILINEAR)
            depth_map = np.array(depth_img).astype(np.float32) / 255.0

        # Handle empty mask
        if not tumor_mask_2d.any():
            return np.zeros((H, W, num_slices), dtype=bool)

        # Derive brain mask from brain volume if containment is requested
        brain_mask_3d = None
        if enforce_brain_containment and brain_volume is not None:
            if brain_volume.shape == (H, W, num_slices):
                brain_mask_3d = brain_volume > brain_iso_threshold
            else:
                # Try to resize brain volume to match
                print(f"[Brain3DReconstructor] Warning: brain_volume shape {brain_volume.shape} "
                      f"doesn't match target ({H}, {W}, {num_slices}), skipping containment")

        # Use SDF-based extrusion if available and enabled
        if use_sdf:
            try:
                from sdf_tumor_extruder import SDFTumorExtruder
                extruder = SDFTumorExtruder(
                    max_depth_extent=tumor_depth_ratio,
                    min_depth_slices=3,
                    erosion_mode="sdf",
                    use_perpixel_depth=use_perpixel_depth,
                    use_regularization=regularize_tumor,
                    regularization_strength=regularization_strength,
                    enforce_containment=enforce_brain_containment
                )
                return extruder.extrude(
                    tumor_mask_2d=tumor_mask_2d,
                    depth_map=depth_map,
                    num_slices=num_slices,
                    spacing=spacing,
                    tumor_depth_ratio=tumor_depth_ratio,
                    brain_mask_3d=brain_mask_3d,
                    slice_index=slice_index  # GradCAM-based Z-placement
                )
            except ImportError:
                print("[Brain3DReconstructor] Warning: sdf_tumor_extruder not available, using Gaussian fallback")

        # Legacy Gaussian extrusion (kept for backward compatibility)
        # FLAW: This produces ellipsoids regardless of actual tumor shape.
        # The mean depth collapses all spatial information to one scalar,
        # and the Gaussian profile is applied uniformly to the entire 2D mask.
        mask_3d_float = np.zeros((H, W, num_slices), dtype=np.float32)

        # Calculate tumor center in depth
        # Use slice_index if provided (from GradCAM), otherwise use depth map
        if slice_index is not None:
            z0 = float(np.clip(slice_index, 0.0, float(num_slices - 1)))
        else:
            tumor_depth = float(depth_map[tumor_mask_2d].mean())
            z0 = tumor_depth * (num_slices - 1)
            z0 = float(np.clip(z0, 0.0, float(num_slices - 1)))

        # Gaussian profile in Z (deterministic)
        # tumor_depth_ratio controls approximate support across Z
        sigma_z = max(1.0, (tumor_depth_ratio * num_slices) / 2.0)

        base = tumor_mask_2d.astype(np.float32)

        # Create 3D mask with deterministic Gaussian falloff in Z
        for z in range(num_slices):
            # Gaussian weight: w[z] = exp(-((z - z0)^2) / (2*sigma_z^2))
            w = np.exp(-((z - z0) ** 2) / (2.0 * (sigma_z ** 2)))
            mask_3d_float[:, :, z] = base * w

        # Smooth the 3D mask (float), then threshold to boolean
        mask_3d_float = gaussian_filter(mask_3d_float, sigma=[1.0, 1.0, 1.5])
        mask_3d = mask_3d_float > 0.3

        # Clean up with morphological operations
        mask_3d = binary_closing(mask_3d, iterations=2)
        mask_3d = binary_opening(mask_3d, iterations=1)

        return mask_3d
    
    def apply_tumor_to_volume(
        self,
        volume: np.ndarray,
        tumor_mask: np.ndarray,
        intensity_boost: float = 0.3
    ) -> np.ndarray:
        """
        Apply tumor intensity to 3D volume.
        
        Args:
            volume: 3D brain volume (H, W, D)
            tumor_mask: 3D tumor mask (H, W, D)
            intensity_boost: Intensity increase for tumor region
            
        Returns:
            volume_with_tumor: Volume with enhanced tumor region
        """
        volume_out = volume.copy()
        
        if tumor_mask.any():
            # Enhance tumor region
            volume_out[tumor_mask] = np.clip(
                volume_out[tumor_mask] + intensity_boost,
                0.0, 1.0
            )
            
            # Add subtle gradient at tumor boundary
            from scipy.ndimage import distance_transform_edt
            boundary_dist = distance_transform_edt(~tumor_mask)
            boundary_mask = (boundary_dist > 0) & (boundary_dist < 3)
            
            if boundary_mask.any():
                gradient = 1.0 - (boundary_dist[boundary_mask] / 3.0)
                volume_out[boundary_mask] = np.clip(
                    volume_out[boundary_mask] + intensity_boost * gradient * 0.5,
                    0.0, 1.0
                )
        
        return volume_out
    
    def generate_high_quality_mesh(
        self,
        mask_3d: np.ndarray,
        smoothing_iterations: int = 10,
        spacing: Optional[Tuple[float, float, float]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate high-quality 3D mesh from binary mask using marching cubes.

        Args:
            mask_3d: Binary 3D mask (H, W, D)
            smoothing_iterations: Number of Laplacian smoothing iterations
            spacing: Voxel spacing (sx, sy, sz) in mm. If provided, vertex
                    coordinates will be in physical units (mm).

        Returns:
            vertices: Mesh vertices (N, 3) in mm if spacing provided, else voxels
            faces: Mesh faces (M, 3)
        """
        if not mask_3d.any():
            warnings.warn(
                "[MESH WARNING] Empty mask provided to generate_high_quality_mesh. "
                "Returning empty mesh.",
                UserWarning
            )
            return np.zeros((0, 3)), np.zeros((0, 3))

        # Use spacing if provided, otherwise default to 1.0
        mesh_spacing = spacing if spacing is not None else (1.0, 1.0, 1.0)

        if spacing is None:
            warnings.warn(
                "[MESH WARNING] No spacing provided to generate_high_quality_mesh. "
                "Using voxel coordinates. For mm-correct mesh, provide spacing.",
                UserWarning
            )

        # Apply marching cubes with spacing
        try:
            vertices, faces, normals, values = marching_cubes(
                mask_3d.astype(np.float32),
                level=0.5,
                spacing=mesh_spacing,
                step_size=1
            )
        except Exception as e:
            print(f"[WARN] Marching cubes failed: {e}")
            return np.zeros((0, 3)), np.zeros((0, 3))

        # Apply Laplacian smoothing
        vertices = self._laplacian_smooth(vertices, faces, iterations=smoothing_iterations)

        return vertices, faces
    
    def _laplacian_smooth(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        iterations: int = 10,
        lambda_factor: float = 0.5
    ) -> np.ndarray:
        """
        Apply Laplacian smoothing to mesh vertices.
        
        Args:
            vertices: Vertex positions (N, 3)
            faces: Face indices (M, 3)
            iterations: Number of smoothing iterations
            lambda_factor: Smoothing strength (0-1)
            
        Returns:
            smoothed_vertices: Smoothed vertex positions
        """
        vertices = vertices.copy()
        
        # Build adjacency list
        n_verts = len(vertices)
        adjacency = [set() for _ in range(n_verts)]
        
        for face in faces:
            for i in range(3):
                v1, v2 = face[i], face[(i + 1) % 3]
                adjacency[v1].add(v2)
                adjacency[v2].add(v1)
        
        # Iterative smoothing
        for _ in range(iterations):
            new_vertices = vertices.copy()
            
            for i in range(n_verts):
                if len(adjacency[i]) > 0:
                    # Average position of neighbors
                    neighbors = list(adjacency[i])
                    neighbor_pos = vertices[neighbors].mean(axis=0)
                    
                    # Move vertex towards average
                    new_vertices[i] = vertices[i] + lambda_factor * (neighbor_pos - vertices[i])
            
            vertices = new_vertices
        
        return vertices
    
    def save_nifti(
        self,
        volume: np.ndarray,
        output_path: Path,
        affine: Optional[np.ndarray] = None,
        spacing: Optional[Tuple[float, float, float]] = None,
        metadata: Optional[Dict] = None
    ):
        """
        Save 3D volume as NIfTI file with optional JSON metadata.

        Args:
            volume: 3D volume (H, W, D)
            output_path: Output file path
            affine: Affine transformation matrix. If None and spacing is provided,
                    creates diagonal affine from spacing. If both None, uses identity
                    (with warning - clinical applications should provide affine/spacing).
            spacing: Voxel spacing (sx, sy, sz) in mm. Used to create affine if
                     affine is not provided.
            metadata: Optional metadata dict to save as JSON
        """
        if affine is None:
            if spacing is not None:
                # Create diagonal affine from spacing
                affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0]).astype(np.float32)
            else:
                # Fallback to identity with warning
                affine = np.eye(4, dtype=np.float32)
                warnings.warn(
                    "[CLINICAL WARNING] save_nifti() called without affine or spacing. "
                    "Output NIfTI will have identity affine (1mm isotropic spacing). "
                    "This may cause incorrect spatial calibration in clinical viewers. "
                    "For clinical use, always provide affine from source DICOM/NIfTI.",
                    UserWarning
                )

        output_path.parent.mkdir(parents=True, exist_ok=True)

        img = nib.Nifti1Image(volume.astype(np.float32), affine)
        nib.save(img, str(output_path))

        # Extract spacing from affine for logging
        voxel_spacing = tuple(np.abs(np.diag(affine)[:3]))
        print(f"[INFO] Saved NIfTI: {output_path} | Shape: {volume.shape} | Spacing: {voxel_spacing}")
        
        # Save metadata if provided
        if metadata is not None:
            import json
            metadata_path = output_path.with_suffix('.json')
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            print(f"[INFO] Saved metadata: {metadata_path}")
    
    def reconstruct_from_mri(
        self,
        image_path: Path,
        output_dir: Path,
        num_slices: int = 64,
        save_intermediate: bool = True,
        volume_backend: str = "atlas",
        volume_backend_kwargs: Optional[Dict] = None,
        use_medsam: bool = False,
        medsam_segmenter = None,
        bbox_thresh: float = 0.5,
        bbox_padding: int = 10,
        perpixel_depth: bool = False,
        regularize_tumor: bool = False,
        regularization_strength: str = "medium",
        enforce_containment: bool = False,
        brain_iso_threshold: float = 0.3,
        spacing: Optional[Tuple[float, float, float]] = None,
        # New advanced localization options
        use_advanced_localization: bool = False,
        localization_config: Optional[Dict[str, Any]] = None,
        # GradCAM-based depth estimation
        use_gradcam_depth: bool = True,
        gradcam_heatmap: Optional[np.ndarray] = None
    ) -> Dict[str, np.ndarray]:
        """
        Complete reconstruction pipeline from single MRI image.

        Args:
            image_path: Path to input MRI image
            output_dir: Directory for output files
            num_slices: Number of slices in 3D reconstruction
            save_intermediate: Save intermediate results
            volume_backend: Volume generation backend ('heuristic' or 'diffusion')
            volume_backend_kwargs: Additional kwargs for volume generator
            use_medsam: Use MedSAM for segmentation refinement
            medsam_segmenter: MedSAM segmenter instance (required if use_medsam=True)
            bbox_thresh: Threshold for bbox extraction from initial mask
            bbox_padding: Padding around bbox in pixels
            spacing: Voxel spacing (sx, sy, sz) in mm. Required for clinically
                     correct output NIfTI files. If None, identity affine is used
                     with a warning.
            use_advanced_localization: Use GradCAM++ pipeline with fallback (default: False)
            localization_config: Configuration for advanced localization:
                - enable_enhancement: bool (preprocessing)
                - clahe_clip_limit: float
                - fallback_enable: bool
                - fallback_method: str

        Returns:
            Dictionary containing all reconstructed volumes and masks, plus 'spacing'
        """
        print("\n" + "="*80)
        print("3D BRAIN AND TUMOR RECONSTRUCTION PIPELINE")
        print("="*80)
        print(f"[INFO] Input image: {image_path}")
        print(f"[INFO] Output directory: {output_dir}")
        print(f"[INFO] Target slices: {num_slices}")
        print(f"[INFO] Volume backend: {volume_backend}")
        print("-"*80)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize volume generator
        from slice_to_volume_generator import create_volume_generator
        if volume_backend_kwargs is None:
            volume_backend_kwargs = {}
        volume_generator = create_volume_generator(volume_backend, **volume_backend_kwargs)
        
        # Step 1: Load and preprocess
        print("\n[STEP 1/6] Loading and preprocessing image...")
        img_array, img_tensor = self.load_and_preprocess_image(image_path)
        print(f"  ✓ Image loaded: {img_array.shape}")
        
        # Step 2: Estimate depth
        print("\n[STEP 2/6] Estimating depth map...")
        depth_map = self.estimate_depth_map(img_tensor)
        print(f"  ✓ Depth map generated: {depth_map.shape}")
        
        # Step 3: Segment tumor
        print("\n[STEP 3/6] Segmenting tumor region...")
        localization_metadata = {}
        segmentation_source = 'network'

        if use_advanced_localization and ADVANCED_LOCALIZATION_AVAILABLE:
            print("  [LOCALIZATION] Using advanced GradCAM++ pipeline...")
            tumor_mask_2d, localization_metadata = self.segment_tumor_with_advanced_localization(
                image_array=img_array,
                image_tensor=img_tensor,
                localization_config=localization_config,
                output_dir=output_dir
            )
            segmentation_source = 'localization_pipeline'

            # Log localization details
            method = localization_metadata.get('method', 'unknown')
            fallback_used = localization_metadata.get('fallback_used', False)
            fallback_method = localization_metadata.get('fallback_method', None)
            enhancement = localization_metadata.get('enhancement_applied', False)
            reliability = localization_metadata.get('reliability', 0.0)

            print(f"  [LOCALIZATION] Method: {method}")
            print(f"  [LOCALIZATION] Enhancement: {'applied' if enhancement else 'disabled'}")
            print(f"  [LOCALIZATION] Fallback: {fallback_method if fallback_used else 'not used'}")
            print(f"  [LOCALIZATION] Reliability: {reliability:.3f}")

        elif use_medsam and medsam_segmenter is not None:
            print("  [MedSAM] Using MedSAM for refined segmentation...")
            tumor_mask_2d = self.segment_tumor_with_medsam(
                image_array=img_array,
                image_tensor=img_tensor,
                medsam_segmenter=medsam_segmenter,
                bbox_thresh=bbox_thresh,
                bbox_padding=bbox_padding
            )
            segmentation_source = 'medsam'
        else:
            tumor_mask_2d_network = self.segment_tumor(img_tensor)

            # Resize tumor mask to match original image dimensions
            if tumor_mask_2d_network.shape != img_array.shape:
                tumor_img = Image.fromarray((tumor_mask_2d_network * 255).astype(np.uint8))
                tumor_img = tumor_img.resize((img_array.shape[1], img_array.shape[0]), Image.NEAREST)
                tumor_mask_2d = (np.array(tumor_img) > 127).astype(bool)
            else:
                tumor_mask_2d = tumor_mask_2d_network
            segmentation_source = 'network'

        tumor_pixels = int(tumor_mask_2d.sum())
        print(f"  ✓ Tumor segmented: {tumor_pixels} pixels")
        print(f"  ✓ Segmentation source: {segmentation_source}")

        # Compute optimal tumor slice index using GradCAM if available
        tumor_slice_index = None
        if use_gradcam_depth and tumor_mask_2d.any():
            # Try to get GradCAM heatmap
            cam_heatmap = gradcam_heatmap  # May be passed as parameter

            # If not passed, try to get from localization metadata
            if cam_heatmap is None and 'heatmap' in localization_metadata:
                cam_heatmap = localization_metadata.get('heatmap')

            # If we have a heatmap, use it for depth estimation
            if cam_heatmap is not None:
                # Resize heatmap to match tumor mask if needed
                if cam_heatmap.shape != tumor_mask_2d.shape:
                    from skimage.transform import resize as sk_resize
                    cam_heatmap = sk_resize(
                        cam_heatmap, tumor_mask_2d.shape,
                        order=1, preserve_range=True
                    )

                # Compute GradCAM-weighted depth
                tumor_depth_frac = self.compute_tumor_depth_from_gradcam(
                    cam_heatmap, depth_map, tumor_mask_2d
                )
                tumor_slice_index = int(tumor_depth_frac * (num_slices - 1))
                print(f"  ✓ GradCAM depth estimate: slice {tumor_slice_index}/{num_slices} "
                      f"(depth={tumor_depth_frac:.3f})")
            else:
                print("  ℹ GradCAM heatmap not available, using depth map for Z-placement")

        # Step 4: Reconstruct 3D brain volume
        print("\n[STEP 4/6] Reconstructing 3D brain volume...")
        brain_volume = volume_generator.generate(
            img_array, depth_map, num_slices,
            target_spacing=spacing
        )
        print(f"  ✓ Brain volume: {brain_volume.shape}")
        
        # Step 5: Create 3D tumor mask
        print("\n[STEP 5/6] Creating 3D tumor mask...")

        # Build extrusion kwargs - include slice_index if computed from GradCAM
        extrude_kwargs = dict(
            use_perpixel_depth=perpixel_depth,
            brain_volume=brain_volume if enforce_containment else None,
            enforce_brain_containment=enforce_containment,
            brain_iso_threshold=brain_iso_threshold,
            regularize_tumor=regularize_tumor,
            regularization_strength=regularization_strength,
            spacing=spacing
        )

        # If we computed GradCAM-based slice index, use it for better Z-placement
        if tumor_slice_index is not None:
            extrude_kwargs['slice_index'] = tumor_slice_index
            print(f"  ✓ Using GradCAM-based Z-placement at slice {tumor_slice_index}")

        tumor_mask_3d = self.extrude_tumor_mask_3d(
            tumor_mask_2d,
            depth_map,
            num_slices,
            **extrude_kwargs
        )
        tumor_voxels = int(tumor_mask_3d.sum())
        print(f"  ✓ Tumor mask 3D: {tumor_voxels} voxels")
        
        # Step 6: Apply tumor to volume
        print("\n[STEP 6/6] Applying tumor to brain volume...")
        brain_with_tumor = self.apply_tumor_to_volume(brain_volume, tumor_mask_3d)
        print(f"  ✓ Final volume created")
        
        # Save results
        print("\n[SAVING] Writing output files...")
        stem = image_path.stem
        
        # Prepare metadata for diffusion backend
        metadata = None
        if volume_backend == "diffusion" and volume_backend_kwargs:
            import datetime
            metadata = {
                "generation_method": "diffusion_synthesis",
                "model_id": volume_backend_kwargs.get('model_id', 'unknown'),
                "parameters": {
                    "num_slices": num_slices,
                    "strength_min": volume_backend_kwargs.get('strength_min', 0.15),
                    "strength_max": volume_backend_kwargs.get('strength_max', 0.65),
                    "guidance_scale": volume_backend_kwargs.get('guidance', 4.0),
                    "num_steps": volume_backend_kwargs.get('steps', 20),
                    "seed": volume_backend_kwargs.get('seed', 0)
                },
                "timestamp": datetime.datetime.now().isoformat(),
                "warning": "This is a SYNTHETIC volume generated by diffusion models. "
                          "It is for DEMO and RESEARCH purposes only. "
                          "DO NOT use for clinical diagnosis or treatment decisions."
            }
        
        # Save volumes with correct spatial metadata
        self.save_nifti(
            brain_with_tumor,
            output_dir / f"{stem}_brain_3d.nii.gz",
            spacing=spacing,
            metadata=metadata
        )
        self.save_nifti(
            tumor_mask_3d.astype(np.uint8),
            output_dir / f"{stem}_tumor_mask_3d.nii.gz",
            spacing=spacing
        )
        
        if save_intermediate:
            # Save depth map as 2D image
            depth_img = (depth_map * 255).astype(np.uint8)
            Image.fromarray(depth_img).save(output_dir / f"{stem}_depth_map.png")
            
            # Save 2D tumor mask
            tumor_img = (tumor_mask_2d * 255).astype(np.uint8)
            Image.fromarray(tumor_img).save(output_dir / f"{stem}_tumor_mask_2d.png")
        
        print("\n" + "="*80)
        print("RECONSTRUCTION COMPLETE")
        print("="*80)
        print(f"\nOutput files:")
        print(f"  • 3D Brain Volume: {stem}_brain_3d.nii.gz")
        print(f"  • 3D Tumor Mask: {stem}_tumor_mask_3d.nii.gz")
        if save_intermediate:
            print(f"  • Depth Map: {stem}_depth_map.png")
            print(f"  • 2D Tumor Mask: {stem}_tumor_mask_2d.png")
        print()
        
        return {
            'brain_volume': brain_with_tumor,
            'tumor_mask_3d': tumor_mask_3d,
            'tumor_mask_2d': tumor_mask_2d,
            'depth_map': depth_map,
            'original_image': img_array,
            'spacing': spacing,
            'segmentation_source': segmentation_source,
            'localization_metadata': localization_metadata
        }


# ============================================================================
# COMMAND LINE INTERFACE
# ============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Advanced 3D Brain and Tumor Reconstruction from Single MRI"
    )
    parser.add_argument(
        "image_path",
        type=str,
        help="Path to input MRI image (JPG/PNG)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/data/users/zaineb/projects/AutoScanAI2/AutoScanAI/data/mri_3d_advanced",
        help="Output directory for reconstructed volumes"
    )
    parser.add_argument(
        "--num_slices",
        type=int,
        default=64,
        help="Number of slices in 3D reconstruction (default: 64)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device to use for neural networks"
    )
    parser.add_argument(
        "--use_pretrained",
        action="store_true",
        help="Use pretrained model weights if available"
    )
    
    args = parser.parse_args()
    
    # Initialize reconstructor
    reconstructor = Brain3DReconstructor(
        device=args.device,
        use_pretrained=args.use_pretrained
    )
    
    # Run reconstruction
    image_path = Path(args.image_path)
    output_dir = Path(args.output_dir)
    
    results = reconstructor.reconstruct_from_mri(
        image_path=image_path,
        output_dir=output_dir,
        num_slices=args.num_slices,
        save_intermediate=True
    )
    
    print("\n✓ Reconstruction pipeline completed successfully!")


if __name__ == "__main__":
    main()

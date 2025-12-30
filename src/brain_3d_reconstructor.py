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
from typing import Tuple, Optional, Dict
from PIL import Image
import nibabel as nib
from scipy.ndimage import gaussian_filter, binary_closing, binary_opening
from skimage.measure import marching_cubes
from skimage.morphology import remove_small_objects, remove_small_holes
import warnings

warnings.filterwarnings('ignore')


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
        root = Path("/Users/zeinebturki/AutoScanAI")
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
    
    def estimate_depth_map(self, image_tensor: torch.Tensor) -> np.ndarray:
        """
        Estimate depth map from 2D MRI slice using neural network.
        
        Args:
            image_tensor: Input tensor (1, 1, H, W)
            
        Returns:
            depth_map: Depth values (H, W) in range [0, 1]
        """
        with torch.no_grad():
            depth = self.depth_net(image_tensor)
        
        depth_map = depth.squeeze().cpu().numpy()
        
        # Apply Gaussian smoothing for better continuity
        depth_map = gaussian_filter(depth_map, sigma=2.0)
        
        return depth_map
    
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
        tumor_depth_ratio: float = 0.4
    ) -> np.ndarray:
        """
        Create 3D tumor mask from 2D segmentation using depth information.
        
        Args:
            tumor_mask_2d: 2D tumor mask (H, W)
            depth_map: Depth map (H_depth, W_depth)
            num_slices: Number of slices in 3D volume
            tumor_depth_ratio: Ratio of volume depth occupied by tumor
            
        Returns:
            tumor_mask_3d: 3D tumor mask (H, W, D)
        """
        H, W = tumor_mask_2d.shape
        
        # Resize depth map to match tumor mask dimensions if needed
        if depth_map.shape != (H, W):
            depth_img = Image.fromarray((depth_map * 255).astype(np.uint8))
            depth_img = depth_img.resize((W, H), Image.BILINEAR)
            depth_map = np.array(depth_img).astype(np.float32) / 255.0
        
        mask_3d_float = np.zeros((H, W, num_slices), dtype=np.float32)
        
        if not tumor_mask_2d.any():
            return mask_3d_float.astype(bool)
        
        # Calculate tumor center in depth using depth map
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
        from scipy.ndimage import binary_closing, binary_opening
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
        smoothing_iterations: int = 10
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate high-quality 3D mesh from binary mask using marching cubes.
        
        Args:
            mask_3d: Binary 3D mask (H, W, D)
            smoothing_iterations: Number of Laplacian smoothing iterations
            
        Returns:
            vertices: Mesh vertices (N, 3)
            faces: Mesh faces (M, 3)
        """
        if not mask_3d.any():
            return np.zeros((0, 3)), np.zeros((0, 3))
        
        # Apply marching cubes
        try:
            vertices, faces, normals, values = marching_cubes(
                mask_3d.astype(np.float32),
                level=0.5,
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
        metadata: Optional[Dict] = None
    ):
        """
        Save 3D volume as NIfTI file with optional JSON metadata.
        
        Args:
            volume: 3D volume (H, W, D)
            output_path: Output file path
            affine: Affine transformation matrix (default: identity)
            metadata: Optional metadata dict to save as JSON
        """
        if affine is None:
            affine = np.eye(4, dtype=np.float32)
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        img = nib.Nifti1Image(volume.astype(np.float32), affine)
        nib.save(img, str(output_path))
        
        print(f"[INFO] Saved NIfTI: {output_path} | Shape: {volume.shape}")
        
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
        volume_backend: str = "heuristic",
        volume_backend_kwargs: Optional[Dict] = None,
        use_medsam: bool = False,
        medsam_segmenter = None,
        bbox_thresh: float = 0.5,
        bbox_padding: int = 10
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
            
        Returns:
            Dictionary containing all reconstructed volumes and masks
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
        if use_medsam and medsam_segmenter is not None:
            print("  [MedSAM] Using MedSAM for refined segmentation...")
            tumor_mask_2d = self.segment_tumor_with_medsam(
                image_array=img_array,
                image_tensor=img_tensor,
                medsam_segmenter=medsam_segmenter,
                bbox_thresh=bbox_thresh,
                bbox_padding=bbox_padding
            )
        else:
            tumor_mask_2d_network = self.segment_tumor(img_tensor)
            
            # Resize tumor mask to match original image dimensions
            if tumor_mask_2d_network.shape != img_array.shape:
                tumor_img = Image.fromarray((tumor_mask_2d_network * 255).astype(np.uint8))
                tumor_img = tumor_img.resize((img_array.shape[1], img_array.shape[0]), Image.NEAREST)
                tumor_mask_2d = (np.array(tumor_img) > 127).astype(bool)
            else:
                tumor_mask_2d = tumor_mask_2d_network
        
        tumor_pixels = int(tumor_mask_2d.sum())
        print(f"  ✓ Tumor segmented: {tumor_pixels} pixels")
        
        # Step 4: Reconstruct 3D brain volume
        print("\n[STEP 4/6] Reconstructing 3D brain volume...")
        brain_volume = volume_generator.generate(img_array, depth_map, num_slices)
        print(f"  ✓ Brain volume: {brain_volume.shape}")
        
        # Step 5: Create 3D tumor mask
        print("\n[STEP 5/6] Creating 3D tumor mask...")
        tumor_mask_3d = self.extrude_tumor_mask_3d(tumor_mask_2d, depth_map, num_slices)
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
        
        # Save volumes
        self.save_nifti(
            brain_with_tumor,
            output_dir / f"{stem}_brain_3d.nii.gz",
            metadata=metadata
        )
        self.save_nifti(
            tumor_mask_3d.astype(np.uint8),
            output_dir / f"{stem}_tumor_mask_3d.nii.gz"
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
            'original_image': img_array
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
        default="/Users/zeinebturki/AutoScanAI/data/mri_3d_advanced",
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

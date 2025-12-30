#!/usr/bin/env python3
"""
Slice-to-Volume Generator Interface

Provides pluggable backends for generating 3D volumes from single 2D MRI slices.

Backends:
- HeuristicVolumeGenerator: Depth-based heuristic approach (default)
- DiffusionVolumeGenerator: Diffusion model-based generation (requires model assets)

Author: AutoScanAI Team
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
from scipy.ndimage import gaussian_filter


class SliceToVolumeGenerator(ABC):
    """
    Abstract base class for slice-to-volume generators.
    """
    
    @abstractmethod
    def generate(
        self,
        slice_2d: np.ndarray,
        depth_map: Optional[np.ndarray] = None,
        num_slices: int = 64,
        **kwargs
    ) -> np.ndarray:
        """
        Generate 3D volume from 2D slice.
        
        Args:
            slice_2d: Input 2D MRI slice (H, W)
            depth_map: Optional depth map (H, W) for depth-aware generation
            num_slices: Number of slices in output volume
            **kwargs: Backend-specific parameters
            
        Returns:
            volume_3d: Generated 3D volume (H, W, D)
        """
        pass


class HeuristicVolumeGenerator(SliceToVolumeGenerator):
    """
    Heuristic depth-based volume generator.
    
    Uses depth map to modulate intensity across slices with Gaussian envelope.
    This is the default backend that preserves existing behavior.
    """
    
    def __init__(self):
        """Initialize heuristic generator."""
        pass
    
    def generate(
        self,
        slice_2d: np.ndarray,
        depth_map: Optional[np.ndarray] = None,
        num_slices: int = 64,
        depth_scale: float = 1.0,
        **kwargs
    ) -> np.ndarray:
        """
        Generate 3D volume using depth-based heuristic.
        
        Args:
            slice_2d: Original 2D MRI slice (H, W)
            depth_map: Estimated depth map (H_depth, W_depth)
            num_slices: Number of slices in 3D volume
            depth_scale: Scale factor for depth variation
            **kwargs: Additional parameters (ignored)
            
        Returns:
            volume_3d: Reconstructed 3D volume (H, W, D)
        """
        from PIL import Image
        
        H, W = slice_2d.shape
        
        # Resize depth map to match slice dimensions if needed
        if depth_map is not None and depth_map.shape != (H, W):
            depth_img = Image.fromarray((depth_map * 255).astype(np.uint8))
            depth_img = depth_img.resize((W, H), Image.BILINEAR)
            depth_map = np.array(depth_img).astype(np.float32) / 255.0
        
        # If no depth map provided, use uniform depth
        if depth_map is None:
            depth_map = np.ones((H, W), dtype=np.float32) * 0.5
        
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


class DiffusionVolumeGenerator(SliceToVolumeGenerator):
    """
    Diffusion model-based volume generator (placeholder).
    
    This backend requires diffusion model assets to be configured.
    If assets are missing, raises RuntimeError with clear instructions.
    """
    
    def __init__(self, model_id: Optional[str] = None, device: str = "cpu", **kwargs):
        """
        Initialize diffusion-based volume generator.
        
        Args:
            model_id: Hugging Face model ID for diffusion (e.g., stabilityai/stable-diffusion-2-1)
            device: Device for inference ("cpu" or "cuda")
            **kwargs: Additional parameters (strength_min, strength_max, guidance, steps, seed)
        """
        self.model_id = model_id
        self.device = device
        self.kwargs = kwargs
        self.slice_generator = None
        
        # Check if model_id is provided
        if model_id is None:
            raise RuntimeError(
                "DiffusionVolumeGenerator requires --diffusion-model-id to be specified.\n"
                "Example: --volume-backend diffusion --diffusion-model-id stabilityai/stable-diffusion-2-1\n"
                "\n"
                "Install dependencies:\n"
                "  pip install diffusers>=0.25.0 transformers>=4.35.0 accelerate>=0.25.0\n"
                "\n"
                "For heuristic backend (default): --volume-backend heuristic"
            )
        
        # Load diffusion slice generator
        self._load_model()
    
    def _load_model(self):
        """
        Load diffusion slice generator.
        Raises:
            RuntimeError: If model loading fails
        """
        from diffusion_slice_generator import DiffusionSliceGenerator
        
        print(f"[DiffusionVolume] Initializing diffusion backend...")
        self.slice_generator = DiffusionSliceGenerator(
            model_id=self.model_id,
            device=self.device
        )
        print(f"[DiffusionVolume] Ready for slice synthesis")
    
    def generate(
        self,
        slice_2d: np.ndarray,
        depth_map: Optional[np.ndarray] = None,
        num_slices: int = 64,
        **kwargs
    ) -> np.ndarray:
        """
        Generate 3D volume using diffusion-based slice synthesis.
        
        Synthesizes adjacent slices from the input slice using diffusion models.
        The input slice is placed at the center, and synthetic slices are generated
        outward with increasing variation.
        
        Args:
            slice_2d: Input 2D MRI slice (H, W) normalized to [0, 1]
            depth_map: Optional depth map (not used by diffusion)
            num_slices: Number of slices in output volume
            **kwargs: Diffusion parameters (strength_min, strength_max, guidance, steps, seed)
            
        Returns:
            volume_3d: Generated 3D volume (H, W, D) normalized to [0, 1]
        """
        from scipy.ndimage import gaussian_filter
        
        if self.slice_generator is None:
            raise RuntimeError("Diffusion slice generator not loaded.")
        
        print(f"\n[DiffusionVolume] Generating {num_slices}-slice volume...")
        
        # Extract diffusion parameters
        strength_min = kwargs.get('strength_min', self.kwargs.get('strength_min', 0.15))
        strength_max = kwargs.get('strength_max', self.kwargs.get('strength_max', 0.65))
        guidance_scale = kwargs.get('guidance', self.kwargs.get('guidance', 4.0))
        num_steps = kwargs.get('steps', self.kwargs.get('steps', 20))
        seed = kwargs.get('seed', self.kwargs.get('seed', 0))
        
        # Create strength schedule (linear from min to max based on distance from center)
        center_idx = num_slices // 2
        strength_schedule = []
        for i in range(num_slices):
            distance = abs(i - center_idx)
            max_distance = max(center_idx, num_slices - center_idx - 1)
            if max_distance == 0:
                strength = strength_min
            else:
                strength = strength_min + (strength_max - strength_min) * (distance / max_distance)
            strength_schedule.append(strength)
        
        # Generate slices using diffusion
        slices = self.slice_generator.generate_slices(
            slice_2d=slice_2d,
            num_slices=num_slices,
            strength_schedule=strength_schedule,
            guidance_scale=guidance_scale,
            num_inference_steps=num_steps,
            seed=seed
        )
        
        # Stack into 3D volume
        H, W = slice_2d.shape
        volume_3d = np.zeros((H, W, num_slices), dtype=np.float32)
        
        for i, slice_arr in enumerate(slices):
            volume_3d[:, :, i] = slice_arr
        
        # Apply light Gaussian smoothing in z-direction for consistency
        print(f"[DiffusionVolume] Applying smoothing for inter-slice consistency...")
        volume_3d = gaussian_filter(volume_3d, sigma=(0, 0, 0.5))
        
        # Normalize to [0, 1]
        volume_3d = (volume_3d - volume_3d.min()) / (volume_3d.max() - volume_3d.min() + 1e-8)
        
        print(f"[DiffusionVolume] ✓ Volume shape: {volume_3d.shape}")
        print(f"[DiffusionVolume] ✓ Value range: [{volume_3d.min():.3f}, {volume_3d.max():.3f}]")
        
        return volume_3d


def create_volume_generator(
    backend: str = "heuristic",
    **kwargs
) -> SliceToVolumeGenerator:
    """
    Factory function to create volume generator.
    
    Args:
        backend: Generator backend ('heuristic' or 'diffusion')
        **kwargs: Backend-specific parameters
        
    Returns:
        Volume generator instance
        
    Raises:
        ValueError: If backend is unknown
        RuntimeError: If backend requirements are not met
    """
    backend = backend.lower()
    
    if backend == "heuristic":
        return HeuristicVolumeGenerator()
    elif backend == "diffusion":
        return DiffusionVolumeGenerator(**kwargs)
    else:
        raise ValueError(
            f"Unknown volume generator backend: '{backend}'\n"
            f"Available backends: 'heuristic', 'diffusion'\n"
            f"Use --volume_backend heuristic (default)"
        )

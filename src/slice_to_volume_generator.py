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
from pathlib import Path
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

    Uses depth map to modulate intensity across slices with anatomical
    depth profile derived from MNI152 brain atlas.

    CHANGE (Phase 1): Replaced symmetric Gaussian Z-envelope with
    anatomy-aware depth weighting. The old approach assumed the brain
    is an ellipsoid centered at z_center, which is anatomically incorrect.
    The new approach uses actual brain occupancy at each Z-level from
    the MNI152 template.
    """

    def __init__(self, use_anatomical_profile: bool = True):
        """
        Initialize heuristic generator.

        Args:
            use_anatomical_profile: Use MNI152-derived depth profile (default: True)
                                   Set to False for legacy Gaussian behavior.
        """
        self.use_anatomical_profile = use_anatomical_profile
        self._anatomical_profile = None

    def _get_anatomical_profile(self):
        """Lazy-load anatomical depth profile."""
        if self._anatomical_profile is None and self.use_anatomical_profile:
            try:
                from anatomical_depth_profile import get_anatomical_profile
                self._anatomical_profile = get_anatomical_profile()
            except ImportError:
                print("[HeuristicVolumeGenerator] Warning: anatomical_depth_profile not available, using Gaussian fallback")
                self.use_anatomical_profile = False
        return self._anatomical_profile
    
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

            # Apply Z-axis weighting
            # CHANGE (Phase 1): Replaced symmetric Gaussian with anatomical profile.
            # OLD (flawed): z_weight = exp(-((z - z_center)^2) / (2 * sigma^2))
            #   This assumed brain is a symmetric ellipsoid - anatomically incorrect.
            # NEW: Use actual brain occupancy at each Z-level from MNI152 atlas.
            profile = self._get_anatomical_profile()
            if profile is not None:
                z_weight = profile.get_weight(z, num_slices)
                # Clamp to [0.3, 1.0] to prevent complete zeroing
                z_weight = max(0.3, z_weight)
            else:
                # Legacy fallback: Gaussian envelope (kept for backward compatibility)
                z_center = num_slices // 2
                z_sigma = num_slices / 4
                z_weight = np.exp(-((z - z_center) ** 2) / (2 * z_sigma ** 2))
                z_weight = 0.5 + 0.5 * z_weight

            volume[:, :, z] *= z_weight
        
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


class AtlasVolumeGenerator(SliceToVolumeGenerator):
    """
    Atlas-based volume generator using real MNI152 brain template.

    This generates a real anatomical brain using the MNI152 template,
    providing much more realistic brain visualization than heuristic methods.
    """

    # Default MNI152 atlas path
    DEFAULT_ATLAS_DIR = Path(__file__).parent.parent / "assets" / "atlases"
    DEFAULT_ATLAS_PATH = DEFAULT_ATLAS_DIR / "MNI152_T1_1mm_brain.nii.gz"
    ATLAS_URL = "https://ndownloader.figshare.com/files/3133832"

    def __init__(self, atlas_path: Optional[str] = None):
        """
        Initialize atlas-based generator.

        Args:
            atlas_path: Path to brain atlas NIfTI file. If None, downloads MNI152.
        """
        import nibabel as nib
        from pathlib import Path

        if atlas_path:
            self.atlas_path = Path(atlas_path)
        else:
            self.atlas_path = self.DEFAULT_ATLAS_PATH
            if not self.atlas_path.exists():
                self._download_mni152_atlas()

        # Load atlas with affine preserved
        print(f"[AtlasVolume] Loading MNI152 brain atlas...")
        self.atlas_nifti = nib.load(str(self.atlas_path))
        self.atlas_data = self.atlas_nifti.get_fdata().astype(np.float32)
        self.atlas_affine = self.atlas_nifti.affine.copy()

        # Get atlas spacing from affine
        self.atlas_spacing = tuple(
            float(np.linalg.norm(self.atlas_affine[:3, i]))
            for i in range(3)
        )

        # Normalize to 0-1
        if self.atlas_data.max() > self.atlas_data.min():
            self.atlas_data = (self.atlas_data - self.atlas_data.min()) / (self.atlas_data.max() - self.atlas_data.min())

        print(f"[AtlasVolume] Atlas loaded: {self.atlas_data.shape}, spacing: {self.atlas_spacing}")

    def _download_mni152_atlas(self):
        """Download MNI152 brain atlas from FSL."""
        import urllib.request

        print("\n" + "="*60)
        print("DOWNLOADING MNI152 BRAIN ATLAS")
        print("="*60)
        print("This is a one-time download of the anatomical brain template.")
        print(f"Source: FSL (FMRIB Software Library)")
        print(f"Destination: {self.atlas_path}")
        print()

        self.DEFAULT_ATLAS_DIR.mkdir(parents=True, exist_ok=True)

        try:
            def progress_hook(count, block_size, total_size):
                percent = int(count * block_size * 100 / total_size)
                print(f"\rDownloading: {percent}%", end='', flush=True)

            urllib.request.urlretrieve(self.ATLAS_URL, self.atlas_path, progress_hook)
            print("\n✓ Download complete!")
            print(f"  Size: {self.atlas_path.stat().st_size / 1024 / 1024:.1f} MB")

        except Exception as e:
            raise RuntimeError(f"Failed to download MNI152 atlas: {e}")

    def generate(
        self,
        slice_2d: np.ndarray,
        depth_map: Optional[np.ndarray] = None,
        num_slices: int = 64,
        target_affine: Optional[np.ndarray] = None,
        target_spacing: Optional[tuple] = None,
        **kwargs
    ) -> np.ndarray:
        """
        Generate 3D volume using real MNI152 brain atlas.

        Args:
            slice_2d: Input 2D MRI slice (H, W) - used for intensity matching
            depth_map: Optional depth map (not used for atlas)
            num_slices: Number of slices in output volume
            target_affine: Target affine matrix (4x4) for affine-aware resampling.
                          If provided, uses nibabel.processing.resample_from_to.
            target_spacing: Target voxel spacing (sx, sy, sz). Used to construct
                           target_affine if target_affine is not provided.
            **kwargs: Additional parameters

        Returns:
            volume_3d: Real anatomical brain volume (H, W, D)
        """
        H, W = slice_2d.shape
        target_shape = (H, W, num_slices)

        # Resample atlas to target dimensions
        volume = self._resample_atlas(target_shape, target_affine, target_spacing)

        # Normalize
        if volume.max() > 0:
            volume = volume / volume.max()

        # Match intensity distribution to input slice
        slice_mean = slice_2d[slice_2d > 0.1].mean() if (slice_2d > 0.1).any() else 0.5
        slice_std = slice_2d[slice_2d > 0.1].std() if (slice_2d > 0.1).any() else 0.2

        volume_mean = volume[volume > 0.1].mean()
        volume_std = volume[volume > 0.1].std()

        # Standardize and rescale
        volume = (volume - volume_mean) / (volume_std + 1e-6)
        volume = volume * slice_std + slice_mean
        volume = np.clip(volume, 0, 1)

        print(f"[AtlasVolume] ✓ Generated anatomical brain: {volume.shape}")

        return volume.astype(np.float32)

    def _resample_atlas(
        self,
        target_shape: tuple,
        target_affine: Optional[np.ndarray] = None,
        target_spacing: Optional[tuple] = None
    ) -> np.ndarray:
        """
        Resample atlas to target shape using affine-aware resampling when possible.

        This method prioritizes nibabel.processing.resample_from_to which properly
        handles affine transformations and produces more accurate resampling than
        scipy.ndimage.zoom which only considers shape.

        Args:
            target_shape: Desired output shape (H, W, D)
            target_affine: Target affine matrix. If provided, uses affine-aware resampling.
            target_spacing: Target voxel spacing. Used to construct diagonal affine
                           if target_affine not provided.

        Returns:
            Resampled volume as numpy array
        """
        import warnings

        # Try affine-aware resampling first
        if target_affine is not None or target_spacing is not None:
            try:
                import nibabel as nib
                from nibabel.processing import resample_from_to

                # Construct target affine if not provided
                if target_affine is None and target_spacing is not None:
                    # Center the target volume on the atlas center
                    # Compute atlas center in physical coordinates
                    atlas_center_vox = np.array(self.atlas_data.shape) / 2.0
                    atlas_center_phys = self.atlas_affine @ np.append(atlas_center_vox, 1.0)
                    atlas_center_phys = atlas_center_phys[:3]

                    # Compute target extent and set origin so volume is centered
                    target_extent = np.array([
                        target_shape[0] * target_spacing[0],
                        target_shape[1] * target_spacing[1],
                        target_shape[2] * target_spacing[2]
                    ])
                    target_origin = atlas_center_phys - target_extent / 2.0

                    target_affine = np.array([
                        [target_spacing[0], 0, 0, target_origin[0]],
                        [0, target_spacing[1], 0, target_origin[1]],
                        [0, 0, target_spacing[2], target_origin[2]],
                        [0, 0, 0, 1]
                    ], dtype=np.float64)

                # Create target image specification
                # resample_from_to needs a target image or (shape, affine) tuple
                target_img = nib.Nifti1Image(
                    np.zeros(target_shape, dtype=np.float32),
                    target_affine
                )

                print(f"[AtlasVolume] Using affine-aware resampling to {target_shape}...")
                print(f"[AtlasVolume]   Atlas spacing: {self.atlas_spacing}")
                target_spacing_actual = tuple(
                    float(np.linalg.norm(target_affine[:3, i]))
                    for i in range(3)
                )
                print(f"[AtlasVolume]   Target spacing: {target_spacing_actual}")

                # Resample with cubic interpolation for smooth results
                resampled_img = resample_from_to(
                    self.atlas_nifti,
                    target_img,
                    order=3  # Cubic interpolation for intensity data
                )

                volume = resampled_img.get_fdata().astype(np.float32)
                print(f"[AtlasVolume]   Resampled shape: {volume.shape}")

                return volume

            except ImportError:
                warnings.warn(
                    "[AtlasVolume] nibabel.processing not available, falling back to zoom-based resampling. "
                    "Install nibabel>=3.0 for affine-aware resampling.",
                    UserWarning
                )
            except Exception as e:
                warnings.warn(
                    f"[AtlasVolume] Affine-aware resampling failed: {e}. Falling back to zoom.",
                    UserWarning
                )

        # Fallback: use scipy.ndimage.zoom (shape-based, ignores affine)
        from scipy.ndimage import zoom

        zoom_factors = [t / s for t, s in zip(target_shape, self.atlas_data.shape)]

        print(f"[AtlasVolume] Using zoom-based resampling to {target_shape}...")
        print(f"[AtlasVolume]   Zoom factors: {[f'{z:.3f}' for z in zoom_factors]}")

        if target_affine is None and target_spacing is None:
            warnings.warn(
                "[AtlasVolume] No target_affine or target_spacing provided. "
                "Using shape-based zoom which ignores voxel spacing. "
                "For clinically correct results, provide target_affine or target_spacing.",
                UserWarning
            )

        volume = zoom(self.atlas_data, zoom_factors, order=1)

        return volume


def create_volume_generator(
    backend: str = "atlas",
    **kwargs
) -> SliceToVolumeGenerator:
    """
    Factory function to create volume generator.

    Args:
        backend: Generator backend ('atlas', 'heuristic', or 'diffusion')
                 'atlas' (default) - Uses real MNI152 anatomical brain
                 'heuristic' - Depth-based approach (legacy)
                 'diffusion' - Diffusion model-based generation
        **kwargs: Backend-specific parameters

    Returns:
        Volume generator instance

    Raises:
        ValueError: If backend is unknown
        RuntimeError: If backend requirements are not met
    """
    backend = backend.lower()

    if backend == "atlas":
        return AtlasVolumeGenerator(**kwargs)
    elif backend == "heuristic":
        return HeuristicVolumeGenerator()
    elif backend == "diffusion":
        return DiffusionVolumeGenerator(**kwargs)
    else:
        raise ValueError(
            f"Unknown volume generator backend: '{backend}'\n"
            f"Available backends: 'atlas' (default), 'heuristic', 'diffusion'\n"
            f"Use --volume_backend atlas for real anatomical brain (recommended)"
        )

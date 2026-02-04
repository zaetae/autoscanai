#!/usr/bin/env python3
"""
Anatomical Depth Profile for Brain Volume Generation

Replaces the naive symmetric Gaussian Z-envelope with an anatomy-aware
depth weighting derived from the MNI152 brain atlas.

The old approach used:
    z_weight = exp(-((z - z_center)^2) / (2 * sigma^2))

This assumes the brain is a symmetric ellipsoid centered at z_center,
which is anatomically incorrect. The brain has:
- Asymmetric anterior/posterior extent
- Variable cross-sectional area along the Z-axis
- More tissue in middle slices, less at poles

This module computes the actual brain occupancy at each Z-level from
the MNI152 template and uses that as the depth weighting profile.

Author: AutoScanAI Team
"""

import numpy as np
from pathlib import Path
from typing import Optional, Union
from scipy.ndimage import gaussian_filter1d


class AnatomicalDepthProfile:
    """
    Anatomy-aware depth weighting using MNI152 brain occupancy.

    Instead of assuming a Gaussian profile, we compute the actual
    fraction of brain tissue at each Z-level from the atlas and
    use that to modulate slice intensity.

    Usage:
        profile = AnatomicalDepthProfile()
        weight = profile.get_weight(z=32, num_slices=64)
        volume[:, :, z] *= weight
    """

    # Default atlas path (same as AtlasVolumeGenerator)
    DEFAULT_ATLAS_DIR = Path(__file__).parent.parent / "assets" / "atlases"
    DEFAULT_ATLAS_PATH = DEFAULT_ATLAS_DIR / "MNI152_T1_1mm_brain.nii.gz"
    ATLAS_URL = "https://ndownloader.figshare.com/files/3133832"

    def __init__(
        self,
        atlas_path: Optional[Union[str, Path]] = None,
        threshold: float = 0.1,
        smoothing_sigma: float = 2.0
    ):
        """
        Initialize anatomical depth profile from MNI152 atlas.

        Args:
            atlas_path: Path to NIfTI brain atlas. If None, uses default MNI152.
            threshold: Intensity threshold for brain tissue (default: 0.1)
            smoothing_sigma: Gaussian smoothing for the Z-profile (default: 2.0)
        """
        self.threshold = threshold
        self.smoothing_sigma = smoothing_sigma

        # Resolve atlas path
        if atlas_path is not None:
            self.atlas_path = Path(atlas_path)
        else:
            self.atlas_path = self.DEFAULT_ATLAS_PATH

        # Compute Z-profile from atlas
        self.z_profile = self._compute_z_profile()
        self.atlas_depth = len(self.z_profile)

    def _ensure_atlas_exists(self) -> bool:
        """
        Check if atlas exists, download if needed.

        Returns:
            True if atlas is available, False otherwise
        """
        if self.atlas_path.exists():
            return True

        # Try to download
        try:
            self._download_atlas()
            return True
        except Exception as e:
            print(f"[AnatomicalDepthProfile] Warning: Could not download atlas: {e}")
            return False

    def _download_atlas(self):
        """Download MNI152 atlas if not present."""
        import urllib.request

        print(f"[AnatomicalDepthProfile] Downloading MNI152 atlas...")
        self.DEFAULT_ATLAS_DIR.mkdir(parents=True, exist_ok=True)

        def progress_hook(count, block_size, total_size):
            percent = int(count * block_size * 100 / total_size)
            print(f"\r  Progress: {percent}%", end='', flush=True)

        urllib.request.urlretrieve(self.ATLAS_URL, self.atlas_path, progress_hook)
        print("\n[AnatomicalDepthProfile] Download complete.")

    def _compute_z_profile(self) -> np.ndarray:
        """
        Compute brain occupancy profile along Z-axis from atlas.

        Returns:
            z_profile: Normalized occupancy at each Z-level, shape (D,)
        """
        if not self._ensure_atlas_exists():
            # Fallback: return reasonable default profile if atlas unavailable
            print("[AnatomicalDepthProfile] Using fallback profile (atlas not available)")
            return self._get_fallback_profile()

        try:
            import nibabel as nib
        except ImportError:
            print("[AnatomicalDepthProfile] nibabel not available, using fallback profile")
            return self._get_fallback_profile()

        # Load atlas
        atlas_nifti = nib.load(str(self.atlas_path))
        atlas_data = atlas_nifti.get_fdata().astype(np.float32)

        # Normalize to [0, 1]
        if atlas_data.max() > atlas_data.min():
            atlas_data = (atlas_data - atlas_data.min()) / (atlas_data.max() - atlas_data.min())

        # Compute brain occupancy at each Z-level
        # Occupancy = fraction of voxels above threshold
        H, W, D = atlas_data.shape
        z_profile = np.zeros(D, dtype=np.float32)

        for z in range(D):
            slice_2d = atlas_data[:, :, z]
            brain_voxels = (slice_2d > self.threshold).sum()
            total_voxels = H * W
            z_profile[z] = brain_voxels / total_voxels

        # Normalize to [0, 1] range
        if z_profile.max() > 0:
            z_profile = z_profile / z_profile.max()

        # Apply smoothing for continuity
        if self.smoothing_sigma > 0:
            z_profile = gaussian_filter1d(z_profile, sigma=self.smoothing_sigma)
            # Re-normalize after smoothing
            if z_profile.max() > 0:
                z_profile = z_profile / z_profile.max()

        print(f"[AnatomicalDepthProfile] Computed profile from atlas: {D} levels")

        return z_profile

    def _get_fallback_profile(self, num_levels: int = 181) -> np.ndarray:
        """
        Generate a reasonable fallback profile if atlas is unavailable.

        This is an asymmetric bell curve that approximates real brain
        occupancy better than a symmetric Gaussian.

        Args:
            num_levels: Number of Z-levels

        Returns:
            Fallback Z-profile, shape (num_levels,)
        """
        z = np.linspace(0, 1, num_levels)

        # Asymmetric profile: peak slightly anterior (at ~0.45)
        # More gradual falloff posteriorly
        peak = 0.45
        sigma_anterior = 0.25
        sigma_posterior = 0.35

        profile = np.where(
            z < peak,
            np.exp(-((z - peak) ** 2) / (2 * sigma_anterior ** 2)),
            np.exp(-((z - peak) ** 2) / (2 * sigma_posterior ** 2))
        )

        return profile.astype(np.float32)

    def get_weight(self, z: int, num_slices: int) -> float:
        """
        Get anatomical weight for a specific Z-slice.

        Maps the target Z-index to the atlas Z-coordinate and
        returns the corresponding brain occupancy weight.

        Args:
            z: Z-index in target volume (0 to num_slices-1)
            num_slices: Total number of slices in target volume

        Returns:
            Weight in range [0, 1], higher = more brain tissue expected
        """
        if num_slices <= 1:
            return 1.0

        # Map z to atlas Z coordinate
        z_norm = z / (num_slices - 1)  # [0, 1]
        atlas_z = z_norm * (self.atlas_depth - 1)
        atlas_z_int = int(np.clip(atlas_z, 0, self.atlas_depth - 1))

        return float(self.z_profile[atlas_z_int])

    def get_weights_array(self, num_slices: int) -> np.ndarray:
        """
        Get anatomical weights for all Z-slices at once.

        More efficient than calling get_weight() in a loop.

        Args:
            num_slices: Number of slices in target volume

        Returns:
            Array of weights, shape (num_slices,)
        """
        if num_slices <= 1:
            return np.array([1.0], dtype=np.float32)

        # Resample profile to target number of slices
        from scipy.ndimage import zoom

        zoom_factor = num_slices / self.atlas_depth
        weights = zoom(self.z_profile, zoom_factor, order=1)

        # Ensure exact length
        if len(weights) > num_slices:
            weights = weights[:num_slices]
        elif len(weights) < num_slices:
            weights = np.pad(weights, (0, num_slices - len(weights)), mode='edge')

        return weights.astype(np.float32)

    def apply_to_volume(
        self,
        volume: np.ndarray,
        min_weight: float = 0.3
    ) -> np.ndarray:
        """
        Apply anatomical depth weighting to entire volume in-place.

        Args:
            volume: 3D volume (H, W, D) to modify
            min_weight: Minimum weight to prevent complete zeroing (default: 0.3)

        Returns:
            Modified volume (same object, modified in-place)
        """
        H, W, D = volume.shape
        weights = self.get_weights_array(D)

        # Clamp weights to [min_weight, 1.0]
        weights = np.clip(weights, min_weight, 1.0)

        # Apply weights along Z-axis
        for z in range(D):
            volume[:, :, z] *= weights[z]

        return volume


# Module-level singleton for efficiency (atlas loaded once)
_profile_cache = {}


def get_anatomical_profile(
    atlas_path: Optional[Union[str, Path]] = None
) -> AnatomicalDepthProfile:
    """
    Get or create an AnatomicalDepthProfile instance.

    Uses caching to avoid reloading the atlas on every call.

    Args:
        atlas_path: Path to atlas (None for default MNI152)

    Returns:
        AnatomicalDepthProfile instance
    """
    cache_key = str(atlas_path) if atlas_path else "default"

    if cache_key not in _profile_cache:
        _profile_cache[cache_key] = AnatomicalDepthProfile(atlas_path=atlas_path)

    return _profile_cache[cache_key]

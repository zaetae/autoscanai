"""
Synthetic Tumor Generator - GliGAN-inspired data augmentation

This module provides GAN-based synthetic tumor generation for data augmentation,
inspired by the BraTS 2023/2024 winning approach (GliGAN).

Key Features:
- Generate realistic synthetic tumors
- Insert tumors into healthy brain regions
- Random tumor shape generation
- Multi-modal tumor appearance synthesis
- On-the-fly augmentation during training

Reference:
- GliGAN: https://arxiv.org/html/2402.17317v1
- TumorGAN: https://ncbi.nlm.nih.gov/pmc/articles/PMC7435374/

Usage:
    # Generate synthetic tumor
    generator = SyntheticTumorGenerator()
    synthetic_volume, synthetic_mask = generator.generate(healthy_volume)

    # On-the-fly augmentation
    augmenter = GliGANAugmentation(generator_path='models/gligen.pth')
    aug_volume, aug_mask = augmenter.augment(volume, mask)
"""

import numpy as np
from typing import Tuple, Optional, Dict, List, Union
from pathlib import Path
import warnings

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from scipy.ndimage import gaussian_filter, distance_transform_edt
    from scipy.ndimage import binary_dilation, binary_erosion
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


class TumorShapeGenerator:
    """
    Generate random realistic 3D tumor shapes.

    Tumors are generated as irregular ellipsoids with:
    - Random center location
    - Random size within constraints
    - Perlin noise for irregular boundaries
    - Multiple connected components for heterogeneous tumors
    """

    def __init__(self, seed: Optional[int] = None):
        """
        Initialize the shape generator.

        Args:
            seed: Random seed for reproducibility
        """
        self.rng = np.random.default_rng(seed)

    def generate_tumor_mask(
        self,
        volume_shape: Tuple[int, int, int],
        brain_mask: Optional[np.ndarray] = None,
        min_size: int = 500,
        max_size: int = 10000,
        irregularity: float = 0.3,
        n_components: int = 1
    ) -> np.ndarray:
        """
        Generate a random 3D tumor mask.

        Args:
            volume_shape: Shape of the output volume (H, W, D)
            brain_mask: Optional brain mask to constrain tumor location
            min_size: Minimum tumor size in voxels
            max_size: Maximum tumor size in voxels
            irregularity: How irregular the boundary (0=smooth ellipsoid, 1=very irregular)
            n_components: Number of connected components (for heterogeneous tumors)

        Returns:
            Binary tumor mask
        """
        h, w, d = volume_shape
        mask = np.zeros(volume_shape, dtype=np.float32)

        for _ in range(n_components):
            # Random center (avoid edges)
            margin = 20
            if brain_mask is not None:
                # Place within brain
                brain_coords = np.argwhere(brain_mask > 0)
                if len(brain_coords) > 0:
                    idx = self.rng.integers(len(brain_coords))
                    center = brain_coords[idx]
                else:
                    center = [h // 2, w // 2, d // 2]
            else:
                center = [
                    self.rng.integers(margin, h - margin),
                    self.rng.integers(margin, w - margin),
                    self.rng.integers(margin, d - margin)
                ]

            # Random size (as radius in each dimension)
            target_volume = self.rng.integers(min_size, max_size)
            # Approximate radius for ellipsoid: V = 4/3 * pi * r1 * r2 * r3
            avg_radius = (3 * target_volume / (4 * np.pi)) ** (1/3)

            # Random aspect ratios
            radii = [
                avg_radius * self.rng.uniform(0.5, 1.5),
                avg_radius * self.rng.uniform(0.5, 1.5),
                avg_radius * self.rng.uniform(0.3, 1.0)  # Usually flatter in z
            ]

            # Create base ellipsoid
            x, y, z = np.ogrid[:h, :w, :d]
            ellipsoid = (
                ((x - center[0]) / radii[0]) ** 2 +
                ((y - center[1]) / radii[1]) ** 2 +
                ((z - center[2]) / radii[2]) ** 2
            )

            component = (ellipsoid <= 1.0).astype(np.float32)

            # Add irregularity using Perlin-like noise
            if irregularity > 0:
                noise = self._generate_3d_noise(volume_shape, scale=radii[0] * 2)
                noise = (noise - noise.mean()) / (noise.std() + 1e-8)
                threshold = 1.0 - irregularity * noise * 0.5
                component = (ellipsoid <= threshold).astype(np.float32)

            mask = np.maximum(mask, component)

        # Constrain to brain mask
        if brain_mask is not None:
            mask = mask * (brain_mask > 0).astype(np.float32)

        return (mask > 0.5).astype(np.float32)

    def generate_multi_region_tumor(
        self,
        volume_shape: Tuple[int, int, int],
        brain_mask: Optional[np.ndarray] = None
    ) -> Dict[str, np.ndarray]:
        """
        Generate tumor with BraTS-style sub-regions.

        Returns:
            Dictionary with masks for:
            - 'ET': Enhancing tumor (innermost)
            - 'NCR': Necrotic core
            - 'ED': Edema (outermost)
            - 'combined': Combined segmentation with BraTS labels
        """
        # Generate core tumor
        core = self.generate_tumor_mask(
            volume_shape, brain_mask,
            min_size=200, max_size=2000,
            irregularity=0.4
        )

        # Generate necrotic center (inside core)
        if SCIPY_AVAILABLE:
            eroded = binary_erosion(core, iterations=3)
            ncr = eroded * self.rng.random(volume_shape) > 0.5
            ncr = ncr.astype(np.float32)
        else:
            ncr = np.zeros_like(core)

        # Enhancing tumor is the core minus necrosis
        et = core * (1 - ncr)

        # Generate edema (surrounding the core)
        if SCIPY_AVAILABLE:
            dilated = binary_dilation(core, iterations=int(5 + self.rng.integers(10)))
            ed = dilated.astype(np.float32) - core
            if brain_mask is not None:
                ed = ed * (brain_mask > 0).astype(np.float32)
        else:
            ed = np.zeros_like(core)

        # Combined BraTS-style labels
        combined = np.zeros(volume_shape, dtype=np.int32)
        combined[ed > 0.5] = 2   # ED
        combined[ncr > 0.5] = 1  # NCR/NET
        combined[et > 0.5] = 4   # ET

        return {
            'ET': et,
            'NCR': ncr,
            'ED': ed,
            'combined': combined
        }

    def _generate_3d_noise(
        self,
        shape: Tuple[int, int, int],
        scale: float = 10.0
    ) -> np.ndarray:
        """Generate smooth 3D noise using Gaussian filtering."""
        if not SCIPY_AVAILABLE:
            return np.zeros(shape)

        noise = self.rng.random(shape).astype(np.float32)
        noise = gaussian_filter(noise, sigma=scale / 4)
        return noise


class TumorAppearanceGenerator:
    """
    Generate realistic tumor appearance/intensity patterns.
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = np.random.default_rng(seed)

    def generate_tumor_intensities(
        self,
        mask: np.ndarray,
        modality: str = 't1ce',
        healthy_intensities: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Generate realistic tumor intensity values.

        Args:
            mask: Binary tumor mask
            modality: MRI modality ('t1', 't1ce', 't2', 'flair')
            healthy_intensities: Reference healthy tissue intensities

        Returns:
            Intensity values for tumor region
        """
        # Typical intensity characteristics by modality
        intensity_params = {
            't1': {'mean': 0.6, 'std': 0.15, 'ring': False},
            't1ce': {'mean': 0.85, 'std': 0.1, 'ring': True},  # Bright with ring enhancement
            't2': {'mean': 0.75, 'std': 0.12, 'ring': False},
            'flair': {'mean': 0.8, 'std': 0.1, 'ring': False}
        }

        params = intensity_params.get(modality, intensity_params['t1ce'])

        # Base intensity
        intensities = np.zeros_like(mask, dtype=np.float32)
        tumor_region = mask > 0.5

        if tumor_region.sum() == 0:
            return intensities

        # Generate heterogeneous intensities
        base = params['mean'] + params['std'] * self.rng.standard_normal(mask.shape)

        if SCIPY_AVAILABLE:
            # Smooth for realistic appearance
            base = gaussian_filter(base, sigma=2)

            # Add ring enhancement for T1ce
            if params['ring']:
                # Distance from tumor boundary
                dist_inside = distance_transform_edt(tumor_region)
                dist_outside = distance_transform_edt(~tumor_region)

                # Ring at boundary
                ring_width = 3
                ring = (dist_inside > 0) & (dist_inside < ring_width)
                base[ring] *= 1.3  # Brighter at boundary

        intensities[tumor_region] = base[tumor_region]

        # Clip to valid range
        intensities = np.clip(intensities, 0, 1)

        return intensities

    def blend_tumor_into_volume(
        self,
        healthy_volume: np.ndarray,
        tumor_mask: np.ndarray,
        tumor_intensities: np.ndarray,
        blend_sigma: float = 1.0
    ) -> np.ndarray:
        """
        Blend synthetic tumor into healthy brain volume.

        Args:
            healthy_volume: Original healthy brain volume
            tumor_mask: Binary tumor mask
            tumor_intensities: Generated tumor intensities
            blend_sigma: Gaussian sigma for boundary blending

        Returns:
            Volume with tumor inserted
        """
        result = healthy_volume.copy()

        if SCIPY_AVAILABLE and blend_sigma > 0:
            # Create smooth blending mask
            blend_mask = gaussian_filter(tumor_mask.astype(np.float32), sigma=blend_sigma)
            blend_mask = np.clip(blend_mask * 2, 0, 1)  # Sharpen
        else:
            blend_mask = tumor_mask

        # Blend
        result = (1 - blend_mask) * healthy_volume + blend_mask * tumor_intensities

        return result


class SyntheticTumorGenerator:
    """
    Complete synthetic tumor generation pipeline.

    Combines shape generation and appearance generation to create
    realistic synthetic tumors for data augmentation.
    """

    def __init__(
        self,
        seed: Optional[int] = None,
        modalities: List[str] = ['t1', 't1ce', 't2', 'flair']
    ):
        """
        Initialize the synthetic tumor generator.

        Args:
            seed: Random seed
            modalities: List of MRI modalities to generate
        """
        self.shape_gen = TumorShapeGenerator(seed)
        self.appearance_gen = TumorAppearanceGenerator(seed)
        self.modalities = modalities
        self.rng = np.random.default_rng(seed)

    def generate(
        self,
        healthy_volume: np.ndarray,
        brain_mask: Optional[np.ndarray] = None,
        multi_region: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate a synthetic tumor and insert it into healthy volume.

        Args:
            healthy_volume: Healthy brain volume (H, W, D) or (C, H, W, D)
            brain_mask: Optional brain mask
            multi_region: Generate multi-region BraTS-style tumor

        Returns:
            synthetic_volume: Volume with synthetic tumor
            tumor_mask: Tumor segmentation mask
        """
        # Handle multi-modal input
        if healthy_volume.ndim == 4:
            # (C, H, W, D) format
            volume_shape = healthy_volume.shape[1:]
            multi_modal = True
        else:
            volume_shape = healthy_volume.shape
            multi_modal = False

        # Generate brain mask if not provided
        if brain_mask is None:
            if multi_modal:
                brain_mask = (healthy_volume[0] > 0.1).astype(np.float32)
            else:
                brain_mask = (healthy_volume > 0.1).astype(np.float32)

        # Generate tumor shape
        if multi_region:
            tumor_regions = self.shape_gen.generate_multi_region_tumor(volume_shape, brain_mask)
            tumor_mask = tumor_regions['combined']
            full_mask = (tumor_mask > 0).astype(np.float32)
        else:
            full_mask = self.shape_gen.generate_tumor_mask(volume_shape, brain_mask)
            tumor_mask = (full_mask * 4).astype(np.int32)  # All as enhancing

        # Generate appearance and blend
        if multi_modal:
            synthetic_volume = healthy_volume.copy()
            for i, mod in enumerate(self.modalities[:healthy_volume.shape[0]]):
                intensities = self.appearance_gen.generate_tumor_intensities(full_mask, mod)
                synthetic_volume[i] = self.appearance_gen.blend_tumor_into_volume(
                    healthy_volume[i], full_mask, intensities
                )
        else:
            intensities = self.appearance_gen.generate_tumor_intensities(full_mask, 't1ce')
            synthetic_volume = self.appearance_gen.blend_tumor_into_volume(
                healthy_volume, full_mask, intensities
            )

        return synthetic_volume, tumor_mask


class GliGANAugmentation:
    """
    On-the-fly GliGAN-style data augmentation.

    Can be used during training to augment the dataset with
    synthetic tumors, improving model robustness.
    """

    def __init__(
        self,
        generator: Optional[SyntheticTumorGenerator] = None,
        augment_prob: float = 0.5,
        seed: Optional[int] = None
    ):
        """
        Initialize augmentation module.

        Args:
            generator: Pre-initialized tumor generator
            augment_prob: Probability of applying augmentation
            seed: Random seed
        """
        self.generator = generator or SyntheticTumorGenerator(seed)
        self.augment_prob = augment_prob
        self.rng = np.random.default_rng(seed)

    def augment(
        self,
        volume: np.ndarray,
        mask: Optional[np.ndarray] = None,
        force_augment: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply augmentation to volume.

        Args:
            volume: Input volume
            mask: Original segmentation mask (if any)
            force_augment: Always apply augmentation

        Returns:
            Augmented volume and mask
        """
        if not force_augment and self.rng.random() > self.augment_prob:
            # No augmentation
            if mask is None:
                mask = np.zeros(volume.shape[-3:] if volume.ndim == 4 else volume.shape, dtype=np.int32)
            return volume, mask

        # Generate synthetic tumor
        synthetic_volume, synthetic_mask = self.generator.generate(volume)

        # If original mask provided, combine (don't overwrite existing tumors)
        if mask is not None and mask.any():
            # Keep original tumor, add synthetic only in healthy regions
            healthy_region = mask == 0
            combined_mask = mask.copy()
            combined_mask[healthy_region & (synthetic_mask > 0)] = synthetic_mask[healthy_region & (synthetic_mask > 0)]
        else:
            combined_mask = synthetic_mask

        return synthetic_volume, combined_mask

    def augment_batch(
        self,
        volumes: np.ndarray,
        masks: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Augment a batch of volumes.

        Args:
            volumes: Batch of volumes (B, C, H, W, D) or (B, H, W, D)
            masks: Batch of masks (B, H, W, D)

        Returns:
            Augmented batch
        """
        batch_size = volumes.shape[0]
        aug_volumes = []
        aug_masks = []

        for i in range(batch_size):
            vol = volumes[i]
            msk = masks[i] if masks is not None else None

            aug_vol, aug_msk = self.augment(vol, msk)
            aug_volumes.append(aug_vol)
            aug_masks.append(aug_msk)

        return np.stack(aug_volumes), np.stack(aug_masks)


# PyTorch integration
if TORCH_AVAILABLE:
    class TumorGeneratorNetwork(nn.Module):
        """
        Neural network-based tumor generator (simplified GliGAN architecture).

        This is a simplified version - the full GliGAN uses Swin UNETR encoder.
        """

        def __init__(self, in_channels: int = 5, out_channels: int = 4):
            """
            Args:
                in_channels: Number of input channels (4 modalities + 1 noise/mask)
                out_channels: Number of output channels (4 modalities)
            """
            super().__init__()

            # Encoder
            self.enc1 = self._conv_block(in_channels, 32)
            self.enc2 = self._conv_block(32, 64)
            self.enc3 = self._conv_block(64, 128)
            self.enc4 = self._conv_block(128, 256)

            # Bottleneck
            self.bottleneck = self._conv_block(256, 512)

            # Decoder
            self.up4 = nn.ConvTranspose3d(512, 256, kernel_size=2, stride=2)
            self.dec4 = self._conv_block(512, 256)

            self.up3 = nn.ConvTranspose3d(256, 128, kernel_size=2, stride=2)
            self.dec3 = self._conv_block(256, 128)

            self.up2 = nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2)
            self.dec2 = self._conv_block(128, 64)

            self.up1 = nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2)
            self.dec1 = self._conv_block(64, 32)

            self.final = nn.Conv3d(32, out_channels, kernel_size=1)

            self.pool = nn.MaxPool3d(2)

        def _conv_block(self, in_ch: int, out_ch: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.InstanceNorm3d(out_ch),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1),
                nn.InstanceNorm3d(out_ch),
                nn.LeakyReLU(0.2, inplace=True)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Encoder
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            e4 = self.enc4(self.pool(e3))

            # Bottleneck
            b = self.bottleneck(self.pool(e4))

            # Decoder with skip connections
            d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
            d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
            d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

            return torch.sigmoid(self.final(d1))


    class TumorDiscriminator(nn.Module):
        """
        Discriminator network for adversarial training.
        """

        def __init__(self, in_channels: int = 4):
            super().__init__()

            self.model = nn.Sequential(
                nn.Conv3d(in_channels, 32, 4, 2, 1),
                nn.LeakyReLU(0.2, inplace=True),

                nn.Conv3d(32, 64, 4, 2, 1),
                nn.InstanceNorm3d(64),
                nn.LeakyReLU(0.2, inplace=True),

                nn.Conv3d(64, 128, 4, 2, 1),
                nn.InstanceNorm3d(128),
                nn.LeakyReLU(0.2, inplace=True),

                nn.Conv3d(128, 256, 4, 2, 1),
                nn.InstanceNorm3d(256),
                nn.LeakyReLU(0.2, inplace=True),

                nn.Conv3d(256, 1, 4, 1, 0),
                nn.Sigmoid()
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.model(x)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Synthetic Tumor Generator Demo')
    parser.add_argument('--output', '-o', type=str, default='synthetic_tumor.nii.gz',
                        help='Output NIfTI file')
    parser.add_argument('--shape', type=int, nargs=3, default=[128, 128, 64],
                        help='Volume shape (H W D)')
    parser.add_argument('--multi-region', action='store_true',
                        help='Generate multi-region BraTS-style tumor')
    parser.add_argument('--seed', type=int, default=None, help='Random seed')

    args = parser.parse_args()

    # Create synthetic healthy volume (simple gradient for demo)
    shape = tuple(args.shape)
    healthy = np.zeros(shape, dtype=np.float32)
    x, y, z = np.ogrid[:shape[0], :shape[1], :shape[2]]
    center = [s // 2 for s in shape]
    dist = np.sqrt((x - center[0])**2 + (y - center[1])**2 + (z - center[2])**2)
    healthy = 1 - dist / dist.max()
    healthy = np.clip(healthy, 0, 1)

    # Generate synthetic tumor
    generator = SyntheticTumorGenerator(seed=args.seed)
    synthetic, mask = generator.generate(healthy, multi_region=args.multi_region)

    print(f"Generated volume shape: {synthetic.shape}")
    print(f"Tumor voxels: {(mask > 0).sum()}")
    print(f"Tumor labels: {np.unique(mask)}")

    # Save
    try:
        import nibabel as nib
        nib.save(nib.Nifti1Image(synthetic, np.eye(4)), args.output)
        mask_path = args.output.replace('.nii', '_mask.nii')
        nib.save(nib.Nifti1Image(mask.astype(np.float32), np.eye(4)), mask_path)
        print(f"Saved to {args.output} and {mask_path}")
    except ImportError:
        print("nibabel not available, skipping save")

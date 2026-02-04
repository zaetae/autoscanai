"""
Multi-Slice Loader - Support for loading multiple 2D slices for better 3D reconstruction

This module enables the pipeline to accept multiple 2D MRI slices when available,
improving reconstruction quality compared to single-slice input.

Features:
- Load ordered 2D slices from a folder
- Load 3D NIfTI volumes directly
- Extract most informative slices from a volume
- Fuse predictions from multiple slices
- Interpolate between sparse slices

Usage:
    loader = MultiSliceLoader()

    # From folder of images
    volume, positions = loader.load_slice_series('path/to/slices/')

    # From NIfTI
    volume = loader.load_nifti_volume('path/to/brain.nii.gz')

    # Extract key slices
    slices, positions = loader.extract_key_slices(volume, n_slices=5)
"""

import os
import re
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Union
from PIL import Image
import warnings

try:
    import nibabel as nib
    NIBABEL_AVAILABLE = True
except ImportError:
    NIBABEL_AVAILABLE = False

try:
    from scipy import ndimage
    from scipy.interpolate import RegularGridInterpolator
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


class MultiSliceLoader:
    """
    Loader for multiple MRI slices supporting various input formats.

    Supports:
    - Folder of 2D images (JPG, PNG, TIFF)
    - DICOM series
    - 3D NIfTI volumes (.nii, .nii.gz)
    """

    SUPPORTED_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}

    def __init__(self, verbose: bool = True):
        """
        Initialize the multi-slice loader.

        Args:
            verbose: Print progress messages
        """
        self.verbose = verbose

    def load_slice_series(
        self,
        folder_path: Union[str, Path],
        sort_method: str = 'natural'
    ) -> Tuple[np.ndarray, List[float]]:
        """
        Load ordered 2D slices from a folder into a 3D volume.

        Args:
            folder_path: Path to folder containing slice images
            sort_method: How to sort slices ('natural', 'numeric', 'alphabetic')

        Returns:
            volume: 3D numpy array (H, W, D)
            z_positions: List of z-positions for each slice
        """
        folder_path = Path(folder_path)

        if not folder_path.exists():
            raise FileNotFoundError(f"Folder not found: {folder_path}")

        # Find all image files
        image_files = []
        for ext in self.SUPPORTED_IMAGE_EXTENSIONS:
            image_files.extend(folder_path.glob(f'*{ext}'))
            image_files.extend(folder_path.glob(f'*{ext.upper()}'))

        if not image_files:
            raise ValueError(f"No image files found in {folder_path}")

        # Sort files
        image_files = self._sort_files(image_files, sort_method)

        if self.verbose:
            print(f"[MultiSlice] Found {len(image_files)} slices in {folder_path}")

        # Load slices
        slices = []
        for img_path in image_files:
            img = Image.open(img_path).convert('L')  # Convert to grayscale
            slices.append(np.array(img, dtype=np.float32) / 255.0)

        # Stack into 3D volume (H, W, D)
        volume = np.stack(slices, axis=-1)

        # Generate z-positions (normalized 0-1)
        n_slices = len(slices)
        z_positions = [i / (n_slices - 1) if n_slices > 1 else 0.5 for i in range(n_slices)]

        if self.verbose:
            print(f"[MultiSlice] Loaded volume shape: {volume.shape}")

        return volume, z_positions

    def load_nifti_volume(
        self,
        nifti_path: Union[str, Path],
        normalize: bool = True,
        canonicalize: bool = True
    ) -> Tuple[np.ndarray, Dict]:
        """
        Load a full 3D NIfTI volume directly.

        Args:
            nifti_path: Path to NIfTI file (.nii or .nii.gz)
            normalize: Normalize intensities to [0, 1]
            canonicalize: Reorient to canonical RAS+ orientation (recommended)

        Returns:
            volume: 3D numpy array (in RAS+ orientation if canonicalize=True)
            metadata: Dictionary with affine, header info, spacing, orientation
        """
        if not NIBABEL_AVAILABLE:
            raise ImportError("nibabel is required for NIfTI loading. Install with: pip install nibabel")

        nifti_path = Path(nifti_path)

        if not nifti_path.exists():
            raise FileNotFoundError(f"NIfTI file not found: {nifti_path}")

        # Load NIfTI
        img = nib.load(str(nifti_path))
        volume = img.get_fdata().astype(np.float32)
        affine = img.affine.copy()

        # Canonicalize to RAS+ orientation if requested
        original_orientation = None
        if canonicalize:
            try:
                from spatial_metadata import reorient_to_ras, get_orientation_codes
                original_orientation = get_orientation_codes(affine)
                volume, affine = reorient_to_ras(volume, affine)
                new_orientation = get_orientation_codes(affine)
                if self.verbose and original_orientation != new_orientation:
                    print(f"[MultiSlice] Reoriented: {original_orientation} -> {new_orientation}")
            except ImportError:
                if self.verbose:
                    print("[MultiSlice] spatial_metadata not available, skipping canonicalization")

        # Get voxel spacing from affine
        spacing = tuple(float(np.linalg.norm(affine[:3, i])) for i in range(3))

        # Get orientation codes
        try:
            from nibabel.orientations import aff2axcodes
            orientation_codes = aff2axcodes(affine)
        except ImportError:
            orientation_codes = ('?', '?', '?')

        metadata = {
            'affine': affine,
            'spacing': spacing,
            'shape': volume.shape,
            'dtype': str(volume.dtype),
            'orientation': ''.join(orientation_codes),
            'original_orientation': ''.join(original_orientation) if original_orientation else None,
            'is_canonical': orientation_codes == ('R', 'A', 'S')
        }

        # Normalize if requested
        if normalize:
            mask = volume > 0
            if mask.sum() > 0:
                p1, p99 = np.percentile(volume[mask], [1, 99])
                volume = np.clip(volume, p1, p99)
                volume = (volume - p1) / (p99 - p1 + 1e-8)
            else:
                volume = volume / (volume.max() + 1e-8)

        if self.verbose:
            print(f"[MultiSlice] Loaded NIfTI volume: {volume.shape}, spacing: {spacing}, orientation: {''.join(orientation_codes)}")

        return volume, metadata

    def extract_key_slices(
        self,
        volume: np.ndarray,
        n_slices: int = 5,
        method: str = 'variance',
        axis: int = 2
    ) -> Tuple[List[np.ndarray], List[int]]:
        """
        Extract the most informative slices from a 3D volume.

        Args:
            volume: 3D numpy array (H, W, D)
            n_slices: Number of slices to extract
            method: Selection method ('variance', 'entropy', 'uniform', 'center_weighted')
            axis: Axis along which to extract slices (default: 2 for axial)

        Returns:
            slices: List of 2D slice arrays
            positions: List of slice indices in the original volume
        """
        # Move target axis to the end
        volume = np.moveaxis(volume, axis, -1)
        n_total = volume.shape[-1]

        if n_slices >= n_total:
            # Return all slices if requesting more than available
            slices = [volume[..., i] for i in range(n_total)]
            positions = list(range(n_total))
            return slices, positions

        if method == 'variance':
            # Select slices with highest variance (most information)
            scores = [volume[..., i].var() for i in range(n_total)]

        elif method == 'entropy':
            # Select slices with highest entropy
            scores = []
            for i in range(n_total):
                slice_data = volume[..., i]
                # Simple histogram-based entropy
                hist, _ = np.histogram(slice_data, bins=256, range=(0, 1))
                hist = hist / hist.sum()
                hist = hist[hist > 0]
                entropy = -np.sum(hist * np.log2(hist))
                scores.append(entropy)

        elif method == 'uniform':
            # Uniformly spaced slices
            indices = np.linspace(0, n_total - 1, n_slices, dtype=int)
            slices = [volume[..., i] for i in indices]
            return slices, list(indices)

        elif method == 'center_weighted':
            # Prefer central slices but also include edges
            center = n_total // 2
            distances = np.abs(np.arange(n_total) - center)
            # Gaussian weighting centered at middle
            scores = np.exp(-distances**2 / (2 * (n_total/4)**2))
            # Add variance component
            variance_scores = np.array([volume[..., i].var() for i in range(n_total)])
            variance_scores = variance_scores / variance_scores.max()
            scores = scores * 0.5 + variance_scores * 0.5
            scores = list(scores)

        else:
            raise ValueError(f"Unknown method: {method}")

        # Select top-n slices
        sorted_indices = np.argsort(scores)[::-1][:n_slices]
        sorted_indices = sorted(sorted_indices)  # Keep in spatial order

        slices = [volume[..., i] for i in sorted_indices]
        positions = list(sorted_indices)

        if self.verbose:
            print(f"[MultiSlice] Extracted {n_slices} key slices at positions: {positions}")

        return slices, positions

    def interpolate_volume(
        self,
        slices: List[np.ndarray],
        z_positions: List[float],
        target_depth: int = 64,
        method: str = 'linear'
    ) -> np.ndarray:
        """
        Interpolate sparse slices into a full 3D volume.

        Args:
            slices: List of 2D slice arrays
            z_positions: Normalized z-positions [0, 1] for each slice
            target_depth: Number of slices in output volume
            method: Interpolation method ('linear', 'nearest', 'cubic')

        Returns:
            volume: Interpolated 3D volume (H, W, target_depth)
        """
        if not SCIPY_AVAILABLE:
            raise ImportError("scipy is required for interpolation. Install with: pip install scipy")

        if len(slices) < 2:
            # Can't interpolate with single slice, just repeat
            return np.repeat(slices[0][..., np.newaxis], target_depth, axis=-1)

        # Stack slices
        h, w = slices[0].shape
        sparse_volume = np.stack(slices, axis=-1)

        # Create interpolator
        z_positions = np.array(z_positions)
        x = np.arange(h)
        y = np.arange(w)

        interpolator = RegularGridInterpolator(
            (x, y, z_positions),
            sparse_volume,
            method=method,
            bounds_error=False,
            fill_value=0
        )

        # Create target grid
        target_z = np.linspace(0, 1, target_depth)
        xx, yy, zz = np.meshgrid(x, y, target_z, indexing='ij')
        points = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=-1)

        # Interpolate
        volume = interpolator(points).reshape(h, w, target_depth)

        if self.verbose:
            print(f"[MultiSlice] Interpolated {len(slices)} slices to volume shape: {volume.shape}")

        return volume

    def _sort_files(self, files: List[Path], method: str) -> List[Path]:
        """Sort files according to specified method."""
        if method == 'natural':
            # Natural sorting (handles numbers in filenames correctly)
            def natural_key(path):
                return [int(c) if c.isdigit() else c.lower()
                        for c in re.split(r'(\d+)', path.stem)]
            return sorted(files, key=natural_key)
        elif method == 'numeric':
            # Extract numbers and sort by them
            def extract_number(path):
                numbers = re.findall(r'\d+', path.stem)
                return int(numbers[-1]) if numbers else 0
            return sorted(files, key=extract_number)
        else:  # alphabetic
            return sorted(files, key=lambda p: p.name.lower())


class MultiSliceFusion:
    """
    Fuse predictions from multiple slices for improved 3D reconstruction.
    """

    def __init__(self, device: str = 'cpu'):
        """
        Initialize fusion module.

        Args:
            device: 'cpu' or 'cuda'
        """
        self.device = device

    def fuse_depth_predictions(
        self,
        depth_maps: List[np.ndarray],
        z_positions: List[float],
        fusion_method: str = 'weighted_average'
    ) -> np.ndarray:
        """
        Fuse depth predictions from multiple slices.

        Args:
            depth_maps: List of 2D depth maps
            z_positions: Z-position of each slice
            fusion_method: 'weighted_average', 'max', 'median'

        Returns:
            fused_depth: Combined depth map
        """
        if len(depth_maps) == 1:
            return depth_maps[0]

        # Stack depth maps
        stacked = np.stack(depth_maps, axis=0)

        if fusion_method == 'weighted_average':
            # Weight by distance from center
            z_positions = np.array(z_positions)
            center = 0.5
            weights = 1.0 / (np.abs(z_positions - center) + 0.1)
            weights = weights / weights.sum()
            fused = np.average(stacked, axis=0, weights=weights)

        elif fusion_method == 'max':
            fused = np.max(stacked, axis=0)

        elif fusion_method == 'median':
            fused = np.median(stacked, axis=0)

        else:
            raise ValueError(f"Unknown fusion method: {fusion_method}")

        return fused

    def fuse_segmentation_predictions(
        self,
        masks: List[np.ndarray],
        z_positions: List[float],
        fusion_method: str = 'union'
    ) -> np.ndarray:
        """
        Fuse segmentation masks from multiple slices.

        Args:
            masks: List of 2D binary masks
            z_positions: Z-position of each slice
            fusion_method: 'union', 'intersection', 'majority_vote', 'weighted'

        Returns:
            fused_mask: Combined segmentation mask
        """
        if len(masks) == 1:
            return masks[0]

        # Stack masks
        stacked = np.stack(masks, axis=0)

        if fusion_method == 'union':
            fused = np.any(stacked > 0.5, axis=0).astype(np.float32)

        elif fusion_method == 'intersection':
            fused = np.all(stacked > 0.5, axis=0).astype(np.float32)

        elif fusion_method == 'majority_vote':
            fused = (np.mean(stacked > 0.5, axis=0) >= 0.5).astype(np.float32)

        elif fusion_method == 'weighted':
            # Weight by distance from center
            z_positions = np.array(z_positions)
            center = 0.5
            weights = 1.0 / (np.abs(z_positions - center) + 0.1)
            weights = weights / weights.sum()
            fused = np.average(stacked, axis=0, weights=weights)
            fused = (fused > 0.5).astype(np.float32)

        else:
            raise ValueError(f"Unknown fusion method: {fusion_method}")

        return fused

    def create_3d_mask_from_slices(
        self,
        masks: List[np.ndarray],
        z_positions: List[int],
        volume_shape: Tuple[int, int, int]
    ) -> np.ndarray:
        """
        Create a 3D mask by placing 2D masks at their z-positions and interpolating.

        Args:
            masks: List of 2D binary masks
            z_positions: Z-index of each mask
            volume_shape: Target volume shape (H, W, D)

        Returns:
            mask_3d: 3D binary mask
        """
        h, w, d = volume_shape
        mask_3d = np.zeros(volume_shape, dtype=np.float32)

        # Place known masks
        for mask, z in zip(masks, z_positions):
            if 0 <= z < d:
                # Resize mask if needed
                if mask.shape != (h, w):
                    mask = np.array(Image.fromarray((mask * 255).astype(np.uint8)).resize((w, h))) / 255.0
                mask_3d[:, :, z] = mask

        # Interpolate between known slices
        if SCIPY_AVAILABLE and len(z_positions) > 1:
            z_positions = sorted(z_positions)
            for i in range(len(z_positions) - 1):
                z_start = z_positions[i]
                z_end = z_positions[i + 1]

                for z in range(z_start + 1, z_end):
                    # Linear interpolation
                    alpha = (z - z_start) / (z_end - z_start)
                    mask_3d[:, :, z] = (1 - alpha) * mask_3d[:, :, z_start] + alpha * mask_3d[:, :, z_end]

        return (mask_3d > 0.5).astype(np.float32)


def load_dicom_series(
    folder_path: Union[str, Path],
    verbose: bool = True
) -> Tuple[np.ndarray, Dict]:
    """
    Load a DICOM series from a folder.

    Args:
        folder_path: Path to folder containing DICOM files
        verbose: Print progress messages

    Returns:
        volume: 3D numpy array
        metadata: Dictionary with DICOM metadata
    """
    try:
        import pydicom
    except ImportError:
        raise ImportError("pydicom is required for DICOM loading. Install with: pip install pydicom")

    folder_path = Path(folder_path)

    # Find all DICOM files
    dicom_files = []
    for f in folder_path.iterdir():
        if f.is_file():
            try:
                ds = pydicom.dcmread(str(f), stop_before_pixels=True)
                dicom_files.append(f)
            except pydicom.errors.InvalidDicomError:
                # Not a valid DICOM file, skip silently
                continue
            except Exception as e:
                # Other errors (permissions, etc.) - warn but continue
                if verbose:
                    print(f"[DICOM] Warning: Could not read {f.name}: {e}")
                continue

    if not dicom_files:
        raise ValueError(f"No DICOM files found in {folder_path}")

    # Load DICOM slices
    slices_data = []
    for dcm_path in dicom_files:
        ds = pydicom.dcmread(str(dcm_path))
        slices_data.append({
            'path': dcm_path,
            'data': ds.pixel_array.astype(np.float32),
            'ds': ds
        })

    # Sort slices using robust ImagePositionPatient method
    try:
        from spatial_metadata import sort_dicom_slices_by_position, check_slice_spacing_uniformity
        slices_data = sort_dicom_slices_by_position(slices_data, fallback_to_instance=True)

        # Check for non-uniform spacing
        computed_spacing, is_uniform, warning_msg = check_slice_spacing_uniformity(slices_data)
        if verbose and not is_uniform:
            print(f"[DICOM] Warning: {warning_msg}")
    except ImportError:
        # Fallback to simple sorting if spatial_metadata not available
        def get_sort_key(slice_info):
            ds = slice_info['ds']
            if hasattr(ds, 'InstanceNumber'):
                return int(ds.InstanceNumber)
            elif hasattr(ds, 'SliceLocation'):
                return float(ds.SliceLocation)
            return 0
        slices_data.sort(key=get_sort_key)
        if verbose:
            print("[DICOM] Using fallback sorting (InstanceNumber/SliceLocation)")

    # Stack into volume
    volume = np.stack([s['data'] for s in slices_data], axis=-1)

    # Extract metadata from first slice
    first_ds = slices_data[0]['ds']

    # Get pixel spacing
    pixel_spacing_raw = getattr(first_ds, 'PixelSpacing', [1.0, 1.0])
    pixel_spacing = (float(pixel_spacing_raw[0]), float(pixel_spacing_raw[1]))

    # Get slice spacing (prefer computed from positions, fallback to SliceThickness)
    try:
        slice_spacing = computed_spacing
    except NameError:
        slice_spacing = float(getattr(first_ds, 'SliceThickness', 1.0))

    spacing = (pixel_spacing[0], pixel_spacing[1], slice_spacing)

    # Compute proper affine from DICOM tags
    affine = None
    try:
        from spatial_metadata import compute_dicom_affine
        image_orientation = getattr(first_ds, 'ImageOrientationPatient', None)
        image_position = getattr(first_ds, 'ImagePositionPatient', None)

        if image_orientation is not None:
            image_orientation = tuple(float(x) for x in image_orientation)
        if image_position is not None:
            image_position = tuple(float(x) for x in image_position)

        affine = compute_dicom_affine(image_orientation, image_position, pixel_spacing, slice_spacing)
    except ImportError:
        # Fallback to diagonal affine
        affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])

    metadata = {
        'patient_id': getattr(first_ds, 'PatientID', 'Unknown'),
        'modality': getattr(first_ds, 'Modality', 'Unknown'),
        'spacing': spacing,
        'affine': affine,
        'shape': volume.shape,
        'n_slices': len(slices_data)
    }

    if verbose:
        print(f"[DICOM] Loaded {len(slices_data)} slices, volume shape: {volume.shape}, spacing: {spacing}")

    return volume, metadata


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Multi-Slice Loader Demo')
    parser.add_argument('input', type=str, help='Input folder or NIfTI file')
    parser.add_argument('--extract', type=int, default=5, help='Number of key slices to extract')
    parser.add_argument('--method', type=str, default='variance',
                        choices=['variance', 'entropy', 'uniform', 'center_weighted'],
                        help='Slice selection method')
    parser.add_argument('--output', type=str, default=None, help='Output NIfTI path')

    args = parser.parse_args()

    loader = MultiSliceLoader(verbose=True)

    input_path = Path(args.input)

    if input_path.is_dir():
        # Check for DICOM or images
        volume, metadata = loader.load_slice_series(input_path)
    elif input_path.suffix in ['.nii', '.gz']:
        volume, metadata = loader.load_nifti_volume(input_path)
    else:
        print(f"Unsupported input: {input_path}")
        exit(1)

    print(f"\nVolume shape: {volume.shape}")
    print(f"Metadata: {metadata}")

    # Extract key slices
    slices, positions = loader.extract_key_slices(volume, n_slices=args.extract, method=args.method)
    print(f"\nExtracted {len(slices)} slices at positions: {positions}")

    if args.output:
        # Save as NIfTI - preserve affine from metadata if available
        if NIBABEL_AVAILABLE:
            affine = metadata.get('affine', np.eye(4)) if isinstance(metadata, dict) else np.eye(4)
            if isinstance(affine, np.ndarray):
                img = nib.Nifti1Image(volume, affine)
            else:
                # metadata might just be z_positions list from load_slice_series
                img = nib.Nifti1Image(volume, np.eye(4))
                print("Note: No affine metadata available, using identity matrix")
            nib.save(img, args.output)
            print(f"\nSaved volume to {args.output}")

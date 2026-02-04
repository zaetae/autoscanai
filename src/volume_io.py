#!/usr/bin/env python3
"""
Volume I/O and Metadata Logging for Tumor Volumes
==================================================

Provides utilities for:
1. Logging volume metadata (shape, dtype, unique values, voxel spacing, affine)
2. Saving tumor volumes to .npy and NIfTI formats
3. Tracking tumor data source (single 2D CAM, per-slice stack, real segmentation)

Usage:
    from volume_io import VolumeLogger, TumorSource, save_tumor_volume

    # Log volume metadata
    logger = VolumeLogger()
    logger.log_volume(tumor_3d, spacing=(1.0, 1.0, 2.0), source=TumorSource.SINGLE_2D_CAM)

    # Save volume
    save_tumor_volume(tumor_3d, output_dir="./output", spacing=(1.0, 1.0, 2.0))

Author: AutoScanAI Team
Date: January 2025
"""

import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, Union, List
from dataclasses import dataclass, field
from enum import Enum
import json
import logging

# Try to import nibabel for NIfTI support
try:
    import nibabel as nib
    HAS_NIBABEL = True
except ImportError:
    HAS_NIBABEL = False
    nib = None


# =============================================================================
# TUMOR SOURCE ENUM
# =============================================================================

class TumorSource(Enum):
    """
    Enum for tracking how the tumor volume was created.

    This is important for understanding the reliability and nature of the 3D data:
    - SINGLE_2D_CAM: Extruded from single 2D GradCAM attention map (most common)
    - PER_SLICE_CAM_STACK: CAM computed per slice then stacked (more reliable)
    - REAL_SEGMENTATION: From actual 3D segmentation network (most reliable)
    - UNKNOWN: Source not specified
    """
    SINGLE_2D_CAM = "single_2d_cam_projection"
    PER_SLICE_CAM_STACK = "per_slice_cam_stack"
    REAL_SEGMENTATION = "real_3d_segmentation"
    ATLAS_BASED = "atlas_based_reconstruction"
    MANUAL = "manual_annotation"
    UNKNOWN = "unknown"

    def __str__(self):
        return self.value

    @property
    def description(self) -> str:
        """Human-readable description of the source."""
        descriptions = {
            TumorSource.SINGLE_2D_CAM: (
                "Tumor volume extruded from a single 2D GradCAM attention map. "
                "The 2D mask is projected to 3D using depth estimation and SDF extrusion. "
                "Shape is approximate - not true volumetric segmentation."
            ),
            TumorSource.PER_SLICE_CAM_STACK: (
                "Tumor volume created by computing GradCAM on each slice independently, "
                "then stacking the 2D masks. More reliable than single-slice projection."
            ),
            TumorSource.REAL_SEGMENTATION: (
                "Tumor volume from true 3D segmentation network (e.g., nnU-Net). "
                "Most reliable - represents actual voxel-level classification."
            ),
            TumorSource.ATLAS_BASED: (
                "Tumor volume mapped onto a brain atlas template. "
                "Uses anatomical priors for 3D reconstruction."
            ),
            TumorSource.MANUAL: (
                "Tumor volume from manual annotation by a clinician."
            ),
            TumorSource.UNKNOWN: (
                "Source of tumor volume not specified."
            ),
        }
        return descriptions.get(self, "Unknown source")

    @property
    def reliability(self) -> str:
        """Reliability level of this source type."""
        reliability = {
            TumorSource.SINGLE_2D_CAM: "LOW",
            TumorSource.PER_SLICE_CAM_STACK: "MEDIUM",
            TumorSource.REAL_SEGMENTATION: "HIGH",
            TumorSource.ATLAS_BASED: "MEDIUM",
            TumorSource.MANUAL: "HIGH",
            TumorSource.UNKNOWN: "UNKNOWN",
        }
        return reliability.get(self, "UNKNOWN")


# =============================================================================
# VOLUME METADATA
# =============================================================================

@dataclass
class VolumeMetadata:
    """Metadata for a 3D volume."""
    shape: Tuple[int, ...]
    dtype: str
    unique_values: List[Any]
    num_unique: int
    voxel_spacing: Tuple[float, ...]
    affine: Optional[np.ndarray]
    source: TumorSource
    min_value: float
    max_value: float
    mean_value: float
    std_value: float
    nonzero_count: int
    nonzero_fraction: float
    volume_mm3: Optional[float] = None  # Volume in cubic mm

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            'shape': list(self.shape),
            'dtype': self.dtype,
            'unique_values': [int(v) if isinstance(v, (np.integer, np.bool_)) else float(v)
                             for v in self.unique_values[:20]],  # Limit to 20 values
            'num_unique': self.num_unique,
            'voxel_spacing': list(self.voxel_spacing) if self.voxel_spacing else None,
            'affine': self.affine.tolist() if self.affine is not None else None,
            'source': str(self.source),
            'source_description': self.source.description,
            'source_reliability': self.source.reliability,
            'min_value': float(self.min_value),
            'max_value': float(self.max_value),
            'mean_value': float(self.mean_value),
            'std_value': float(self.std_value),
            'nonzero_count': int(self.nonzero_count),
            'nonzero_fraction': float(self.nonzero_fraction),
            'volume_mm3': float(self.volume_mm3) if self.volume_mm3 else None,
        }

    def __str__(self) -> str:
        return (
            f"VolumeMetadata(\n"
            f"  shape={self.shape}, dtype={self.dtype}\n"
            f"  unique_values={self.unique_values[:10]}{'...' if self.num_unique > 10 else ''}\n"
            f"  voxel_spacing={self.voxel_spacing}\n"
            f"  source={self.source} (reliability: {self.source.reliability})\n"
            f"  range=[{self.min_value:.4f}, {self.max_value:.4f}]\n"
            f"  nonzero={self.nonzero_count} ({self.nonzero_fraction:.2%})\n"
            f"  volume_mm3={self.volume_mm3:.2f} mm³\n"
            f")"
        )


# =============================================================================
# VOLUME LOGGER
# =============================================================================

class VolumeLogger:
    """
    Logger for tumor volume metadata.

    Prints comprehensive volume information and optionally logs to file.
    """

    def __init__(
        self,
        logger: Optional[logging.Logger] = None,
        print_output: bool = True,
    ):
        """
        Initialize volume logger.

        Args:
            logger: Optional Python logger instance
            print_output: Whether to print to stdout
        """
        self.logger = logger
        self.print_output = print_output

    def log_volume(
        self,
        volume: np.ndarray,
        spacing: Optional[Tuple[float, ...]] = None,
        affine: Optional[np.ndarray] = None,
        source: TumorSource = TumorSource.UNKNOWN,
        name: str = "tumor_volume",
    ) -> VolumeMetadata:
        """
        Log comprehensive volume metadata.

        Args:
            volume: 3D numpy array
            spacing: Voxel spacing (x, y, z) in mm
            affine: 4x4 affine transformation matrix
            source: How the tumor volume was created
            name: Name for logging output

        Returns:
            VolumeMetadata object
        """
        # Compute metadata
        unique_vals = np.unique(volume)
        nonzero_mask = volume != 0
        nonzero_count = np.sum(nonzero_mask)

        # Calculate volume in mm³
        if spacing is not None:
            voxel_volume_mm3 = np.prod(spacing)
            volume_mm3 = nonzero_count * voxel_volume_mm3
        else:
            volume_mm3 = None

        metadata = VolumeMetadata(
            shape=volume.shape,
            dtype=str(volume.dtype),
            unique_values=unique_vals.tolist(),
            num_unique=len(unique_vals),
            voxel_spacing=spacing,
            affine=affine,
            source=source,
            min_value=float(volume.min()),
            max_value=float(volume.max()),
            mean_value=float(volume.mean()),
            std_value=float(volume.std()),
            nonzero_count=int(nonzero_count),
            nonzero_fraction=float(nonzero_count / volume.size),
            volume_mm3=volume_mm3,
        )

        # Format output
        output = self._format_log(metadata, name)

        # Log/print
        if self.print_output:
            print(output)

        if self.logger:
            self.logger.info(output)

        return metadata

    def _format_log(self, metadata: VolumeMetadata, name: str) -> str:
        """Format metadata for logging."""
        lines = [
            "",
            "=" * 70,
            f"VOLUME METADATA: {name}",
            "=" * 70,
            f"Shape:           {metadata.shape}",
            f"Dtype:           {metadata.dtype}",
            f"Unique values:   {metadata.num_unique} values: {metadata.unique_values[:10]}{'...' if metadata.num_unique > 10 else ''}",
            f"Voxel spacing:   {metadata.voxel_spacing}",
            f"Value range:     [{metadata.min_value:.6f}, {metadata.max_value:.6f}]",
            f"Mean ± Std:      {metadata.mean_value:.6f} ± {metadata.std_value:.6f}",
            f"Nonzero voxels:  {metadata.nonzero_count:,} ({metadata.nonzero_fraction:.2%})",
            "",
            f"SOURCE: {metadata.source}",
            f"  Reliability: {metadata.source.reliability}",
            f"  Description: {metadata.source.description}",
        ]

        if metadata.volume_mm3 is not None:
            lines.insert(-3, f"Volume (mm³):    {metadata.volume_mm3:,.2f}")

        if metadata.affine is not None:
            lines.extend([
                "",
                "Affine matrix:",
                str(metadata.affine),
            ])

        lines.append("=" * 70)

        return "\n".join(lines)


# =============================================================================
# VOLUME SAVING
# =============================================================================

def save_tumor_volume(
    volume: np.ndarray,
    output_dir: Union[str, Path],
    prefix: str = "tumor",
    spacing: Optional[Tuple[float, ...]] = None,
    affine: Optional[np.ndarray] = None,
    source: TumorSource = TumorSource.UNKNOWN,
    save_npy: bool = True,
    save_nifti: bool = True,
    save_metadata: bool = True,
    log_output: bool = True,
) -> Dict[str, Path]:
    """
    Save tumor volume to .npy and NIfTI formats.

    Args:
        volume: 3D tumor volume (H, W, D) or (D, H, W)
        output_dir: Output directory
        prefix: Filename prefix
        spacing: Voxel spacing (x, y, z) in mm
        affine: 4x4 affine transformation matrix
        source: How the tumor volume was created
        save_npy: Whether to save .npy file
        save_nifti: Whether to save .nii.gz file
        save_metadata: Whether to save metadata JSON
        log_output: Whether to print volume metadata

    Returns:
        Dictionary of saved file paths
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_files = {}

    # Log metadata
    logger = VolumeLogger(print_output=log_output)
    metadata = logger.log_volume(volume, spacing, affine, source, prefix)

    # Save .npy
    if save_npy:
        npy_path = output_dir / f"{prefix}_volume.npy"
        np.save(npy_path, volume)
        saved_files['npy'] = npy_path
        if log_output:
            print(f"Saved: {npy_path}")

    # Save NIfTI
    if save_nifti:
        if not HAS_NIBABEL:
            print("Warning: nibabel not installed, skipping NIfTI save")
        else:
            nifti_path = output_dir / f"{prefix}_volume.nii.gz"

            # Create affine if not provided
            if affine is None:
                if spacing is not None:
                    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
                else:
                    affine = np.eye(4)

            # Create NIfTI image
            # NIfTI expects (X, Y, Z) order with affine handling orientation
            nifti_img = nib.Nifti1Image(volume.astype(np.float32), affine)

            # Set voxel dimensions in header
            if spacing is not None:
                nifti_img.header.set_zooms(spacing)

            # Save
            nib.save(nifti_img, nifti_path)
            saved_files['nifti'] = nifti_path
            if log_output:
                print(f"Saved: {nifti_path}")

    # Save metadata JSON
    if save_metadata:
        meta_path = output_dir / f"{prefix}_metadata.json"
        with open(meta_path, 'w') as f:
            json.dump(metadata.to_dict(), f, indent=2)
        saved_files['metadata'] = meta_path
        if log_output:
            print(f"Saved: {meta_path}")

    return saved_files


def load_tumor_volume(
    path: Union[str, Path],
) -> Tuple[np.ndarray, Optional[VolumeMetadata]]:
    """
    Load tumor volume from .npy or NIfTI file.

    Args:
        path: Path to volume file

    Returns:
        (volume array, metadata if available)
    """
    path = Path(path)

    if path.suffix == '.npy':
        volume = np.load(path)
        metadata = None

        # Try to load accompanying metadata
        meta_path = path.with_name(path.stem.replace('_volume', '_metadata') + '.json')
        if meta_path.exists():
            with open(meta_path) as f:
                meta_dict = json.load(f)
            # Reconstruct partial metadata
            metadata = VolumeMetadata(
                shape=tuple(meta_dict['shape']),
                dtype=meta_dict['dtype'],
                unique_values=meta_dict['unique_values'],
                num_unique=meta_dict['num_unique'],
                voxel_spacing=tuple(meta_dict['voxel_spacing']) if meta_dict['voxel_spacing'] else None,
                affine=np.array(meta_dict['affine']) if meta_dict['affine'] else None,
                source=TumorSource(meta_dict['source']),
                min_value=meta_dict['min_value'],
                max_value=meta_dict['max_value'],
                mean_value=meta_dict['mean_value'],
                std_value=meta_dict['std_value'],
                nonzero_count=meta_dict['nonzero_count'],
                nonzero_fraction=meta_dict['nonzero_fraction'],
                volume_mm3=meta_dict.get('volume_mm3'),
            )

        return volume, metadata

    elif path.suffix in ['.nii', '.gz']:
        if not HAS_NIBABEL:
            raise ImportError("nibabel required to load NIfTI files")

        nifti_img = nib.load(path)
        volume = np.asarray(nifti_img.dataobj)
        affine = nifti_img.affine
        spacing = tuple(nifti_img.header.get_zooms()[:3])

        # Create metadata
        unique_vals = np.unique(volume)
        nonzero_count = np.sum(volume != 0)
        voxel_volume = np.prod(spacing)

        metadata = VolumeMetadata(
            shape=volume.shape,
            dtype=str(volume.dtype),
            unique_values=unique_vals.tolist(),
            num_unique=len(unique_vals),
            voxel_spacing=spacing,
            affine=affine,
            source=TumorSource.UNKNOWN,
            min_value=float(volume.min()),
            max_value=float(volume.max()),
            mean_value=float(volume.mean()),
            std_value=float(volume.std()),
            nonzero_count=int(nonzero_count),
            nonzero_fraction=float(nonzero_count / volume.size),
            volume_mm3=float(nonzero_count * voxel_volume),
        )

        return volume, metadata

    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")


# =============================================================================
# INTEGRATION HELPERS
# =============================================================================

def create_default_affine(
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """
    Create a default RAS affine matrix.

    Args:
        spacing: Voxel spacing (x, y, z) in mm
        origin: Volume origin (x, y, z) in mm

    Returns:
        4x4 affine matrix
    """
    affine = np.eye(4)
    affine[0, 0] = spacing[0]
    affine[1, 1] = spacing[1]
    affine[2, 2] = spacing[2]
    affine[0, 3] = origin[0]
    affine[1, 3] = origin[1]
    affine[2, 3] = origin[2]
    return affine


def infer_tumor_source(
    has_multiple_slices_cam: bool = False,
    has_segmentation_network: bool = False,
    is_atlas_based: bool = False,
    is_manual: bool = False,
) -> TumorSource:
    """
    Infer tumor source from available information.

    Args:
        has_multiple_slices_cam: CAM computed per slice
        has_segmentation_network: Uses 3D segmentation network
        is_atlas_based: Uses atlas-based reconstruction
        is_manual: Manual annotation

    Returns:
        Inferred TumorSource
    """
    if is_manual:
        return TumorSource.MANUAL
    if has_segmentation_network:
        return TumorSource.REAL_SEGMENTATION
    if has_multiple_slices_cam:
        return TumorSource.PER_SLICE_CAM_STACK
    if is_atlas_based:
        return TumorSource.ATLAS_BASED
    return TumorSource.SINGLE_2D_CAM


# =============================================================================
# MODULE EXPORTS
# =============================================================================

__all__ = [
    'TumorSource',
    'VolumeMetadata',
    'VolumeLogger',
    'save_tumor_volume',
    'load_tumor_volume',
    'create_default_affine',
    'infer_tumor_source',
]


if __name__ == "__main__":
    # Demo
    print("Volume I/O Demo")
    print("=" * 50)

    # Create synthetic tumor volume
    np.random.seed(42)
    volume = np.zeros((64, 64, 32), dtype=np.float32)

    # Add tumor region
    z, y, x = np.ogrid[:64, :64, :32]
    tumor = ((x - 32) ** 2 + (y - 32) ** 2 + (z - 16) ** 2) < 200
    volume[tumor] = 1.0

    # Define spacing
    spacing = (1.0, 1.0, 2.0)  # 1mm x 1mm x 2mm voxels

    # Save
    from pathlib import Path
    output_dir = Path(__file__).parent.parent / "reports" / "volume_io_demo"

    saved = save_tumor_volume(
        volume,
        output_dir,
        prefix="demo_tumor",
        spacing=spacing,
        source=TumorSource.SINGLE_2D_CAM,
    )

    print(f"\nSaved files: {list(saved.keys())}")

    # Load and verify
    loaded_vol, loaded_meta = load_tumor_volume(saved['npy'])
    print(f"\nLoaded volume shape: {loaded_vol.shape}")
    print(f"Loaded metadata source: {loaded_meta.source}")

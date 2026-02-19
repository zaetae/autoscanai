#!/usr/bin/env python3
"""
Pipeline Input Mode Detection and Reliability Flags

This module provides utilities for detecting input types and tracking
reliability flags throughout the AutoScanAI processing pipeline.

Input Mode Rules:
-----------------
TWO_D (2D single slice):
    - PNG files (.png)
    - JPEG files (.jpg, .jpeg)
    - Single-frame TIFF (.tif, .tiff)
    - BMP files (.bmp)
    - WebP files (.webp)

THREE_D (3D volumetric data):
    - NIfTI files (.nii, .nii.gz)
    - DICOM series (directory containing .dcm files)
    - Single DICOM file (.dcm) - treated as potential series
    - NumPy arrays (.npy, .npz) with 3D shape

Reliability Implications:
-------------------------
- TWO_D inputs result in synthetic 3D extrusion (lower reliability)
- THREE_D inputs preserve true volumetric information (higher reliability)
- Spacing metadata availability affects measurement accuracy
- CAM quality and fragmentation affect segmentation confidence

Author: AutoScanAI Team
"""

from enum import Enum, auto
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
import os


# =============================================================================
# INPUT MODE ENUM
# =============================================================================

class InputMode(Enum):
    """
    Enumeration of supported input modes for the processing pipeline.

    TWO_D: Single 2D slice input (PNG, JPG, etc.)
           - Results in synthetic 3D extrusion
           - Spacing typically unknown
           - Lower 3D reliability

    THREE_D: Volumetric 3D input (NIfTI, DICOM series)
             - Preserves true 3D structure
             - Spacing typically available from metadata
             - Higher 3D reliability
    """
    TWO_D = auto()
    THREE_D = auto()

    def __str__(self) -> str:
        return "2D" if self == InputMode.TWO_D else "3D"

    @property
    def is_volumetric(self) -> bool:
        """Returns True if this mode represents volumetric data."""
        return self == InputMode.THREE_D

    @property
    def requires_extrusion(self) -> bool:
        """Returns True if 3D reconstruction requires synthetic extrusion."""
        return self == InputMode.TWO_D


# =============================================================================
# RELIABILITY FLAGS
# =============================================================================

@dataclass
class ReliabilityFlags:
    """
    Tracks reliability factors for the processing pipeline.

    These flags are used to compute the overall reliability badge
    displayed near the 3D visualization.

    Attributes:
        spacing_known: Whether voxel spacing metadata is available
        spacing_values: Tuple of (x, y, z) spacing in mm, or None
        cam_quality_score: CAM activation quality (0.0-1.0), None if not computed
        num_components: Number of connected components in segmentation
        tumor_brain_ratio: Ratio of tumor voxels to brain voxels
        is_2d_projection: Whether the 3D volume is extruded from 2D
        extrusion_severity: Severity of extrusion artifacts ("none", "mild", "severe")
        input_mode: The detected input mode
        warnings: List of warning messages
        errors: List of error messages
    """
    # Spacing
    spacing_known: bool = False
    spacing_values: Optional[Tuple[float, float, float]] = None

    # CAM Quality
    cam_quality_score: Optional[float] = None
    cam_max_activation: Optional[float] = None
    cam_coverage: Optional[float] = None

    # Fragmentation
    num_components: int = 0
    largest_component_ratio: Optional[float] = None

    # Tumor/Brain Ratio
    tumor_brain_ratio: Optional[float] = None
    tumor_voxels: int = 0
    brain_voxels: int = 0

    # Extrusion
    is_2d_projection: bool = False
    extrusion_severity: str = "none"  # "none", "mild", "severe"
    projection_extrusion_blocked: bool = False  # True if tumor mesh skipped due to 2D input

    # Input mode
    input_mode: Optional[InputMode] = None

    # Messages
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def add_warning(self, message: str) -> None:
        """Add a warning message."""
        if message not in self.warnings:
            self.warnings.append(message)

    def add_error(self, message: str) -> None:
        """Add an error message."""
        if message not in self.errors:
            self.errors.append(message)

    @property
    def has_warnings(self) -> bool:
        """Returns True if there are any warnings."""
        return len(self.warnings) > 0

    @property
    def has_errors(self) -> bool:
        """Returns True if there are any errors."""
        return len(self.errors) > 0

    def compute_overall_score(self) -> float:
        """
        Compute weighted reliability score (0.0-1.0).

        Weights:
            - spacing: 1.0
            - cam_quality: 1.5
            - fragmentation: 2.0
            - ratio_sanity: 1.5
            - extrusion: 2.5

        Returns:
            Float score between 0.0 (low reliability) and 1.0 (high reliability)
        """
        factors = []
        weights = []

        # Spacing factor
        weights.append(1.0)
        factors.append(1.0 if self.spacing_known else 0.0)

        # CAM quality factor
        weights.append(1.5)
        if self.cam_quality_score is not None:
            factors.append(self.cam_quality_score)
        elif self.cam_max_activation is not None:
            # Estimate from max activation
            if self.cam_max_activation >= 0.3:
                factors.append(1.0)
            elif self.cam_max_activation >= 0.15:
                factors.append(0.5)
            else:
                factors.append(0.0)
        else:
            factors.append(0.5)  # Unknown = warning

        # Fragmentation factor
        weights.append(2.0)
        if self.num_components == 0:
            factors.append(0.0)
        elif self.num_components >= 10:
            factors.append(0.0)
        elif self.num_components >= 5:
            factors.append(0.5)
        else:
            factors.append(1.0)

        # Ratio sanity factor
        weights.append(1.5)
        if self.tumor_brain_ratio is not None:
            if self.tumor_brain_ratio > 0.50:
                factors.append(0.0)
            elif self.tumor_brain_ratio > 0.30:
                factors.append(0.0)
            elif self.tumor_brain_ratio > 0.15:
                factors.append(0.5)
            else:
                factors.append(1.0)
        else:
            factors.append(0.5)  # Unknown = warning

        # Extrusion factor
        weights.append(2.5)
        if self.is_2d_projection or self.extrusion_severity == "severe":
            factors.append(0.0)
        elif self.extrusion_severity == "mild":
            factors.append(0.5)
        else:
            factors.append(1.0)

        # Compute weighted average
        total_weight = sum(weights)
        weighted_sum = sum(f * w for f, w in zip(factors, weights))

        return weighted_sum / total_weight if total_weight > 0 else 0.0

    def get_badge_color(self) -> str:
        """
        Get badge color based on reliability score.

        Returns:
            "green", "yellow", or "red"
        """
        score = self.compute_overall_score()

        # Check for hard failures
        if self.has_errors:
            return "red"
        if self.is_2d_projection:
            return "red"
        if self.num_components == 0:
            return "red"
        if self.num_components >= 10:
            return "red"
        if self.tumor_brain_ratio is not None and self.tumor_brain_ratio > 0.30:
            return "red"

        # Score-based
        if score < 0.5:
            return "red"
        elif score < 0.75:
            return "yellow"
        else:
            return "green"

    def get_badge_label(self) -> str:
        """Get human-readable badge label."""
        color = self.get_badge_color()
        labels = {
            "green": "Verified",
            "yellow": "Partially Verified",
            "red": "Unverified"
        }
        return labels.get(color, "Unknown")

    def get_verifications(self) -> list:
        """Return three positive verification indicators."""
        from reliability import VerificationIndicator

        # Anatomy verified: valid segmentation, reasonable ratio, not 2D
        anatomy_ok = (
            1 <= self.num_components < 10
            and (self.tumor_brain_ratio is None or self.tumor_brain_ratio < 0.30)
            and not self.is_2d_projection
        )
        # Consistent across slices: 3D input with known spacing
        consistent_ok = not self.is_2d_projection and self.spacing_known

        # Stable attention: good CAM quality
        cam_score = self.cam_quality_score or 0.0
        cam_max = self.cam_max_activation or 0.0
        attention_ok = cam_score >= 0.3 or cam_max >= 0.3

        return [
            VerificationIndicator(
                name="anatomy_verified", label="Anatomy verified",
                verified=anatomy_ok,
                detail="Segmentation checks pass" if anatomy_ok else "Anatomical issues"),
            VerificationIndicator(
                name="consistent_slices", label="Consistent across slices",
                verified=consistent_ok,
                detail="3D volume with known spacing" if consistent_ok else "2D or unknown spacing"),
            VerificationIndicator(
                name="stable_attention", label="Stable attention",
                verified=attention_ok,
                detail="Good CAM activation" if attention_ok else "Weak or missing CAM"),
        ]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "spacing_known": self.spacing_known,
            "spacing_values": self.spacing_values,
            "cam_quality_score": self.cam_quality_score,
            "cam_max_activation": self.cam_max_activation,
            "cam_coverage": self.cam_coverage,
            "num_components": self.num_components,
            "largest_component_ratio": self.largest_component_ratio,
            "tumor_brain_ratio": self.tumor_brain_ratio,
            "tumor_voxels": self.tumor_voxels,
            "brain_voxels": self.brain_voxels,
            "is_2d_projection": self.is_2d_projection,
            "extrusion_severity": self.extrusion_severity,
            "projection_extrusion_blocked": self.projection_extrusion_blocked,
            "input_mode": str(self.input_mode) if self.input_mode else None,
            "warnings": self.warnings,
            "errors": self.errors,
            "overall_score": self.compute_overall_score(),
            "badge_color": self.get_badge_color(),
            "badge_label": self.get_badge_label(),
            "verifications": [v.to_dict() for v in self.get_verifications()],
        }


# =============================================================================
# FILE EXTENSION MAPPINGS
# =============================================================================

# 2D image extensions (single slice)
TWO_D_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
    ".gif",  # Single frame only
}

# 3D volumetric extensions
THREE_D_EXTENSIONS = {
    ".nii",
    ".nii.gz",
    ".dcm",
    ".npy",
    ".npz",
    ".mha",
    ".mhd",
    ".nrrd",
}


# =============================================================================
# INPUT MODE DETECTION
# =============================================================================

def decide_input_mode(
    input_path: str | Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[InputMode, ReliabilityFlags]:
    """
    Determine the input mode based on file path and optional metadata.

    Rules:
    ------
    TWO_D (2D single slice):
        - PNG files (.png)
        - JPEG files (.jpg, .jpeg)
        - BMP files (.bmp)
        - Single-frame TIFF (.tif, .tiff)
        - WebP files (.webp)

    THREE_D (3D volumetric data):
        - NIfTI files (.nii, .nii.gz)
        - DICOM series (directory with .dcm files)
        - Single DICOM file (.dcm)
        - NumPy arrays (.npy, .npz) with 3D shape
        - MetaImage (.mha, .mhd)
        - NRRD (.nrrd)

    Args:
        input_path: Path to input file or directory
        metadata: Optional dict with additional metadata:
            - "force_mode": "2d" or "3d" to override detection
            - "spacing": (x, y, z) tuple for voxel spacing
            - "num_slices": int for explicit slice count
            - "is_series": bool for DICOM series

    Returns:
        Tuple of (InputMode, ReliabilityFlags)

    Examples:
        >>> mode, flags = decide_input_mode("scan.jpg")
        >>> print(mode)
        2D
        >>> print(flags.is_2d_projection)
        True

        >>> mode, flags = decide_input_mode("volume.nii.gz")
        >>> print(mode)
        3D
        >>> print(flags.is_2d_projection)
        False
    """
    input_path = Path(input_path)
    metadata = metadata or {}

    flags = ReliabilityFlags()

    # Check for forced mode override
    force_mode = metadata.get("force_mode", "").lower()
    if force_mode == "2d":
        flags.input_mode = InputMode.TWO_D
        flags.is_2d_projection = True
        flags.add_warning("Mode forced to 2D by metadata")
        return InputMode.TWO_D, flags
    elif force_mode == "3d":
        flags.input_mode = InputMode.THREE_D
        flags.is_2d_projection = False
        flags.add_warning("Mode forced to 3D by metadata")
        _extract_spacing(metadata, flags)
        return InputMode.THREE_D, flags

    # Check if path is a directory (potential DICOM series)
    if input_path.is_dir():
        return _detect_dicom_series(input_path, metadata, flags)

    # Get file extension (handle .nii.gz specially)
    suffix = input_path.suffix.lower()
    if suffix == ".gz" and input_path.stem.lower().endswith(".nii"):
        suffix = ".nii.gz"

    # Detect based on extension
    if suffix in TWO_D_EXTENSIONS:
        return _handle_2d_input(input_path, metadata, flags)
    elif suffix in THREE_D_EXTENSIONS:
        return _handle_3d_input(input_path, suffix, metadata, flags)
    else:
        # Unknown extension - try to infer from metadata or default to 2D
        flags.add_warning(f"Unknown file extension: {suffix}")
        if metadata.get("num_slices", 1) > 1:
            flags.input_mode = InputMode.THREE_D
            flags.is_2d_projection = False
            return InputMode.THREE_D, flags
        else:
            flags.input_mode = InputMode.TWO_D
            flags.is_2d_projection = True
            return InputMode.TWO_D, flags


def _handle_2d_input(
    input_path: Path,
    metadata: Dict[str, Any],
    flags: ReliabilityFlags,
) -> Tuple[InputMode, ReliabilityFlags]:
    """Handle 2D image input."""
    flags.input_mode = InputMode.TWO_D
    flags.is_2d_projection = True
    flags.extrusion_severity = "severe"  # 2D always requires extrusion
    flags.spacing_known = False

    # Check for pixel spacing in metadata (rare for 2D images)
    if "pixel_spacing" in metadata:
        flags.spacing_values = (
            metadata["pixel_spacing"][0],
            metadata["pixel_spacing"][1],
            1.0,  # Default z-spacing
        )
        flags.spacing_known = True

    return InputMode.TWO_D, flags


def _handle_3d_input(
    input_path: Path,
    suffix: str,
    metadata: Dict[str, Any],
    flags: ReliabilityFlags,
) -> Tuple[InputMode, ReliabilityFlags]:
    """Handle 3D volumetric input."""
    flags.input_mode = InputMode.THREE_D
    flags.is_2d_projection = False
    flags.extrusion_severity = "none"

    # Extract spacing from metadata
    _extract_spacing(metadata, flags)

    # For NIfTI, try to read header if spacing not in metadata
    if suffix in {".nii", ".nii.gz"} and not flags.spacing_known:
        try:
            import nibabel as nib
            img = nib.load(str(input_path))
            header = img.header
            zooms = header.get_zooms()
            if zooms and len(zooms) >= 3:
                flags.spacing_values = (float(zooms[0]), float(zooms[1]), float(zooms[2]))
                flags.spacing_known = True
        except Exception as e:
            flags.add_warning(f"Could not read NIfTI header: {e}")

    # For DICOM, spacing should come from metadata
    if suffix == ".dcm" and not flags.spacing_known:
        flags.add_warning("DICOM spacing not provided in metadata")

    return InputMode.THREE_D, flags


def _detect_dicom_series(
    dir_path: Path,
    metadata: Dict[str, Any],
    flags: ReliabilityFlags,
) -> Tuple[InputMode, ReliabilityFlags]:
    """Detect DICOM series in a directory."""
    # Look for .dcm files
    dcm_files = list(dir_path.glob("*.dcm")) + list(dir_path.glob("*.DCM"))

    if len(dcm_files) > 1:
        # Multiple DICOM files = 3D series
        flags.input_mode = InputMode.THREE_D
        flags.is_2d_projection = False
        flags.extrusion_severity = "none"
        _extract_spacing(metadata, flags)

        if not flags.spacing_known:
            flags.add_warning("DICOM series spacing not provided")

        return InputMode.THREE_D, flags
    elif len(dcm_files) == 1:
        # Single DICOM - could be 2D or multi-frame
        num_frames = metadata.get("num_frames", 1)
        if num_frames > 1:
            flags.input_mode = InputMode.THREE_D
            flags.is_2d_projection = False
            _extract_spacing(metadata, flags)
            return InputMode.THREE_D, flags
        else:
            flags.input_mode = InputMode.TWO_D
            flags.is_2d_projection = True
            flags.extrusion_severity = "severe"
            return InputMode.TWO_D, flags
    else:
        # No DICOM files found - check for other volumetric formats
        nifti_files = list(dir_path.glob("*.nii")) + list(dir_path.glob("*.nii.gz"))
        if nifti_files:
            return _handle_3d_input(nifti_files[0], ".nii.gz", metadata, flags)

        # Default to error
        flags.add_error(f"No supported files found in directory: {dir_path}")
        flags.input_mode = InputMode.TWO_D
        flags.is_2d_projection = True
        return InputMode.TWO_D, flags


def _extract_spacing(metadata: Dict[str, Any], flags: ReliabilityFlags) -> None:
    """Extract spacing information from metadata."""
    if "spacing" in metadata:
        spacing = metadata["spacing"]
        if isinstance(spacing, (list, tuple)) and len(spacing) >= 3:
            flags.spacing_values = (float(spacing[0]), float(spacing[1]), float(spacing[2]))
            flags.spacing_known = True
    elif "voxel_size" in metadata:
        voxel_size = metadata["voxel_size"]
        if isinstance(voxel_size, (list, tuple)) and len(voxel_size) >= 3:
            flags.spacing_values = (float(voxel_size[0]), float(voxel_size[1]), float(voxel_size[2]))
            flags.spacing_known = True


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_supported_extensions() -> Dict[str, List[str]]:
    """
    Get dictionary of supported file extensions by mode.

    Returns:
        Dict with "2d" and "3d" keys containing lists of extensions
    """
    return {
        "2d": sorted(TWO_D_EXTENSIONS),
        "3d": sorted(THREE_D_EXTENSIONS),
    }


def is_supported_format(path: str | Path) -> bool:
    """
    Check if a file format is supported.

    Args:
        path: Path to file

    Returns:
        True if format is supported
    """
    path = Path(path)

    if path.is_dir():
        return True  # Directories are checked for DICOM series

    suffix = path.suffix.lower()
    if suffix == ".gz" and path.stem.lower().endswith(".nii"):
        suffix = ".nii.gz"

    return suffix in TWO_D_EXTENSIONS or suffix in THREE_D_EXTENSIONS


def create_flags_from_status(status_3d: Dict[str, Any]) -> ReliabilityFlags:
    """
    Create ReliabilityFlags from a 3d_status dictionary.

    Args:
        status_3d: Dictionary from 3D reconstruction pipeline

    Returns:
        Populated ReliabilityFlags instance
    """
    flags = ReliabilityFlags()

    # Input mode
    input_type = status_3d.get("input_type_used", "2D_jpg")
    if input_type in ("nifti_volume", "dicom_series"):
        flags.input_mode = InputMode.THREE_D
        flags.is_2d_projection = False
    else:
        flags.input_mode = InputMode.TWO_D
        flags.is_2d_projection = True

    # Spacing
    flags.spacing_known = status_3d.get("patient_volume_used", False)

    # Extrusion
    if flags.is_2d_projection:
        flags.extrusion_severity = "severe"
    else:
        flags.extrusion_severity = "none"

    # Mask postprocess info for fragmentation
    mask_info = status_3d.get("mask_postprocess", {})
    flags.num_components = mask_info.get("components_found", 1)

    # Warnings from status
    for warning in status_3d.get("warnings", []):
        flags.add_warning(warning)

    return flags


# =============================================================================
# MODULE ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    # Simple CLI for testing
    import sys

    if len(sys.argv) < 2:
        print("Usage: python pipeline_modes.py <input_path>")
        print("\nSupported extensions:")
        for mode, exts in get_supported_extensions().items():
            print(f"  {mode.upper()}: {', '.join(exts)}")
        sys.exit(1)

    input_path = sys.argv[1]
    mode, flags = decide_input_mode(input_path)

    print(f"\nInput: {input_path}")
    print(f"Mode: {mode}")
    print(f"Reliability Score: {flags.compute_overall_score():.2%}")
    print(f"Badge: {flags.get_badge_color()} ({flags.get_badge_label()})")
    print(f"\nFlags:")
    for key, value in flags.to_dict().items():
        if value is not None and value != [] and value != "":
            print(f"  {key}: {value}")

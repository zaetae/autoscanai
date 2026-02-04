#!/usr/bin/env python3
"""
Volume Slice Validator Module
==============================

Renders z-slices of tumor volumes and detects extrusion artifacts
by analyzing slice-to-slice similarity.

If slices are identical or near-identical, flags as "extrusion artifact"
and recommends disabling 3D tumor mesh generation.

Author: AutoScanAI Team
Date: January 2025
"""

import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Union
from enum import Enum
import json

try:
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    from skimage.metrics import structural_similarity as ssim
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False


# =============================================================================
# CONSTANTS
# =============================================================================

DEFAULT_NUM_SLICES = 10
SIMILARITY_THRESHOLD_HIGH = 0.95  # Nearly identical
SIMILARITY_THRESHOLD_MEDIUM = 0.85  # Very similar
MIN_UNIQUE_SLICES_RATIO = 0.3  # At least 30% of slices should be unique

# Display settings for 2D projected volumes
DEFAULT_DIAGNOSTIC_OPACITY = 0.6
REDUCED_OPACITY_2D_PROJECTION = 0.25  # Significantly reduced for non-diagnostic


class ArtifactSeverity(Enum):
    """Severity levels for extrusion artifacts."""
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def should_disable_mesh(self) -> bool:
        """Whether mesh generation should be disabled."""
        return self in [ArtifactSeverity.HIGH, ArtifactSeverity.CRITICAL]

    @property
    def description(self) -> str:
        """Human-readable description."""
        descriptions = {
            ArtifactSeverity.NONE: "No extrusion artifacts detected",
            ArtifactSeverity.LOW: "Minor slice similarity, likely acceptable",
            ArtifactSeverity.MEDIUM: "Moderate slice similarity, review recommended",
            ArtifactSeverity.HIGH: "High slice similarity - extrusion artifact detected",
            ArtifactSeverity.CRITICAL: "Critical: Nearly all slices identical - pure extrusion",
        }
        return descriptions.get(self, "Unknown")


@dataclass
class SliceInfo:
    """Information about a single z-slice."""
    index: int
    z_position: int
    min_value: float
    max_value: float
    mean_value: float
    nonzero_count: int
    nonzero_fraction: float

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "z_position": self.z_position,
            "min_value": float(self.min_value),
            "max_value": float(self.max_value),
            "mean_value": float(self.mean_value),
            "nonzero_count": int(self.nonzero_count),
            "nonzero_fraction": float(self.nonzero_fraction),
        }


@dataclass
class SliceSimilarity:
    """Similarity between two adjacent slices."""
    slice_a_idx: int
    slice_b_idx: int
    correlation: float
    ssim_score: Optional[float] = None
    is_identical: bool = False
    is_near_identical: bool = False

    def to_dict(self) -> dict:
        return {
            "slice_a_idx": self.slice_a_idx,
            "slice_b_idx": self.slice_b_idx,
            "correlation": float(self.correlation),
            "ssim_score": float(self.ssim_score) if self.ssim_score is not None else None,
            "is_identical": self.is_identical,
            "is_near_identical": self.is_near_identical,
        }


@dataclass
class TumorDisplayConfig:
    """
    Configuration for how tumor data should be displayed.

    When a tumor volume is detected as a 2D projection (not real 3D data),
    the display is adjusted to clearly indicate non-diagnostic status.
    """
    # Classification
    is_2d_projection: bool = False
    is_diagnostic: bool = True

    # Labels
    label: str = "3D Tumor Volume"
    sublabel: Optional[str] = None

    # Display settings
    opacity: float = DEFAULT_DIAGNOSTIC_OPACITY
    show_z_extent: bool = True
    show_volume_mm3: bool = True
    show_mesh: bool = True

    # Warnings
    reliability_warning: Optional[str] = None
    warning_level: str = "none"  # "none", "info", "warning", "critical"

    def to_dict(self) -> dict:
        return {
            "is_2d_projection": self.is_2d_projection,
            "is_diagnostic": self.is_diagnostic,
            "label": self.label,
            "sublabel": self.sublabel,
            "opacity": self.opacity,
            "show_z_extent": self.show_z_extent,
            "show_volume_mm3": self.show_volume_mm3,
            "show_mesh": self.show_mesh,
            "reliability_warning": self.reliability_warning,
            "warning_level": self.warning_level,
        }

    @classmethod
    def for_2d_projection(cls) -> "TumorDisplayConfig":
        """Create config for 2D projected (non-diagnostic) tumor."""
        return cls(
            is_2d_projection=True,
            is_diagnostic=False,
            label="2D Projected Overlay",
            sublabel="(non-diagnostic)",
            opacity=REDUCED_OPACITY_2D_PROJECTION,
            show_z_extent=False,
            show_volume_mm3=False,
            show_mesh=False,
            reliability_warning=(
                "This tumor visualization is derived from a single 2D attention map "
                "projected into 3D space. It does NOT represent true volumetric data. "
                "Z-extent and volume measurements are hidden as they are not meaningful. "
                "Do not use for clinical decision-making."
            ),
            warning_level="critical",
        )

    @classmethod
    def for_diagnostic_3d(cls) -> "TumorDisplayConfig":
        """Create config for real 3D diagnostic tumor."""
        return cls(
            is_2d_projection=False,
            is_diagnostic=True,
            label="3D Tumor Volume",
            sublabel=None,
            opacity=DEFAULT_DIAGNOSTIC_OPACITY,
            show_z_extent=True,
            show_volume_mm3=True,
            show_mesh=True,
            reliability_warning=None,
            warning_level="none",
        )

    def get_display_label(self) -> str:
        """Get full display label with sublabel if present."""
        if self.sublabel:
            return f"{self.label} {self.sublabel}"
        return self.label

    def format_volume_info(
        self,
        volume_mm3: Optional[float] = None,
        z_extent_mm: Optional[float] = None,
    ) -> dict:
        """
        Format volume information respecting display settings.

        Args:
            volume_mm3: Volume in cubic millimeters
            z_extent_mm: Z-axis extent in millimeters

        Returns:
            Dict with formatted values or hidden placeholders
        """
        result = {}

        if self.show_volume_mm3 and volume_mm3 is not None:
            result["volume_mm3"] = f"{volume_mm3:.1f} mm³"
            result["volume_mm3_value"] = volume_mm3
        else:
            result["volume_mm3"] = "[hidden - non-diagnostic]"
            result["volume_mm3_value"] = None

        if self.show_z_extent and z_extent_mm is not None:
            result["z_extent_mm"] = f"{z_extent_mm:.1f} mm"
            result["z_extent_mm_value"] = z_extent_mm
        else:
            result["z_extent_mm"] = "[hidden - non-diagnostic]"
            result["z_extent_mm_value"] = None

        return result


@dataclass
class ValidationResult:
    """Result of volume slice validation."""
    volume_shape: Tuple[int, int, int]
    num_slices_extracted: int
    slice_indices: List[int]
    slice_infos: List[SliceInfo]
    similarities: List[SliceSimilarity]

    # Artifact detection results
    num_identical_pairs: int
    num_near_identical_pairs: int
    mean_similarity: float
    max_similarity: float
    artifact_severity: ArtifactSeverity
    should_disable_mesh: bool

    # Display configuration
    display_config: Optional[TumorDisplayConfig] = None

    # Output paths
    visualization_path: Optional[Path] = None
    metadata_path: Optional[Path] = None

    def to_dict(self) -> dict:
        return {
            "volume_shape": list(self.volume_shape),
            "num_slices_extracted": self.num_slices_extracted,
            "slice_indices": self.slice_indices,
            "slice_infos": [s.to_dict() for s in self.slice_infos],
            "similarities": [s.to_dict() for s in self.similarities],
            "num_identical_pairs": self.num_identical_pairs,
            "num_near_identical_pairs": self.num_near_identical_pairs,
            "mean_similarity": float(self.mean_similarity),
            "max_similarity": float(self.max_similarity),
            "artifact_severity": self.artifact_severity.value,
            "artifact_description": self.artifact_severity.description,
            "should_disable_mesh": self.should_disable_mesh,
            "display_config": self.display_config.to_dict() if self.display_config else None,
            "visualization_path": str(self.visualization_path) if self.visualization_path else None,
            "metadata_path": str(self.metadata_path) if self.metadata_path else None,
        }


# =============================================================================
# VOLUME SLICE VALIDATOR
# =============================================================================

class VolumeSliceValidator:
    """
    Validates tumor volumes by analyzing z-slices for extrusion artifacts.

    Extrusion artifacts occur when a 2D CAM is projected into 3D without
    real volumetric information, resulting in identical or near-identical
    slices along the z-axis.
    """

    def __init__(
        self,
        num_slices: int = DEFAULT_NUM_SLICES,
        similarity_threshold: float = SIMILARITY_THRESHOLD_HIGH,
        use_ssim: bool = True,
        print_output: bool = True,
    ):
        """
        Initialize validator.

        Args:
            num_slices: Number of evenly spaced slices to extract
            similarity_threshold: Threshold above which slices are considered near-identical
            use_ssim: Whether to use SSIM in addition to correlation
            print_output: Whether to print validation results
        """
        self.num_slices = num_slices
        self.similarity_threshold = similarity_threshold
        self.use_ssim = use_ssim and HAS_SKIMAGE
        self.print_output = print_output

    def extract_slices(
        self,
        volume: np.ndarray,
        num_slices: Optional[int] = None
    ) -> Tuple[List[np.ndarray], List[int]]:
        """
        Extract evenly spaced z-slices from volume.

        Args:
            volume: 3D numpy array (D, H, W) or (H, W, D)
            num_slices: Number of slices to extract (default: self.num_slices)

        Returns:
            Tuple of (list of 2D slice arrays, list of z-indices)
        """
        if volume.ndim != 3:
            raise ValueError(f"Volume must be 3D, got shape {volume.shape}")

        num_slices = num_slices or self.num_slices

        # Assume z-axis is the smallest dimension (common for medical volumes)
        # or the last dimension if dimensions are similar
        z_axis = np.argmin(volume.shape)
        z_depth = volume.shape[z_axis]

        # Calculate evenly spaced indices
        if num_slices >= z_depth:
            indices = list(range(z_depth))
        else:
            # Linspace with integer indices
            indices = np.linspace(0, z_depth - 1, num_slices, dtype=int).tolist()
            # Remove duplicates while preserving order
            indices = list(dict.fromkeys(indices))

        # Extract slices along z-axis
        slices = []
        for idx in indices:
            if z_axis == 0:
                slices.append(volume[idx, :, :])
            elif z_axis == 1:
                slices.append(volume[:, idx, :])
            else:  # z_axis == 2
                slices.append(volume[:, :, idx])

        return slices, indices

    def compute_slice_info(
        self,
        slice_2d: np.ndarray,
        index: int,
        z_position: int
    ) -> SliceInfo:
        """Compute statistics for a single slice."""
        total_pixels = slice_2d.size
        nonzero_count = np.count_nonzero(slice_2d)

        return SliceInfo(
            index=index,
            z_position=z_position,
            min_value=float(slice_2d.min()),
            max_value=float(slice_2d.max()),
            mean_value=float(slice_2d.mean()),
            nonzero_count=nonzero_count,
            nonzero_fraction=nonzero_count / total_pixels if total_pixels > 0 else 0,
        )

    def compute_similarity(
        self,
        slice_a: np.ndarray,
        slice_b: np.ndarray,
        idx_a: int,
        idx_b: int,
    ) -> SliceSimilarity:
        """
        Compute similarity between two slices.

        Uses normalized correlation and optionally SSIM.
        """
        # Flatten for correlation
        a_flat = slice_a.flatten().astype(np.float64)
        b_flat = slice_b.flatten().astype(np.float64)

        # Check for identical slices
        if np.allclose(slice_a, slice_b, rtol=1e-7, atol=1e-10):
            return SliceSimilarity(
                slice_a_idx=idx_a,
                slice_b_idx=idx_b,
                correlation=1.0,
                ssim_score=1.0 if self.use_ssim else None,
                is_identical=True,
                is_near_identical=True,
            )

        # Pearson correlation
        a_centered = a_flat - a_flat.mean()
        b_centered = b_flat - b_flat.mean()

        a_norm = np.linalg.norm(a_centered)
        b_norm = np.linalg.norm(b_centered)

        if a_norm < 1e-10 or b_norm < 1e-10:
            # One or both slices are constant
            correlation = 1.0 if np.allclose(a_flat, b_flat) else 0.0
        else:
            correlation = float(np.dot(a_centered, b_centered) / (a_norm * b_norm))

        # SSIM if available
        ssim_score = None
        if self.use_ssim:
            try:
                # Normalize to 0-1 for SSIM
                a_norm_img = (slice_a - slice_a.min()) / (slice_a.max() - slice_a.min() + 1e-10)
                b_norm_img = (slice_b - slice_b.min()) / (slice_b.max() - slice_b.min() + 1e-10)
                ssim_score = float(ssim(a_norm_img, b_norm_img, data_range=1.0))
            except Exception:
                ssim_score = None

        # Determine if near-identical
        effective_similarity = max(correlation, ssim_score or 0)
        is_near_identical = effective_similarity >= self.similarity_threshold

        return SliceSimilarity(
            slice_a_idx=idx_a,
            slice_b_idx=idx_b,
            correlation=correlation,
            ssim_score=ssim_score,
            is_identical=False,
            is_near_identical=is_near_identical,
        )

    def determine_artifact_severity(
        self,
        similarities: List[SliceSimilarity],
        num_slices: int,
    ) -> ArtifactSeverity:
        """
        Determine artifact severity based on slice similarities.

        Args:
            similarities: List of pairwise similarities
            num_slices: Total number of slices analyzed

        Returns:
            ArtifactSeverity enum value
        """
        if not similarities:
            return ArtifactSeverity.NONE

        num_pairs = len(similarities)
        num_identical = sum(1 for s in similarities if s.is_identical)
        num_near_identical = sum(1 for s in similarities if s.is_near_identical)

        identical_ratio = num_identical / num_pairs
        near_identical_ratio = num_near_identical / num_pairs

        # Critical: Almost all slices identical
        if identical_ratio >= 0.8:
            return ArtifactSeverity.CRITICAL

        # High: Most slices near-identical
        if near_identical_ratio >= 0.7:
            return ArtifactSeverity.HIGH

        # Medium: Many similar slices
        if near_identical_ratio >= 0.4:
            return ArtifactSeverity.MEDIUM

        # Low: Some similar slices
        if near_identical_ratio >= 0.2:
            return ArtifactSeverity.LOW

        return ArtifactSeverity.NONE

    def validate(
        self,
        volume: np.ndarray,
        output_dir: Optional[Path] = None,
        prefix: str = "volume",
        save_visualization: bool = True,
    ) -> ValidationResult:
        """
        Validate volume for extrusion artifacts.

        Args:
            volume: 3D numpy array
            output_dir: Directory to save visualization and metadata
            prefix: Prefix for output files
            save_visualization: Whether to save slice visualization

        Returns:
            ValidationResult with artifact analysis
        """
        # Extract slices
        slices, indices = self.extract_slices(volume)
        num_slices = len(slices)

        # Compute slice info
        slice_infos = [
            self.compute_slice_info(s, i, indices[i])
            for i, s in enumerate(slices)
        ]

        # Compute pairwise similarities
        similarities = []
        for i in range(len(slices) - 1):
            sim = self.compute_similarity(slices[i], slices[i + 1], i, i + 1)
            similarities.append(sim)

        # Aggregate statistics
        num_identical = sum(1 for s in similarities if s.is_identical)
        num_near_identical = sum(1 for s in similarities if s.is_near_identical)

        if similarities:
            correlations = [s.correlation for s in similarities]
            mean_similarity = float(np.mean(correlations))
            max_similarity = float(np.max(correlations))
        else:
            mean_similarity = 0.0
            max_similarity = 0.0

        # Determine severity
        severity = self.determine_artifact_severity(similarities, num_slices)

        # Determine display configuration based on artifact severity
        if severity.should_disable_mesh:
            display_config = TumorDisplayConfig.for_2d_projection()
        else:
            display_config = TumorDisplayConfig.for_diagnostic_3d()

        # Create result
        result = ValidationResult(
            volume_shape=volume.shape,
            num_slices_extracted=num_slices,
            slice_indices=indices,
            slice_infos=slice_infos,
            similarities=similarities,
            num_identical_pairs=num_identical,
            num_near_identical_pairs=num_near_identical,
            mean_similarity=mean_similarity,
            max_similarity=max_similarity,
            artifact_severity=severity,
            should_disable_mesh=severity.should_disable_mesh,
            display_config=display_config,
        )

        # Print output
        if self.print_output:
            self._print_validation_result(result)

        # Save outputs
        if output_dir is not None:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            if save_visualization and HAS_MATPLOTLIB:
                viz_path = output_dir / f"{prefix}_z_slices.png"
                self.render_slices(slices, indices, result, viz_path)
                result.visualization_path = viz_path

            # Save metadata
            metadata_path = output_dir / f"{prefix}_slice_validation.json"
            with open(metadata_path, 'w') as f:
                json.dump(result.to_dict(), f, indent=2)
            result.metadata_path = metadata_path

        return result

    def render_slices(
        self,
        slices: List[np.ndarray],
        indices: List[int],
        result: ValidationResult,
        output_path: Path,
    ) -> np.ndarray:
        """
        Render z-slices in a grid visualization.

        Args:
            slices: List of 2D slice arrays
            indices: Z-indices of slices
            result: Validation result for annotations
            output_path: Path to save visualization

        Returns:
            RGB image array
        """
        if not HAS_MATPLOTLIB:
            raise ImportError("matplotlib required for visualization")

        num_slices = len(slices)
        ncols = min(5, num_slices)
        nrows = (num_slices + ncols - 1) // ncols

        fig = plt.figure(figsize=(3 * ncols, 3 * nrows + 1))

        # Create gridspec for slices and info bar
        gs = gridspec.GridSpec(nrows + 1, ncols, height_ratios=[1] * nrows + [0.3])

        # Determine global vmin/vmax for consistent coloring
        all_values = np.concatenate([s.flatten() for s in slices])
        vmin, vmax = all_values.min(), all_values.max()
        if vmax == vmin:
            vmax = vmin + 1

        # Plot each slice
        for i, (slice_2d, z_idx) in enumerate(zip(slices, indices)):
            row = i // ncols
            col = i % ncols

            ax = fig.add_subplot(gs[row, col])
            im = ax.imshow(slice_2d, cmap='gray', vmin=vmin, vmax=vmax)
            ax.set_title(f'z={z_idx}', fontsize=10)
            ax.axis('off')

            # Highlight if near-identical to previous
            if i > 0 and result.similarities[i-1].is_near_identical:
                for spine in ax.spines.values():
                    spine.set_edgecolor('red')
                    spine.set_linewidth(3)
                    spine.set_visible(True)

        # Info bar at bottom
        ax_info = fig.add_subplot(gs[-1, :])
        ax_info.axis('off')

        # Create info text
        severity_color = {
            ArtifactSeverity.NONE: 'green',
            ArtifactSeverity.LOW: 'yellowgreen',
            ArtifactSeverity.MEDIUM: 'orange',
            ArtifactSeverity.HIGH: 'red',
            ArtifactSeverity.CRITICAL: 'darkred',
        }

        info_text = (
            f"Volume: {result.volume_shape}  |  "
            f"Identical pairs: {result.num_identical_pairs}/{len(result.similarities)}  |  "
            f"Near-identical: {result.num_near_identical_pairs}/{len(result.similarities)}  |  "
            f"Mean corr: {result.mean_similarity:.3f}  |  "
            f"Severity: {result.artifact_severity.value.upper()}"
        )

        if result.should_disable_mesh:
            info_text += "  |  ⚠️ MESH DISABLED"

        ax_info.text(
            0.5, 0.5, info_text,
            transform=ax_info.transAxes,
            ha='center', va='center',
            fontsize=10,
            bbox=dict(
                boxstyle='round',
                facecolor=severity_color.get(result.artifact_severity, 'gray'),
                alpha=0.3
            )
        )

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')

        # Convert to array
        fig.canvas.draw()
        img_array = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        plt.close(fig)

        return img_array

    def _print_validation_result(self, result: ValidationResult):
        """Print validation result to console."""
        print("\n" + "=" * 60)
        print("VOLUME SLICE VALIDATION")
        print("=" * 60)
        print(f"  Volume shape: {result.volume_shape}")
        print(f"  Slices analyzed: {result.num_slices_extracted}")
        print(f"  Z-indices: {result.slice_indices}")
        print()
        print("SIMILARITY ANALYSIS:")
        print(f"  Identical pairs: {result.num_identical_pairs}/{len(result.similarities)}")
        print(f"  Near-identical pairs: {result.num_near_identical_pairs}/{len(result.similarities)}")
        print(f"  Mean correlation: {result.mean_similarity:.4f}")
        print(f"  Max correlation: {result.max_similarity:.4f}")
        print()
        print("ARTIFACT DETECTION:")
        print(f"  Severity: {result.artifact_severity.value.upper()}")
        print(f"  Description: {result.artifact_severity.description}")
        print(f"  Should disable mesh: {result.should_disable_mesh}")

        if result.should_disable_mesh and result.display_config:
            dc = result.display_config
            print()
            print("=" * 60)
            print("⚠️  HARD GATE ACTIVATED: 2D PROJECTION DETECTED")
            print("=" * 60)
            print(f"  Label: {dc.get_display_label()}")
            print(f"  Diagnostic: {dc.is_diagnostic}")
            print(f"  Opacity: {dc.opacity:.2f} (reduced from {DEFAULT_DIAGNOSTIC_OPACITY:.2f})")
            print()
            print("  HIDDEN METRICS (non-meaningful for 2D projection):")
            print(f"    - Z-extent: {dc.show_z_extent}")
            print(f"    - Volume mm³: {dc.show_volume_mm3}")
            print(f"    - 3D Mesh: {dc.show_mesh}")
            print()
            print("  RELIABILITY WARNING:")
            if dc.reliability_warning:
                # Word wrap the warning
                import textwrap
                wrapped = textwrap.fill(dc.reliability_warning, width=56)
                for line in wrapped.split('\n'):
                    print(f"    {line}")

        print("=" * 60 + "\n")


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def validate_volume_slices(
    volume: np.ndarray,
    output_dir: Optional[Path] = None,
    num_slices: int = DEFAULT_NUM_SLICES,
    similarity_threshold: float = SIMILARITY_THRESHOLD_HIGH,
    prefix: str = "volume",
    print_output: bool = True,
) -> ValidationResult:
    """
    Validate tumor volume for extrusion artifacts.

    Convenience function that creates a VolumeSliceValidator and runs validation.

    Args:
        volume: 3D numpy array
        output_dir: Directory to save outputs
        num_slices: Number of slices to analyze
        similarity_threshold: Threshold for near-identical detection
        prefix: Prefix for output files
        print_output: Whether to print results

    Returns:
        ValidationResult with artifact analysis
    """
    validator = VolumeSliceValidator(
        num_slices=num_slices,
        similarity_threshold=similarity_threshold,
        print_output=print_output,
    )
    return validator.validate(volume, output_dir, prefix)


def check_extrusion_artifact(
    volume: np.ndarray,
    threshold: float = SIMILARITY_THRESHOLD_HIGH,
) -> Tuple[bool, ArtifactSeverity]:
    """
    Quick check for extrusion artifacts.

    Args:
        volume: 3D numpy array
        threshold: Similarity threshold

    Returns:
        Tuple of (should_disable_mesh, artifact_severity)
    """
    validator = VolumeSliceValidator(
        num_slices=10,
        similarity_threshold=threshold,
        print_output=False,
    )
    result = validator.validate(volume)
    return result.should_disable_mesh, result.artifact_severity


def get_tumor_display_config(
    volume: np.ndarray,
    threshold: float = SIMILARITY_THRESHOLD_HIGH,
    print_output: bool = False,
) -> TumorDisplayConfig:
    """
    Get display configuration for a tumor volume.

    This is the main entry point for the hard gate system.
    If the volume is detected as a 2D projection, returns config with:
    - Label: "2D Projected Overlay (non-diagnostic)"
    - Hidden: z-extent, volume_mm3
    - Reduced opacity: 0.25 (vs 0.6 default)
    - Reliability warning text
    - Mesh disabled

    Args:
        volume: 3D numpy array
        threshold: Similarity threshold for detection
        print_output: Whether to print validation results

    Returns:
        TumorDisplayConfig with appropriate settings
    """
    validator = VolumeSliceValidator(
        num_slices=10,
        similarity_threshold=threshold,
        print_output=print_output,
    )
    result = validator.validate(volume)
    return result.display_config


def apply_display_config_to_metadata(
    metadata: dict,
    display_config: TumorDisplayConfig,
) -> dict:
    """
    Apply display configuration to volume metadata.

    Modifies metadata dict to hide non-diagnostic fields and add warnings.

    Args:
        metadata: Volume metadata dictionary
        display_config: Display configuration

    Returns:
        Modified metadata dictionary
    """
    result = metadata.copy()

    # Add display config
    result["display_config"] = display_config.to_dict()
    result["display_label"] = display_config.get_display_label()
    result["is_diagnostic"] = display_config.is_diagnostic

    # Handle hidden fields
    if not display_config.show_volume_mm3:
        if "volume_mm3" in result:
            result["volume_mm3_hidden"] = result.pop("volume_mm3")
            result["volume_mm3"] = None
            result["volume_mm3_display"] = "[hidden - non-diagnostic]"

    if not display_config.show_z_extent:
        # Hide z-extent related fields
        for key in ["z_extent", "z_extent_mm", "z_depth"]:
            if key in result:
                result[f"{key}_hidden"] = result.pop(key)
                result[key] = None
                result[f"{key}_display"] = "[hidden - non-diagnostic]"

    # Add reliability warning
    if display_config.reliability_warning:
        result["reliability_warning"] = display_config.reliability_warning
        result["warning_level"] = display_config.warning_level

    # Override opacity recommendation
    result["recommended_opacity"] = display_config.opacity

    return result


class HardGate:
    """
    Hard gate for 2D projection detection.

    Use this class to enforce display restrictions on tumor volumes
    that are detected as 2D projections rather than true 3D data.

    Example:
        gate = HardGate()
        config = gate.check(tumor_volume)

        if config.is_2d_projection:
            print(f"Warning: {config.reliability_warning}")
            # Use reduced opacity
            opacity = config.opacity
            # Don't show volume/z-extent
            show_metrics = False
    """

    def __init__(
        self,
        similarity_threshold: float = SIMILARITY_THRESHOLD_HIGH,
        print_warnings: bool = True,
    ):
        """
        Initialize hard gate.

        Args:
            similarity_threshold: Threshold for 2D projection detection
            print_warnings: Whether to print warnings when gate activates
        """
        self.similarity_threshold = similarity_threshold
        self.print_warnings = print_warnings
        self.last_result: Optional[ValidationResult] = None

    def check(self, volume: np.ndarray) -> TumorDisplayConfig:
        """
        Check volume and return display configuration.

        Args:
            volume: 3D tumor volume

        Returns:
            TumorDisplayConfig with appropriate settings
        """
        validator = VolumeSliceValidator(
            num_slices=10,
            similarity_threshold=self.similarity_threshold,
            print_output=self.print_warnings,
        )
        self.last_result = validator.validate(volume)
        return self.last_result.display_config

    def is_2d_projection(self, volume: np.ndarray) -> bool:
        """Quick check if volume is a 2D projection."""
        config = self.check(volume)
        return config.is_2d_projection

    def get_opacity(self, volume: np.ndarray) -> float:
        """Get recommended opacity for volume."""
        config = self.check(volume)
        return config.opacity

    def format_for_display(
        self,
        volume: np.ndarray,
        volume_mm3: Optional[float] = None,
        z_extent_mm: Optional[float] = None,
    ) -> dict:
        """
        Get formatted display information for a volume.

        Args:
            volume: 3D tumor volume
            volume_mm3: Calculated volume in mm³
            z_extent_mm: Z-axis extent in mm

        Returns:
            Dictionary with display-ready values
        """
        config = self.check(volume)

        return {
            "label": config.get_display_label(),
            "is_diagnostic": config.is_diagnostic,
            "opacity": config.opacity,
            "show_mesh": config.show_mesh,
            **config.format_volume_info(volume_mm3, z_extent_mm),
            "reliability_warning": config.reliability_warning,
            "warning_level": config.warning_level,
        }


# =============================================================================
# MESH GATING
# =============================================================================

class MeshGenerationGate:
    """
    Gates mesh generation based on volume validation.

    Use this class to wrap mesh generation calls and automatically
    disable them when extrusion artifacts are detected.
    """

    def __init__(
        self,
        similarity_threshold: float = SIMILARITY_THRESHOLD_HIGH,
        allow_override: bool = False,
        print_warnings: bool = True,
    ):
        """
        Initialize mesh generation gate.

        Args:
            similarity_threshold: Threshold for artifact detection
            allow_override: Whether to allow mesh generation even with artifacts
            print_warnings: Whether to print warnings
        """
        self.similarity_threshold = similarity_threshold
        self.allow_override = allow_override
        self.print_warnings = print_warnings
        self.last_validation: Optional[ValidationResult] = None

    def should_generate_mesh(
        self,
        volume: np.ndarray,
        force: bool = False,
    ) -> Tuple[bool, Optional[ValidationResult]]:
        """
        Check if mesh should be generated for the given volume.

        Args:
            volume: 3D tumor volume
            force: Force mesh generation regardless of artifacts

        Returns:
            Tuple of (should_generate, validation_result)
        """
        validator = VolumeSliceValidator(
            similarity_threshold=self.similarity_threshold,
            print_output=self.print_warnings,
        )
        result = validator.validate(volume)
        self.last_validation = result

        if force or self.allow_override:
            if result.should_disable_mesh and self.print_warnings:
                print("⚠️  Mesh generation forced despite artifact detection!")
            return True, result

        return not result.should_disable_mesh, result

    def validate_and_gate(
        self,
        volume: np.ndarray,
        mesh_function: callable,
        *args,
        output_dir: Optional[Path] = None,
        **kwargs,
    ):
        """
        Validate volume and conditionally run mesh generation.

        Args:
            volume: 3D tumor volume
            mesh_function: Function to call for mesh generation
            *args: Arguments to pass to mesh_function
            output_dir: Directory to save validation outputs
            **kwargs: Keyword arguments to pass to mesh_function

        Returns:
            Mesh result if generated, None if gated
        """
        should_generate, result = self.should_generate_mesh(volume)

        if output_dir is not None:
            # Save validation visualization
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            validator = VolumeSliceValidator(print_output=False)
            slices, indices = validator.extract_slices(volume)
            viz_path = output_dir / "slice_validation.png"
            validator.render_slices(slices, indices, result, viz_path)

        if should_generate:
            return mesh_function(volume, *args, **kwargs)
        else:
            if self.print_warnings:
                print("\n🚫 Mesh generation DISABLED due to extrusion artifact.")
                print("   The tumor volume appears to be a 2D projection.")
                print("   Set force=True or allow_override=True to override.\n")
            return None


# =============================================================================
# DEMO
# =============================================================================

if __name__ == "__main__":
    print("Volume Slice Validator Demo")
    print("=" * 40)

    # Create synthetic volumes for testing

    # 1. Real 3D volume (spherical tumor)
    print("\n1. Testing REAL 3D volume (spherical tumor)...")
    real_3d = np.zeros((64, 64, 32), dtype=np.float32)
    z, y, x = np.ogrid[:64, :64, :32]
    sphere = ((x - 16) ** 2 + (y - 32) ** 2 + (z - 32) ** 2) < 200
    real_3d[sphere] = 1.0

    result_3d = validate_volume_slices(real_3d, prefix="real_3d")
    print(f"Result: Mesh enabled = {not result_3d.should_disable_mesh}")

    # 2. Extruded 2D volume (same slice repeated)
    print("\n2. Testing EXTRUDED 2D volume (same slice repeated)...")
    slice_2d = np.zeros((64, 64), dtype=np.float32)
    y, x = np.ogrid[:64, :64]
    circle = ((x - 32) ** 2 + (y - 32) ** 2) < 200
    slice_2d[circle] = 1.0

    extruded = np.stack([slice_2d] * 32, axis=-1)  # Repeat same slice

    result_extruded = validate_volume_slices(extruded, prefix="extruded")
    print(f"Result: Mesh enabled = {not result_extruded.should_disable_mesh}")

    # 3. Partially extruded (gradual change)
    print("\n3. Testing PARTIALLY extruded volume...")
    partial = np.zeros((64, 64, 32), dtype=np.float32)
    for z in range(32):
        scale = 1.0 - abs(z - 16) / 32  # Gradual scaling
        y, x = np.ogrid[:64, :64]
        radius = 200 * scale
        if radius > 0:
            circle = ((x - 32) ** 2 + (y - 32) ** 2) < radius
            partial[:, :, z][circle] = 1.0

    result_partial = validate_volume_slices(partial, prefix="partial")
    print(f"Result: Mesh enabled = {not result_partial.should_disable_mesh}")

    print("\nDemo complete!")

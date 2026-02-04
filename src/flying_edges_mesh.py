"""
Flying Edges Mesh Generator - Improved 3D surface extraction

Flying Edges is a faster and more robust alternative to Marching Cubes for
generating 3D meshes from volumetric data. It handles noisy data better and
produces cleaner meshes.

Advantages over Marching Cubes:
- Faster execution (especially on large volumes)
- Better handling of noisy data
- Reduced staircase artifacts
- More robust edge case handling

Reference:
- Schroeder et al. "Flying Edges: A High-Performance Scalable Isocontouring
  Algorithm" (2015)
- VTK Implementation: https://vtk.org/doc/nightly/html/classvtkFlyingEdges3D.html

Usage:
    generator = FlyingEdgesMeshGenerator()
    vertices, faces = generator.generate_mesh(volume, iso_value=0.5)
"""

import numpy as np
import warnings
import json
import logging
from datetime import datetime
from typing import Tuple, Optional, Dict, Union, List
from pathlib import Path
from dataclasses import dataclass, field, asdict

# Setup logger
logger = logging.getLogger(__name__)

# Try to import VTK (preferred for Flying Edges)
try:
    import vtk
    from vtk.util import numpy_support
    VTK_AVAILABLE = True
except ImportError:
    VTK_AVAILABLE = False

# Fallback to scikit-image marching cubes
try:
    from skimage import measure
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False

try:
    from scipy.ndimage import gaussian_filter, binary_closing, binary_opening, label as ndimage_label
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


# =============================================================================
# 3D MASK VALIDATION UTILITIES
# =============================================================================

@dataclass
class Mask3DStats:
    """Statistics for 3D tumor mask validation."""
    total_voxels: int
    n_components: int
    largest_component_size: int
    largest_component_pct: float
    is_fragmented: bool
    component_sizes: List[int]


def compute_3d_mask_stats(
    mask_3d: np.ndarray,
    min_component_threshold: int = 100,
) -> Mask3DStats:
    """
    Compute statistics for a 3D binary mask.

    Args:
        mask_3d: Binary 3D mask (H, W, D)
        min_component_threshold: Minimum voxels for largest component warning

    Returns:
        Mask3DStats with voxel counts and connected component info
    """
    mask_bool = mask_3d > 0
    total_voxels = int(mask_bool.sum())

    if total_voxels == 0:
        return Mask3DStats(
            total_voxels=0,
            n_components=0,
            largest_component_size=0,
            largest_component_pct=0.0,
            is_fragmented=False,
            component_sizes=[]
        )

    # Compute 3D connected components
    if SCIPY_AVAILABLE:
        labeled, n_components = ndimage_label(mask_bool)
        component_sizes = []
        for i in range(1, n_components + 1):
            size = int((labeled == i).sum())
            component_sizes.append(size)
        component_sizes.sort(reverse=True)
    else:
        # Fallback: assume single component
        n_components = 1
        component_sizes = [total_voxels]

    largest_component_size = component_sizes[0] if component_sizes else 0
    largest_component_pct = (largest_component_size / total_voxels * 100) if total_voxels > 0 else 0.0

    # Consider fragmented if largest component is < 50% of total
    is_fragmented = largest_component_pct < 50.0

    return Mask3DStats(
        total_voxels=total_voxels,
        n_components=n_components,
        largest_component_size=largest_component_size,
        largest_component_pct=largest_component_pct,
        is_fragmented=is_fragmented,
        component_sizes=component_sizes[:10]  # Top 10 components
    )


def save_3d_slice_montage(
    mask_3d: np.ndarray,
    output_path: Path,
    stats: Optional[Mask3DStats] = None,
    title: str = "3D Mask Slice Montage",
) -> None:
    """
    Save a 3x3 montage showing axial, coronal, and sagittal slices.

    Layout:
        Row 1: Axial slices (Z) at 25%, 50%, 75%
        Row 2: Coronal slices (Y) at 25%, 50%, 75%
        Row 3: Sagittal slices (X) at 25%, 50%, 75%

    Args:
        mask_3d: 3D mask array (H, W, D) or (Y, X, Z)
        output_path: Path to save PNG
        stats: Optional Mask3DStats for annotation
        title: Title for the montage
    """
    if not MATPLOTLIB_AVAILABLE:
        logger.warning("matplotlib not available, cannot save slice montage")
        return

    H, W, D = mask_3d.shape

    fig, axes = plt.subplots(3, 3, figsize=(12, 12))

    # Row 1: Axial slices (fixed Z)
    z_positions = [int(D * 0.25), int(D * 0.5), int(D * 0.75)]
    for i, z in enumerate(z_positions):
        z = min(z, D - 1)
        axes[0, i].imshow(mask_3d[:, :, z], cmap='Reds', vmin=0, vmax=1)
        axes[0, i].set_title(f'Axial z={z}', fontsize=10)
        axes[0, i].axis('off')

    # Row 2: Coronal slices (fixed Y)
    y_positions = [int(H * 0.25), int(H * 0.5), int(H * 0.75)]
    for i, y in enumerate(y_positions):
        y = min(y, H - 1)
        axes[1, i].imshow(mask_3d[y, :, :].T, cmap='Reds', vmin=0, vmax=1, aspect='auto')
        axes[1, i].set_title(f'Coronal y={y}', fontsize=10)
        axes[1, i].axis('off')

    # Row 3: Sagittal slices (fixed X)
    x_positions = [int(W * 0.25), int(W * 0.5), int(W * 0.75)]
    for i, x in enumerate(x_positions):
        x = min(x, W - 1)
        axes[2, i].imshow(mask_3d[:, x, :].T, cmap='Reds', vmin=0, vmax=1, aspect='auto')
        axes[2, i].set_title(f'Sagittal x={x}', fontsize=10)
        axes[2, i].axis('off')

    # Add stats annotation
    if stats is not None:
        info_text = (
            f"Total voxels: {stats.total_voxels:,}\n"
            f"Components: {stats.n_components}\n"
            f"Largest: {stats.largest_component_size:,} ({stats.largest_component_pct:.1f}%)\n"
            f"Fragmented: {stats.is_fragmented}"
        )
        fig.text(0.02, 0.02, info_text, fontsize=9, fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    fig.suptitle(title, fontsize=12, fontweight='bold')
    plt.tight_layout(rect=[0, 0.05, 1, 0.97])
    plt.savefig(output_path, dpi=100, bbox_inches='tight', facecolor='white')
    plt.close()

    logger.info(f"[MESH DEBUG] Saved slice montage: {output_path}")


@dataclass
class MeshResult:
    """
    Container for mesh generation results with metadata.

    Attributes:
        vertices: (N, 3) array of vertex coordinates in physical units (mm)
        faces: (M, 3) array of triangle face indices
        is_empty: True if no isosurface was found (empty mesh)
        warnings: List of warning messages generated during mesh creation
        spacing: Voxel spacing used for generation
        iso_value: Isosurface value used
        n_vertices: Number of vertices
        n_faces: Number of faces
    """
    vertices: np.ndarray
    faces: np.ndarray
    is_empty: bool = False
    warnings: List[str] = field(default_factory=list)
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    iso_value: float = 0.5
    n_vertices: int = 0
    n_faces: int = 0

    def __post_init__(self):
        self.n_vertices = len(self.vertices) if self.vertices is not None else 0
        self.n_faces = len(self.faces) if self.faces is not None else 0
        self.is_empty = self.n_vertices == 0 or self.n_faces == 0

    def to_dict(self) -> Dict:
        """Convert to serializable dictionary (excludes numpy arrays)."""
        return {
            'is_empty': self.is_empty,
            'warnings': self.warnings,
            'spacing': self.spacing,
            'iso_value': self.iso_value,
            'n_vertices': self.n_vertices,
            'n_faces': self.n_faces
        }


class FlyingEdgesMeshGenerator:
    """
    Mesh generator using the Flying Edges algorithm.

    Falls back to Marching Cubes if VTK is not available.
    """

    def __init__(
        self,
        smooth_iterations: int = 20,
        smooth_factor: float = 0.1,
        decimate_ratio: Optional[float] = None,
        verbose: bool = True,
        min_component_voxels: int = 100,
        dump_debug_on_fragmented: bool = True,
        debug_output_dir: Optional[Path] = None,
        adaptive_for_small_tumors: bool = True,
        small_tumor_threshold: int = 1000,
    ):
        """
        Initialize the mesh generator.

        Args:
            smooth_iterations: Number of smoothing iterations
            smooth_factor: Smoothing relaxation factor (0-1)
            decimate_ratio: Optional mesh decimation (0-1, e.g., 0.5 = 50% reduction)
            verbose: Print progress messages
            min_component_voxels: Minimum voxels for largest component (default: 100).
                If largest component is smaller, logs a warning.
            dump_debug_on_fragmented: If True, save slice montage when mask is
                fragmented (largest component < 50% of total) or too small.
            debug_output_dir: Directory for debug montages. If None, uses
                logs/mesh_debug/
            adaptive_for_small_tumors: If True, automatically reduce smoothing and
                disable decimation for small tumors to preserve detail (default: True).
            small_tumor_threshold: Voxel count below which tumor is considered small
                and adaptive parameters are applied (default: 1000).
        """
        self.smooth_iterations = smooth_iterations
        self.smooth_factor = smooth_factor
        self.decimate_ratio = decimate_ratio
        self.verbose = verbose

        # 3D validation parameters
        self.min_component_voxels = min_component_voxels
        self.dump_debug_on_fragmented = dump_debug_on_fragmented
        self.debug_output_dir = debug_output_dir

        # Adaptive parameters for small tumors
        self.adaptive_for_small_tumors = adaptive_for_small_tumors
        self.small_tumor_threshold = small_tumor_threshold

        # Store original values for restoration
        self._original_smooth_iterations = smooth_iterations
        self._original_smooth_factor = smooth_factor
        self._original_decimate_ratio = decimate_ratio

        if VTK_AVAILABLE:
            self.method = 'flying_edges'
        elif SKIMAGE_AVAILABLE:
            self.method = 'marching_cubes'
            if verbose:
                print("[Mesh] VTK not available, falling back to Marching Cubes")
        else:
            raise ImportError("Neither VTK nor scikit-image available for mesh generation")

    def generate_mesh(
        self,
        volume: np.ndarray,
        iso_value: float = 0.5,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        preprocess: bool = True,
        strict: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate a 3D mesh from a volumetric array.

        Args:
            volume: 3D numpy array (binary mask or intensity volume)
            iso_value: Isosurface value for extraction
            spacing: Voxel spacing in each dimension (vertex coords will be in mm)
            preprocess: Apply preprocessing (smoothing, closing)
            strict: If True, raise ValueError on empty/degenerate volumes

        Returns:
            vertices: (N, 3) array of vertex coordinates in physical units (mm)
            faces: (M, 3) array of triangle face indices

        Raises:
            ValueError: If strict=True and volume produces no isosurface
        """
        result = self.generate_mesh_with_metadata(
            volume, iso_value, spacing, preprocess, strict
        )
        return result.vertices, result.faces

    def generate_mesh_with_metadata(
        self,
        volume: np.ndarray,
        iso_value: float = 0.5,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        preprocess: bool = True,
        strict: bool = False
    ) -> MeshResult:
        """
        Generate a 3D mesh with full metadata and diagnostics.

        This is the preferred method for clinical pipelines as it provides
        explicit empty detection, warnings, and spacing traceability.

        Args:
            volume: 3D numpy array (binary mask or intensity volume)
            iso_value: Isosurface value for extraction
            spacing: Voxel spacing (sx, sy, sz) in mm - vertices will be scaled
            preprocess: Apply preprocessing (smoothing, closing)
            strict: If True, raise ValueError on empty/degenerate volumes

        Returns:
            MeshResult with vertices, faces, is_empty flag, and warnings

        Raises:
            ValueError: If strict=True and volume produces no isosurface
        """
        warn_list = []

        # Warn if using default isotropic spacing (likely missing metadata)
        if spacing == (1.0, 1.0, 1.0):
            msg = (
                "[MESH WARNING] Using default spacing (1.0, 1.0, 1.0). "
                "If source data has different voxel spacing, mesh will be incorrectly scaled. "
                "Pass actual spacing from DICOM/NIfTI metadata for accurate geometry."
            )
            warnings.warn(msg, UserWarning)
            warn_list.append(msg)

        # Check for empty volume before processing
        if not volume.any():
            msg = "[MESH ERROR] Input volume is all zeros - no isosurface possible."
            warn_list.append(msg)
            if strict:
                raise ValueError(msg)
            warnings.warn(msg, UserWarning)
            return MeshResult(
                vertices=np.zeros((0, 3), dtype=np.float32),
                faces=np.zeros((0, 3), dtype=np.int32),
                is_empty=True,
                warnings=warn_list,
                spacing=spacing,
                iso_value=iso_value
            )

        # =====================================================================
        # 3D CONNECTED COMPONENT VALIDATION
        # =====================================================================
        # Compute stats before preprocessing to analyze the raw mask
        mask_stats = compute_3d_mask_stats(volume, self.min_component_voxels)

        # Log stats
        logger.debug(
            f"[MESH 3D STATS] total_voxels={mask_stats.total_voxels:,}, "
            f"n_components={mask_stats.n_components}, "
            f"largest_component={mask_stats.largest_component_size:,} "
            f"({mask_stats.largest_component_pct:.1f}%)"
        )

        should_dump_debug = False

        # Check if largest component is too small
        if mask_stats.largest_component_size < self.min_component_voxels:
            msg = (
                f"[MESH WARNING] Largest 3D component ({mask_stats.largest_component_size:,} voxels) "
                f"is below threshold ({self.min_component_voxels}). "
                f"Tumor may be too small or fragmented for reliable mesh."
            )
            warn_list.append(msg)
            warnings.warn(msg, UserWarning)
            should_dump_debug = True

        # Check if mask is fragmented (largest < 50% of total)
        if mask_stats.is_fragmented:
            msg = (
                f"[MESH WARNING] Fragmented 3D mask: largest component is only "
                f"{mask_stats.largest_component_pct:.1f}% of total voxels. "
                f"Found {mask_stats.n_components} disconnected components. "
                f"Consider checking segmentation quality."
            )
            warn_list.append(msg)
            warnings.warn(msg, UserWarning)
            should_dump_debug = True

        # Dump debug montage if requested
        if should_dump_debug and self.dump_debug_on_fragmented:
            self._save_debug_montage(volume, mask_stats)

        # Check for volume with no values above iso_value
        if volume.max() < iso_value:
            msg = (
                f"[MESH ERROR] Volume max ({volume.max():.4f}) is below iso_value ({iso_value}). "
                f"No isosurface can be extracted. Try lowering iso_value."
            )
            warn_list.append(msg)
            if strict:
                raise ValueError(msg)
            warnings.warn(msg, UserWarning)
            return MeshResult(
                vertices=np.zeros((0, 3), dtype=np.float32),
                faces=np.zeros((0, 3), dtype=np.int32),
                is_empty=True,
                warnings=warn_list,
                spacing=spacing,
                iso_value=iso_value
            )

        # =====================================================================
        # ADAPTIVE SMOOTHING/DECIMATION FOR SMALL TUMORS
        # =====================================================================
        # For small tumors, reduce smoothing to preserve detail and disable
        # decimation which can collapse small meshes.
        adaptive_applied = False
        original_params = {
            'smooth_iterations': self.smooth_iterations,
            'smooth_factor': self.smooth_factor,
            'decimate_ratio': self.decimate_ratio,
        }

        if self.adaptive_for_small_tumors and mask_stats.total_voxels < self.small_tumor_threshold:
            adaptive_applied = True

            # Compute adaptive parameters based on voxel count
            voxel_count = mask_stats.total_voxels

            if voxel_count < 200:
                # Very small: minimal smoothing, no decimation
                self.smooth_iterations = 5
                self.smooth_factor = 0.02
                self.decimate_ratio = None
                adaptive_level = 'minimal'
            elif voxel_count < 500:
                # Small: light smoothing, no decimation
                self.smooth_iterations = 10
                self.smooth_factor = 0.05
                self.decimate_ratio = None
                adaptive_level = 'light'
            else:
                # Medium-small: moderate smoothing, no decimation
                self.smooth_iterations = 15
                self.smooth_factor = 0.08
                self.decimate_ratio = None
                adaptive_level = 'moderate'

            logger.debug(
                f"[MESH ADAPTIVE] Small tumor detected ({voxel_count} voxels). "
                f"Applied {adaptive_level} smoothing: iterations={self.smooth_iterations}, "
                f"factor={self.smooth_factor}, decimation=disabled"
            )

            if self.verbose:
                print(
                    f"[Mesh] Adaptive mode for small tumor: "
                    f"smooth={self.smooth_iterations}/{original_params['smooth_iterations']}, "
                    f"factor={self.smooth_factor}/{original_params['smooth_factor']:.2f}"
                )

        # Preprocess volume
        if preprocess:
            volume = self._preprocess_volume(volume)

        # Generate mesh
        if self.method == 'flying_edges':
            vertices, faces = self._flying_edges(volume, iso_value, spacing)
        else:
            vertices, faces = self._marching_cubes(volume, iso_value, spacing)

        # Restore original parameters if adaptive was applied
        if adaptive_applied:
            self.smooth_iterations = original_params['smooth_iterations']
            self.smooth_factor = original_params['smooth_factor']
            self.decimate_ratio = original_params['decimate_ratio']

        # Check for degenerate result
        if len(vertices) == 0 or len(faces) == 0:
            msg = (
                f"[MESH WARNING] Mesh generation produced no triangles. "
                f"Volume may be too small or iso_value ({iso_value}) inappropriate."
            )
            warn_list.append(msg)
            if strict:
                raise ValueError(msg)
            warnings.warn(msg, UserWarning)
            return MeshResult(
                vertices=np.zeros((0, 3), dtype=np.float32),
                faces=np.zeros((0, 3), dtype=np.int32),
                is_empty=True,
                warnings=warn_list,
                spacing=spacing,
                iso_value=iso_value
            )

        if self.verbose:
            print(f"[Mesh] Generated {len(vertices)} vertices, {len(faces)} faces")

        return MeshResult(
            vertices=vertices,
            faces=faces,
            is_empty=False,
            warnings=warn_list,
            spacing=spacing,
            iso_value=iso_value
        )

    def _save_debug_montage(
        self,
        volume: np.ndarray,
        stats: Mask3DStats,
    ) -> None:
        """
        Save debug slice montage when mask validation fails.

        Creates axial/coronal/sagittal montage for debugging fragmented
        or too-small 3D masks.
        """
        # Determine output directory
        if self.debug_output_dir is not None:
            output_dir = Path(self.debug_output_dir)
        else:
            # Default to logs/mesh_debug/
            output_dir = Path(__file__).resolve().parents[1] / 'logs' / 'mesh_debug'

        output_dir.mkdir(parents=True, exist_ok=True)

        # Generate unique filename
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        output_path = output_dir / f'fragmented_mask_{timestamp}.png'

        # Determine title based on issue
        issues = []
        if stats.largest_component_size < self.min_component_voxels:
            issues.append(f"small ({stats.largest_component_size} voxels)")
        if stats.is_fragmented:
            issues.append(f"fragmented ({stats.n_components} components)")
        title = f"3D Mask Issue: {', '.join(issues)}"

        # Save montage
        save_3d_slice_montage(volume, output_path, stats, title)

        if self.verbose:
            print(f"[Mesh] Debug montage saved: {output_path}")

    def _flying_edges(
        self,
        volume: np.ndarray,
        iso_value: float,
        spacing: Tuple[float, float, float]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate mesh using VTK Flying Edges algorithm."""
        # Convert numpy array to VTK image
        volume = volume.astype(np.float32)

        # Create VTK image data
        vtk_image = vtk.vtkImageData()
        vtk_image.SetDimensions(volume.shape[0], volume.shape[1], volume.shape[2])
        vtk_image.SetSpacing(spacing[0], spacing[1], spacing[2])
        vtk_image.SetOrigin(0, 0, 0)

        # Flatten and convert to VTK array
        vtk_array = numpy_support.numpy_to_vtk(
            volume.ravel(order='F'),
            deep=True,
            array_type=vtk.VTK_FLOAT
        )
        vtk_image.GetPointData().SetScalars(vtk_array)

        # Apply Flying Edges
        flying_edges = vtk.vtkFlyingEdges3D()
        flying_edges.SetInputData(vtk_image)
        flying_edges.SetValue(0, iso_value)
        flying_edges.ComputeNormalsOn()
        flying_edges.ComputeGradientsOff()
        flying_edges.ComputeScalarsOff()
        flying_edges.Update()

        polydata = flying_edges.GetOutput()

        # Apply smoothing
        if self.smooth_iterations > 0:
            smoother = vtk.vtkWindowedSincPolyDataFilter()
            smoother.SetInputData(polydata)
            smoother.SetNumberOfIterations(self.smooth_iterations)
            smoother.SetPassBand(self.smooth_factor)
            smoother.NonManifoldSmoothingOn()
            smoother.NormalizeCoordinatesOn()
            smoother.Update()
            polydata = smoother.GetOutput()

        # Apply decimation
        if self.decimate_ratio is not None and self.decimate_ratio < 1.0:
            decimate = vtk.vtkQuadricDecimation()
            decimate.SetInputData(polydata)
            decimate.SetTargetReduction(1.0 - self.decimate_ratio)
            decimate.Update()
            polydata = decimate.GetOutput()

        # Extract vertices and faces
        vertices = numpy_support.vtk_to_numpy(polydata.GetPoints().GetData())

        # Extract faces (triangles)
        cells = polydata.GetPolys()
        cells_array = numpy_support.vtk_to_numpy(cells.GetData())

        # VTK cell array format: [n_vertices, v0, v1, v2, n_vertices, v0, v1, v2, ...]
        # For triangles, n_vertices = 3
        n_cells = cells.GetNumberOfCells()
        faces = cells_array.reshape(-1, 4)[:, 1:4]  # Skip the count, take 3 vertices

        return vertices, faces

    def _marching_cubes(
        self,
        volume: np.ndarray,
        iso_value: float,
        spacing: Tuple[float, float, float]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fallback: Generate mesh using scikit-image Marching Cubes."""
        try:
            vertices, faces, normals, values = measure.marching_cubes(
                volume,
                level=iso_value,
                spacing=spacing,
                allow_degenerate=False
            )
        except ValueError:
            # Handle edge cases (empty volume, etc.)
            vertices = np.zeros((0, 3), dtype=np.float32)
            faces = np.zeros((0, 3), dtype=np.int32)
            return vertices, faces

        # Apply Laplacian smoothing
        if self.smooth_iterations > 0:
            vertices = self._laplacian_smooth(vertices, faces)

        return vertices, faces.astype(np.int32)

    def _laplacian_smooth(
        self,
        vertices: np.ndarray,
        faces: np.ndarray
    ) -> np.ndarray:
        """Apply Laplacian smoothing to vertices."""
        n_vertices = len(vertices)
        smoothed = vertices.copy()

        # Build adjacency list
        adjacency = [set() for _ in range(n_vertices)]
        for face in faces:
            for i in range(3):
                adjacency[face[i]].add(face[(i + 1) % 3])
                adjacency[face[i]].add(face[(i + 2) % 3])

        # Iterative smoothing
        for _ in range(self.smooth_iterations):
            new_vertices = smoothed.copy()
            for i in range(n_vertices):
                if adjacency[i]:
                    neighbors = list(adjacency[i])
                    neighbor_mean = smoothed[neighbors].mean(axis=0)
                    new_vertices[i] = (1 - self.smooth_factor) * smoothed[i] + self.smooth_factor * neighbor_mean
            smoothed = new_vertices

        return smoothed

    def _preprocess_volume(self, volume: np.ndarray) -> np.ndarray:
        """Preprocess volume for better mesh quality."""
        if not SCIPY_AVAILABLE:
            return volume

        # Apply light Gaussian smoothing to reduce noise
        volume = gaussian_filter(volume.astype(np.float32), sigma=0.5)

        # For binary masks, apply morphological operations
        if volume.max() <= 1.0:
            binary = volume > 0.5
            # Close small holes
            binary = binary_closing(binary, iterations=1)
            # Remove small protrusions
            binary = binary_opening(binary, iterations=1)
            volume = binary.astype(np.float32)

        return volume

    def save_mesh(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        output_path: Union[str, Path],
        file_format: str = 'auto',
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        iso_value: float = 0.5,
        write_metrics: bool = True
    ) -> Optional[Path]:
        """
        Save mesh to file and optionally write metrics JSON.

        Args:
            vertices: Vertex coordinates (in physical units if spacing was applied)
            faces: Triangle face indices
            output_path: Output file path
            file_format: 'stl', 'ply', 'obj', or 'auto' (detect from extension)
            spacing: Voxel spacing used (for metrics traceability)
            iso_value: Isosurface value used (for metrics traceability)
            write_metrics: If True, write .metrics.json alongside mesh file

        Returns:
            Path to metrics JSON file if write_metrics=True, else None
        """
        output_path = Path(output_path)

        if file_format == 'auto':
            file_format = output_path.suffix.lower().replace('.', '')

        if file_format == 'stl':
            self._save_stl(vertices, faces, output_path)
        elif file_format == 'ply':
            self._save_ply(vertices, faces, output_path)
        elif file_format == 'obj':
            self._save_obj(vertices, faces, output_path)
        else:
            raise ValueError(f"Unknown file format: {file_format}")

        if self.verbose:
            print(f"[Mesh] Saved to {output_path}")

        # Write metrics JSON
        metrics_path = None
        if write_metrics:
            try:
                from mesh_quality import compute_all_mesh_metrics, write_mesh_metrics_json
                metrics = compute_all_mesh_metrics(vertices, faces, spacing, iso_value)
                metrics_path = output_path.with_suffix(output_path.suffix + '.metrics.json')
                write_mesh_metrics_json(metrics, metrics_path, output_path)
                if self.verbose:
                    print(f"[Mesh] Metrics saved to {metrics_path}")
            except ImportError:
                pass  # mesh_quality not available

        return metrics_path

    def _save_stl(self, vertices: np.ndarray, faces: np.ndarray, path: Path):
        """Save as binary STL."""
        n_triangles = len(faces)

        with open(path, 'wb') as f:
            # Header (80 bytes)
            f.write(b'\x00' * 80)
            # Number of triangles
            f.write(np.array([n_triangles], dtype=np.uint32).tobytes())

            for face in faces:
                v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
                # Compute normal
                normal = np.cross(v1 - v0, v2 - v0)
                norm = np.linalg.norm(normal)
                if norm > 0:
                    normal = normal / norm

                # Write triangle
                f.write(normal.astype(np.float32).tobytes())
                f.write(v0.astype(np.float32).tobytes())
                f.write(v1.astype(np.float32).tobytes())
                f.write(v2.astype(np.float32).tobytes())
                f.write(np.array([0], dtype=np.uint16).tobytes())  # Attribute byte count

    def _save_ply(self, vertices: np.ndarray, faces: np.ndarray, path: Path):
        """Save as PLY format."""
        with open(path, 'w') as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(vertices)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write(f"element face {len(faces)}\n")
            f.write("property list uchar int vertex_indices\n")
            f.write("end_header\n")

            for v in vertices:
                f.write(f"{v[0]} {v[1]} {v[2]}\n")

            for face in faces:
                f.write(f"3 {face[0]} {face[1]} {face[2]}\n")

    def _save_obj(self, vertices: np.ndarray, faces: np.ndarray, path: Path):
        """Save as OBJ format."""
        with open(path, 'w') as f:
            f.write("# Generated by AutoScanAI Flying Edges\n")

            for v in vertices:
                f.write(f"v {v[0]} {v[1]} {v[2]}\n")

            for face in faces:
                # OBJ uses 1-based indexing
                f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")


class AdaptiveMeshGenerator:
    """
    Adaptive mesh generator that selects parameters based on input characteristics.
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.generator = FlyingEdgesMeshGenerator(verbose=verbose)

    def generate_adaptive_mesh(
        self,
        volume: np.ndarray,
        iso_value: float = 0.5,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    ) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Generate mesh with automatically tuned parameters.

        Args:
            volume: 3D numpy array
            iso_value: Isosurface value
            spacing: Voxel spacing

        Returns:
            vertices: Vertex coordinates
            faces: Face indices
            params: Dictionary of parameters used
        """
        # Analyze volume characteristics
        voxel_count = (volume > iso_value).sum()
        volume_size = volume.shape[0] * volume.shape[1] * volume.shape[2]
        density = voxel_count / volume_size

        # Adapt parameters based on size
        if voxel_count < 500:
            # Small structure: light smoothing
            smooth_iters = 10
            smooth_factor = 0.05
            decimate = None
        elif voxel_count < 5000:
            # Medium structure: moderate smoothing
            smooth_iters = 30
            smooth_factor = 0.1
            decimate = None
        else:
            # Large structure: full smoothing, consider decimation
            smooth_iters = 50
            smooth_factor = 0.15
            decimate = 0.8 if voxel_count > 50000 else None

        if self.verbose:
            print(f"[Adaptive] Voxels: {voxel_count}, Density: {density:.4f}")
            print(f"[Adaptive] Smooth iters: {smooth_iters}, factor: {smooth_factor}")

        # Configure generator
        self.generator.smooth_iterations = smooth_iters
        self.generator.smooth_factor = smooth_factor
        self.generator.decimate_ratio = decimate

        # Generate mesh
        vertices, faces = self.generator.generate_mesh(volume, iso_value, spacing)

        params = {
            'voxel_count': int(voxel_count),
            'density': float(density),
            'smooth_iterations': smooth_iters,
            'smooth_factor': smooth_factor,
            'decimate_ratio': decimate,
            'n_vertices': len(vertices),
            'n_faces': len(faces)
        }

        return vertices, faces, params


def create_mesh_from_mask(
    mask: np.ndarray,
    method: str = 'flying_edges',
    **kwargs
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convenience function to create mesh from binary mask.

    Args:
        mask: 3D binary mask
        method: 'flying_edges' or 'marching_cubes'
        **kwargs: Additional arguments for mesh generator

    Returns:
        vertices, faces
    """
    if method == 'adaptive':
        generator = AdaptiveMeshGenerator(verbose=kwargs.get('verbose', True))
        vertices, faces, _ = generator.generate_adaptive_mesh(mask, **kwargs)
    else:
        generator = FlyingEdgesMeshGenerator(**kwargs)
        vertices, faces = generator.generate_mesh(mask)

    return vertices, faces


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Flying Edges Mesh Generator')
    parser.add_argument('input', type=str, help='Input NIfTI file')
    parser.add_argument('--output', '-o', type=str, required=True, help='Output mesh file')
    parser.add_argument('--iso', type=float, default=0.5, help='Isosurface value')
    parser.add_argument('--smooth', type=int, default=20, help='Smoothing iterations')
    parser.add_argument('--decimate', type=float, default=None, help='Decimation ratio')
    parser.add_argument('--adaptive', action='store_true', help='Use adaptive parameters')

    args = parser.parse_args()

    # Load input
    import nibabel as nib
    volume = nib.load(args.input).get_fdata()

    if args.adaptive:
        generator = AdaptiveMeshGenerator()
        vertices, faces, params = generator.generate_adaptive_mesh(volume, args.iso)
        print(f"Parameters used: {params}")
    else:
        generator = FlyingEdgesMeshGenerator(
            smooth_iterations=args.smooth,
            decimate_ratio=args.decimate
        )
        vertices, faces = generator.generate_mesh(volume, args.iso)

    # Save
    generator.save_mesh(vertices, faces, args.output)

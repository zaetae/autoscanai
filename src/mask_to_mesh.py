#!/usr/bin/env python3
"""
Mask to Mesh Conversion Module

Converts stacked 2D tumor masks into 3D surface meshes using marching cubes.
Requires valid spatial metadata (pixel spacing + slice thickness) and
multiple contiguous slices with mask data.

Usage:
    from mask_to_mesh import generate_mesh_from_masks, check_3d_eligibility

    # Check if 3D generation is possible
    eligible, reasons = check_3d_eligibility(masks, spatial_meta)

    if eligible:
        mesh = generate_mesh_from_masks(masks, spatial_meta, output_path="tumor.stl")
    else:
        print(f"Cannot generate 3D: {reasons}")
"""

import logging
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple, Optional, Union, Dict, Any
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Mesh3DResult:
    """Result of 3D mesh generation."""
    success: bool
    output_path: Optional[str]
    vertex_count: int
    face_count: int
    volume_mm3: Optional[float]
    surface_area_mm2: Optional[float]
    bounding_box_mm: Optional[Tuple[float, float, float]]
    spacing_used: Tuple[float, float, float]
    error_message: Optional[str] = None
    warnings: List[str] = None

    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []

    def to_dict(self) -> Dict[str, Any]:
        return {
            'success': self.success,
            'output_path': self.output_path,
            'vertex_count': self.vertex_count,
            'face_count': self.face_count,
            'volume_mm3': self.volume_mm3,
            'surface_area_mm2': self.surface_area_mm2,
            'bounding_box_mm': list(self.bounding_box_mm) if self.bounding_box_mm else None,
            'spacing_used': list(self.spacing_used),
            'error_message': self.error_message,
            'warnings': self.warnings
        }


@dataclass
class EligibilityResult:
    """Result of 3D eligibility check."""
    eligible: bool
    reasons: List[str]
    details: Dict[str, Any]

    def get_summary(self) -> str:
        """Get human-readable summary."""
        status = "ELIGIBLE" if self.eligible else "NOT ELIGIBLE"
        lines = [f"3D Mesh Generation: {status}"]

        if self.eligible:
            lines.append(f"  Slices with mask: {self.details.get('slices_with_mask', 0)}")
            lines.append(f"  Contiguous slices: {self.details.get('contiguous_count', 0)}")
            lines.append(f"  Spacing: {self.details.get('spacing', 'unknown')}")
        else:
            lines.append("  Reasons:")
            for reason in self.reasons:
                lines.append(f"    - {reason}")

        return "\n".join(lines)


def check_3d_eligibility(
    masks: Union[np.ndarray, List[np.ndarray]],
    pixel_spacing_mm: Tuple[float, float],
    slice_thickness_mm: Optional[float],
    valid_for_3d: bool = None,
    min_contiguous_slices: int = 3,
    min_mask_pixels: int = 10
) -> EligibilityResult:
    """
    Check if mask data is eligible for 3D mesh generation.

    Requirements:
    1. valid_for_3d must be True (or slice_thickness_mm must be provided)
    2. At least min_contiguous_slices consecutive slices must have masks
    3. Each mask slice must have at least min_mask_pixels

    Args:
        masks: 3D array (slices, H, W) or list of 2D arrays
        pixel_spacing_mm: (x, y) pixel spacing in mm
        slice_thickness_mm: z spacing in mm (None if unknown)
        valid_for_3d: Override validity flag (uses slice_thickness if None)
        min_contiguous_slices: Minimum number of consecutive slices required
        min_mask_pixels: Minimum pixels per slice to count as having a mask

    Returns:
        EligibilityResult with eligibility status and reasons
    """
    reasons = []
    details = {
        'pixel_spacing': pixel_spacing_mm,
        'slice_thickness': slice_thickness_mm,
        'min_contiguous_required': min_contiguous_slices,
    }

    # Convert list to array if needed
    if isinstance(masks, list):
        if len(masks) == 0:
            reasons.append("No mask data provided")
            return EligibilityResult(False, reasons, details)
        masks = np.stack(masks, axis=0)

    # Check array dimensions
    if masks.ndim != 3:
        reasons.append(f"Masks must be 3D (slices, H, W), got {masks.ndim}D")
        return EligibilityResult(False, reasons, details)

    num_slices = masks.shape[0]
    details['total_slices'] = num_slices

    # Check spatial metadata validity
    if valid_for_3d is None:
        valid_for_3d = slice_thickness_mm is not None and slice_thickness_mm > 0

    if not valid_for_3d:
        reasons.append("Spatial metadata not valid for 3D (missing or invalid slice thickness)")

    if slice_thickness_mm is None or slice_thickness_mm <= 0:
        reasons.append(f"Invalid slice thickness: {slice_thickness_mm}")

    if pixel_spacing_mm[0] <= 0 or pixel_spacing_mm[1] <= 0:
        reasons.append(f"Invalid pixel spacing: {pixel_spacing_mm}")

    # Check for slices with masks
    slices_with_mask = []
    for i in range(num_slices):
        mask_pixels = np.sum(masks[i] > 0)
        if mask_pixels >= min_mask_pixels:
            slices_with_mask.append(i)

    details['slices_with_mask'] = len(slices_with_mask)
    details['slice_indices'] = slices_with_mask

    if len(slices_with_mask) == 0:
        reasons.append("No slices contain mask data")
        return EligibilityResult(False, reasons, details)

    if len(slices_with_mask) < min_contiguous_slices:
        reasons.append(f"Only {len(slices_with_mask)} slices have masks, need at least {min_contiguous_slices}")

    # Find longest contiguous run
    max_contiguous = 0
    current_run = 1
    contiguous_start = slices_with_mask[0] if slices_with_mask else 0

    for i in range(1, len(slices_with_mask)):
        if slices_with_mask[i] == slices_with_mask[i-1] + 1:
            current_run += 1
        else:
            if current_run > max_contiguous:
                max_contiguous = current_run
                contiguous_start = slices_with_mask[i - current_run]
            current_run = 1

    if current_run > max_contiguous:
        max_contiguous = current_run
        contiguous_start = slices_with_mask[len(slices_with_mask) - current_run]

    details['contiguous_count'] = max_contiguous
    details['contiguous_start'] = contiguous_start

    if max_contiguous < min_contiguous_slices:
        reasons.append(
            f"Longest contiguous run is {max_contiguous} slices, need at least {min_contiguous_slices}"
        )

    # Compile spacing info
    if slice_thickness_mm:
        details['spacing'] = (pixel_spacing_mm[0], pixel_spacing_mm[1], slice_thickness_mm)

    eligible = len(reasons) == 0
    return EligibilityResult(eligible, reasons, details)


def generate_mesh_from_masks(
    masks: Union[np.ndarray, List[np.ndarray]],
    pixel_spacing_mm: Tuple[float, float],
    slice_thickness_mm: float,
    output_path: Optional[Union[str, Path]] = None,
    output_format: str = 'stl',
    smooth_iterations: int = 2,
    decimate_ratio: float = 1.0,
    iso_value: float = 0.5
) -> Mesh3DResult:
    """
    Generate 3D mesh from stacked 2D masks using marching cubes.

    Args:
        masks: 3D array (slices, H, W) or list of 2D arrays
        pixel_spacing_mm: (x, y) pixel spacing in mm
        slice_thickness_mm: z spacing in mm
        output_path: Path to save mesh (None for no save)
        output_format: 'stl', 'obj', or 'ply'
        smooth_iterations: Number of smoothing passes (0 to disable)
        decimate_ratio: Mesh decimation ratio (1.0 = no decimation)
        iso_value: Isosurface value for marching cubes

    Returns:
        Mesh3DResult with mesh data and statistics
    """
    spacing = (pixel_spacing_mm[0], pixel_spacing_mm[1], slice_thickness_mm)

    # Validate inputs first
    eligibility = check_3d_eligibility(
        masks, pixel_spacing_mm, slice_thickness_mm,
        valid_for_3d=True, min_contiguous_slices=2
    )

    if not eligibility.eligible:
        return Mesh3DResult(
            success=False,
            output_path=None,
            vertex_count=0,
            face_count=0,
            volume_mm3=None,
            surface_area_mm2=None,
            bounding_box_mm=None,
            spacing_used=spacing,
            error_message=f"Not eligible for 3D: {'; '.join(eligibility.reasons)}"
        )

    # Convert to numpy array
    if isinstance(masks, list):
        masks = np.stack(masks, axis=0)

    # Ensure binary mask
    volume = (masks > 0).astype(np.float32)

    logger.info(f"Generating mesh from volume shape {volume.shape}, spacing {spacing}")

    try:
        # Try scikit-image marching cubes first
        try:
            from skimage.measure import marching_cubes
            verts, faces, normals, values = marching_cubes(
                volume,
                level=iso_value,
                spacing=spacing,
                allow_degenerate=False
            )
            logger.info(f"Generated mesh with {len(verts)} vertices, {len(faces)} faces")

        except ImportError:
            # Fallback to VTK if available
            try:
                return _generate_mesh_vtk(volume, spacing, output_path, output_format)
            except ImportError:
                return Mesh3DResult(
                    success=False,
                    output_path=None,
                    vertex_count=0,
                    face_count=0,
                    volume_mm3=None,
                    surface_area_mm2=None,
                    bounding_box_mm=None,
                    spacing_used=spacing,
                    error_message="Neither scikit-image nor VTK available for marching cubes"
                )

        warnings = []

        # Optional smoothing
        if smooth_iterations > 0:
            try:
                verts = _smooth_mesh(verts, faces, smooth_iterations)
            except Exception as e:
                warnings.append(f"Smoothing failed: {e}")

        # Optional decimation
        if decimate_ratio < 1.0:
            try:
                verts, faces = _decimate_mesh(verts, faces, decimate_ratio)
            except Exception as e:
                warnings.append(f"Decimation failed: {e}")

        # Compute statistics
        volume_mm3 = _compute_mesh_volume(verts, faces)
        surface_area = _compute_surface_area(verts, faces)
        bbox = _compute_bounding_box(verts)

        # Save mesh if path provided
        saved_path = None
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            if output_format.lower() == 'stl':
                _save_stl(verts, faces, normals, output_path)
            elif output_format.lower() == 'obj':
                _save_obj(verts, faces, output_path)
            elif output_format.lower() == 'ply':
                _save_ply(verts, faces, output_path)
            else:
                warnings.append(f"Unknown format {output_format}, saving as STL")
                _save_stl(verts, faces, normals, output_path.with_suffix('.stl'))

            saved_path = str(output_path)
            logger.info(f"Saved mesh to {saved_path}")

        return Mesh3DResult(
            success=True,
            output_path=saved_path,
            vertex_count=len(verts),
            face_count=len(faces),
            volume_mm3=volume_mm3,
            surface_area_mm2=surface_area,
            bounding_box_mm=bbox,
            spacing_used=spacing,
            warnings=warnings
        )

    except Exception as e:
        logger.error(f"Mesh generation failed: {e}")
        import traceback
        traceback.print_exc()
        return Mesh3DResult(
            success=False,
            output_path=None,
            vertex_count=0,
            face_count=0,
            volume_mm3=None,
            surface_area_mm2=None,
            bounding_box_mm=None,
            spacing_used=spacing,
            error_message=str(e)
        )


def _generate_mesh_vtk(
    volume: np.ndarray,
    spacing: Tuple[float, float, float],
    output_path: Optional[Path],
    output_format: str
) -> Mesh3DResult:
    """Generate mesh using VTK (fallback)."""
    import vtk
    from vtk.util import numpy_support

    # Create VTK image data
    vtk_data = vtk.vtkImageData()
    vtk_data.SetDimensions(volume.shape[2], volume.shape[1], volume.shape[0])
    vtk_data.SetSpacing(spacing[0], spacing[1], spacing[2])

    # Convert numpy to VTK array
    flat = volume.flatten(order='F')
    vtk_arr = numpy_support.numpy_to_vtk(flat, deep=True)
    vtk_data.GetPointData().SetScalars(vtk_arr)

    # Marching cubes
    mc = vtk.vtkFlyingEdges3D()
    mc.SetInputData(vtk_data)
    mc.SetValue(0, 0.5)
    mc.Update()

    mesh = mc.GetOutput()
    num_verts = mesh.GetNumberOfPoints()
    num_faces = mesh.GetNumberOfCells()

    # Save
    saved_path = None
    if output_path:
        output_path = Path(output_path)
        if output_format.lower() == 'stl':
            writer = vtk.vtkSTLWriter()
        else:
            writer = vtk.vtkPLYWriter()
        writer.SetFileName(str(output_path))
        writer.SetInputData(mesh)
        writer.Write()
        saved_path = str(output_path)

    return Mesh3DResult(
        success=True,
        output_path=saved_path,
        vertex_count=num_verts,
        face_count=num_faces,
        volume_mm3=None,
        surface_area_mm2=None,
        bounding_box_mm=None,
        spacing_used=spacing,
        warnings=["Used VTK backend - some statistics not available"]
    )


def _smooth_mesh(verts: np.ndarray, faces: np.ndarray, iterations: int) -> np.ndarray:
    """Simple Laplacian smoothing."""
    from collections import defaultdict

    # Build adjacency
    adjacency = defaultdict(set)
    for face in faces:
        for i in range(3):
            adjacency[face[i]].add(face[(i+1) % 3])
            adjacency[face[i]].add(face[(i+2) % 3])

    smoothed = verts.copy()
    for _ in range(iterations):
        new_verts = smoothed.copy()
        for i in range(len(smoothed)):
            if adjacency[i]:
                neighbors = list(adjacency[i])
                new_verts[i] = 0.5 * smoothed[i] + 0.5 * np.mean(smoothed[neighbors], axis=0)
        smoothed = new_verts

    return smoothed


def _decimate_mesh(verts: np.ndarray, faces: np.ndarray, ratio: float) -> Tuple[np.ndarray, np.ndarray]:
    """Simple mesh decimation by random face removal."""
    if ratio >= 1.0:
        return verts, faces

    target_faces = int(len(faces) * ratio)
    indices = np.random.choice(len(faces), target_faces, replace=False)
    return verts, faces[indices]


def _compute_mesh_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    """Compute mesh volume using signed tetrahedra."""
    volume = 0.0
    for face in faces:
        v0, v1, v2 = verts[face[0]], verts[face[1]], verts[face[2]]
        # Signed volume of tetrahedron with origin
        volume += np.dot(v0, np.cross(v1, v2)) / 6.0
    return abs(volume)


def _compute_surface_area(verts: np.ndarray, faces: np.ndarray) -> float:
    """Compute total surface area."""
    area = 0.0
    for face in faces:
        v0, v1, v2 = verts[face[0]], verts[face[1]], verts[face[2]]
        area += 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0))
    return area


def _compute_bounding_box(verts: np.ndarray) -> Tuple[float, float, float]:
    """Compute bounding box dimensions."""
    mins = verts.min(axis=0)
    maxs = verts.max(axis=0)
    return tuple(maxs - mins)


def _save_stl(verts: np.ndarray, faces: np.ndarray, normals: np.ndarray, path: Path):
    """Save mesh as binary STL."""
    with open(path, 'wb') as f:
        # Header (80 bytes)
        f.write(b'\0' * 80)
        # Number of triangles
        f.write(np.uint32(len(faces)).tobytes())
        # Triangles
        for i, face in enumerate(faces):
            # Normal
            if normals is not None and len(normals) > i:
                n = normals[i] if normals.ndim == 2 else normals[face[0]]
            else:
                v0, v1, v2 = verts[face[0]], verts[face[1]], verts[face[2]]
                n = np.cross(v1 - v0, v2 - v0)
                n = n / (np.linalg.norm(n) + 1e-10)
            f.write(np.float32(n).tobytes())
            # Vertices
            for vi in face:
                f.write(np.float32(verts[vi]).tobytes())
            # Attribute byte count
            f.write(np.uint16(0).tobytes())


def _save_obj(verts: np.ndarray, faces: np.ndarray, path: Path):
    """Save mesh as OBJ."""
    with open(path, 'w') as f:
        f.write("# Generated by AutoScanAI mask_to_mesh\n")
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            # OBJ uses 1-based indexing
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")


def _save_ply(verts: np.ndarray, faces: np.ndarray, path: Path):
    """Save mesh as PLY."""
    with open(path, 'w') as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(verts)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write(f"element face {len(faces)}\n")
        f.write("property list uchar int vertex_indices\n")
        f.write("end_header\n")
        for v in verts:
            f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            f.write(f"3 {face[0]} {face[1]} {face[2]}\n")


def get_3d_status_report(
    masks: Union[np.ndarray, List[np.ndarray], None],
    pixel_spacing_mm: Tuple[float, float],
    slice_thickness_mm: Optional[float],
    source_path: str = "unknown"
) -> str:
    """
    Generate a detailed report on 3D mesh generation eligibility.

    Args:
        masks: 3D mask array or list of 2D masks
        pixel_spacing_mm: (x, y) pixel spacing
        slice_thickness_mm: z spacing (None if unknown)
        source_path: Path to source file for reference

    Returns:
        Human-readable status report
    """
    lines = [
        "=" * 60,
        "3D MESH GENERATION STATUS REPORT",
        "=" * 60,
        f"Source: {source_path}",
        "",
        "--- Spatial Metadata ---"
    ]

    # Spacing info
    lines.append(f"  Pixel spacing (x, y): {pixel_spacing_mm[0]:.4f} x {pixel_spacing_mm[1]:.4f} mm")

    if slice_thickness_mm is not None:
        lines.append(f"  Slice thickness (z):  {slice_thickness_mm:.4f} mm")
        lines.append(f"  Voxel volume:         {pixel_spacing_mm[0] * pixel_spacing_mm[1] * slice_thickness_mm:.6f} mm³")
    else:
        lines.append("  Slice thickness (z):  UNKNOWN")
        lines.append("  Voxel volume:         CANNOT COMPUTE")

    lines.append("")
    lines.append("--- Validity Check ---")

    # Spacing validity
    valid_spacing = (
        pixel_spacing_mm[0] > 0 and
        pixel_spacing_mm[1] > 0 and
        slice_thickness_mm is not None and
        slice_thickness_mm > 0
    )

    if valid_spacing:
        lines.append("  [PASS] Spatial metadata is valid for 3D reconstruction")
    else:
        lines.append("  [FAIL] Spatial metadata NOT valid for 3D")
        if slice_thickness_mm is None:
            lines.append("         - Slice thickness is unknown")
        elif slice_thickness_mm <= 0:
            lines.append(f"         - Invalid slice thickness: {slice_thickness_mm}")
        if pixel_spacing_mm[0] <= 0 or pixel_spacing_mm[1] <= 0:
            lines.append(f"         - Invalid pixel spacing: {pixel_spacing_mm}")

    # Mask data check
    lines.append("")
    lines.append("--- Mask Data Check ---")

    if masks is None:
        lines.append("  [FAIL] No mask data provided")
        eligible = False
    else:
        if isinstance(masks, list):
            if len(masks) == 0:
                lines.append("  [FAIL] Empty mask list")
                eligible = False
            else:
                masks = np.stack(masks, axis=0)

        if isinstance(masks, np.ndarray):
            lines.append(f"  Shape: {masks.shape}")
            num_slices = masks.shape[0]
            lines.append(f"  Total slices: {num_slices}")

            # Count slices with masks
            slices_with_mask = []
            for i in range(num_slices):
                pixels = np.sum(masks[i] > 0)
                if pixels >= 10:
                    slices_with_mask.append((i, pixels))

            lines.append(f"  Slices with mask data: {len(slices_with_mask)}")

            if len(slices_with_mask) > 0:
                lines.append(f"  Mask slice indices: {[s[0] for s in slices_with_mask[:10]]}{'...' if len(slices_with_mask) > 10 else ''}")

                # Find contiguous runs
                indices = [s[0] for s in slices_with_mask]
                max_run = 1
                current_run = 1
                for i in range(1, len(indices)):
                    if indices[i] == indices[i-1] + 1:
                        current_run += 1
                        max_run = max(max_run, current_run)
                    else:
                        current_run = 1
                max_run = max(max_run, current_run) if indices else 0

                lines.append(f"  Longest contiguous run: {max_run} slices")

                if max_run >= 3:
                    lines.append("  [PASS] Sufficient contiguous slices for 3D")
                else:
                    lines.append("  [FAIL] Need at least 3 contiguous slices")
            else:
                lines.append("  [FAIL] No slices contain significant mask data")

            # Full eligibility check
            eligibility = check_3d_eligibility(
                masks, pixel_spacing_mm, slice_thickness_mm,
                valid_for_3d=valid_spacing
            )
            eligible = eligibility.eligible
        else:
            lines.append("  [FAIL] Invalid mask data type")
            eligible = False

    # Final verdict
    lines.append("")
    lines.append("=" * 60)
    if eligible:
        lines.append("VERDICT: 3D MESH GENERATION IS AVAILABLE")
        lines.append("")
        lines.append("You can generate a 3D mesh from this data.")
    else:
        lines.append("VERDICT: 3D MESH GENERATION NOT AVAILABLE")
        lines.append("")
        lines.append("Reasons:")
        if not valid_spacing:
            lines.append("  - Missing or invalid spatial metadata")
        if masks is None:
            lines.append("  - No mask data provided")
        elif eligible is False:  # We have masks but still not eligible
            for reason in eligibility.reasons if 'eligibility' in dir() else []:
                lines.append(f"  - {reason}")

    lines.append("=" * 60)

    return "\n".join(lines)

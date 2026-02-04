#!/usr/bin/env python3
"""
Mesh Quality Metrics Module

Computes quality metrics for 3D meshes and writes them to JSON files
for traceability and quality assurance in clinical pipelines.

Metrics computed:
- Bounding box (min/max coordinates, extents in mm)
- Triangle count
- Vertex count
- Connected component count
- Surface area (sum of triangle areas)
- Volume (for watertight meshes)

Author: AutoScanAI Team
"""

import numpy as np
import json
from pathlib import Path
from typing import Dict, Tuple, Optional, List, Union
from datetime import datetime


def compute_mesh_bbox(vertices: np.ndarray) -> Dict:
    """
    Compute bounding box of mesh vertices.

    Args:
        vertices: (N, 3) array of vertex coordinates

    Returns:
        Dictionary with:
        - min: [x_min, y_min, z_min]
        - max: [x_max, y_max, z_max]
        - extent: [x_extent, y_extent, z_extent] in same units as vertices
        - center: [cx, cy, cz]
    """
    if len(vertices) == 0:
        return {
            'min': [0.0, 0.0, 0.0],
            'max': [0.0, 0.0, 0.0],
            'extent': [0.0, 0.0, 0.0],
            'center': [0.0, 0.0, 0.0]
        }

    v_min = vertices.min(axis=0)
    v_max = vertices.max(axis=0)
    extent = v_max - v_min
    center = (v_min + v_max) / 2

    return {
        'min': v_min.tolist(),
        'max': v_max.tolist(),
        'extent': extent.tolist(),
        'center': center.tolist()
    }


def compute_triangle_count(faces: np.ndarray) -> int:
    """
    Count triangles in mesh.

    Args:
        faces: (M, 3) array of face indices

    Returns:
        Number of triangles
    """
    return len(faces) if faces is not None else 0


def compute_vertex_count(vertices: np.ndarray) -> int:
    """
    Count vertices in mesh.

    Args:
        vertices: (N, 3) array of vertex coordinates

    Returns:
        Number of vertices
    """
    return len(vertices) if vertices is not None else 0


def compute_component_count(vertices: np.ndarray, faces: np.ndarray) -> int:
    """
    Count connected components in mesh using graph connectivity.

    Uses union-find algorithm for efficiency.

    Args:
        vertices: (N, 3) array of vertex coordinates
        faces: (M, 3) array of face indices

    Returns:
        Number of connected components
    """
    if len(vertices) == 0 or len(faces) == 0:
        return 0

    n_vertices = len(vertices)

    # Union-find data structure
    parent = list(range(n_vertices))
    rank = [0] * n_vertices

    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])  # Path compression
        return parent[x]

    def union(x, y):
        rx, ry = find(x), find(y)
        if rx == ry:
            return
        # Union by rank
        if rank[rx] < rank[ry]:
            parent[rx] = ry
        elif rank[rx] > rank[ry]:
            parent[ry] = rx
        else:
            parent[ry] = rx
            rank[rx] += 1

    # Connect vertices that share faces
    for face in faces:
        union(face[0], face[1])
        union(face[1], face[2])
        union(face[0], face[2])

    # Count unique roots
    roots = set(find(i) for i in range(n_vertices))
    return len(roots)


def compute_surface_area(vertices: np.ndarray, faces: np.ndarray) -> float:
    """
    Compute total surface area of mesh (sum of triangle areas).

    Args:
        vertices: (N, 3) array of vertex coordinates
        faces: (M, 3) array of face indices

    Returns:
        Total surface area in square units (e.g., mm^2 if vertices in mm)
    """
    if len(vertices) == 0 or len(faces) == 0:
        return 0.0

    total_area = 0.0
    for face in faces:
        v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
        # Triangle area = 0.5 * |cross(v1-v0, v2-v0)|
        edge1 = v1 - v0
        edge2 = v2 - v0
        cross = np.cross(edge1, edge2)
        area = 0.5 * np.linalg.norm(cross)
        total_area += area

    return float(total_area)


def compute_volume(vertices: np.ndarray, faces: np.ndarray) -> Optional[float]:
    """
    Compute enclosed volume of mesh (only valid for watertight meshes).

    Uses the signed volume method: sum of signed tetrahedra volumes
    formed by each triangle and the origin.

    Args:
        vertices: (N, 3) array of vertex coordinates
        faces: (M, 3) array of face indices

    Returns:
        Volume in cubic units, or None if computation fails
    """
    if len(vertices) == 0 or len(faces) == 0:
        return None

    try:
        total_volume = 0.0
        for face in faces:
            v0, v1, v2 = vertices[face[0]], vertices[face[1]], vertices[face[2]]
            # Signed volume of tetrahedron with origin
            # V = (1/6) * v0 . (v1 x v2)
            signed_vol = np.dot(v0, np.cross(v1, v2)) / 6.0
            total_volume += signed_vol

        # Return absolute value (sign depends on normal orientation)
        return float(abs(total_volume))
    except Exception:
        return None


def compute_all_mesh_metrics(
    vertices: np.ndarray,
    faces: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    iso_value: float = 0.5
) -> Dict:
    """
    Compute all mesh quality metrics.

    Args:
        vertices: (N, 3) array of vertex coordinates (in mm if spacing applied)
        faces: (M, 3) array of face indices
        spacing: Voxel spacing used for mesh generation
        iso_value: Isosurface value used

    Returns:
        Dictionary with all metrics
    """
    bbox = compute_mesh_bbox(vertices)
    n_triangles = compute_triangle_count(faces)
    n_vertices = compute_vertex_count(vertices)
    n_components = compute_component_count(vertices, faces)
    surface_area = compute_surface_area(vertices, faces)
    volume = compute_volume(vertices, faces)

    return {
        'n_vertices': n_vertices,
        'n_triangles': n_triangles,
        'n_components': n_components,
        'bbox': bbox,
        'surface_area_mm2': surface_area,
        'volume_mm3': volume,
        'spacing': list(spacing),
        'iso_value': iso_value,
        'is_empty': n_triangles == 0,
        'timestamp': datetime.now().isoformat()
    }


def write_mesh_metrics_json(
    metrics: Dict,
    output_path: Union[str, Path],
    mesh_path: Optional[Union[str, Path]] = None
) -> Path:
    """
    Write mesh metrics to JSON file.

    Args:
        metrics: Dictionary of mesh metrics
        output_path: Path to write JSON (typically mesh_path.with_suffix('.metrics.json'))
        mesh_path: Optional path to associated mesh file (for reference in JSON)

    Returns:
        Path to written JSON file
    """
    output_path = Path(output_path)

    # Add mesh path reference if provided
    if mesh_path is not None:
        metrics['mesh_file'] = str(Path(mesh_path).name)

    # Write JSON with nice formatting
    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    return output_path


def save_mesh_with_metrics(
    vertices: np.ndarray,
    faces: np.ndarray,
    mesh_path: Union[str, Path],
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    iso_value: float = 0.5,
    save_mesh_func=None
) -> Tuple[Path, Path]:
    """
    Save mesh file and compute+write metrics JSON.

    This is a convenience function that combines mesh saving with
    metrics computation and JSON writing.

    Args:
        vertices: (N, 3) array of vertex coordinates
        faces: (M, 3) array of face indices
        mesh_path: Path to save mesh file
        spacing: Voxel spacing used
        iso_value: Isosurface value used
        save_mesh_func: Optional function(vertices, faces, path) to save mesh.
                       If None, mesh is not saved, only metrics.

    Returns:
        Tuple of (mesh_path, metrics_json_path)
    """
    mesh_path = Path(mesh_path)

    # Compute metrics
    metrics = compute_all_mesh_metrics(vertices, faces, spacing, iso_value)

    # Save mesh if function provided
    if save_mesh_func is not None:
        save_mesh_func(vertices, faces, mesh_path)

    # Write metrics JSON
    metrics_path = mesh_path.with_suffix(mesh_path.suffix + '.metrics.json')
    write_mesh_metrics_json(metrics, metrics_path, mesh_path)

    return mesh_path, metrics_path


def print_mesh_metrics_summary(metrics: Dict, prefix: str = "") -> None:
    """
    Print a human-readable summary of mesh metrics.

    Args:
        metrics: Dictionary from compute_all_mesh_metrics
        prefix: Optional prefix for each line
    """
    print(f"{prefix}Mesh Quality Metrics:")
    print(f"{prefix}  Vertices: {metrics['n_vertices']}")
    print(f"{prefix}  Triangles: {metrics['n_triangles']}")
    print(f"{prefix}  Components: {metrics['n_components']}")

    bbox = metrics['bbox']
    print(f"{prefix}  Bounding Box:")
    print(f"{prefix}    X: [{bbox['min'][0]:.2f}, {bbox['max'][0]:.2f}] mm (extent: {bbox['extent'][0]:.2f})")
    print(f"{prefix}    Y: [{bbox['min'][1]:.2f}, {bbox['max'][1]:.2f}] mm (extent: {bbox['extent'][1]:.2f})")
    print(f"{prefix}    Z: [{bbox['min'][2]:.2f}, {bbox['max'][2]:.2f}] mm (extent: {bbox['extent'][2]:.2f})")

    print(f"{prefix}  Surface Area: {metrics['surface_area_mm2']:.2f} mm^2")
    if metrics['volume_mm3'] is not None:
        print(f"{prefix}  Volume: {metrics['volume_mm3']:.2f} mm^3")
    print(f"{prefix}  Spacing: {metrics['spacing']}")
    print(f"{prefix}  Is Empty: {metrics['is_empty']}")

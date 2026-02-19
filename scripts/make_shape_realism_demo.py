#!/usr/bin/env python3
"""
Shape Realism Demo Generator

Generates side-by-side comparison of:
  A) Synthetic ellipsoid tumor (baseline)
  B) SDF-extruded tumor from irregular 2D mask

Outputs for each tumor:
  - Middle Z-slice PNG
  - Z max-projection PNG
  - Mesh file (OBJ)
  - Summary metrics table

All outputs are deterministic (fixed seeds, no GPU).

Usage:
    python scripts/make_shape_realism_demo.py
    python scripts/make_shape_realism_demo.py --dry-run  # Skip file writes

Author: AutoScanAI Team
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Fixed random seed for determinism
RANDOM_SEED = 42

# Volume parameters
VOLUME_SIZE = 64
NUM_SLICES = 32
SPACING = (1.0, 1.0, 1.0)  # mm


# =============================================================================
# TUMOR GENERATION FUNCTIONS
# =============================================================================

def create_synthetic_ellipsoid(
    size: int = 64,
    radii: tuple = (15, 12, 8),
    center: tuple = None
) -> np.ndarray:
    """
    Create a synthetic 3D ellipsoid mask.

    Args:
        size: Volume size (size x size x size)
        radii: (rx, ry, rz) radii of the ellipsoid
        center: (cx, cy, cz) center, defaults to volume center

    Returns:
        3D boolean mask
    """
    if center is None:
        center = (size // 2, size // 2, size // 2)

    mask = np.zeros((size, size, size), dtype=bool)
    rx, ry, rz = radii
    cx, cy, cz = center

    # Vectorized computation for speed
    z, y, x = np.ogrid[:size, :size, :size]
    val = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 + ((z - cz) / rz) ** 2
    mask = val < 1.0

    return mask


def create_irregular_2d_mask(size: int = 64) -> np.ndarray:
    """
    Create an irregular (L-shaped with protrusions) 2D tumor mask.

    This mask has features that CANNOT be reproduced by simple ellipsoid:
    - L-shaped main body
    - Protrusions
    - Non-convex boundary

    Args:
        size: Image size (size x size)

    Returns:
        2D boolean mask
    """
    mask = np.zeros((size, size), dtype=bool)

    # L-shaped main body
    mask[15:45, 20:30] = True  # Vertical bar
    mask[35:45, 20:45] = True  # Horizontal bar

    # Add protrusion (makes it clearly non-ellipsoidal)
    mask[20:28, 30:38] = True

    # Add small bump
    mask[25:30, 38:42] = True

    return mask


def create_simple_depth_map(size: int = 64) -> np.ndarray:
    """Create a simple depth map with slight variation."""
    np.random.seed(RANDOM_SEED)
    x, y = np.meshgrid(np.linspace(0, 1, size), np.linspace(0, 1, size))
    depth = 0.5 + 0.1 * np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)
    return depth.astype(np.float32)


def generate_sdf_tumor(size: int = 64, num_slices: int = 32) -> np.ndarray:
    """
    Generate SDF-extruded tumor from irregular 2D mask.

    Args:
        size: XY dimension size
        num_slices: Z dimension size

    Returns:
        3D boolean mask
    """
    from sdf_tumor_extruder import SDFTumorExtruder

    tumor_2d = create_irregular_2d_mask(size=size)
    depth_map = create_simple_depth_map(size=size)

    extruder = SDFTumorExtruder()
    tumor_3d = extruder.extrude(
        tumor_mask_2d=tumor_2d,
        depth_map=depth_map,
        num_slices=num_slices,
        spacing=SPACING
    )

    return tumor_3d


# =============================================================================
# METRIC COMPUTATION
# =============================================================================

def compute_tumor_metrics(mask_3d: np.ndarray, name: str) -> dict:
    """
    Compute all geometry metrics for a tumor mask.

    Args:
        mask_3d: 3D boolean mask
        name: Tumor name for display

    Returns:
        Dictionary with all metrics
    """
    from geometry_metrics import (
        tumor_irregularity_score,
        compute_compactness,
        compute_surface_roughness,
        compute_surface_area
    )

    # Basic stats
    volume_voxels = int(mask_3d.sum())
    voxel_volume = SPACING[0] * SPACING[1] * SPACING[2]
    volume_mm3 = volume_voxels * voxel_volume

    # Z-extent
    slices_with_tumor = np.any(mask_3d, axis=(0, 1))
    z_extent = int(slices_with_tumor.sum())

    # Geometry metrics
    irregularity = tumor_irregularity_score(mask_3d, spacing=SPACING)
    compactness = compute_compactness(mask_3d, spacing=SPACING)
    roughness = compute_surface_roughness(mask_3d, spacing=SPACING)
    surface_area = compute_surface_area(mask_3d, spacing=SPACING)

    return {
        'name': name,
        'volume_voxels': volume_voxels,
        'volume_mm3': volume_mm3,
        'z_extent': z_extent,
        'irregularity': irregularity,
        'compactness': compactness,
        'roughness': roughness,
        'surface_area': surface_area
    }


# =============================================================================
# VISUALIZATION FUNCTIONS
# =============================================================================

def save_middle_z_slice(mask_3d: np.ndarray, output_path: Path, title: str) -> None:
    """Save middle Z-slice as PNG."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Find middle slice with content
    slices_with_tumor = np.any(mask_3d, axis=(0, 1))
    z_indices = np.where(slices_with_tumor)[0]

    if len(z_indices) > 0:
        middle_z = z_indices[len(z_indices) // 2]
    else:
        middle_z = mask_3d.shape[2] // 2

    slice_img = mask_3d[:, :, middle_z]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(slice_img.T, cmap='gray', origin='lower')
    ax.set_title(f'{title}\nMiddle Z-slice (z={middle_z})')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_aspect('equal')

    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()


def save_z_max_projection(mask_3d: np.ndarray, output_path: Path, title: str) -> None:
    """Save Z-axis maximum intensity projection as PNG."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    max_proj = np.max(mask_3d, axis=2)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(max_proj.T, cmap='gray', origin='lower')
    ax.set_title(f'{title}\nZ-axis Max Projection')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_aspect('equal')

    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()


def save_mesh_obj(mask_3d: np.ndarray, output_path: Path) -> bool:
    """
    Save tumor mesh as OBJ file using marching cubes.

    Args:
        mask_3d: 3D boolean mask
        output_path: Path to save OBJ file

    Returns:
        True if successful, False otherwise
    """
    try:
        from skimage.measure import marching_cubes
    except ImportError:
        return False

    if not mask_3d.any():
        return False

    try:
        verts, faces, normals, _ = marching_cubes(
            mask_3d.astype(np.float32),
            level=0.5,
            spacing=SPACING
        )
    except (ValueError, RuntimeError):
        return False

    if len(faces) == 0:
        return False

    # Write OBJ file
    with open(output_path, 'w') as f:
        f.write(f"# Shape Realism Demo - Tumor Mesh\n")
        f.write(f"# Vertices: {len(verts)}, Faces: {len(faces)}\n\n")

        # Write vertices
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

        # Write normals
        for n in normals:
            f.write(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")

        # Write faces (OBJ uses 1-based indexing)
        for face in faces:
            f.write(f"f {face[0]+1}//{face[0]+1} {face[1]+1}//{face[1]+1} {face[2]+1}//{face[2]+1}\n")

    return True


# =============================================================================
# OUTPUT FUNCTIONS
# =============================================================================

def create_readme(output_dir: Path, metrics_ellipsoid: dict, metrics_sdf: dict) -> None:
    """Create README.txt explaining the demo outputs."""
    readme_path = output_dir / "README.txt"

    content = f"""Shape Realism Demo Output
========================

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

This folder contains a side-by-side comparison of two 3D tumor generation methods:

1. ELLIPSOID (Baseline)
   - Synthetic perfect ellipsoid
   - Represents "worst case" over-smoothing
   - Files: ellipsoid_*.png, ellipsoid.obj

2. SDF-EXTRUDED (Improved)
   - Generated from irregular L-shaped 2D mask using SDF extrusion
   - Preserves boundary shape features
   - Files: sdf_tumor_*.png, sdf_tumor.obj

FILES:
------
ellipsoid_middle_z.png    - Middle Z-slice of ellipsoid tumor
ellipsoid_z_max_proj.png  - Z-axis max projection of ellipsoid
ellipsoid.obj             - 3D mesh of ellipsoid tumor

sdf_tumor_middle_z.png    - Middle Z-slice of SDF tumor
sdf_tumor_z_max_proj.png  - Z-axis max projection of SDF tumor
sdf_tumor.obj             - 3D mesh of SDF tumor

METRICS COMPARISON:
-------------------
                        Ellipsoid       SDF Tumor
Volume (voxels):        {metrics_ellipsoid['volume_voxels']:>8}        {metrics_sdf['volume_voxels']:>8}
Volume (mm^3):          {metrics_ellipsoid['volume_mm3']:>8.1f}        {metrics_sdf['volume_mm3']:>8.1f}
Z-extent (slices):      {metrics_ellipsoid['z_extent']:>8}        {metrics_sdf['z_extent']:>8}
Irregularity Score:     {metrics_ellipsoid['irregularity']:>8.4f}        {metrics_sdf['irregularity']:>8.4f}
Compactness:            {metrics_ellipsoid['compactness']:>8.4f}        {metrics_sdf['compactness']:>8.4f}
Surface Roughness:      {metrics_ellipsoid['roughness']:>8.4f}        {metrics_sdf['roughness']:>8.4f}

KEY INSIGHT:
------------
The SDF tumor has HIGHER irregularity score ({metrics_sdf['irregularity']:.4f} > {metrics_ellipsoid['irregularity']:.4f}),
demonstrating that the SDF extrusion method preserves shape features
rather than collapsing into an ellipsoidal blob.

Lower compactness and higher roughness for SDF tumor also indicate
more complex, realistic tumor geometry.

REPRODUCIBILITY:
----------------
All outputs are deterministic (random seed: {RANDOM_SEED}).
Running the script again will produce identical results.

To regenerate:
    python scripts/make_shape_realism_demo.py
"""
    with open(readme_path, 'w') as f:
        f.write(content)


def print_metrics_table(metrics_ellipsoid: dict, metrics_sdf: dict) -> None:
    """Print formatted comparison table to console."""
    print("\n" + "=" * 70)
    print("SHAPE REALISM DEMO - METRICS COMPARISON")
    print("=" * 70)
    print(f"\n{'Metric':<25} {'Ellipsoid':>15} {'SDF Tumor':>15} {'Diff':>12}")
    print("-" * 70)

    # Volume
    print(f"{'Volume (voxels)':<25} {metrics_ellipsoid['volume_voxels']:>15} {metrics_sdf['volume_voxels']:>15}")
    print(f"{'Volume (mm^3)':<25} {metrics_ellipsoid['volume_mm3']:>15.1f} {metrics_sdf['volume_mm3']:>15.1f}")

    # Z-extent
    print(f"{'Z-extent (slices)':<25} {metrics_ellipsoid['z_extent']:>15} {metrics_sdf['z_extent']:>15}")

    # Irregularity (key metric)
    diff_irreg = metrics_sdf['irregularity'] - metrics_ellipsoid['irregularity']
    print(f"{'Irregularity Score':<25} {metrics_ellipsoid['irregularity']:>15.4f} {metrics_sdf['irregularity']:>15.4f} {diff_irreg:>+12.4f}")

    # Compactness
    diff_comp = metrics_sdf['compactness'] - metrics_ellipsoid['compactness']
    print(f"{'Compactness (sphericity)':<25} {metrics_ellipsoid['compactness']:>15.4f} {metrics_sdf['compactness']:>15.4f} {diff_comp:>+12.4f}")

    # Roughness
    diff_rough = metrics_sdf['roughness'] - metrics_ellipsoid['roughness']
    print(f"{'Surface Roughness':<25} {metrics_ellipsoid['roughness']:>15.4f} {metrics_sdf['roughness']:>15.4f} {diff_rough:>+12.4f}")

    # Surface area
    print(f"{'Surface Area (mm^2)':<25} {metrics_ellipsoid['surface_area']:>15.2f} {metrics_sdf['surface_area']:>15.2f}")

    print("-" * 70)

    # Interpretation
    if metrics_sdf['irregularity'] > metrics_ellipsoid['irregularity']:
        print("\n[OK] SDF tumor has HIGHER irregularity than ellipsoid")
        print("     -> Shape features are preserved, not collapsed to ellipsoid")
    else:
        print("\n[WARNING] SDF tumor has LOWER irregularity than ellipsoid")
        print("          -> May indicate over-smoothing problem")

    print("=" * 70)


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def run_demo(dry_run: bool = False) -> dict:
    """
    Run the shape realism demo.

    Args:
        dry_run: If True, compute metrics but don't save files

    Returns:
        Dictionary with results for testing
    """
    print("\n" + "=" * 70)
    print("SHAPE REALISM DEMO GENERATOR")
    print("=" * 70)
    print(f"Volume size: {VOLUME_SIZE}x{VOLUME_SIZE}x{NUM_SLICES}")
    print(f"Spacing: {SPACING} mm")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Dry run: {dry_run}")
    print("=" * 70)

    # Set random seed for determinism
    np.random.seed(RANDOM_SEED)

    # -------------------------------------------------------------------------
    # Generate tumors
    # -------------------------------------------------------------------------
    print("\n[1/4] Generating tumors...")

    # Ellipsoid
    print("  - Creating synthetic ellipsoid...")
    ellipsoid = create_synthetic_ellipsoid(
        size=NUM_SLICES,  # Use NUM_SLICES for all dims to match SDF tumor z-dim
        radii=(10, 8, 6),
        center=(NUM_SLICES // 2, NUM_SLICES // 2, NUM_SLICES // 2)
    )
    print(f"    Shape: {ellipsoid.shape}, Voxels: {ellipsoid.sum()}")

    # SDF tumor
    print("  - Creating SDF-extruded tumor from irregular mask...")
    sdf_tumor = generate_sdf_tumor(size=VOLUME_SIZE, num_slices=NUM_SLICES)
    print(f"    Shape: {sdf_tumor.shape}, Voxels: {sdf_tumor.sum()}")

    # -------------------------------------------------------------------------
    # Compute metrics
    # -------------------------------------------------------------------------
    print("\n[2/4] Computing metrics...")

    metrics_ellipsoid = compute_tumor_metrics(ellipsoid, "Ellipsoid")
    metrics_sdf = compute_tumor_metrics(sdf_tumor, "SDF Tumor")

    print(f"  - Ellipsoid irregularity: {metrics_ellipsoid['irregularity']:.4f}")
    print(f"  - SDF tumor irregularity: {metrics_sdf['irregularity']:.4f}")

    # Print comparison table
    print_metrics_table(metrics_ellipsoid, metrics_sdf)

    # -------------------------------------------------------------------------
    # Save outputs (unless dry run)
    # -------------------------------------------------------------------------
    output_dir = None
    if not dry_run:
        print("\n[3/4] Saving outputs...")

        # Create timestamped output directory
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = Path(__file__).parent.parent / "outputs" / "shape_realism_demo" / timestamp
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"  Output directory: {output_dir}")

        # Save ellipsoid visualizations
        print("  - Saving ellipsoid outputs...")
        save_middle_z_slice(ellipsoid, output_dir / "ellipsoid_middle_z.png", "Ellipsoid")
        save_z_max_projection(ellipsoid, output_dir / "ellipsoid_z_max_proj.png", "Ellipsoid")
        mesh_ok = save_mesh_obj(ellipsoid, output_dir / "ellipsoid.obj")
        print(f"    Mesh saved: {mesh_ok}")

        # Save SDF tumor visualizations
        print("  - Saving SDF tumor outputs...")
        save_middle_z_slice(sdf_tumor, output_dir / "sdf_tumor_middle_z.png", "SDF Tumor")
        save_z_max_projection(sdf_tumor, output_dir / "sdf_tumor_z_max_proj.png", "SDF Tumor")
        mesh_ok = save_mesh_obj(sdf_tumor, output_dir / "sdf_tumor.obj")
        print(f"    Mesh saved: {mesh_ok}")

        # Create README
        print("  - Creating README.txt...")
        create_readme(output_dir, metrics_ellipsoid, metrics_sdf)

        # List created files
        print("\n  Created files:")
        for f in sorted(output_dir.iterdir()):
            size_kb = f.stat().st_size / 1024
            print(f"    - {f.name} ({size_kb:.1f} KB)")
    else:
        print("\n[3/4] Skipping file outputs (dry run)")

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    print("\n[4/4] Summary")
    print("=" * 70)

    result = {
        'ellipsoid': ellipsoid,
        'sdf_tumor': sdf_tumor,
        'metrics_ellipsoid': metrics_ellipsoid,
        'metrics_sdf': metrics_sdf,
        'output_dir': output_dir,
        'sdf_more_irregular': metrics_sdf['irregularity'] > metrics_ellipsoid['irregularity']
    }

    if result['sdf_more_irregular']:
        print("[SUCCESS] SDF tumor is more irregular than ellipsoid")
        print("          Shape realism improvement CONFIRMED")
    else:
        print("[WARNING] SDF tumor is NOT more irregular than ellipsoid")
        print("          This may indicate a problem with the extrusion")

    if output_dir:
        print(f"\nOutputs saved to: {output_dir}")
        print("\nTo view meshes, use any 3D viewer (Blender, MeshLab, etc.)")

    print("=" * 70)

    return result


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Generate shape realism demo comparing ellipsoid vs SDF tumor"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute metrics but don't save files"
    )
    args = parser.parse_args()

    result = run_demo(dry_run=args.dry_run)

    # Exit with error if SDF is not more irregular
    if not result['sdf_more_irregular']:
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

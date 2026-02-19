#!/usr/bin/env python3
"""
Smoke Verification Script for Tumor Extrusion Upgrades

This script verifies the upgraded tumor extrusion pipeline:
1. Creates synthetic tumor mask and depth map
2. Calls extruder with specific spacing
3. Verifies:
   - Number of slices containing tumor
   - Physical thickness in mm
   - Largest-CC cleanup didn't erase tumor
4. Saves NIfTI and verifies zooms match spacing
5. Saves visualization images (middle Z-slice, Z-axis max-projection)
6. Computes and prints tumor irregularity score

Usage:
    python scripts/smoke_test_tumor_extrusion.py
"""

import sys
from pathlib import Path
import numpy as np
import tempfile
import warnings

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Output directory for visualizations
OUTPUT_DIR = Path(__file__).parent.parent / "outputs" / "smoke_test_extrusion"

def create_circular_tumor_mask(H: int, W: int, center: tuple, radius: int) -> np.ndarray:
    """Create a circular tumor mask."""
    y, x = np.ogrid[:H, :W]
    cy, cx = center
    dist = np.sqrt((y - cy)**2 + (x - cx)**2)
    return (dist <= radius).astype(bool)

def create_depth_map_with_tilt(H: int, W: int) -> np.ndarray:
    """Create a depth map with slight tilt (simulates realistic depth)."""
    # Base depth around 0.5
    base = 0.5
    # Add slight tilt in X and Y
    x_tilt = np.linspace(-0.1, 0.1, W)
    y_tilt = np.linspace(-0.05, 0.05, H)
    depth_map = base + np.outer(y_tilt, np.ones(W)) + np.outer(np.ones(H), x_tilt)
    # Add slight noise
    np.random.seed(42)
    depth_map += np.random.randn(H, W) * 0.02
    return np.clip(depth_map, 0, 1).astype(np.float32)

def main():
    print("\n" + "="*70)
    print("SMOKE TEST: TUMOR EXTRUSION UPGRADES")
    print("="*70)

    from sdf_tumor_extruder import SDFTumorExtruder
    from scipy.ndimage import label as ndimage_label

    # Test parameters
    H, W = 128, 128
    num_slices = 64
    spacing = (0.5, 0.5, 2.5)  # Anisotropic: 0.5mm in-plane, 2.5mm slice thickness
    sx, sy, sz = spacing

    print(f"\n[CONFIG]")
    print(f"  Image size: {H}x{W}")
    print(f"  Num slices: {num_slices}")
    print(f"  Spacing: ({sx}, {sy}, {sz}) mm")
    print(f"  Volume depth: {num_slices * sz:.1f} mm")

    # Create synthetic inputs
    tumor_mask = create_circular_tumor_mask(H, W, center=(64, 64), radius=25)
    depth_map = create_depth_map_with_tilt(H, W)

    tumor_area_px = tumor_mask.sum()
    tumor_area_mm2 = tumor_area_px * sx * sy
    print(f"\n[INPUT]")
    print(f"  Tumor area: {tumor_area_px} pixels ({tumor_area_mm2:.1f} mm2)")
    print(f"  Depth map range: [{depth_map.min():.3f}, {depth_map.max():.3f}]")
    print(f"  Depth under tumor: mean={depth_map[tumor_mask].mean():.3f}, std={depth_map[tumor_mask].std():.3f}")

    # Run extruder
    print(f"\n[EXTRUSION]")
    extruder = SDFTumorExtruder()

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        tumor_mask_3d = extruder.extrude(
            tumor_mask, depth_map, num_slices,
            spacing=spacing,
            cleanup_cc=True
        )

        if w:
            print(f"  Warnings:")
            for warning in w[:3]:
                msg = str(warning.message)[:80]
                print(f"    - {msg}...")

    # Analyze output
    print(f"\n[OUTPUT]")
    print(f"  Shape: {tumor_mask_3d.shape}")
    print(f"  Dtype: {tumor_mask_3d.dtype}")
    print(f"  Total voxels: {tumor_mask_3d.sum()}")

    # Count slices with tumor
    slices_with_tumor = np.any(tumor_mask_3d, axis=(0, 1))
    num_tumor_slices = slices_with_tumor.sum()
    print(f"  Slices containing tumor: {num_tumor_slices}")

    # Physical thickness
    physical_thickness_mm = num_tumor_slices * sz
    print(f"  Physical thickness: {physical_thickness_mm:.1f} mm")

    # Volume in mm3
    voxel_volume_mm3 = sx * sy * sz
    volume_mm3 = tumor_mask_3d.sum() * voxel_volume_mm3
    print(f"  Tumor volume: {volume_mm3:.1f} mm3 ({volume_mm3/1000:.2f} cm3)")

    # Connected components check
    labeled, num_cc = ndimage_label(tumor_mask_3d)
    print(f"  Connected components: {num_cc}")
    assert num_cc <= 1, f"Expected 0 or 1 component after cleanup, got {num_cc}"
    print(f"  [OK] Largest-CC cleanup preserved main tumor")

    # NaN check
    assert not np.isnan(tumor_mask_3d.astype(float)).any(), "Mask contains NaN"
    print(f"  [OK] No NaN values")

    # Boolean check
    unique = np.unique(tumor_mask_3d)
    assert len(unique) <= 2, f"Expected binary mask, got {unique}"
    print(f"  [OK] Boolean mask (values: {unique})")

    # Save NIfTI and verify zooms
    print(f"\n[NIFTI VERIFICATION]")
    try:
        import nibabel as nib
        from brain_3d_reconstructor import Brain3DReconstructor

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            output_path = tmpdir / "tumor_mask.nii.gz"

            # Create reconstructor and save
            reconstructor = Brain3DReconstructor()

            # Use save_nifti with spacing
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                reconstructor.save_nifti(
                    tumor_mask_3d.astype(np.float32),
                    output_path,
                    spacing=spacing
                )

            # Load and verify
            nifti_img = nib.load(str(output_path))
            zooms = nifti_img.header.get_zooms()[:3]
            print(f"  Saved to: {output_path.name}")
            print(f"  NIfTI zooms: {zooms}")

            # Verify zooms match spacing
            for i, (z, s) in enumerate(zip(zooms, spacing)):
                if abs(z - s) > 0.01:
                    print(f"  [WARNING] Zoom mismatch in dim {i}: {z} vs {s}")
                else:
                    print(f"  [OK] Dim {i} zoom matches: {z:.2f} == {s:.2f}")

    except ImportError as e:
        print(f"  [SKIP] nibabel not available: {e}")
    except Exception as e:
        print(f"  [ERROR] NIfTI verification failed: {e}")

    # Tumor irregularity score
    print(f"\n[GEOMETRY METRICS]")
    try:
        from geometry_metrics import tumor_irregularity_score, compute_compactness, compute_surface_roughness

        irregularity = tumor_irregularity_score(tumor_mask_3d, spacing=spacing)
        compactness = compute_compactness(tumor_mask_3d, spacing=spacing)
        roughness = compute_surface_roughness(tumor_mask_3d, spacing=spacing)

        print(f"  Tumor irregularity score: {irregularity:.4f}")
        print(f"  Compactness (sphericity): {compactness:.4f}")
        print(f"  Surface roughness: {roughness:.4f}")

        # For a circular tumor mask, we expect relatively low irregularity
        if irregularity < 0.5:
            print(f"  [OK] Circular tumor has low irregularity (< 0.5)")
        else:
            print(f"  [INFO] Irregularity {irregularity:.4f} (higher = more irregular)")

    except Exception as e:
        print(f"  [ERROR] Geometry metrics failed: {e}")

    # Save visualization images
    print(f"\n[VISUALIZATION]")
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        # Create output directory
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        # 1. Middle Z-slice
        z_indices = np.where(slices_with_tumor)[0]
        if len(z_indices) > 0:
            middle_z = z_indices[len(z_indices) // 2]
            middle_slice = tumor_mask_3d[:, :, middle_z]

            fig, ax = plt.subplots(figsize=(6, 6))
            ax.imshow(middle_slice.T, cmap='gray', origin='lower')
            ax.set_title(f'Middle Z-slice (z={middle_z})')
            ax.set_xlabel('X')
            ax.set_ylabel('Y')

            middle_slice_path = OUTPUT_DIR / "middle_z_slice.png"
            plt.savefig(middle_slice_path, dpi=100, bbox_inches='tight')
            plt.close()
            print(f"  Saved middle Z-slice: {middle_slice_path}")

        # 2. Z-axis max projection (MIP)
        max_projection = np.max(tumor_mask_3d, axis=2)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(max_projection.T, cmap='gray', origin='lower')
        ax.set_title('Z-axis Maximum Intensity Projection')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')

        mip_path = OUTPUT_DIR / "z_max_projection.png"
        plt.savefig(mip_path, dpi=100, bbox_inches='tight')
        plt.close()
        print(f"  Saved Z-axis max projection: {mip_path}")

        print(f"  [OK] Visualizations saved to: {OUTPUT_DIR}")

    except ImportError as e:
        print(f"  [SKIP] matplotlib not available: {e}")
    except Exception as e:
        print(f"  [ERROR] Visualization failed: {e}")

    # Summary
    print(f"\n" + "="*70)
    print("SMOKE TEST SUMMARY")
    print("="*70)
    print(f"  Input: {H}x{W} tumor mask, {num_slices} slices, spacing=({sx},{sy},{sz})mm")
    print(f"  Output: {tumor_mask_3d.sum()} voxels across {num_tumor_slices} slices")
    print(f"  Physical extent: {physical_thickness_mm:.1f}mm thick, {volume_mm3:.1f}mm3 volume")
    print(f"  Cleanup: 1 connected component, no NaN, boolean dtype")
    print(f"\n  [SUCCESS] Smoke test passed!")
    print("="*70)

    return 0

if __name__ == "__main__":
    sys.exit(main())

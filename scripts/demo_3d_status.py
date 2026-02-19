#!/usr/bin/env python3
"""
Demo script: 3D Mesh Generation Status

Shows whether 3D mesh generation is possible for given input data
and explains exactly why it is enabled or disabled.

Usage:
    cd /data/users/zaineb/projects/AutoScanAI2/AutoScanAI
    python scripts/demo_3d_status.py

    # Check specific NIfTI file:
    python scripts/demo_3d_status.py --file path/to/volume.nii.gz

    # Check with synthetic masks:
    python scripts/demo_3d_status.py --synthetic

    # Generate mesh if eligible:
    python scripts/demo_3d_status.py --file volume.nii.gz --generate --output tumor.stl
"""

import sys
import argparse
from pathlib import Path

# Add src to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))


def demo_synthetic_cases():
    """Demonstrate 3D eligibility with synthetic test cases."""
    import numpy as np
    from mask_to_mesh import check_3d_eligibility, get_3d_status_report

    print("\n" + "=" * 70)
    print("SYNTHETIC TEST CASES")
    print("=" * 70)

    # Case 1: Valid data - should pass
    print("\n--- Case 1: Valid 3D data (should PASS) ---")
    masks = np.zeros((20, 256, 256), dtype=np.uint8)
    # Add spherical tumor across multiple slices
    for z in range(5, 15):
        r = 30 - abs(z - 10) * 3
        if r > 0:
            y, x = np.ogrid[:256, :256]
            mask = ((x - 128)**2 + (y - 128)**2) < r**2
            masks[z] = mask.astype(np.uint8) * 255

    report = get_3d_status_report(
        masks,
        pixel_spacing_mm=(0.5, 0.5),
        slice_thickness_mm=2.0,
        source_path="synthetic_valid.nii.gz"
    )
    print(report)

    # Case 2: Missing slice thickness
    print("\n--- Case 2: Missing slice thickness (should FAIL) ---")
    report = get_3d_status_report(
        masks,
        pixel_spacing_mm=(0.5, 0.5),
        slice_thickness_mm=None,
        source_path="synthetic_no_z.nii.gz"
    )
    print(report)

    # Case 3: Only 2 slices with mask
    print("\n--- Case 3: Only 2 slices with mask (should FAIL) ---")
    sparse_masks = np.zeros((20, 256, 256), dtype=np.uint8)
    sparse_masks[5, 100:150, 100:150] = 255
    sparse_masks[10, 100:150, 100:150] = 255  # Non-contiguous!

    report = get_3d_status_report(
        sparse_masks,
        pixel_spacing_mm=(0.5, 0.5),
        slice_thickness_mm=2.0,
        source_path="synthetic_sparse.nii.gz"
    )
    print(report)

    # Case 4: Unit spacing (suspicious)
    print("\n--- Case 4: Unit spacing - possibly uncalibrated (should PASS with warning) ---")
    report = get_3d_status_report(
        masks,
        pixel_spacing_mm=(1.0, 1.0),
        slice_thickness_mm=1.0,
        source_path="synthetic_unit_spacing.nii.gz"
    )
    print(report)

    # Case 5: No mask data
    print("\n--- Case 5: No mask data (should FAIL) ---")
    empty_masks = np.zeros((20, 256, 256), dtype=np.uint8)
    report = get_3d_status_report(
        empty_masks,
        pixel_spacing_mm=(0.5, 0.5),
        slice_thickness_mm=2.0,
        source_path="synthetic_empty.nii.gz"
    )
    print(report)

    # Case 6: 3 contiguous slices (minimum)
    print("\n--- Case 6: Exactly 3 contiguous slices (should PASS) ---")
    minimal_masks = np.zeros((20, 256, 256), dtype=np.uint8)
    minimal_masks[8, 100:150, 100:150] = 255
    minimal_masks[9, 100:150, 100:150] = 255
    minimal_masks[10, 100:150, 100:150] = 255

    report = get_3d_status_report(
        minimal_masks,
        pixel_spacing_mm=(0.5, 0.5),
        slice_thickness_mm=2.0,
        source_path="synthetic_minimal.nii.gz"
    )
    print(report)


def check_real_file(file_path: str, generate: bool = False, output_path: str = None):
    """Check 3D status for a real NIfTI file."""
    import numpy as np
    from spatial_metadata import get_spatial_metadata
    from mask_to_mesh import get_3d_status_report, generate_mesh_from_masks, check_3d_eligibility

    path = Path(file_path)
    if not path.exists():
        print(f"ERROR: File not found: {path}")
        return False

    print(f"\nLoading: {path}")

    # Get spatial metadata
    meta = get_spatial_metadata(path, verbose=False)
    print(f"\n{meta.get_summary()}")

    # Load volume (as mask proxy - threshold at some value)
    try:
        import nibabel as nib
        img = nib.load(str(path))
        volume = np.asarray(img.dataobj)

        # For CAM/atlas volumes, threshold to create mask
        if volume.max() <= 1.0:
            # Normalized volume - threshold at 0.3
            masks = (volume > 0.3).astype(np.uint8)
        else:
            # Raw intensity - use Otsu or simple threshold
            threshold = volume.mean() + volume.std()
            masks = (volume > threshold).astype(np.uint8)

        print(f"\nVolume shape: {volume.shape}")
        print(f"Value range: [{volume.min():.4f}, {volume.max():.4f}]")
        print(f"Mask pixels: {np.sum(masks > 0):,}")

    except Exception as e:
        print(f"ERROR loading volume: {e}")
        return False

    # Generate status report
    report = get_3d_status_report(
        masks,
        pixel_spacing_mm=meta.pixel_spacing_mm,
        slice_thickness_mm=meta.slice_thickness_mm,
        source_path=str(path)
    )
    print(report)

    # Generate mesh if requested
    if generate:
        eligibility = check_3d_eligibility(
            masks,
            meta.pixel_spacing_mm,
            meta.slice_thickness_mm,
            valid_for_3d=meta.valid_for_3d
        )

        if not eligibility.eligible:
            print(f"\nCannot generate mesh: {'; '.join(eligibility.reasons)}")
            return False

        if output_path is None:
            output_path = path.with_suffix('.stl')

        print(f"\nGenerating mesh to: {output_path}")
        result = generate_mesh_from_masks(
            masks,
            meta.pixel_spacing_mm,
            meta.slice_thickness_mm,
            output_path=output_path
        )

        if result.success:
            print(f"\nMesh generated successfully!")
            print(f"  Vertices: {result.vertex_count:,}")
            print(f"  Faces: {result.face_count:,}")
            if result.volume_mm3:
                print(f"  Volume: {result.volume_mm3:.2f} mm³ ({result.volume_mm3/1000:.2f} cm³)")
            if result.surface_area_mm2:
                print(f"  Surface area: {result.surface_area_mm2:.2f} mm²")
            if result.bounding_box_mm:
                print(f"  Bounding box: {result.bounding_box_mm[0]:.1f} x {result.bounding_box_mm[1]:.1f} x {result.bounding_box_mm[2]:.1f} mm")
            print(f"  Saved to: {result.output_path}")
        else:
            print(f"\nMesh generation failed: {result.error_message}")
            return False

    return True


def main():
    parser = argparse.ArgumentParser(
        description="Demo: 3D mesh generation status and eligibility"
    )
    parser.add_argument(
        "--file", "-f", type=str,
        help="Path to NIfTI volume to check"
    )
    parser.add_argument(
        "--synthetic", "-s", action="store_true",
        help="Run synthetic test cases"
    )
    parser.add_argument(
        "--generate", "-g", action="store_true",
        help="Generate mesh if eligible"
    )
    parser.add_argument(
        "--output", "-o", type=str,
        help="Output path for mesh (default: input.stl)"
    )

    args = parser.parse_args()

    print("=" * 70)
    print("3D MESH GENERATION STATUS DEMO")
    print("=" * 70)
    print()
    print("This demo shows when 3D mesh generation is possible and why.")
    print("Requirements for 3D mesh generation:")
    print("  1. Valid spatial metadata (pixel spacing + slice thickness)")
    print("  2. At least 3 contiguous slices with mask data")
    print()

    if args.synthetic:
        demo_synthetic_cases()
    elif args.file:
        check_real_file(args.file, generate=args.generate, output_path=args.output)
    else:
        # Default: run synthetic and check for sample files
        demo_synthetic_cases()

        # Try to find sample files
        print("\n" + "=" * 70)
        print("CHECKING SAMPLE FILES")
        print("=" * 70)

        sample_paths = [
            ROOT / "static/outputs/Te-me_0015/brain_3d_atlas.nii.gz",
            ROOT / "static/outputs/Te-me_0072/brain_3d_atlas.nii.gz",
        ]

        for sample in sample_paths:
            if sample.exists():
                print(f"\n{'='*70}")
                check_real_file(str(sample))
                break
        else:
            print("\nNo sample NIfTI files found in static/outputs/")
            print("Use --file to check a specific file:")
            print("  python scripts/demo_3d_status.py --file path/to/volume.nii.gz")

    return 0


if __name__ == "__main__":
    sys.exit(main())

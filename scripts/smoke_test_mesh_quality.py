#!/usr/bin/env python3
"""
Smoke Test for Mesh Generation Quality

Verifies the upgraded mesh generation system:
1. Spacing-aware bounding box (vertices in mm)
2. Fail-loud on empty/degenerate volumes
3. Metrics JSON written alongside mesh files

Usage:
    python scripts/smoke_test_mesh_quality.py
"""

import sys
from pathlib import Path
import tempfile
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np


def create_ellipsoid_volume(shape: tuple, radii: tuple, center: tuple = None) -> np.ndarray:
    """Create an ellipsoid-like volume for testing."""
    H, W, D = shape
    if center is None:
        center = (H // 2, W // 2, D // 2)

    y, x, z = np.ogrid[:H, :W, :D]
    cy, cx, cz = center
    ry, rx, rz = radii

    ellipsoid = (
        ((y - cy) / ry) ** 2 +
        ((x - cx) / rx) ** 2 +
        ((z - cz) / rz) ** 2
    ) <= 1.0

    return ellipsoid.astype(np.float32)


def main():
    print("=" * 60)
    print("MESH GENERATION QUALITY SMOKE TEST")
    print("=" * 60)

    errors = []

    # Test 1: Import mesh modules
    print("\n[1/5] Importing mesh modules...")
    try:
        from flying_edges_mesh import FlyingEdgesMeshGenerator, MeshResult
        from mesh_quality import (
            compute_mesh_bbox,
            compute_all_mesh_metrics,
            write_mesh_metrics_json
        )
        print("      OK: All mesh modules imported")
    except ImportError as e:
        errors.append(f"Import error: {e}")
        print(f"      FAIL: {e}")
        print("\nSmoke test FAILED - cannot continue without imports")
        return 1

    # Test 2: Spacing-aware mesh generation
    print("\n[2/5] Testing spacing-aware mesh generation...")
    try:
        volume = create_ellipsoid_volume((64, 64, 64), radii=(15, 15, 15))
        generator = FlyingEdgesMeshGenerator(smooth_iterations=5, verbose=False)

        # Generate with anisotropic spacing
        spacing = (1.0, 1.0, 3.0)  # z is 3x thicker
        vertices, faces = generator.generate_mesh(
            volume, iso_value=0.5, spacing=spacing
        )

        # Check bounding box reflects spacing
        bbox = compute_mesh_bbox(vertices)
        z_extent = bbox['extent'][2]
        x_extent = bbox['extent'][0]
        ratio = z_extent / x_extent if x_extent > 0 else 0

        if 2.4 <= ratio <= 3.6:
            print(f"      OK: Z/X extent ratio = {ratio:.2f} (expected ~3.0)")
        else:
            errors.append(f"Z/X ratio {ratio:.2f} not in expected range [2.4, 3.6]")
            print(f"      WARN: Z/X ratio = {ratio:.2f}, expected ~3.0")
    except Exception as e:
        errors.append(f"Spacing-aware mesh: {e}")
        print(f"      FAIL: {e}")

    # Test 3: Fail-loud on empty volume
    print("\n[3/5] Testing fail-loud on empty volume...")
    try:
        empty_volume = np.zeros((32, 32, 32), dtype=np.float32)

        # strict=True should raise ValueError
        raised_error = False
        try:
            result = generator.generate_mesh_with_metadata(
                empty_volume, iso_value=0.5, strict=True
            )
        except ValueError as e:
            raised_error = True
            print(f"      OK: ValueError raised for empty volume")

        if not raised_error:
            errors.append("Expected ValueError for empty volume with strict=True")
            print("      FAIL: No ValueError raised for empty volume")

        # strict=False should return is_empty=True
        result = generator.generate_mesh_with_metadata(
            empty_volume, iso_value=0.5, strict=False
        )
        if result.is_empty:
            print(f"      OK: is_empty=True for empty volume")
        else:
            errors.append("Expected is_empty=True for empty volume")
            print("      FAIL: is_empty should be True")
    except Exception as e:
        errors.append(f"Fail-loud test: {e}")
        print(f"      FAIL: {e}")

    # Test 4: Metrics JSON written
    print("\n[4/5] Testing metrics JSON writing...")
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Generate mesh
            volume = create_ellipsoid_volume((64, 64, 64), radii=(20, 20, 20))
            spacing = (0.5, 0.5, 2.0)
            vertices, faces = generator.generate_mesh(
                volume, iso_value=0.5, spacing=spacing
            )

            mesh_path = Path(tmpdir) / "test_tumor.ply"
            metrics_path = generator.save_mesh(
                vertices, faces, mesh_path,
                spacing=spacing,
                iso_value=0.5,
                write_metrics=True
            )

            # Check files exist
            expected_metrics_path = mesh_path.with_suffix('.ply.metrics.json')
            if mesh_path.exists() and expected_metrics_path.exists():
                with open(expected_metrics_path) as f:
                    metrics = json.load(f)

                if metrics['n_triangles'] > 0 and metrics['spacing'] == list(spacing):
                    print(f"      OK: Metrics JSON written with {metrics['n_triangles']} triangles")
                else:
                    errors.append("Metrics JSON has invalid content")
                    print(f"      FAIL: Invalid metrics content")
            else:
                errors.append("Mesh or metrics file not created")
                print(f"      FAIL: Files not created")
    except Exception as e:
        errors.append(f"Metrics JSON test: {e}")
        print(f"      FAIL: {e}")

    # Test 5: Mesh quality metrics computation
    print("\n[5/5] Testing mesh quality metrics computation...")
    try:
        volume = create_ellipsoid_volume((64, 64, 64), radii=(18, 18, 18))
        spacing = (1.0, 1.0, 1.0)
        vertices, faces = generator.generate_mesh(
            volume, iso_value=0.5, spacing=spacing
        )

        metrics = compute_all_mesh_metrics(vertices, faces, spacing, iso_value=0.5)

        checks_passed = 0
        if metrics['n_vertices'] > 100:
            checks_passed += 1
        if metrics['n_triangles'] > 100:
            checks_passed += 1
        if metrics['n_components'] == 1:
            checks_passed += 1
        if metrics['surface_area_mm2'] > 1000:
            checks_passed += 1
        if not metrics['is_empty']:
            checks_passed += 1

        if checks_passed == 5:
            print(f"      OK: All metrics valid (v={metrics['n_vertices']}, "
                  f"t={metrics['n_triangles']}, area={metrics['surface_area_mm2']:.0f}mm^2)")
        else:
            errors.append(f"Only {checks_passed}/5 metric checks passed")
            print(f"      WARN: Only {checks_passed}/5 metric checks passed")
    except Exception as e:
        errors.append(f"Metrics computation: {e}")
        print(f"      FAIL: {e}")

    # Summary
    print("\n" + "=" * 60)
    print("SMOKE TEST SUMMARY")
    print("=" * 60)

    if errors:
        print(f"\nErrors ({len(errors)}):")
        for err in errors:
            print(f"  - {err}")
        print("\nSmoke test completed with issues")
        return 1
    else:
        print("\nAll smoke tests passed!")
        print("Mesh generation quality system is operational")
        return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Test Suite for Mesh Generation Quality

Tests the upgraded mesh generation for:
1. Spacing-aware bounding box (vertices in mm)
2. Fail-loud on empty/degenerate volumes
3. Metrics JSON written alongside mesh files

Usage:
    python tests/test_mesh_generation_quality.py
    pytest tests/test_mesh_generation_quality.py -v
"""

import sys
from pathlib import Path
import numpy as np
import tempfile
import warnings
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def create_ellipsoid_volume(
    shape: tuple,
    radii: tuple,
    center: tuple = None
) -> np.ndarray:
    """Create an ellipsoid-like volume for testing."""
    H, W, D = shape
    if center is None:
        center = (H // 2, W // 2, D // 2)

    y, x, z = np.ogrid[:H, :W, :D]
    cy, cx, cz = center
    ry, rx, rz = radii

    # Ellipsoid equation: (x-cx)^2/rx^2 + (y-cy)^2/ry^2 + (z-cz)^2/rz^2 <= 1
    ellipsoid = (
        ((y - cy) / ry) ** 2 +
        ((x - cx) / rx) ** 2 +
        ((z - cz) / rz) ** 2
    ) <= 1.0

    return ellipsoid.astype(np.float32)


def create_sphere_volume(shape: tuple, radius: int, center: tuple = None) -> np.ndarray:
    """Create a spherical volume for testing."""
    return create_ellipsoid_volume(shape, (radius, radius, radius), center)


def test_anisotropic_spacing_affects_bbox():
    """
    TEST 1: Verify anisotropic spacing affects bounding box extents.

    Create an ellipsoid with similar voxel radii in x/y/z.
    With spacing (1, 1, 3), z extent in mm should be ~3x larger than x extent.
    """
    print("\n" + "="*60)
    print("TEST: Anisotropic spacing affects bounding box")
    print("="*60)

    try:
        from flying_edges_mesh import FlyingEdgesMeshGenerator
        from mesh_quality import compute_mesh_bbox

        # Create volume: 64x64x64 with ~20 voxel radius sphere
        volume = create_sphere_volume((64, 64, 64), radius=20)

        generator = FlyingEdgesMeshGenerator(smooth_iterations=5, verbose=False)

        # Generate mesh with anisotropic spacing: z is 3x thicker
        spacing = (1.0, 1.0, 3.0)
        vertices, faces = generator.generate_mesh(
            volume, iso_value=0.5, spacing=spacing
        )

        # Compute bounding box
        bbox = compute_mesh_bbox(vertices)
        print(f"  Spacing: {spacing}")
        print(f"  Bounding box extents: X={bbox['extent'][0]:.2f}, Y={bbox['extent'][1]:.2f}, Z={bbox['extent'][2]:.2f} mm")

        x_extent = bbox['extent'][0]
        y_extent = bbox['extent'][1]
        z_extent = bbox['extent'][2]

        # Z extent should be approximately 3x larger due to spacing
        z_to_x_ratio = z_extent / x_extent if x_extent > 0 else 0
        print(f"  Z/X extent ratio: {z_to_x_ratio:.2f} (expected ~3.0)")

        # Allow 20% tolerance for smoothing effects
        assert 2.4 <= z_to_x_ratio <= 3.6, \
            f"Z/X ratio {z_to_x_ratio:.2f} not within expected range [2.4, 3.6]"
        print("  PASS: Z extent reflects anisotropic spacing")

        # X and Y should be similar (isotropic in xy)
        xy_ratio = y_extent / x_extent if x_extent > 0 else 0
        assert 0.8 <= xy_ratio <= 1.2, f"X/Y ratio {xy_ratio:.2f} not ~1.0"
        print("  PASS: X and Y extents are similar (isotropic)")

        return True

    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_empty_volume_fail_loud():
    """
    TEST 2: Verify empty volume handling with strict and non-strict modes.

    - strict=False: returns is_empty=True + warning
    - strict=True: raises ValueError
    """
    print("\n" + "="*60)
    print("TEST: Empty volume fail-loud")
    print("="*60)

    try:
        from flying_edges_mesh import FlyingEdgesMeshGenerator, MeshResult

        # Create empty volume
        volume = np.zeros((64, 64, 64), dtype=np.float32)

        generator = FlyingEdgesMeshGenerator(verbose=False)

        # Test non-strict mode
        print("  Testing strict=False...")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = generator.generate_mesh_with_metadata(
                volume, iso_value=0.5, spacing=(1.0, 1.0, 1.0), strict=False
            )

            assert result.is_empty, "Expected is_empty=True for zero volume"
            assert len(result.warnings) > 0, "Expected warnings for empty volume"
            print(f"    is_empty: {result.is_empty}")
            print(f"    warnings: {result.warnings[0][:60]}...")
        print("  PASS: strict=False returns empty result with warning")

        # Test strict mode
        print("  Testing strict=True...")
        raised_error = False
        try:
            result = generator.generate_mesh_with_metadata(
                volume, iso_value=0.5, spacing=(1.0, 1.0, 1.0), strict=True
            )
        except ValueError as e:
            raised_error = True
            print(f"    ValueError raised: {str(e)[:60]}...")

        assert raised_error, "Expected ValueError in strict mode for empty volume"
        print("  PASS: strict=True raises ValueError")

        # Test volume with max < iso_value
        print("  Testing max < iso_value...")
        low_volume = np.ones((64, 64, 64), dtype=np.float32) * 0.3
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = generator.generate_mesh_with_metadata(
                low_volume, iso_value=0.5, strict=False
            )
            assert result.is_empty, "Expected is_empty for max < iso_value"
        print("  PASS: Volume below iso_value returns empty")

        return True

    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_metrics_json_written():
    """
    TEST 3: Verify metrics JSON is written alongside mesh file.
    """
    print("\n" + "="*60)
    print("TEST: Metrics JSON written")
    print("="*60)

    try:
        from flying_edges_mesh import FlyingEdgesMeshGenerator

        # Create test volume
        volume = create_sphere_volume((64, 64, 64), radius=15)
        spacing = (0.5, 0.5, 2.0)

        generator = FlyingEdgesMeshGenerator(smooth_iterations=5, verbose=False)
        vertices, faces = generator.generate_mesh(volume, iso_value=0.5, spacing=spacing)

        with tempfile.TemporaryDirectory() as tmpdir:
            mesh_path = Path(tmpdir) / "tumor.ply"

            # Save mesh with metrics
            metrics_path = generator.save_mesh(
                vertices, faces, mesh_path,
                spacing=spacing,
                iso_value=0.5,
                write_metrics=True
            )

            # Check mesh file exists
            assert mesh_path.exists(), f"Mesh file not found: {mesh_path}"
            print(f"  Mesh file: {mesh_path.name} ({mesh_path.stat().st_size} bytes)")

            # Check metrics JSON exists
            expected_metrics_path = mesh_path.with_suffix('.ply.metrics.json')
            assert expected_metrics_path.exists(), f"Metrics JSON not found: {expected_metrics_path}"
            print(f"  Metrics file: {expected_metrics_path.name}")

            # Load and verify metrics content
            with open(expected_metrics_path) as f:
                metrics = json.load(f)

            print(f"  Metrics content:")
            print(f"    n_triangles: {metrics['n_triangles']}")
            print(f"    n_vertices: {metrics['n_vertices']}")
            print(f"    spacing: {metrics['spacing']}")
            print(f"    bbox extent: {[f'{e:.2f}' for e in metrics['bbox']['extent']]}")

            # Verify required fields
            assert metrics['n_triangles'] > 0, "Expected triangles > 0"
            assert metrics['n_vertices'] > 0, "Expected vertices > 0"
            assert 'bbox' in metrics, "Expected bbox in metrics"
            assert metrics['spacing'] == list(spacing), f"Spacing mismatch: {metrics['spacing']}"
            assert not metrics['is_empty'], "Expected is_empty=False"

            print("  PASS: Metrics JSON written with correct content")

        return True

    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_mesh_quality_metrics():
    """
    TEST 4: Verify mesh quality metric computations.
    """
    print("\n" + "="*60)
    print("TEST: Mesh quality metrics computation")
    print("="*60)

    try:
        from mesh_quality import (
            compute_mesh_bbox,
            compute_triangle_count,
            compute_vertex_count,
            compute_component_count,
            compute_surface_area,
            compute_all_mesh_metrics
        )
        from flying_edges_mesh import FlyingEdgesMeshGenerator

        # Create test volume
        volume = create_sphere_volume((64, 64, 64), radius=20)
        spacing = (1.0, 1.0, 1.0)

        generator = FlyingEdgesMeshGenerator(smooth_iterations=5, verbose=False)
        vertices, faces = generator.generate_mesh(volume, iso_value=0.5, spacing=spacing)

        # Test individual metrics
        bbox = compute_mesh_bbox(vertices)
        n_triangles = compute_triangle_count(faces)
        n_vertices = compute_vertex_count(vertices)
        n_components = compute_component_count(vertices, faces)
        surface_area = compute_surface_area(vertices, faces)

        print(f"  Vertices: {n_vertices}")
        print(f"  Triangles: {n_triangles}")
        print(f"  Components: {n_components}")
        print(f"  Surface area: {surface_area:.2f} mm^2")
        print(f"  Bbox extent: {[f'{e:.2f}' for e in bbox['extent']]}")

        # Verify metrics are reasonable
        assert n_vertices > 100, f"Expected >100 vertices, got {n_vertices}"
        assert n_triangles > 100, f"Expected >100 triangles, got {n_triangles}"
        assert n_components == 1, f"Expected 1 component for sphere, got {n_components}"
        assert surface_area > 1000, f"Expected surface area > 1000, got {surface_area}"

        print("  PASS: All mesh quality metrics computed correctly")

        # Test combined metrics function
        all_metrics = compute_all_mesh_metrics(vertices, faces, spacing, iso_value=0.5)
        assert 'timestamp' in all_metrics, "Expected timestamp in metrics"
        print("  PASS: compute_all_mesh_metrics works correctly")

        return True

    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_empty_mesh_metrics():
    """
    TEST 5: Verify metrics handle empty meshes gracefully.
    """
    print("\n" + "="*60)
    print("TEST: Empty mesh metrics handling")
    print("="*60)

    try:
        from mesh_quality import compute_all_mesh_metrics

        # Empty arrays
        vertices = np.zeros((0, 3), dtype=np.float32)
        faces = np.zeros((0, 3), dtype=np.int32)

        metrics = compute_all_mesh_metrics(vertices, faces)

        print(f"  n_vertices: {metrics['n_vertices']}")
        print(f"  n_triangles: {metrics['n_triangles']}")
        print(f"  is_empty: {metrics['is_empty']}")

        assert metrics['n_vertices'] == 0, "Expected 0 vertices"
        assert metrics['n_triangles'] == 0, "Expected 0 triangles"
        assert metrics['is_empty'] == True, "Expected is_empty=True"
        assert metrics['surface_area_mm2'] == 0.0, "Expected surface area 0"

        print("  PASS: Empty mesh metrics handled correctly")

        return True

    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all mesh generation quality tests."""
    print("\n" + "="*60)
    print("MESH GENERATION QUALITY TEST SUITE")
    print("="*60)

    results = {}

    results['anisotropic_spacing_bbox'] = test_anisotropic_spacing_affects_bbox()
    results['empty_volume_fail_loud'] = test_empty_volume_fail_loud()
    results['metrics_json_written'] = test_metrics_json_written()
    results['mesh_quality_metrics'] = test_mesh_quality_metrics()
    results['empty_mesh_metrics'] = test_empty_mesh_metrics()

    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)

    passed = sum(1 for v in results.values() if v)
    total = len(results)

    for test_name, result in results.items():
        status = "PASS" if result else "FAIL"
        print(f"  [{status}] {test_name}")

    print("-" * 60)
    print(f"Results: {passed}/{total} tests passed")

    if passed == total:
        print("\nAll mesh generation quality tests passed!")
        return 0
    else:
        print(f"\n{total - passed} test(s) failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())

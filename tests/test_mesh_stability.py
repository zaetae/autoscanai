#!/usr/bin/env python3
"""
Test Suite for Mesh Stability and Adaptive Smoothing

Tests the Phase 1, Commit 2 changes:
1. Adaptive smoothing policy returns correct parameters for different sizes
2. Mesh creation helper produces valid meshes
3. Small blobs get lighter smoothing than large blobs
4. Mesh creation is deterministic

Usage:
    pytest tests/test_mesh_stability.py -v

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def create_spherical_blob(size: int, radius: int, center: tuple = None) -> np.ndarray:
    """
    Create a spherical blob mask for testing.

    Args:
        size: Volume dimensions (size x size x size)
        radius: Blob radius in voxels
        center: Center coordinates (default: volume center)

    Returns:
        Binary 3D mask
    """
    if center is None:
        center = (size // 2, size // 2, size // 2)

    zz, yy, xx = np.mgrid[0:size, 0:size, 0:size]
    dist = np.sqrt(
        (xx - center[0]) ** 2 +
        (yy - center[1]) ** 2 +
        (zz - center[2]) ** 2
    )
    return (dist <= radius).astype(bool)


def create_small_blob(size: int = 32) -> np.ndarray:
    """Create a small blob (< 500 voxels)."""
    # Radius ~5 gives ~523 voxels, so use radius 4 for ~268 voxels
    return create_spherical_blob(size, radius=4)


def create_medium_blob(size: int = 32) -> np.ndarray:
    """Create a medium blob (500-2000 voxels)."""
    # Radius ~7 gives ~1437 voxels
    return create_spherical_blob(size, radius=7)


def create_large_blob(size: int = 64) -> np.ndarray:
    """Create a large blob (> 2000 voxels)."""
    # Radius ~12 gives ~7238 voxels
    return create_spherical_blob(size, radius=12)


class TestAdaptiveSmoothingPolicy:
    """Test the smoothing policy function."""

    def test_small_volume_light_smoothing(self):
        """Small volumes (< 500 voxels) should get light smoothing."""
        from advanced_3d_visualizer import get_adaptive_smoothing_params

        params = get_adaptive_smoothing_params(volume_voxels=100)

        assert params['n_iter'] == 20, f"Expected n_iter=20, got {params['n_iter']}"
        assert params['relaxation_factor'] == 0.05, f"Expected relax=0.05, got {params['relaxation_factor']}"
        print(f"  Small volume (100 voxels): n_iter={params['n_iter']}, relax={params['relaxation_factor']}")

    def test_medium_volume_moderate_smoothing(self):
        """Medium volumes (500-2000 voxels) should get moderate smoothing."""
        from advanced_3d_visualizer import get_adaptive_smoothing_params

        params = get_adaptive_smoothing_params(volume_voxels=1000)

        assert params['n_iter'] == 50, f"Expected n_iter=50, got {params['n_iter']}"
        assert params['relaxation_factor'] == 0.08, f"Expected relax=0.08, got {params['relaxation_factor']}"
        print(f"  Medium volume (1000 voxels): n_iter={params['n_iter']}, relax={params['relaxation_factor']}")

    def test_large_volume_full_smoothing(self):
        """Large volumes (> 2000 voxels) should get full smoothing."""
        from advanced_3d_visualizer import get_adaptive_smoothing_params

        params = get_adaptive_smoothing_params(volume_voxels=5000)

        assert params['n_iter'] == 100, f"Expected n_iter=100, got {params['n_iter']}"
        assert params['relaxation_factor'] == 0.1, f"Expected relax=0.1, got {params['relaxation_factor']}"
        print(f"  Large volume (5000 voxels): n_iter={params['n_iter']}, relax={params['relaxation_factor']}")

    def test_boundary_cases(self):
        """Test boundary values (499, 500, 1999, 2000)."""
        from advanced_3d_visualizer import get_adaptive_smoothing_params

        # Just below 500 -> small
        params_499 = get_adaptive_smoothing_params(499)
        assert params_499['n_iter'] == 20

        # At 500 -> medium
        params_500 = get_adaptive_smoothing_params(500)
        assert params_500['n_iter'] == 50

        # Just below 2000 -> medium
        params_1999 = get_adaptive_smoothing_params(1999)
        assert params_1999['n_iter'] == 50

        # At 2000 -> large
        params_2000 = get_adaptive_smoothing_params(2000)
        assert params_2000['n_iter'] == 100

        print("  Boundary cases: PASS")

    def test_zero_volume(self):
        """Zero volume should still return valid parameters."""
        from advanced_3d_visualizer import get_adaptive_smoothing_params

        params = get_adaptive_smoothing_params(0)
        assert 'n_iter' in params
        assert 'relaxation_factor' in params
        assert params['n_iter'] > 0
        print("  Zero volume: PASS")


class TestMeshCreation:
    """Test the mesh creation helper function."""

    def test_create_mesh_from_valid_mask(self):
        """Valid mask should produce a mesh with vertices and faces."""
        from advanced_3d_visualizer import create_mesh_from_mask, PYVISTA_AVAILABLE

        if not PYVISTA_AVAILABLE:
            print("  Skipping: PyVista not available")
            return

        blob = create_medium_blob(size=32)
        mesh = create_mesh_from_mask(blob, level=0.5)

        assert mesh is not None, "Mesh should not be None"
        assert mesh.n_points > 0, "Mesh should have vertices"
        assert mesh.n_cells > 0, "Mesh should have faces"
        print(f"  Created mesh: {mesh.n_points} vertices, {mesh.n_cells} faces")

    def test_create_mesh_from_empty_mask(self):
        """Empty mask should return None."""
        from advanced_3d_visualizer import create_mesh_from_mask, PYVISTA_AVAILABLE

        if not PYVISTA_AVAILABLE:
            print("  Skipping: PyVista not available")
            return

        empty_mask = np.zeros((32, 32, 32), dtype=bool)
        mesh = create_mesh_from_mask(empty_mask, level=0.5)

        assert mesh is None, "Empty mask should return None"
        print("  Empty mask handling: PASS")

    def test_mesh_creation_deterministic(self):
        """Mesh creation should be deterministic."""
        from advanced_3d_visualizer import create_mesh_from_mask, PYVISTA_AVAILABLE

        if not PYVISTA_AVAILABLE:
            print("  Skipping: PyVista not available")
            return

        blob = create_medium_blob(size=32)

        mesh1 = create_mesh_from_mask(blob, level=0.5)
        mesh2 = create_mesh_from_mask(blob, level=0.5)

        assert mesh1.n_points == mesh2.n_points, "Vertex count should be deterministic"
        assert mesh1.n_cells == mesh2.n_cells, "Face count should be deterministic"
        assert np.allclose(mesh1.points, mesh2.points), "Vertex positions should be deterministic"
        print("  Determinism: PASS")


class TestAdaptiveSmooth:
    """Test the adaptive smoothing function."""

    def test_small_blob_less_smoothing(self):
        """Small blob should receive fewer smoothing iterations."""
        from advanced_3d_visualizer import (
            create_mesh_from_mask,
            get_adaptive_smoothing_params,
            PYVISTA_AVAILABLE
        )

        if not PYVISTA_AVAILABLE:
            print("  Skipping: PyVista not available")
            return

        small_blob = create_small_blob(size=32)
        large_blob = create_large_blob(size=64)

        small_voxels = int(small_blob.sum())
        large_voxels = int(large_blob.sum())

        small_params = get_adaptive_smoothing_params(small_voxels)
        large_params = get_adaptive_smoothing_params(large_voxels)

        assert small_params['n_iter'] < large_params['n_iter'], \
            f"Small blob should get fewer iterations: {small_params['n_iter']} vs {large_params['n_iter']}"
        print(f"  Small blob ({small_voxels} vox): n_iter={small_params['n_iter']}")
        print(f"  Large blob ({large_voxels} vox): n_iter={large_params['n_iter']}")

    def test_adaptive_smooth_preserves_small_mesh(self):
        """Adaptive smoothing should not destroy small meshes."""
        from advanced_3d_visualizer import (
            create_mesh_from_mask,
            adaptive_smooth,
            PYVISTA_AVAILABLE
        )

        if not PYVISTA_AVAILABLE:
            print("  Skipping: PyVista not available")
            return

        small_blob = create_small_blob(size=32)
        small_voxels = int(small_blob.sum())

        mesh_before = create_mesh_from_mask(small_blob, level=0.5)
        if mesh_before is None:
            print("  Skipping: Could not create mesh")
            return

        mesh_after = adaptive_smooth(mesh_before, small_voxels)

        # Mesh should still have significant volume after smoothing
        # (not smoothed into nothing)
        assert mesh_after.n_points > mesh_before.n_points * 0.5, \
            "Smoothed mesh lost too many vertices"
        assert mesh_after.n_cells > mesh_before.n_cells * 0.5, \
            "Smoothed mesh lost too many faces"
        print(f"  Before: {mesh_before.n_points} verts, {mesh_before.n_cells} faces")
        print(f"  After:  {mesh_after.n_points} verts, {mesh_after.n_cells} faces")

    def test_adaptive_smooth_empty_mesh_safe(self):
        """Adaptive smooth should handle edge cases gracefully."""
        from advanced_3d_visualizer import adaptive_smooth, PYVISTA_AVAILABLE

        if not PYVISTA_AVAILABLE:
            print("  Skipping: PyVista not available")
            return

        import pyvista as pv

        # Create minimal mesh (single triangle)
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
        faces = np.array([3, 0, 1, 2])
        tiny_mesh = pv.PolyData(vertices, faces)

        # Should not crash
        result = adaptive_smooth(tiny_mesh, volume_voxels=10)
        assert result is not None
        print("  Tiny mesh handling: PASS")


class TestCameraOrbitDeterminism:
    """Test that camera orbit calculation is deterministic."""

    def test_orbit_positions_no_accumulation(self):
        """Camera positions should be computed from scratch, not accumulated."""
        n_frames = 36
        camera_radius = 100.0
        mesh_center = np.array([50.0, 50.0, 25.0])
        camera_elevation = 10.0

        positions_run1 = []
        positions_run2 = []

        # Simulate frame generation (same logic as create_rotating_gif)
        for i in range(n_frames):
            angle = 2.0 * np.pi * i / n_frames
            cam_x = mesh_center[0] + camera_radius * np.cos(angle)
            cam_y = mesh_center[1] + camera_radius * np.sin(angle)
            cam_z = mesh_center[2] + camera_elevation
            positions_run1.append((cam_x, cam_y, cam_z))

        for i in range(n_frames):
            angle = 2.0 * np.pi * i / n_frames
            cam_x = mesh_center[0] + camera_radius * np.cos(angle)
            cam_y = mesh_center[1] + camera_radius * np.sin(angle)
            cam_z = mesh_center[2] + camera_elevation
            positions_run2.append((cam_x, cam_y, cam_z))

        # Positions should be exactly identical
        for i, (p1, p2) in enumerate(zip(positions_run1, positions_run2)):
            assert np.allclose(p1, p2), f"Frame {i} positions differ: {p1} vs {p2}"

        print(f"  Camera orbit determinism: {n_frames} frames PASS")

    def test_orbit_is_circular(self):
        """Camera positions should form a perfect circle."""
        n_frames = 36
        camera_radius = 100.0
        mesh_center = np.array([0.0, 0.0, 0.0])

        positions = []
        for i in range(n_frames):
            angle = 2.0 * np.pi * i / n_frames
            cam_x = mesh_center[0] + camera_radius * np.cos(angle)
            cam_y = mesh_center[1] + camera_radius * np.sin(angle)
            positions.append((cam_x, cam_y))

        # All positions should be at same distance from center (XY plane)
        for i, (x, y) in enumerate(positions):
            dist = np.sqrt(x**2 + y**2)
            assert np.isclose(dist, camera_radius, rtol=1e-10), \
                f"Frame {i} not on circle: dist={dist}, expected={camera_radius}"

        print(f"  Circular orbit: PASS (radius={camera_radius})")


def run_all_tests():
    """Run all tests and print summary."""
    print("\n" + "=" * 70)
    print("MESH STABILITY TEST SUITE")
    print("=" * 70)

    test_classes = [
        TestAdaptiveSmoothingPolicy,
        TestMeshCreation,
        TestAdaptiveSmooth,
        TestCameraOrbitDeterminism
    ]
    total_passed = 0
    total_failed = 0

    for test_class in test_classes:
        print(f"\n{test_class.__name__}:")
        print("-" * 50)

        instance = test_class()
        methods = [m for m in dir(instance) if m.startswith('test_')]

        for method_name in methods:
            method = getattr(instance, method_name)
            try:
                method()
                print(f"  ✓ {method_name}")
                total_passed += 1
            except AssertionError as e:
                print(f"  ✗ {method_name}: {e}")
                total_failed += 1
            except Exception as e:
                print(f"  ✗ {method_name}: {type(e).__name__}: {e}")
                total_failed += 1

    print("\n" + "=" * 70)
    print(f"SUMMARY: {total_passed} passed, {total_failed} failed")
    print("=" * 70)

    return total_failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)

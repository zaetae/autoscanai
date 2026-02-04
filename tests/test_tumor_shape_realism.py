#!/usr/bin/env python3
"""
Tumor Shape Realism Regression Tests

Ensures that SDF-extruded tumors from irregular 2D masks remain geometrically
meaningful and do NOT collapse into ellipsoidal shapes.

This test suite catches regressions where over-smoothing or morphological
operations silently transform irregular shapes into spheres/ellipsoids.

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import numpy as np
import pytest

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


# =============================================================================
# HELPER FUNCTIONS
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

    for z in range(size):
        for y in range(size):
            for x in range(size):
                val = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 + ((z - cz) / rz) ** 2
                if val < 1.0:
                    mask[y, x, z] = True

    return mask


def create_irregular_2d_mask(size: int = 64) -> np.ndarray:
    """
    Create an irregular (L-shaped) 2D tumor mask.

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
    x, y = np.meshgrid(np.linspace(0, 1, size), np.linspace(0, 1, size))
    depth = 0.5 + 0.1 * np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y)
    return depth.astype(np.float32)


# =============================================================================
# TESTS
# =============================================================================

class TestTumorShapeRealism:
    """Tests ensuring tumor shapes remain geometrically realistic."""

    def test_ellipsoid_has_low_irregularity(self):
        """Synthetic ellipsoid should have low irregularity score."""
        from geometry_metrics import tumor_irregularity_score

        ellipsoid = create_synthetic_ellipsoid(size=32, radii=(10, 8, 6))
        score = tumor_irregularity_score(ellipsoid)

        # Ellipsoid should have relatively low irregularity (< 0.5)
        assert score < 0.5, f"Ellipsoid should have low irregularity, got {score:.3f}"
        print(f"  Ellipsoid irregularity score: {score:.4f}")

    def test_sdf_irregular_has_higher_score(self):
        """
        SDF-extruded tumor from irregular 2D mask should have higher
        irregularity score than a synthetic ellipsoid.

        This is the KEY REGRESSION TEST: if SDF extrusion collapses into
        ellipsoidal shapes, this test will fail.
        """
        from geometry_metrics import tumor_irregularity_score
        from sdf_tumor_extruder import SDFTumorExtruder

        # Create SDF-extruded tumor from irregular mask
        tumor_2d = create_irregular_2d_mask(size=64)
        depth_map = create_simple_depth_map(size=64)

        extruder = SDFTumorExtruder()
        sdf_tumor = extruder.extrude(
            tumor_mask_2d=tumor_2d,
            depth_map=depth_map,
            num_slices=32
        )

        # Create synthetic ellipsoid for comparison
        ellipsoid = create_synthetic_ellipsoid(size=32, radii=(10, 8, 6))

        # Compute scores
        sdf_score = tumor_irregularity_score(sdf_tumor)
        ellipsoid_score = tumor_irregularity_score(ellipsoid)

        print(f"  SDF tumor irregularity: {sdf_score:.4f}")
        print(f"  Ellipsoid irregularity: {ellipsoid_score:.4f}")

        # SDF tumor from irregular mask MUST be more irregular than ellipsoid
        assert sdf_score > ellipsoid_score, (
            f"SDF tumor should be more irregular than ellipsoid: "
            f"SDF={sdf_score:.3f}, ellipsoid={ellipsoid_score:.3f}"
        )

    def test_both_tumors_nonempty(self):
        """Both synthetic and SDF tumors should be non-empty."""
        from sdf_tumor_extruder import SDFTumorExtruder

        # SDF tumor
        tumor_2d = create_irregular_2d_mask(size=64)
        depth_map = create_simple_depth_map(size=64)
        extruder = SDFTumorExtruder()
        sdf_tumor = extruder.extrude(tumor_2d, depth_map, num_slices=32)

        # Ellipsoid
        ellipsoid = create_synthetic_ellipsoid(size=32, radii=(10, 8, 6))

        assert sdf_tumor.any(), "SDF tumor should not be empty"
        assert ellipsoid.any(), "Ellipsoid should not be empty"

        print(f"  SDF tumor volume: {sdf_tumor.sum()} voxels")
        print(f"  Ellipsoid volume: {ellipsoid.sum()} voxels")

    def test_both_tumors_can_generate_mesh(self):
        """Both tumors should be able to generate valid meshes."""
        from skimage.measure import marching_cubes
        from sdf_tumor_extruder import SDFTumorExtruder

        # SDF tumor
        tumor_2d = create_irregular_2d_mask(size=64)
        depth_map = create_simple_depth_map(size=64)
        extruder = SDFTumorExtruder()
        sdf_tumor = extruder.extrude(tumor_2d, depth_map, num_slices=32)

        # Ellipsoid
        ellipsoid = create_synthetic_ellipsoid(size=32, radii=(10, 8, 6))

        # Try mesh generation
        try:
            verts_sdf, faces_sdf, _, _ = marching_cubes(
                sdf_tumor.astype(np.float32), level=0.5
            )
            assert len(faces_sdf) > 0, "SDF tumor mesh has no faces"
            print(f"  SDF tumor mesh: {len(verts_sdf)} vertices, {len(faces_sdf)} faces")
        except Exception as e:
            pytest.fail(f"SDF tumor mesh generation failed: {e}")

        try:
            verts_ell, faces_ell, _, _ = marching_cubes(
                ellipsoid.astype(np.float32), level=0.5
            )
            assert len(faces_ell) > 0, "Ellipsoid mesh has no faces"
            print(f"  Ellipsoid mesh: {len(verts_ell)} vertices, {len(faces_ell)} faces")
        except Exception as e:
            pytest.fail(f"Ellipsoid mesh generation failed: {e}")

    def test_irregularity_score_determinism(self):
        """Irregularity score should be deterministic."""
        from geometry_metrics import tumor_irregularity_score
        from sdf_tumor_extruder import SDFTumorExtruder

        tumor_2d = create_irregular_2d_mask(size=64)
        depth_map = create_simple_depth_map(size=64)

        extruder = SDFTumorExtruder()

        # Run twice
        tumor_a = extruder.extrude(tumor_2d, depth_map, num_slices=32)
        tumor_b = extruder.extrude(tumor_2d, depth_map, num_slices=32)

        score_a = tumor_irregularity_score(tumor_a)
        score_b = tumor_irregularity_score(tumor_b)

        assert np.allclose(score_a, score_b), (
            f"Irregularity score not deterministic: {score_a:.6f} vs {score_b:.6f}"
        )
        print(f"  Score consistency: {score_a:.6f} == {score_b:.6f}")

    def test_irregularity_minimum_threshold(self):
        """
        SDF tumor from irregular mask should have meaningful irregularity.

        This ensures the tumor doesn't become "too smooth" due to over-processing.
        The threshold is set based on empirical testing.
        """
        from geometry_metrics import tumor_irregularity_score
        from sdf_tumor_extruder import SDFTumorExtruder

        tumor_2d = create_irregular_2d_mask(size=64)
        depth_map = create_simple_depth_map(size=64)

        extruder = SDFTumorExtruder()
        sdf_tumor = extruder.extrude(tumor_2d, depth_map, num_slices=32)

        score = tumor_irregularity_score(sdf_tumor)

        # Minimum threshold: irregular tumors should score at least 0.3
        # (based on empirical testing with L-shaped masks)
        MIN_IRREGULARITY = 0.3
        assert score >= MIN_IRREGULARITY, (
            f"SDF tumor irregularity {score:.3f} below minimum threshold {MIN_IRREGULARITY}. "
            f"Tumor may have been over-smoothed into ellipsoid shape."
        )
        print(f"  Irregularity score: {score:.4f} (min: {MIN_IRREGULARITY})")


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])

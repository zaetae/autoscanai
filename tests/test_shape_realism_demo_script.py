#!/usr/bin/env python3
"""
Tests for Shape Realism Demo Script

Verifies that the demo script:
1. Runs successfully in dry-run mode
2. Creates expected output files when run fully
3. Produces SDF tumor with higher irregularity than ellipsoid

Author: AutoScanAI Team
"""

import sys
import tempfile
from pathlib import Path
import numpy as np
import pytest

# Add src and scripts to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


class TestShapeRealismDemo:
    """Tests for the shape realism demo script."""

    def test_dry_run_returns_results(self):
        """Demo script should return valid results in dry-run mode."""
        from make_shape_realism_demo import run_demo

        result = run_demo(dry_run=True)

        # Check result structure
        assert 'ellipsoid' in result
        assert 'sdf_tumor' in result
        assert 'metrics_ellipsoid' in result
        assert 'metrics_sdf' in result
        assert 'sdf_more_irregular' in result

        # Dry run should not create output directory
        assert result['output_dir'] is None

    def test_tumors_are_nonempty(self):
        """Both generated tumors should have content."""
        from make_shape_realism_demo import run_demo

        result = run_demo(dry_run=True)

        assert result['ellipsoid'].any(), "Ellipsoid should not be empty"
        assert result['sdf_tumor'].any(), "SDF tumor should not be empty"

        # Check reasonable sizes
        assert result['ellipsoid'].sum() > 100, "Ellipsoid too small"
        assert result['sdf_tumor'].sum() > 100, "SDF tumor too small"

    def test_sdf_tumor_more_irregular_than_ellipsoid(self):
        """
        KEY TEST: SDF tumor should have higher irregularity score than ellipsoid.

        This confirms that the SDF extrusion preserves shape features
        rather than collapsing to an ellipsoidal blob.
        """
        from make_shape_realism_demo import run_demo

        result = run_demo(dry_run=True)

        ellipsoid_irregularity = result['metrics_ellipsoid']['irregularity']
        sdf_irregularity = result['metrics_sdf']['irregularity']

        assert result['sdf_more_irregular'], (
            f"SDF tumor should be more irregular than ellipsoid: "
            f"SDF={sdf_irregularity:.4f}, ellipsoid={ellipsoid_irregularity:.4f}"
        )

        # Also verify the actual values
        assert sdf_irregularity > ellipsoid_irregularity, (
            f"Irregularity comparison failed: "
            f"SDF={sdf_irregularity:.4f} <= ellipsoid={ellipsoid_irregularity:.4f}"
        )

        print(f"  Ellipsoid irregularity: {ellipsoid_irregularity:.4f}")
        print(f"  SDF tumor irregularity: {sdf_irregularity:.4f}")
        print(f"  Difference: {sdf_irregularity - ellipsoid_irregularity:+.4f}")

    def test_metrics_are_valid(self):
        """All computed metrics should be valid numbers."""
        from make_shape_realism_demo import run_demo

        result = run_demo(dry_run=True)

        for name, metrics in [
            ('ellipsoid', result['metrics_ellipsoid']),
            ('sdf_tumor', result['metrics_sdf'])
        ]:
            # Check all metrics exist and are valid
            assert metrics['volume_voxels'] > 0, f"{name} volume should be > 0"
            assert metrics['volume_mm3'] > 0, f"{name} volume_mm3 should be > 0"
            assert metrics['z_extent'] > 0, f"{name} z_extent should be > 0"

            assert 0 <= metrics['irregularity'] <= 3, f"{name} irregularity out of range"
            assert 0 <= metrics['compactness'] <= 1, f"{name} compactness out of range"
            assert metrics['roughness'] > 0, f"{name} roughness should be > 0"
            assert metrics['surface_area'] > 0, f"{name} surface_area should be > 0"

            # Check no NaN or inf
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    assert np.isfinite(value), f"{name}.{key} is not finite: {value}"

    def test_ellipsoid_has_high_compactness(self):
        """Ellipsoid should have higher compactness (sphericity) than SDF tumor."""
        from make_shape_realism_demo import run_demo

        result = run_demo(dry_run=True)

        ellipsoid_compactness = result['metrics_ellipsoid']['compactness']
        sdf_compactness = result['metrics_sdf']['compactness']

        # Ellipsoid should be more compact (closer to sphere)
        assert ellipsoid_compactness > sdf_compactness, (
            f"Ellipsoid should be more compact: "
            f"ellipsoid={ellipsoid_compactness:.4f}, SDF={sdf_compactness:.4f}"
        )

        print(f"  Ellipsoid compactness: {ellipsoid_compactness:.4f}")
        print(f"  SDF tumor compactness: {sdf_compactness:.4f}")

    def test_full_run_creates_files(self, tmp_path, monkeypatch):
        """Full run should create all expected output files."""
        from make_shape_realism_demo import run_demo
        import make_shape_realism_demo as demo_module

        # Temporarily override output directory to use tmp_path
        original_file = demo_module.__file__

        # Create a custom output directory in tmp_path
        output_base = tmp_path / "outputs" / "shape_realism_demo"
        output_base.mkdir(parents=True, exist_ok=True)

        # Monkey-patch the output path construction
        from datetime import datetime
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        expected_output_dir = output_base / timestamp

        def mock_run_demo(dry_run=False):
            # Call original but redirect output
            import make_shape_realism_demo as m
            from datetime import datetime

            # Store original Path reference
            original_path = Path

            # Temporarily change the script's __file__ to redirect output
            result = run_demo(dry_run=dry_run)

            # If not dry run, move files to tmp location
            if not dry_run and result['output_dir']:
                # Copy the actual output dir to our tmp location
                import shutil
                if expected_output_dir.exists():
                    shutil.rmtree(expected_output_dir)
                shutil.copytree(result['output_dir'], expected_output_dir)
                result['output_dir'] = expected_output_dir

            return result

        # Run the demo (will create files in default location)
        result = run_demo(dry_run=False)

        # Check that output directory was created
        assert result['output_dir'] is not None
        assert result['output_dir'].exists()

        # Check expected files exist
        expected_files = [
            "ellipsoid_middle_z.png",
            "ellipsoid_z_max_proj.png",
            "ellipsoid.obj",
            "sdf_tumor_middle_z.png",
            "sdf_tumor_z_max_proj.png",
            "sdf_tumor.obj",
            "README.txt"
        ]

        for filename in expected_files:
            filepath = result['output_dir'] / filename
            assert filepath.exists(), f"Missing file: {filename}"
            assert filepath.stat().st_size > 0, f"Empty file: {filename}"

        print(f"  Output directory: {result['output_dir']}")
        print(f"  Files created: {len(list(result['output_dir'].iterdir()))}")

    def test_determinism(self):
        """Running twice should produce identical results."""
        from make_shape_realism_demo import run_demo

        result1 = run_demo(dry_run=True)
        result2 = run_demo(dry_run=True)

        # Check volumes match
        assert np.array_equal(result1['ellipsoid'], result2['ellipsoid']), \
            "Ellipsoid not deterministic"
        assert np.array_equal(result1['sdf_tumor'], result2['sdf_tumor']), \
            "SDF tumor not deterministic"

        # Check metrics match
        for key in result1['metrics_ellipsoid']:
            v1 = result1['metrics_ellipsoid'][key]
            v2 = result2['metrics_ellipsoid'][key]
            if isinstance(v1, (int, float)):
                assert np.isclose(v1, v2), f"Ellipsoid {key} not deterministic: {v1} vs {v2}"

        for key in result1['metrics_sdf']:
            v1 = result1['metrics_sdf'][key]
            v2 = result2['metrics_sdf'][key]
            if isinstance(v1, (int, float)):
                assert np.isclose(v1, v2), f"SDF {key} not deterministic: {v1} vs {v2}"

        print("  Results are deterministic across runs")


class TestHelperFunctions:
    """Tests for individual helper functions in the demo script."""

    def test_create_synthetic_ellipsoid(self):
        """Ellipsoid creation should produce valid shape."""
        from make_shape_realism_demo import create_synthetic_ellipsoid

        ellipsoid = create_synthetic_ellipsoid(size=32, radii=(10, 8, 6))

        assert ellipsoid.shape == (32, 32, 32)
        assert ellipsoid.dtype == bool
        assert ellipsoid.any()

        # Check it's roughly centered
        coords = np.array(np.where(ellipsoid))
        center = coords.mean(axis=1)
        assert np.allclose(center, [16, 16, 16], atol=2)

    def test_create_irregular_2d_mask(self):
        """Irregular 2D mask should be non-convex."""
        from make_shape_realism_demo import create_irregular_2d_mask

        mask = create_irregular_2d_mask(size=64)

        assert mask.shape == (64, 64)
        assert mask.dtype == bool
        assert mask.any()

        # L-shaped mask should have significant area
        assert mask.sum() > 500

    def test_create_simple_depth_map(self):
        """Depth map should be in valid range."""
        from make_shape_realism_demo import create_simple_depth_map

        depth = create_simple_depth_map(size=64)

        assert depth.shape == (64, 64)
        assert depth.dtype == np.float32
        assert depth.min() >= 0
        assert depth.max() <= 1

    def test_compute_tumor_metrics_returns_all_fields(self):
        """Metrics computation should return all expected fields."""
        from make_shape_realism_demo import compute_tumor_metrics, create_synthetic_ellipsoid

        ellipsoid = create_synthetic_ellipsoid(size=32, radii=(8, 6, 5))
        metrics = compute_tumor_metrics(ellipsoid, "test")

        expected_keys = [
            'name', 'volume_voxels', 'volume_mm3', 'z_extent',
            'irregularity', 'compactness', 'roughness', 'surface_area'
        ]

        for key in expected_keys:
            assert key in metrics, f"Missing metric: {key}"


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])

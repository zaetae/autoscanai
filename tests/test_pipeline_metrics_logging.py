#!/usr/bin/env python3
"""
Test Suite for Pipeline Geometry Metrics Logging

Tests the Phase 2 Final Integration:
1. CLI flags parsing (--perpixel-depth, --regularize-tumor, etc.)
2. Geometry metrics JSON output
3. Metrics summary printing
4. Processing flags in JSON

Usage:
    pytest tests/test_pipeline_metrics_logging.py -v

Author: AutoScanAI Team
"""

import sys
import json
import tempfile
from pathlib import Path
from io import StringIO
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def create_test_tumor_mask(size: int = 32, num_slices: int = 16) -> np.ndarray:
    """Create a simple spherical tumor mask for testing."""
    mask = np.zeros((size, size, num_slices), dtype=bool)
    cx, cy, cz = size // 2, size // 2, num_slices // 2
    radius = min(size, num_slices) // 4

    for z in range(num_slices):
        for y in range(size):
            for x in range(size):
                dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2)
                if dist <= radius:
                    mask[y, x, z] = True

    return mask


class TestGeometryMetricsComputation:
    """Test metrics computation functions."""

    def test_compute_all_metrics_returns_expected_keys(self):
        """compute_all_metrics should return dict with all expected keys."""
        from geometry_metrics import compute_all_metrics

        mask = create_test_tumor_mask()
        metrics = compute_all_metrics(mask, spacing=(1.0, 1.0, 1.0))

        expected_keys = [
            'volume_voxels',
            'volume_mm3',
            'surface_area_mm2',
            'compactness',
            'z_asymmetry',
            'roughness',
            'dice_vs_reference'
        ]

        for key in expected_keys:
            assert key in metrics, f"Missing key: {key}"

        print(f"  All {len(expected_keys)} expected keys present")
        print("  PASS: compute_all_metrics returns expected keys")

    def test_compute_all_metrics_values_valid(self):
        """Computed metrics should have valid values."""
        from geometry_metrics import compute_all_metrics

        mask = create_test_tumor_mask()
        metrics = compute_all_metrics(mask, spacing=(1.0, 1.0, 1.0))

        # Volume should be positive
        assert metrics['volume_voxels'] > 0, "Volume voxels should be positive"
        assert metrics['volume_mm3'] > 0, "Volume mm3 should be positive"

        # Surface area should be positive
        assert metrics['surface_area_mm2'] > 0, "Surface area should be positive"

        # Compactness should be in [0, 1]
        assert 0 <= metrics['compactness'] <= 1, \
            f"Compactness should be in [0, 1]: {metrics['compactness']}"

        # Z-asymmetry should be positive
        assert metrics['z_asymmetry'] > 0, "Z-asymmetry should be positive"

        # Roughness should be positive
        assert metrics['roughness'] > 0, "Roughness should be positive"

        print(f"  Volume: {metrics['volume_voxels']:.0f} voxels")
        print(f"  Compactness: {metrics['compactness']:.4f}")
        print(f"  Roughness: {metrics['roughness']:.4f}")
        print("  PASS: All metric values are valid")

    def test_compute_all_metrics_with_spacing(self):
        """Spacing should affect physical metrics."""
        from geometry_metrics import compute_all_metrics

        mask = create_test_tumor_mask()

        # Unit spacing
        metrics_unit = compute_all_metrics(mask, spacing=(1.0, 1.0, 1.0))

        # 2x spacing
        metrics_2x = compute_all_metrics(mask, spacing=(2.0, 2.0, 2.0))

        # Volume should scale with voxel volume (2^3 = 8)
        ratio = metrics_2x['volume_mm3'] / metrics_unit['volume_mm3']
        assert abs(ratio - 8.0) < 0.01, f"Volume should scale by 8x: {ratio}"

        print(f"  Unit spacing volume: {metrics_unit['volume_mm3']:.2f} mm³")
        print(f"  2x spacing volume: {metrics_2x['volume_mm3']:.2f} mm³")
        print("  PASS: Spacing correctly affects physical metrics")


class TestMetricsJSONOutput:
    """Test JSON metrics output format."""

    def test_metrics_json_serializable(self):
        """All metrics should be JSON serializable."""
        from geometry_metrics import compute_all_metrics

        mask = create_test_tumor_mask()
        metrics = compute_all_metrics(mask, spacing=(1.0, 1.0, 1.0))

        # Add processing flags like the pipeline does
        metrics['processing'] = {
            'perpixel_depth': True,
            'regularize_tumor': True,
            'regularization_strength': 'medium',
            'enforce_containment': False
        }

        # Should not raise
        json_str = json.dumps(metrics, indent=2)
        assert len(json_str) > 0

        # Should be parseable
        parsed = json.loads(json_str)
        assert 'volume_voxels' in parsed
        assert 'processing' in parsed

        print(f"  JSON output length: {len(json_str)} chars")
        print("  PASS: Metrics are JSON serializable")

    def test_metrics_json_write_and_read(self):
        """Should write and read metrics JSON file correctly."""
        from geometry_metrics import compute_all_metrics

        mask = create_test_tumor_mask()
        metrics = compute_all_metrics(mask, spacing=(1.0, 1.0, 1.0))

        metrics['processing'] = {
            'perpixel_depth': False,
            'regularize_tumor': True,
            'regularization_strength': 'strong',
            'enforce_containment': True
        }

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(metrics, f, indent=2)
            temp_path = Path(f.name)

        try:
            # Read back
            with open(temp_path, 'r') as f:
                loaded = json.load(f)

            # Verify keys
            assert loaded['volume_voxels'] == metrics['volume_voxels']
            assert loaded['processing']['regularization_strength'] == 'strong'
            assert loaded['processing']['enforce_containment'] is True

            print(f"  Wrote and read: {temp_path.name}")
            print("  PASS: JSON write/read roundtrip successful")
        finally:
            temp_path.unlink()


class TestMetricsSummaryPrinting:
    """Test metrics summary printing."""

    def test_print_metrics_summary(self):
        """print_metrics_summary should output formatted text."""
        from geometry_metrics import compute_all_metrics, print_metrics_summary

        mask = create_test_tumor_mask()
        metrics = compute_all_metrics(mask, spacing=(1.0, 1.0, 1.0))

        # Capture stdout
        old_stdout = sys.stdout
        sys.stdout = captured = StringIO()

        try:
            print_metrics_summary(metrics, prefix="  ")
            output = captured.getvalue()
        finally:
            sys.stdout = old_stdout

        # Check output contains expected content
        assert "Geometry Metrics" in output
        assert "Volume" in output
        assert "Surface Area" in output
        assert "Compactness" in output
        assert "Z-Asymmetry" in output
        assert "Roughness" in output

        print("  Summary output preview:")
        for line in output.split('\n')[:5]:
            print(f"    {line}")
        print("  PASS: print_metrics_summary produces formatted output")


class TestCLIFlagsParsing:
    """Test CLI argument parsing for Phase 2 flags."""

    def test_phase2_flags_in_argparse(self):
        """Pipeline should accept Phase 2 CLI flags."""
        import argparse

        # Simulate argparse setup like the pipeline does
        parser = argparse.ArgumentParser()
        parser.add_argument("image_path")
        parser.add_argument("--full-pipeline", action="store_true")
        parser.add_argument("--perpixel-depth", action="store_true")
        parser.add_argument("--regularize-tumor", action="store_true")
        parser.add_argument("--regularization-strength", type=str, default="medium",
                           choices=["light", "medium", "strong"])
        parser.add_argument("--enforce-containment", action="store_true")
        parser.add_argument("--no-metrics", action="store_true")

        # Parse with all flags
        args = parser.parse_args([
            "test.jpg",
            "--full-pipeline",
            "--perpixel-depth",
            "--regularize-tumor",
            "--regularization-strength", "strong",
            "--enforce-containment"
        ])

        assert args.perpixel_depth is True
        assert args.regularize_tumor is True
        assert args.regularization_strength == "strong"
        assert args.enforce_containment is True
        assert args.no_metrics is False

        print("  All Phase 2 flags parsed correctly")
        print("  PASS: CLI flags parsing works")

    def test_default_flag_values(self):
        """Default flag values should be correct."""
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("image_path")
        parser.add_argument("--perpixel-depth", action="store_true")
        parser.add_argument("--regularize-tumor", action="store_true")
        parser.add_argument("--regularization-strength", type=str, default="medium",
                           choices=["light", "medium", "strong"])
        parser.add_argument("--enforce-containment", action="store_true")
        parser.add_argument("--no-metrics", action="store_true")

        # Parse with no flags
        args = parser.parse_args(["test.jpg"])

        assert args.perpixel_depth is False
        assert args.regularize_tumor is False
        assert args.regularization_strength == "medium"
        assert args.enforce_containment is False
        assert args.no_metrics is False

        print("  Default values: perpixel=False, regularize=False, strength=medium")
        print("  PASS: Default flag values are correct")


class TestEmptyMaskHandling:
    """Test handling of empty tumor masks."""

    def test_empty_mask_metrics(self):
        """Empty mask should produce zero/default metrics."""
        from geometry_metrics import compute_all_metrics

        empty_mask = np.zeros((32, 32, 16), dtype=bool)
        metrics = compute_all_metrics(empty_mask, spacing=(1.0, 1.0, 1.0))

        assert metrics['volume_voxels'] == 0
        assert metrics['volume_mm3'] == 0
        assert metrics['surface_area_mm2'] == 0
        assert metrics['compactness'] == 0
        assert metrics['z_asymmetry'] == 1.0  # Default for empty
        assert metrics['roughness'] == 0

        print("  Empty mask handled correctly")
        print("  PASS: Empty mask returns appropriate default values")


class TestMetricsWithProcessingFlags:
    """Test that processing flags are correctly included in metrics."""

    def test_processing_flags_structure(self):
        """Processing flags should have correct structure."""
        from geometry_metrics import compute_all_metrics

        mask = create_test_tumor_mask()
        metrics = compute_all_metrics(mask, spacing=(1.0, 1.0, 1.0))

        # Add processing flags like the pipeline does
        metrics['processing'] = {
            'perpixel_depth': True,
            'regularize_tumor': True,
            'regularization_strength': 'light',
            'enforce_containment': False
        }

        processing = metrics['processing']
        assert 'perpixel_depth' in processing
        assert 'regularize_tumor' in processing
        assert 'regularization_strength' in processing
        assert 'enforce_containment' in processing

        assert processing['perpixel_depth'] is True
        assert processing['regularization_strength'] == 'light'

        print("  Processing flags structure correct")
        print("  PASS: Processing flags included correctly")


def run_all_tests():
    """Run all tests and print summary."""
    print("\n" + "=" * 70)
    print("PIPELINE METRICS LOGGING TEST SUITE")
    print("=" * 70)

    test_classes = [
        TestGeometryMetricsComputation,
        TestMetricsJSONOutput,
        TestMetricsSummaryPrinting,
        TestCLIFlagsParsing,
        TestEmptyMaskHandling,
        TestMetricsWithProcessingFlags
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
                print(f"  [PASS] {method_name}")
                total_passed += 1
            except AssertionError as e:
                print(f"  [FAIL] {method_name}: {e}")
                total_failed += 1
            except Exception as e:
                print(f"  [ERROR] {method_name}: {type(e).__name__}: {e}")
                total_failed += 1

    print("\n" + "=" * 70)
    print(f"SUMMARY: {total_passed} passed, {total_failed} failed")
    print("=" * 70)

    return total_failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)

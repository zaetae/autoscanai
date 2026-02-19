#!/usr/bin/env python3
"""
Test script for relative_tumor_burden metric.

Tests the computation of relative tumor burden from:
1. Synthetic tumor masks
2. CAM heatmaps
3. Baseline comparison

Usage:
    cd /data/users/zaineb/projects/AutoScanAI2/AutoScanAI
    python scripts/test_relative_tumor_burden.py
"""

import sys
from pathlib import Path

# Add src to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np


def test_relative_tumor_burden():
    """Test the relative tumor burden computation."""

    print("=" * 70)
    print("RELATIVE TUMOR BURDEN TEST")
    print("=" * 70)
    print()

    try:
        from relative_tumor_burden import (
            compute_relative_tumor_burden,
            compute_burden_from_cam,
            get_burden_summary,
            RelativeTumorBurden,
        )
    except ImportError as e:
        print(f"ERROR: Failed to import: {e}")
        return False

    # =========================================================================
    # TEST 1: Simple 2D mask
    # =========================================================================
    print("-" * 70)
    print("TEST 1: Simple 2D tumor mask")
    print("-" * 70)

    # Create a simple 2D tumor mask (50x50 tumor in 224x224 image)
    mask_2d = np.zeros((224, 224), dtype=np.uint8)
    mask_2d[80:130, 80:130] = 1  # 50x50 = 2500 pixels

    burden_2d = compute_relative_tumor_burden(mask_2d)
    print(get_burden_summary(burden_2d))
    print()

    assert burden_2d.relative_tumor_burden == 2500, f"Expected 2500, got {burden_2d.relative_tumor_burden}"
    assert burden_2d.slices_with_tumor == 1
    assert burden_2d.total_slices == 1
    print("  >>> TEST 1 PASSED")
    print()

    # =========================================================================
    # TEST 2: 3D mask
    # =========================================================================
    print("-" * 70)
    print("TEST 2: 3D tumor mask (100 slices)")
    print("-" * 70)

    # Create a 3D tumor mask (sphere-like tumor)
    mask_3d = np.zeros((100, 128, 128), dtype=np.uint8)

    # Add tumor in slices 40-60 (21 slices)
    for z in range(40, 61):
        # Radius varies by slice (ellipsoid)
        r = int(15 * np.sqrt(1 - ((z - 50) / 10) ** 2))
        if r > 0:
            y, x = np.ogrid[:128, :128]
            dist = np.sqrt((x - 64)**2 + (y - 64)**2)
            mask_3d[z, dist <= r] = 1

    burden_3d = compute_relative_tumor_burden(mask_3d)
    print(get_burden_summary(burden_3d))
    print()

    assert burden_3d.slices_with_tumor == 21, f"Expected 21 slices with tumor, got {burden_3d.slices_with_tumor}"
    assert burden_3d.total_slices == 100
    print(f"  Total tumor pixels: {burden_3d.relative_tumor_burden:,}")
    print("  >>> TEST 2 PASSED")
    print()

    # =========================================================================
    # TEST 3: CAM heatmap (float values)
    # =========================================================================
    print("-" * 70)
    print("TEST 3: CAM heatmap (continuous values)")
    print("-" * 70)

    # Create a CAM heatmap with Gaussian activation
    cam = np.zeros((50, 128, 128), dtype=np.float32)
    y, x = np.ogrid[:128, :128]
    dist = np.sqrt((x - 64)**2 + (y - 64)**2)
    gaussian = np.exp(-dist**2 / (2 * 20**2))

    for z in range(20, 35):
        cam[z] = gaussian * 0.8  # Max value 0.8

    burden_cam = compute_burden_from_cam(cam, threshold=0.5)
    print(get_burden_summary(burden_cam))
    print()

    assert burden_cam.slices_with_tumor > 0
    print("  >>> TEST 3 PASSED")
    print()

    # =========================================================================
    # TEST 4: Baseline comparison
    # =========================================================================
    print("-" * 70)
    print("TEST 4: Baseline comparison (followup has more tumor)")
    print("-" * 70)

    # Baseline: smaller tumor
    baseline_mask = np.zeros((50, 128, 128), dtype=np.uint8)
    baseline_mask[20:30, 50:70, 50:70] = 1  # 10*20*20 = 4000 pixels

    # Followup: larger tumor
    followup_mask = np.zeros((50, 128, 128), dtype=np.uint8)
    followup_mask[18:35, 45:80, 45:80] = 1  # 17*35*35 = 20825 pixels

    baseline_burden = compute_relative_tumor_burden(baseline_mask)
    followup_burden = compute_relative_tumor_burden(
        followup_mask,
        baseline_burden=baseline_burden.relative_tumor_burden
    )

    print("BASELINE:")
    print(get_burden_summary(baseline_burden))
    print()
    print("FOLLOWUP (with baseline comparison):")
    print(get_burden_summary(followup_burden))
    print()

    assert followup_burden.delta_absolute > 0, "Followup should have more tumor"
    assert followup_burden.delta_percent > 0, "Percent change should be positive"
    assert followup_burden._get_change_direction() == 'increased'
    print("  >>> TEST 4 PASSED")
    print()

    # =========================================================================
    # TEST 5: API JSON output
    # =========================================================================
    print("-" * 70)
    print("TEST 5: JSON serialization")
    print("-" * 70)

    json_output = followup_burden.to_dict()
    print("JSON output:")
    for key, value in json_output.items():
        print(f"  {key}: {value}")
    print()

    assert 'relative_tumor_burden' in json_output
    assert 'label' in json_output
    assert json_output['label'] == 'relative (unitless)'
    assert 'baseline_comparison' in json_output
    print("  >>> TEST 5 PASSED")
    print()

    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("=" * 70)
    print("ALL TESTS PASSED")
    print("=" * 70)
    print()
    print("The relative_tumor_burden metric can be used in the API response.")
    print("To compare with baseline, pass 'baseline_tumor_burden' in the request.")
    print()
    print("API Response Example:")
    print('  "volume_metrics": {')
    print('    "tumor_volume_mm3": null,')
    print('    "relative_tumor_burden": {')
    print('      "relative_tumor_burden": 12345,')
    print('      "relative_burden_normalized": 0.001234,')
    print('      "slices_with_tumor": 15,')
    print('      "total_slices": 100,')
    print('      "label": "relative (unitless)",')
    print('      "warning": "Only compare scans with same acquisition parameters",')
    print('      "baseline_comparison": {')
    print('        "baseline_relative_burden": 10000,')
    print('        "delta_absolute": 2345,')
    print('        "delta_percent": 23.45,')
    print('        "change_direction": "increased"')
    print('      }')
    print('    }')
    print('  }')
    print()

    return True


if __name__ == "__main__":
    try:
        success = test_relative_tumor_burden()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\nTEST ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

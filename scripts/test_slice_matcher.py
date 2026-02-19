#!/usr/bin/env python3
"""
Test script for slice_matcher module.

Tests slice matching on sample NIfTI volumes using NCC and SSIM metrics.

Usage:
    cd /data/users/zaineb/projects/AutoScanAI2/AutoScanAI
    python scripts/test_slice_matcher.py

    # Or with custom volumes:
    python scripts/test_slice_matcher.py --baseline path/to/vol1.nii.gz --followup path/to/vol2.nii.gz
"""

import sys
from pathlib import Path

# Add src to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

import argparse


def test_slice_matcher(baseline_path: str, followup_path: str, metric: str = 'ncc'):
    """Test slice matching between two volumes."""

    print("=" * 70)
    print("SLICE MATCHER TEST")
    print("=" * 70)
    print()

    # Import slice matcher
    try:
        from slice_matcher import (
            load_volume,
            find_best_matching_slice,
            normalized_cross_correlation,
            HAS_NIBABEL,
            HAS_SKIMAGE
        )
    except ImportError as e:
        print(f"ERROR: Failed to import slice_matcher: {e}")
        return False

    print("Dependencies:")
    print(f"  nibabel available: {HAS_NIBABEL}")
    print(f"  scikit-image available: {HAS_SKIMAGE}")
    print()

    # Check if files exist
    baseline_path = Path(baseline_path)
    followup_path = Path(followup_path)

    if not baseline_path.exists():
        print(f"ERROR: Baseline volume not found: {baseline_path}")
        return False

    if not followup_path.exists():
        print(f"ERROR: Followup volume not found: {followup_path}")
        return False

    print(f"Baseline volume: {baseline_path}")
    print(f"Followup volume: {followup_path}")
    print()

    # Load volumes
    print("Loading volumes...")
    try:
        baseline_vol = load_volume(baseline_path)
        followup_vol = load_volume(followup_path)
    except Exception as e:
        print(f"ERROR: Failed to load volumes: {e}")
        import traceback
        traceback.print_exc()
        return False

    print(f"  Baseline shape: {baseline_vol.shape}")
    print(f"  Followup shape: {followup_vol.shape}")
    print()

    # Define test ROI (center region)
    roi = {
        'x': 0.25,
        'y': 0.25,
        'width': 0.5,
        'height': 0.5
    }

    print(f"Test ROI (normalized):")
    print(f"  x: {roi['x']}")
    print(f"  y: {roi['y']}")
    print(f"  width: {roi['width']}")
    print(f"  height: {roi['height']}")
    print()

    # Test with center slice of baseline
    num_slices = baseline_vol.shape[0]
    test_slice_idx = num_slices // 2

    print(f"Testing with baseline slice index: {test_slice_idx} (center of {num_slices} slices)")
    print(f"Metric: {metric.upper()}")
    print()

    # Run matching
    print("Running slice matching...")
    try:
        result = find_best_matching_slice(
            baseline_volume=baseline_vol,
            followup_volume=followup_vol,
            baseline_slice_idx=test_slice_idx,
            roi=roi,
            metric=metric
        )
    except Exception as e:
        print(f"ERROR: Slice matching failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    print()
    print("-" * 70)
    print("RESULTS")
    print("-" * 70)
    print(f"  Baseline slice index:    {test_slice_idx}")
    print(f"  Matched followup index:  {result.matched_slice_index}")
    print(f"  Similarity score:        {result.similarity_score:.4f}")
    print(f"  Metric used:             {result.metric_used}")
    print()

    # Show top 5 matches
    scores_with_idx = list(enumerate(result.all_scores))
    scores_sorted = sorted(scores_with_idx, key=lambda x: x[1], reverse=True)[:5]

    print("Top 5 matching slices:")
    for rank, (idx, score) in enumerate(scores_sorted, 1):
        marker = " <-- BEST" if idx == result.matched_slice_index else ""
        print(f"  {rank}. Slice {idx}: score = {score:.4f}{marker}")

    print()

    # Test with different slice indices
    print("-" * 70)
    print("Additional tests with different baseline slices:")
    print("-" * 70)

    test_indices = [
        num_slices // 4,      # 25%
        num_slices // 2,      # 50% (already tested)
        3 * num_slices // 4,  # 75%
    ]

    for test_idx in test_indices:
        if test_idx == test_slice_idx:
            continue  # Skip already tested

        try:
            result = find_best_matching_slice(
                baseline_volume=baseline_vol,
                followup_volume=followup_vol,
                baseline_slice_idx=test_idx,
                roi=roi,
                metric=metric
            )
            print(f"  Baseline slice {test_idx:3d} -> Matched slice {result.matched_slice_index:3d} (score: {result.similarity_score:.4f})")
        except Exception as e:
            print(f"  Baseline slice {test_idx:3d} -> ERROR: {e}")

    print()
    print("=" * 70)
    print("TEST COMPLETED SUCCESSFULLY")
    print("=" * 70)

    return True


def test_api_endpoint(baseline_path: str, followup_path: str):
    """Test the Flask API endpoint (requires running server)."""

    print()
    print("=" * 70)
    print("API ENDPOINT TEST")
    print("=" * 70)
    print()

    try:
        import requests
    except ImportError:
        print("WARNING: requests library not available, skipping API test")
        return True

    # Assume server is running on default port
    url = "http://localhost:5001/api/match_slice"

    payload = {
        "baseline_id": str(baseline_path),
        "followup_id": str(followup_path),
        "baseline_slice_idx": 50,
        "roi": {
            "x": 0.25,
            "y": 0.25,
            "width": 0.5,
            "height": 0.5
        },
        "metric": "ncc"
    }

    print(f"POST {url}")
    print(f"Payload: {payload}")
    print()

    try:
        response = requests.post(url, json=payload, timeout=30)
        print(f"Status: {response.status_code}")
        print(f"Response: {response.json()}")

        if response.status_code == 200:
            print()
            print("API test PASSED")
        else:
            print()
            print(f"API test FAILED: {response.status_code}")

    except requests.exceptions.ConnectionError:
        print("WARNING: Could not connect to server at localhost:5001")
        print("Start the server with: python app_flask.py")
    except Exception as e:
        print(f"ERROR: API request failed: {e}")

    return True


def main():
    parser = argparse.ArgumentParser(
        description="Test slice matching between two volumes"
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="Path to baseline volume (default: use sample from static/outputs)"
    )
    parser.add_argument(
        "--followup",
        type=str,
        default=None,
        help="Path to followup volume (default: use sample from static/outputs)"
    )
    parser.add_argument(
        "--metric",
        type=str,
        choices=['ncc', 'ssim'],
        default='ncc',
        help="Similarity metric to use (default: ncc)"
    )
    parser.add_argument(
        "--test-api",
        action="store_true",
        help="Also test the API endpoint (requires running server)"
    )

    args = parser.parse_args()

    # Default sample paths
    if args.baseline is None:
        args.baseline = ROOT / "static/outputs/Te-me_0015/brain_3d_atlas.nii.gz"
    if args.followup is None:
        args.followup = ROOT / "static/outputs/Te-me_0072/brain_3d_atlas.nii.gz"

    # Run tests
    success = test_slice_matcher(args.baseline, args.followup, args.metric)

    if success and args.test_api:
        test_api_endpoint(args.baseline, args.followup)

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())

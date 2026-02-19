#!/usr/bin/env python3
"""
Smoke Test: Legacy UI Mode

Tests that LEGACY_UI_MODE=True ensures all required UI fields are present
in the API response, preventing the UI from going empty/blank.

Required fields that MUST be present when LEGACY_UI_MODE=True:
- prediction (not 'unknown' unless model truly failed)
- confidence (numeric, >= 0)
- gradcam_image OR cam_status.is_fallback=True
- explanation OR explanation_text (some text)
- has_3d=True (always in legacy mode)
- 3d_badge (with label, color, description)
- display_volume, display_dimensions, display_z_extent (may be "N/A" but not None)
- legacy_ui_mode=True

Usage:
    python scripts/smoke_legacy_ui.py [--image PATH] [--endpoint URL]

Example:
    python scripts/smoke_legacy_ui.py --image uploads/BT-MRI_Test_GL_8.jpg
    python scripts/smoke_legacy_ui.py --endpoint http://localhost:5001/upload
"""

import sys
import os
import json
import argparse
from pathlib import Path

# Add src to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

# Ensure LEGACY_UI_MODE is set
os.environ['AUTOSCAN_LEGACY_UI'] = 'true'


def find_test_image():
    """Find a test image in the uploads directory."""
    uploads_dir = ROOT / "uploads"
    if uploads_dir.exists():
        for img in uploads_dir.glob("*.jpg"):
            return img
        for img in uploads_dir.glob("*.png"):
            return img
    # Fallback to any image in the project
    for img in ROOT.glob("**/*.jpg"):
        if "output" not in str(img).lower():
            return img
    return None


def test_via_api(endpoint: str, image_path: Path) -> dict:
    """Test via HTTP API endpoint."""
    import requests

    with open(image_path, 'rb') as f:
        files = {'file': (image_path.name, f, 'image/jpeg')}
        response = requests.post(endpoint, files=files, timeout=120)

    if response.status_code != 200:
        raise RuntimeError(f"API returned {response.status_code}: {response.text}")

    return response.json()


def test_via_direct_import(image_path: Path) -> dict:
    """Test by directly importing the app and calling the pipeline."""
    # Import the orchestrator
    from app_orchestrator import AutoScanOrchestrator

    # Initialize
    orchestrator = AutoScanOrchestrator(
        device='auto',
        cache_models=True,
        verbose=True,
        output_root=ROOT / "static" / "results"
    )

    # Process
    result = orchestrator.process_mri_scan(
        image_path=str(image_path),
        options={
            'use_medsam': False,
            'volume_backend': 'heuristic',
            'num_slices': 8,
            'export_meshes': False,
        },
        scan_id='smoke_test_legacy'
    )

    # Build a minimal response dict from result
    return {
        'prediction': result.predicted_class,
        'confidence': result.prediction_confidence,
        'gradcam_image': result.gradcam_heatmap is not None,
        'has_3d': result.brain_volume_3d is not None,
        'explanation': result.medical_explanation,
        'status': result.status,
    }


def validate_legacy_response(response: dict) -> tuple[bool, list[str]]:
    """
    Validate that the response has all required fields for LEGACY_UI_MODE.

    Returns:
        (all_passed, list_of_failures)
    """
    failures = []

    # 1. Check legacy_ui_mode flag
    if not response.get('legacy_ui_mode'):
        failures.append("FAIL: legacy_ui_mode not set to True in response")

    # 2. Check prediction is not silently unknown
    pred = response.get('prediction')
    conf = response.get('confidence', 0)
    if pred in (None, 'unknown') and conf == 0:
        failures.append(f"FAIL: prediction='{pred}' with confidence=0 - model may have failed silently")
    elif pred is None:
        failures.append("FAIL: prediction is None")

    # 3. Check confidence is numeric
    if not isinstance(conf, (int, float)):
        failures.append(f"FAIL: confidence is not numeric: {conf}")

    # 4. Check GradCAM or fallback
    gradcam = response.get('gradcam_image')
    cam_status = response.get('cam_status', {})
    if not gradcam and not cam_status.get('is_fallback'):
        failures.append("FAIL: gradcam_image missing and no fallback CAM generated")

    # 5. Check explanation exists
    explanation = response.get('explanation') or response.get('explanation_text')
    if not explanation:
        failures.append("FAIL: no explanation or explanation_text provided")

    # 6. Check has_3d is True in legacy mode
    has_3d = response.get('has_3d')
    if not has_3d:
        failures.append("FAIL: has_3d should be True in LEGACY_UI_MODE")

    # 7. Check 3d_badge exists when has_3d
    if has_3d:
        badge_3d = response.get('3d_badge')
        if not badge_3d:
            failures.append("FAIL: 3d_badge missing when has_3d=True")
        elif not badge_3d.get('label'):
            failures.append("FAIL: 3d_badge.label missing")

    # 8. Check legacy display fields (should be strings, not None)
    for field in ['display_volume', 'display_dimensions', 'display_z_extent']:
        val = response.get(field)
        # In legacy mode, these should be strings like "N/A" not None
        if val is None:
            failures.append(f"FAIL: {field} is None (should be 'N/A' string in legacy mode)")

    # 9. Check reliability_badge exists
    rel_badge = response.get('reliability_badge')
    if not rel_badge and has_3d:
        failures.append("WARN: reliability_badge missing (expected in legacy mode)")

    return len(failures) == 0, failures


def main():
    parser = argparse.ArgumentParser(description="Smoke test for LEGACY_UI_MODE")
    parser.add_argument('--image', type=str, help="Path to test image")
    parser.add_argument('--endpoint', type=str, default=None,
                        help="API endpoint (e.g., http://localhost:5001/upload)")
    parser.add_argument('--verbose', '-v', action='store_true', help="Print full response")
    args = parser.parse_args()

    # Find or use provided image
    if args.image:
        image_path = Path(args.image)
        if not image_path.exists():
            print(f"ERROR: Image not found: {image_path}")
            sys.exit(1)
    else:
        image_path = find_test_image()
        if not image_path:
            print("ERROR: No test image found. Provide --image PATH")
            sys.exit(1)

    print("=" * 70)
    print("SMOKE TEST: Legacy UI Mode")
    print("=" * 70)
    print(f"Image: {image_path}")
    print(f"LEGACY_UI_MODE: {os.environ.get('AUTOSCAN_LEGACY_UI', 'not set')}")
    print()

    # Run test
    try:
        if args.endpoint:
            print(f"Testing via API: {args.endpoint}")
            response = test_via_api(args.endpoint, image_path)
        else:
            print("Testing via direct import...")
            response = test_via_direct_import(image_path)
    except Exception as e:
        print(f"ERROR: Test failed with exception: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Validate response
    print("\nValidating response...")
    all_passed, failures = validate_legacy_response(response)

    if args.verbose:
        print("\nFull response:")
        print(json.dumps(response, indent=2, default=str)[:2000] + "...")

    print("\n" + "=" * 70)
    if all_passed:
        print("PASS: All legacy UI mode checks passed")
        print("=" * 70)
        print("\nKey fields verified:")
        print(f"  - prediction: {response.get('prediction')}")
        print(f"  - confidence: {response.get('confidence')}")
        print(f"  - gradcam_image: {'present' if response.get('gradcam_image') else 'fallback'}")
        print(f"  - has_3d: {response.get('has_3d')}")
        print(f"  - explanation: {'present' if response.get('explanation') else 'missing'}")
        print(f"  - legacy_ui_mode: {response.get('legacy_ui_mode')}")
        sys.exit(0)
    else:
        print("FAIL: Some legacy UI mode checks failed")
        print("=" * 70)
        for f in failures:
            print(f"  {f}")
        print("\nThis means the UI may show blank panels or UNKNOWN values.")
        print("Fix the issues above to ensure proper legacy UI rendering.")
        sys.exit(1)


if __name__ == '__main__':
    main()

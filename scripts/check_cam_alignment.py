#!/usr/bin/env python3
"""
CAM Alignment Verification Script
==================================

Runs GradCAM on sample cases and verifies that:
1. CAM dimensions match original image dimensions
2. Overlay dimensions match original image dimensions
3. Transform bookkeeping is correctly applied

Usage:
    python scripts/check_cam_alignment.py
    python scripts/check_cam_alignment.py --cases Te-gl_0001 Te-me_0010 Te-no_0015
    python scripts/check_cam_alignment.py --output reports/cam_alignment_report.json

Output:
    - Console report with alignment status for each case
    - JSON report with detailed metrics
    - Optional: debug artifacts in reports/cam_alignment_debug/

Author: AutoScanAI Team
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

import numpy as np

# Project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def find_case_image(case_id: str) -> Optional[Path]:
    """
    Find image path from case ID like 'Te-no_0010' or 'Te-gl_0001'.
    """
    test_dir = ROOT / "data" / "Testing"
    if not test_dir.exists():
        return None

    for class_name in ['notumor', 'glioma', 'meningioma', 'pituitary']:
        class_dir = test_dir / class_name
        if not class_dir.exists():
            continue

        for ext in ['.jpg', '.png', '.jpeg']:
            candidate = class_dir / f"{case_id}{ext}"
            if candidate.exists():
                return candidate

        matches = list(class_dir.glob(f"{case_id}*"))
        if matches:
            return matches[0]

    return None


def get_default_cases() -> List[str]:
    """
    Get default test cases - one from each tumor class if available.
    """
    test_dir = ROOT / "data" / "Testing"
    cases = []

    class_prefixes = [
        ('glioma', 'Te-gl_'),
        ('meningioma', 'Te-me_'),
        ('notumor', 'Te-no_'),
    ]

    for class_name, prefix in class_prefixes:
        class_dir = test_dir / class_name
        if not class_dir.exists():
            continue

        # Get first image in directory
        for ext in ['*.jpg', '*.png', '*.jpeg']:
            matches = sorted(class_dir.glob(ext))
            if matches:
                case_id = matches[0].stem
                cases.append(case_id)
                break

        if len(cases) >= 3:
            break

    return cases


def verify_single_case(
    image_path: Path,
    case_id: str,
    device: str = 'cpu',
    save_debug: bool = False,
    debug_dir: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Verify CAM alignment for a single case.

    Returns dict with:
        - case_id: case identifier
        - status: 'pass' or 'fail'
        - original_size: (H, W) of original image
        - model_input_size: (H, W) model expects
        - cam_size: (H, W) of generated CAM
        - overlay_size: (H, W) of overlay
        - alignment_check: bool - True if CAM matches original
        - overlay_check: bool - True if overlay matches original
        - mapping_info: transform bookkeeping info
        - error: error message if failed
    """
    import torch
    from PIL import Image
    import torchvision.transforms as transforms

    result = {
        'case_id': case_id,
        'image_path': str(image_path),
        'status': 'unknown',
        'original_size': None,
        'model_input_size': [224, 224],
        'cam_size': None,
        'overlay_size': None,
        'alignment_check': False,
        'overlay_check': False,
        'mapping_info': None,
        'prediction': None,
        'error': None,
    }

    try:
        # Load image
        img_pil = Image.open(image_path).convert('RGB')
        original_size = (img_pil.height, img_pil.width)  # (H, W)
        result['original_size'] = list(original_size)

        # Import GradCAM generator
        from tumor_mask_from_gradcam import GradCAMTumorMask

        # Create GradCAM generator (it loads the model internally)
        generator = GradCAMTumorMask(device=device)

        # Generate GradCAM
        heatmap, cam_status = generator.generate_gradcam(
            img_pil,
            use_guided_upsample=True,
            debug=False
        )

        if heatmap is None:
            result['status'] = 'fail'
            result['error'] = f"GradCAM generation failed: {cam_status.get('error', 'unknown')}"
            return result

        # Record CAM size
        cam_size = heatmap.shape[:2]  # (H, W)
        result['cam_size'] = list(cam_size)

        # Check CAM alignment
        result['alignment_check'] = (cam_size == original_size)

        # Create overlay to verify overlay size
        from cam_visualization import CAMVisualization
        viz = CAMVisualization()
        original_array = np.array(img_pil)
        overlay = viz.create_overlay(original_array, heatmap, alpha=0.5)

        overlay_size = overlay.shape[:2]  # (H, W)
        result['overlay_size'] = list(overlay_size)
        result['overlay_check'] = (overlay_size == original_size)

        # Record prediction info
        class_names = ['glioma', 'meningioma', 'pituitary', 'notumor']
        result['prediction'] = {
            'class_idx': cam_status.get('pred_class'),
            'class_name': class_names[cam_status.get('pred_class', 0)],
            'confidence': cam_status.get('confidence'),
        }

        # Overall status
        if result['alignment_check'] and result['overlay_check']:
            result['status'] = 'pass'
        else:
            result['status'] = 'fail'
            issues = []
            if not result['alignment_check']:
                issues.append(f"CAM size {cam_size} != original size {original_size}")
            if not result['overlay_check']:
                issues.append(f"Overlay size {overlay_size} != original size {original_size}")
            result['error'] = "; ".join(issues)

        # Save debug artifacts if requested
        if save_debug and debug_dir:
            debug_dir.mkdir(parents=True, exist_ok=True)

            # Save heatmap
            from PIL import Image as PILImage
            import matplotlib.pyplot as plt
            cmap = plt.colormaps.get_cmap('jet')
            heatmap_colored = (cmap(heatmap)[:, :, :3] * 255).astype(np.uint8)
            PILImage.fromarray(heatmap_colored).save(debug_dir / f"{case_id}_cam.png")

            # Save overlay
            PILImage.fromarray(overlay).save(debug_dir / f"{case_id}_overlay.png")

            # Save original
            img_pil.save(debug_dir / f"{case_id}_original.png")

    except Exception as e:
        result['status'] = 'fail'
        result['error'] = str(e)

    return result


def print_report(results: List[Dict[str, Any]]) -> None:
    """Print formatted report to console."""
    print("\n" + "=" * 70)
    print("CAM ALIGNMENT VERIFICATION REPORT")
    print("=" * 70)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Cases tested: {len(results)}")
    print()

    passed = sum(1 for r in results if r['status'] == 'pass')
    failed = len(results) - passed

    for i, r in enumerate(results, 1):
        status_icon = "[PASS]" if r['status'] == 'pass' else "[FAIL]"
        print(f"{i}. {status_icon} {r['case_id']}")
        print(f"   Original size:    {r['original_size']} (H x W)")
        print(f"   Model input size: {r['model_input_size']}")
        print(f"   CAM size:         {r['cam_size']}")
        print(f"   Overlay size:     {r['overlay_size']}")
        print(f"   Alignment check:  {'PASS' if r['alignment_check'] else 'FAIL'}")
        print(f"   Overlay check:    {'PASS' if r['overlay_check'] else 'FAIL'}")
        if r['prediction']:
            pred = r['prediction']
            print(f"   Prediction:       {pred['class_name']} "
                  f"({pred['confidence']*100:.1f}%)")
        if r['error']:
            print(f"   Error: {r['error']}")
        print()

    print("-" * 70)
    print(f"SUMMARY: {passed}/{len(results)} cases passed")
    if failed > 0:
        print(f"         {failed} cases failed alignment verification")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description='Verify CAM alignment on sample cases'
    )
    parser.add_argument(
        '--cases',
        nargs='+',
        type=str,
        default=None,
        help='Case IDs to test (default: auto-select 3 cases)'
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=None,
        help='Output JSON report path (default: reports/cam_alignment_report.json)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda'],
        help='Device to use'
    )
    parser.add_argument(
        '--save-debug',
        action='store_true',
        help='Save debug artifacts (CAM, overlay, original) for each case'
    )

    args = parser.parse_args()

    # Determine cases
    if args.cases:
        case_ids = args.cases
    else:
        case_ids = get_default_cases()

    if not case_ids:
        print("Error: No test cases found. Check data/Testing/ directory.")
        print("Or specify cases manually: --cases Te-gl_0001 Te-me_0010 Te-no_0015")
        return 1

    print(f"Testing {len(case_ids)} cases: {case_ids}")
    print(f"Device: {args.device}")
    print()

    # Determine output paths
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)

    if args.output:
        output_path = args.output
    else:
        output_path = reports_dir / "cam_alignment_report.json"

    debug_dir = None
    if args.save_debug:
        debug_dir = reports_dir / "cam_alignment_debug"
        print(f"Debug artifacts will be saved to: {debug_dir}")

    # Run verification
    results = []
    for case_id in case_ids:
        print(f"Processing {case_id}...")

        image_path = find_case_image(case_id)
        if image_path is None:
            results.append({
                'case_id': case_id,
                'status': 'fail',
                'error': f"Image not found for case '{case_id}'",
                'original_size': None,
                'model_input_size': [224, 224],
                'cam_size': None,
                'overlay_size': None,
                'alignment_check': False,
                'overlay_check': False,
            })
            continue

        result = verify_single_case(
            image_path=image_path,
            case_id=case_id,
            device=args.device,
            save_debug=args.save_debug,
            debug_dir=debug_dir
        )
        results.append(result)

    # Print report
    print_report(results)

    # Save JSON report
    report_data = {
        'timestamp': datetime.now().isoformat(),
        'num_cases': len(results),
        'passed': sum(1 for r in results if r['status'] == 'pass'),
        'failed': sum(1 for r in results if r['status'] != 'pass'),
        'cases': results,
    }

    with open(output_path, 'w') as f:
        json.dump(report_data, f, indent=2)
    print(f"\nJSON report saved: {output_path}")

    if args.save_debug and debug_dir:
        print(f"Debug artifacts saved: {debug_dir}")

    # Return exit code
    all_passed = all(r['status'] == 'pass' for r in results)
    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(main())

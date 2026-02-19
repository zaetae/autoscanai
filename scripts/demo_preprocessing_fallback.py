#!/usr/bin/env python3
"""
Demonstration script for preprocessing enhancement and fallback segmentation.

Shows the effect of:
1. CLAHE preprocessing enhancement
2. Fallback segmentation when CAM fails

Usage:
    # Run with defaults (all features OFF - backward compatible)
    python scripts/demo_preprocessing_fallback.py

    # Enable preprocessing enhancement
    python scripts/demo_preprocessing_fallback.py --enable-enhancement

    # Enable fallback (already ON by default)
    python scripts/demo_preprocessing_fallback.py --enable-fallback

    # Full demo with all features
    python scripts/demo_preprocessing_fallback.py --enable-enhancement --enable-fallback

    # Custom CLAHE parameters
    python scripts/demo_preprocessing_fallback.py --enable-enhancement --clahe-clip 3.0 --clahe-grid 4

    # With median filter
    python scripts/demo_preprocessing_fallback.py --enable-enhancement --median-kernel 5

Author: AutoScanAI Team
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import json

# Add src to path
SRC_PATH = Path(__file__).parent.parent / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from preprocessing_enhancement import (
    PreprocessingConfig,
    PreprocessingEnhancer
)
from fallback_segmentation import (
    FallbackConfig,
    FallbackSegmenter
)


def create_synthetic_tumor_image():
    """Create a synthetic brain MRI-like image with a bright tumor blob."""
    np.random.seed(42)
    h, w = 224, 224
    y, x = np.ogrid[:h, :w]
    center = (h // 2, w // 2)

    # Brain ellipse
    brain_mask = ((x - center[1])**2 / 90**2 + (y - center[0])**2 / 70**2) < 1

    # Create image
    image = np.zeros((h, w), dtype=np.float32)
    image[brain_mask] = 0.4 + 0.1 * np.random.randn(brain_mask.sum())

    # Add bright tumor blob
    tumor_center = (100, 120)
    tumor_mask = ((x - tumor_center[1])**2 + (y - tumor_center[0])**2) < 25**2
    image[tumor_mask] = 0.85 + 0.05 * np.random.randn(tumor_mask.sum())

    # Normalize to uint8
    image = np.clip(image, 0, 1)
    image = (image * 255).astype(np.uint8)

    return image, tumor_mask


def draw_bbox_on_image(image, bbox, color=(0, 255, 0), thickness=2):
    """Draw bounding box on image."""
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        image = image.copy()

    x1, y1, x2, y2 = bbox
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    return image


def main():
    parser = argparse.ArgumentParser(
        description="Demo for preprocessing enhancement and fallback segmentation"
    )
    parser.add_argument(
        "--enable-enhancement",
        action="store_true",
        help="Enable CLAHE preprocessing enhancement"
    )
    parser.add_argument(
        "--clahe-clip",
        type=float,
        default=2.0,
        help="CLAHE clip limit (default: 2.0)"
    )
    parser.add_argument(
        "--clahe-grid",
        type=int,
        default=8,
        help="CLAHE tile grid size (default: 8)"
    )
    parser.add_argument(
        "--median-kernel",
        type=int,
        default=0,
        help="Median filter kernel size, 0 to disable (default: 0)"
    )
    parser.add_argument(
        "--enable-fallback",
        action="store_true",
        default=True,
        help="Enable fallback segmentation (default: True)"
    )
    parser.add_argument(
        "--fallback-method",
        choices=["otsu_morph", "intensity", "fcm"],
        default="otsu_morph",
        help="Fallback method (default: otsu_morph)"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("demo_output"),
        help="Output directory for demo images"
    )
    parser.add_argument(
        "--simulate-cam-failure",
        action="store_true",
        help="Simulate CAM failure to trigger fallback"
    )

    args = parser.parse_args()

    print("=" * 60)
    print("PREPROCESSING & FALLBACK SEGMENTATION DEMO")
    print("=" * 60)

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Create synthetic image
    print("\n[1] Creating synthetic brain MRI with tumor blob...")
    image, true_tumor_mask = create_synthetic_tumor_image()
    print(f"    Image shape: {image.shape}")
    print(f"    True tumor area: {true_tumor_mask.sum()} pixels")

    # Save original
    Image.fromarray(image).save(args.output_dir / "1_original.png")
    print(f"    Saved: {args.output_dir}/1_original.png")

    # ============================================
    # Step 2: Preprocessing Enhancement
    # ============================================
    print("\n[2] Preprocessing Enhancement")
    print(f"    Enabled: {args.enable_enhancement}")

    preprocess_config = PreprocessingConfig(
        enable_enhancement=args.enable_enhancement,
        clahe_clip_limit=args.clahe_clip,
        clahe_tile_grid=(args.clahe_grid, args.clahe_grid),
        median_kernel=args.median_kernel,
        save_debug_images=False  # We'll save manually
    )

    enhancer = PreprocessingEnhancer(preprocess_config, verbose=True)
    enhancement_result = enhancer.enhance(image)

    if enhancement_result.enhancement_applied:
        print(f"    CLAHE: clip_limit={args.clahe_clip}, grid={args.clahe_grid}x{args.clahe_grid}")
        print(f"    Median kernel: {args.median_kernel}")
        print(f"    Contrast: {enhancement_result.contrast_ratio_before:.3f} -> {enhancement_result.contrast_ratio_after:.3f}")

        Image.fromarray(enhancement_result.enhanced_image).save(
            args.output_dir / "2_enhanced.png"
        )
        print(f"    Saved: {args.output_dir}/2_enhanced.png")
    else:
        print("    Enhancement disabled - using original image")

    # ============================================
    # Step 3: Simulate CAM (or failure)
    # ============================================
    print("\n[3] CAM-based Localization (simulated)")

    if args.simulate_cam_failure:
        print("    Simulating CAM failure (empty mask)...")
        cam_mask = np.zeros_like(image, dtype=bool)
        cam_reliability = 0.1
    else:
        print("    Simulating successful CAM...")
        # Create a slightly offset version of true tumor (simulating CAM)
        h, w = image.shape
        y, x = np.ogrid[:h, :w]
        cam_center = (105, 125)  # Slightly offset
        cam_mask = ((x - cam_center[1])**2 + (y - cam_center[0])**2) < 22**2
        cam_reliability = 0.75

    print(f"    CAM mask area: {cam_mask.sum()} pixels")
    print(f"    CAM reliability: {cam_reliability:.3f}")

    # Save CAM mask visualization
    cam_vis = draw_bbox_on_image(image, _mask_to_bbox(cam_mask), color=(255, 0, 0))
    Image.fromarray(cam_vis).save(args.output_dir / "3_cam_result.png")
    print(f"    Saved: {args.output_dir}/3_cam_result.png")

    # ============================================
    # Step 4: Fallback Segmentation
    # ============================================
    print("\n[4] Fallback Segmentation")
    print(f"    Enabled: {args.enable_fallback}")
    print(f"    Method: {args.fallback_method}")

    fallback_config = FallbackConfig(
        enable_fallback=args.enable_fallback,
        min_reliability_threshold=0.3,
        min_area_threshold=50,
        fallback_method=args.fallback_method
    )

    segmenter = FallbackSegmenter(fallback_config, verbose=True)

    # Use enhanced image for fallback if available
    image_for_fallback = (
        enhancement_result.enhanced_image
        if enhancement_result.enhancement_applied
        else image
    )

    fallback_result = segmenter.segment(
        image=image_for_fallback,
        cam_mask=cam_mask,
        cam_reliability=cam_reliability
    )

    print(f"\n    Fallback triggered: {fallback_result.fallback_used}")
    if fallback_result.fallback_used:
        print(f"    Trigger reason: {fallback_result.trigger_reason}")
        print(f"    Fallback method: {fallback_result.fallback_method}")
        print(f"    Fallback area: {fallback_result.area_px} pixels")
        print(f"    Fallback reliability: {fallback_result.reliability:.3f}")
        print(f"    Fallback bbox: {fallback_result.bbox}")

        # Save fallback result
        fallback_vis = draw_bbox_on_image(image, fallback_result.bbox, color=(0, 255, 0))
        Image.fromarray(fallback_vis).save(args.output_dir / "4_fallback_result.png")
        print(f"    Saved: {args.output_dir}/4_fallback_result.png")

        # Save fallback mask
        fallback_mask_vis = (fallback_result.mask.astype(np.uint8) * 255)
        Image.fromarray(fallback_mask_vis).save(args.output_dir / "4_fallback_mask.png")
        print(f"    Saved: {args.output_dir}/4_fallback_mask.png")

        # Compute overlap with true tumor
        overlap = (fallback_result.mask & true_tumor_mask).sum()
        overlap_ratio = overlap / true_tumor_mask.sum() if true_tumor_mask.sum() > 0 else 0
        print(f"\n    Overlap with true tumor: {overlap_ratio*100:.1f}%")

    # ============================================
    # Step 5: Final Results
    # ============================================
    print("\n[5] Final Results")

    final_mask = fallback_result.mask if fallback_result.fallback_used else cam_mask
    final_bbox = fallback_result.bbox if fallback_result.fallback_used else _mask_to_bbox(cam_mask)

    # Create final visualization
    final_vis = draw_bbox_on_image(image, final_bbox, color=(0, 255, 0), thickness=3)
    Image.fromarray(final_vis).save(args.output_dir / "5_final_result.png")
    print(f"    Saved: {args.output_dir}/5_final_result.png")

    print(f"\n    Final tumor pixels: {final_mask.sum()}")
    print(f"    Final bbox: {final_bbox}")

    # Save summary JSON
    summary = {
        "preprocessing": {
            "enabled": args.enable_enhancement,
            "clahe_applied": enhancement_result.clahe_applied,
            "median_applied": enhancement_result.median_applied,
            "contrast_before": enhancement_result.contrast_ratio_before,
            "contrast_after": enhancement_result.contrast_ratio_after
        },
        "cam": {
            "simulated_failure": args.simulate_cam_failure,
            "area_px": int(cam_mask.sum()),
            "reliability": cam_reliability
        },
        "fallback": {
            "enabled": args.enable_fallback,
            "triggered": fallback_result.fallback_used,
            "trigger_reason": fallback_result.trigger_reason,
            "method": fallback_result.fallback_method,
            "area_px": fallback_result.area_px,
            "reliability": fallback_result.reliability
        },
        "final": {
            "tumor_pixels": int(final_mask.sum()),
            "bbox": list(final_bbox)
        }
    }

    with open(args.output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n    Saved: {args.output_dir}/summary.json")

    print("\n" + "=" * 60)
    print("DEMO COMPLETE")
    print("=" * 60)

    return 0


def _mask_to_bbox(mask):
    """Convert binary mask to bounding box."""
    if mask.sum() == 0:
        h, w = mask.shape
        return (w//4, h//4, 3*w//4, 3*h//4)

    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    y1, y2 = np.where(rows)[0][[0, -1]]
    x1, x2 = np.where(cols)[0][[0, -1]]
    return (int(x1), int(y1), int(x2), int(y2))


if __name__ == "__main__":
    raise SystemExit(main())

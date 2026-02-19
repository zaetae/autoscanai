#!/usr/bin/env python3
"""
Test script for ROI alignment with before/after screenshots.

Generates side-by-side comparison images showing:
- Before: Original baseline and followup ROIs
- After: Followup ROI translated to align with baseline

Usage:
    cd /data/users/zaineb/projects/AutoScanAI2/AutoScanAI
    python scripts/test_roi_alignment.py

    # With custom volumes:
    python scripts/test_roi_alignment.py \
        --baseline static/outputs/Te-me_0015/brain_3d_atlas.nii.gz \
        --followup static/outputs/Te-me_0072/brain_3d_atlas.nii.gz \
        --output static/outputs/alignment_test/

Output:
    Creates PNG files showing before/after alignment comparison.
"""

import sys
from pathlib import Path
import argparse
from datetime import datetime

# Add src to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))


def create_comparison_image(
    baseline_roi,
    followup_roi_before,
    followup_roi_after,
    translation,
    output_path
):
    """Create a side-by-side comparison image."""
    import numpy as np

    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, creating simple numpy-based output")
        # Fallback: save as numpy arrays
        np.save(str(output_path).replace('.png', '_baseline.npy'), baseline_roi)
        np.save(str(output_path).replace('.png', '_followup_before.npy'), followup_roi_before)
        np.save(str(output_path).replace('.png', '_followup_after.npy'), followup_roi_after)
        print(f"Saved numpy arrays to {output_path.parent}")
        return

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Row 1: Individual images
    axes[0, 0].imshow(baseline_roi, cmap='gray')
    axes[0, 0].set_title('Baseline ROI', fontsize=12)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(followup_roi_before, cmap='gray')
    axes[0, 1].set_title('Followup ROI (Before)', fontsize=12)
    axes[0, 1].axis('off')

    axes[0, 2].imshow(followup_roi_after, cmap='gray')
    axes[0, 2].set_title(f'Followup ROI (After)\ntx={translation[0]:.1f}, ty={translation[1]:.1f}', fontsize=12)
    axes[0, 2].axis('off')

    # Row 2: Overlays
    # Normalize for overlay
    def normalize(img):
        img = img.astype(np.float32)
        if img.max() > img.min():
            return (img - img.min()) / (img.max() - img.min())
        return img

    baseline_norm = normalize(baseline_roi)
    followup_before_norm = normalize(followup_roi_before)
    followup_after_norm = normalize(followup_roi_after)

    # Create RGB overlays (baseline=red, followup=green)
    h, w = baseline_norm.shape
    h2, w2 = followup_before_norm.shape

    # Ensure same size for overlay
    min_h, min_w = min(h, h2), min(w, w2)
    b = baseline_norm[:min_h, :min_w]
    fb = followup_before_norm[:min_h, :min_w]
    fa = followup_after_norm[:min_h, :min_w]

    overlay_before = np.stack([b, fb, np.zeros_like(b)], axis=-1)
    overlay_after = np.stack([b, fa, np.zeros_like(b)], axis=-1)

    axes[1, 0].imshow(overlay_before)
    axes[1, 0].set_title('Overlay BEFORE\n(Red=Baseline, Green=Followup)', fontsize=11)
    axes[1, 0].axis('off')

    axes[1, 1].imshow(overlay_after)
    axes[1, 1].set_title('Overlay AFTER alignment\n(Red=Baseline, Green=Followup)', fontsize=11)
    axes[1, 1].axis('off')

    # Difference images
    diff_before = np.abs(b - fb)
    diff_after = np.abs(b - fa)

    axes[1, 2].imshow(diff_before, cmap='hot')
    axes[1, 2].set_title(f'Difference BEFORE\nMean: {diff_before.mean():.4f}', fontsize=11)
    axes[1, 2].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Saved comparison image: {output_path}")


def test_roi_alignment(baseline_path, followup_path, output_dir, roi=None):
    """Test ROI alignment and generate comparison images."""

    print("=" * 70)
    print("ROI ALIGNMENT TEST")
    print("=" * 70)
    print()

    # Import modules
    try:
        from slice_matcher import load_volume, find_best_matching_slice
        from roi_aligner import align_roi_from_volumes, apply_translation, extract_roi, HAS_SCIPY
    except ImportError as e:
        print(f"ERROR: Failed to import modules: {e}")
        return False

    print(f"scipy available: {HAS_SCIPY}")
    if not HAS_SCIPY:
        print("ERROR: scipy required for alignment")
        return False

    print()

    # Check files
    baseline_path = Path(baseline_path)
    followup_path = Path(followup_path)
    output_dir = Path(output_dir)

    if not baseline_path.exists():
        print(f"ERROR: Baseline not found: {baseline_path}")
        return False
    if not followup_path.exists():
        print(f"ERROR: Followup not found: {followup_path}")
        return False

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Baseline: {baseline_path}")
    print(f"Followup: {followup_path}")
    print(f"Output:   {output_dir}")
    print()

    # Load volumes
    print("Loading volumes...")
    try:
        baseline_vol = load_volume(baseline_path)
        followup_vol = load_volume(followup_path)
    except Exception as e:
        print(f"ERROR: Failed to load volumes: {e}")
        return False

    print(f"  Baseline shape: {baseline_vol.shape}")
    print(f"  Followup shape: {followup_vol.shape}")
    print()

    # Default ROI (center region)
    if roi is None:
        roi = {'x': 0.25, 'y': 0.25, 'width': 0.5, 'height': 0.5}

    print(f"ROI: x={roi['x']}, y={roi['y']}, w={roi['width']}, h={roi['height']}")
    print()

    # Test slice matching first
    baseline_slice_idx = baseline_vol.shape[0] // 2
    print(f"Testing with baseline slice {baseline_slice_idx}...")

    match_result = find_best_matching_slice(
        baseline_vol, followup_vol,
        baseline_slice_idx, roi, metric='ncc'
    )
    followup_slice_idx = match_result.matched_slice_index

    print(f"  Matched followup slice: {followup_slice_idx}")
    print(f"  Match score: {match_result.similarity_score:.4f}")
    print()

    # Compute alignment
    print("Computing alignment...")
    try:
        alignment = align_roi_from_volumes(
            baseline_vol, followup_vol,
            baseline_slice_idx, followup_slice_idx,
            roi, method='translation'
        )
    except Exception as e:
        print(f"ERROR: Alignment failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    print(f"  Translation: tx={alignment.translation_x:.2f}, ty={alignment.translation_y:.2f}")
    print(f"  Correlation score: {alignment.correlation_score:.4f}")
    print()

    # Extract slices and ROIs
    print("Generating comparison images...")
    import numpy as np

    baseline_slice = baseline_vol[baseline_slice_idx]
    followup_slice = followup_vol[followup_slice_idx]

    if len(baseline_slice.shape) == 3:
        baseline_slice = baseline_slice.mean(axis=-1)
    if len(followup_slice.shape) == 3:
        followup_slice = followup_slice.mean(axis=-1)

    baseline_roi_img = extract_roi(baseline_slice, roi)
    followup_roi_before = extract_roi(followup_slice, roi)

    # Apply alignment to followup
    followup_aligned = apply_translation(
        followup_slice,
        alignment.translation_x,
        alignment.translation_y
    )
    followup_roi_after = extract_roi(followup_aligned, roi)

    # Generate comparison image
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"alignment_comparison_{timestamp}.png"

    create_comparison_image(
        baseline_roi_img,
        followup_roi_before,
        followup_roi_after,
        (alignment.translation_x, alignment.translation_y),
        output_path
    )

    # Also save full slice comparison
    full_output = output_dir / f"alignment_full_slice_{timestamp}.png"
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(baseline_slice, cmap='gray')
        axes[0].set_title(f'Baseline (slice {baseline_slice_idx})')
        axes[0].axis('off')

        axes[1].imshow(followup_slice, cmap='gray')
        axes[1].set_title(f'Followup BEFORE (slice {followup_slice_idx})')
        axes[1].axis('off')

        axes[2].imshow(followup_aligned, cmap='gray')
        axes[2].set_title(f'Followup AFTER alignment\ntx={alignment.translation_x:.1f}, ty={alignment.translation_y:.1f}')
        axes[2].axis('off')

        # Draw ROI rectangles
        for ax in axes:
            h, w = baseline_slice.shape
            rect_x = roi['x'] * w
            rect_y = roi['y'] * h
            rect_w = roi['width'] * w
            rect_h = roi['height'] * h
            rect = plt.Rectangle((rect_x, rect_y), rect_w, rect_h,
                                  fill=False, edgecolor='red', linewidth=2)
            ax.add_patch(rect)

        plt.tight_layout()
        plt.savefig(full_output, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved full slice comparison: {full_output}")
    except Exception as e:
        print(f"Warning: Could not save full slice comparison: {e}")

    print()
    print("=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"  Baseline slice:    {baseline_slice_idx}")
    print(f"  Matched slice:     {followup_slice_idx}")
    print(f"  Translation X:     {alignment.translation_x:.2f} pixels")
    print(f"  Translation Y:     {alignment.translation_y:.2f} pixels")
    print(f"  Correlation:       {alignment.correlation_score:.4f}")
    print()
    print(f"  Output files:")
    print(f"    {output_path}")
    if full_output.exists():
        print(f"    {full_output}")
    print()
    print("TEST COMPLETED SUCCESSFULLY")
    print("=" * 70)

    return True


def main():
    parser = argparse.ArgumentParser(
        description="Test ROI alignment with before/after screenshots"
    )
    parser.add_argument(
        "--baseline", type=str,
        default=None,
        help="Path to baseline volume"
    )
    parser.add_argument(
        "--followup", type=str,
        default=None,
        help="Path to followup volume"
    )
    parser.add_argument(
        "--output", type=str,
        default=None,
        help="Output directory for screenshots"
    )
    parser.add_argument(
        "--roi-x", type=float, default=0.25,
        help="ROI x coordinate (normalized)"
    )
    parser.add_argument(
        "--roi-y", type=float, default=0.25,
        help="ROI y coordinate (normalized)"
    )
    parser.add_argument(
        "--roi-w", type=float, default=0.5,
        help="ROI width (normalized)"
    )
    parser.add_argument(
        "--roi-h", type=float, default=0.5,
        help="ROI height (normalized)"
    )

    args = parser.parse_args()

    # Defaults
    if args.baseline is None:
        args.baseline = ROOT / "static/outputs/Te-me_0015/brain_3d_atlas.nii.gz"
    if args.followup is None:
        args.followup = ROOT / "static/outputs/Te-me_0072/brain_3d_atlas.nii.gz"
    if args.output is None:
        args.output = ROOT / "static/outputs/alignment_test"

    roi = {
        'x': args.roi_x,
        'y': args.roi_y,
        'width': args.roi_w,
        'height': args.roi_h
    }

    success = test_roi_alignment(args.baseline, args.followup, args.output, roi)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())

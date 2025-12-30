#!/usr/bin/env python3
"""
A/B Test: Baseline vs MedSAM Segmentation

Compares baseline segmentation (no MedSAM) with MedSAM HF mode.
Shows tumor pixel counts and bbox strategy used.

Usage:
    python scripts/ab_test_medsam.py --image uploads/BT-MRI_Test_GL_96.jpg \
        --model-id wanglab/medsam-vit-base \
        --bbox-thresh 0.3 \
        --bbox-padding 15

Author: AutoScanAI Team
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from brain_3d_reconstructor import Brain3DReconstructor


def run_baseline(image_path: Path, device: str = "cpu"):
    """Run baseline segmentation without MedSAM."""
    print("\n" + "="*80)
    print("TEST 1: BASELINE SEGMENTATION (No MedSAM)")
    print("="*80)
    
    # Load image
    img = Image.open(image_path).convert('L')
    img_array = np.array(img).astype(np.float32) / 255.0
    H, W = img_array.shape
    
    print(f"Image: {image_path}")
    print(f"Size: {W}x{H}")
    
    # Initialize reconstructor
    reconstructor = Brain3DReconstructor(device=device)
    
    # Preprocess
    img_tensor = torch.from_numpy(img_array).unsqueeze(0).unsqueeze(0)
    img_resized = torch.nn.functional.interpolate(
        img_tensor, 
        size=(256, 256), 
        mode='bilinear', 
        align_corners=False
    )
    
    # Segment
    mask = reconstructor.segment_tumor(img_resized, threshold=0.5)
    
    # Resize mask to original size
    if mask.shape != (H, W):
        mask_img = Image.fromarray((mask * 255).astype(np.uint8))
        mask_img = mask_img.resize((W, H), Image.NEAREST)
        mask = (np.array(mask_img) > 127).astype(bool)
    
    tumor_pixels = int(mask.sum())
    tumor_percent = (tumor_pixels / (H * W)) * 100
    
    print(f"\nResults:")
    print(f"  Tumor pixels: {tumor_pixels:,}")
    print(f"  Coverage: {tumor_percent:.2f}%")
    
    return tumor_pixels, tumor_percent


def run_medsam(
    image_path: Path,
    model_id: str,
    bbox_thresh: float = 0.5,
    bbox_padding: int = 10,
    device: str = "cpu"
):
    """Run MedSAM segmentation."""
    print("\n" + "="*80)
    print("TEST 2: MedSAM SEGMENTATION (Hugging Face)")
    print("="*80)
    
    # Load image
    img = Image.open(image_path).convert('L')
    img_array = np.array(img).astype(np.float32) / 255.0
    H, W = img_array.shape
    
    print(f"Image: {image_path}")
    print(f"Size: {W}x{H}")
    print(f"Model: {model_id}")
    print(f"Bbox thresh: {bbox_thresh}")
    print(f"Bbox padding: {bbox_padding}")
    
    # Initialize reconstructor and MedSAM
    reconstructor = Brain3DReconstructor(device=device)
    
    from medsam_segmenter import create_medsam_segmenter
    
    print("\nInitializing MedSAM...")
    try:
        medsam_segmenter = create_medsam_segmenter(
            model_id=model_id,
            device=device
        )
    except Exception as e:
        print(f"\n[ERROR] Failed to initialize MedSAM: {e}")
        return None, None, None
    
    # Preprocess
    img_tensor = torch.from_numpy(img_array).unsqueeze(0).unsqueeze(0)
    img_resized = torch.nn.functional.interpolate(
        img_tensor, 
        size=(256, 256), 
        mode='bilinear', 
        align_corners=False
    )
    
    # Segment with MedSAM
    print("\nRunning MedSAM segmentation with auto-retry...")
    print("-" * 60)
    mask = reconstructor.segment_tumor_with_medsam(
        image_array=img_array,
        image_tensor=img_resized,
        medsam_segmenter=medsam_segmenter,
        bbox_thresh=bbox_thresh,
        bbox_padding=bbox_padding
    )
    print("-" * 60)
    
    tumor_pixels = int(mask.sum())
    tumor_percent = (tumor_pixels / (H * W)) * 100
    
    print(f"\nFinal Results:")
    print(f"  Tumor pixels: {tumor_pixels:,}")
    print(f"  Coverage: {tumor_percent:.2f}%")
    
    return tumor_pixels, tumor_percent


def main():
    parser = argparse.ArgumentParser(
        description="A/B test baseline vs MedSAM segmentation"
    )
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to input MRI image"
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="wanglab/medsam-vit-base",
        help="Hugging Face model ID (default: wanglab/medsam-vit-base)"
    )
    parser.add_argument(
        "--bbox-thresh",
        type=float,
        default=0.5,
        help="Bbox threshold (default: 0.5)"
    )
    parser.add_argument(
        "--bbox-padding",
        type=int,
        default=10,
        help="Bbox padding in pixels (default: 10)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device for inference (default: cpu)"
    )
    
    args = parser.parse_args()
    
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"[ERROR] Image not found: {image_path}")
        sys.exit(1)
    
    print("\n" + "="*80)
    print("MedSAM A/B Test")
    print("="*80)
    
    # Run baseline
    baseline_pixels, baseline_percent = run_baseline(image_path, args.device)
    
    # Run MedSAM
    medsam_result = run_medsam(
        image_path,
        args.model_id,
        args.bbox_thresh,
        args.bbox_padding,
        args.device
    )
    
    if medsam_result is not None:
        medsam_pixels, medsam_percent = medsam_result
    else:
        medsam_pixels, medsam_percent = None, None
    
    # Summary
    print("\n" + "="*80)
    print("COMPARISON SUMMARY")
    print("="*80)
    print(f"Baseline:  {baseline_pixels:,} pixels ({baseline_percent:.2f}%)")
    
    if medsam_pixels is not None:
        print(f"MedSAM:    {medsam_pixels:,} pixels ({medsam_percent:.2f}%)")
        
        if baseline_pixels > 0:
            change = ((medsam_pixels - baseline_pixels) / baseline_pixels) * 100
            print(f"Change:    {change:+.1f}%")
        else:
            print(f"Change:    N/A (baseline was empty)")
        
        print("\n✓ MedSAM test completed successfully")
    else:
        print("MedSAM:    FAILED (see errors above)")
        print("\n✗ MedSAM test failed")
    
    print("="*80 + "\n")


if __name__ == "__main__":
    main()

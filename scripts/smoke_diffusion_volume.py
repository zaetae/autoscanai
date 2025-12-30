#!/usr/bin/env python3
"""
Smoke Test for Diffusion Volume Generation

Tests the diffusion backend for slice-to-volume synthesis.
Loads a single MRI slice and generates a 3D volume using diffusion models.

Usage:
    python scripts/smoke_diffusion_volume.py --image <path> --model-id <HF_model>

Author: AutoScanAI Team
"""

import sys
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def main():
    parser = argparse.ArgumentParser(
        description="Smoke test for diffusion volume generation"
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
        default="stabilityai/stable-diffusion-2-1",
        help="Hugging Face diffusion model ID (default: stabilityai/stable-diffusion-2-1)"
    )
    parser.add_argument(
        "--num-slices",
        type=int,
        default=8,
        help="Number of slices to generate (default: 8)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device for inference (default: cpu)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="/tmp/diffusion_smoke_test",
        help="Output directory (default: /tmp/diffusion_smoke_test)"
    )
    
    args = parser.parse_args()
    
    # Validate input
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"[ERROR] Image not found: {image_path}")
        sys.exit(1)
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("="*80)
    print("DIFFUSION VOLUME GENERATION - SMOKE TEST")
    print("="*80)
    print(f"Image: {image_path}")
    print(f"Model: {args.model_id}")
    print(f"Slices: {args.num_slices}")
    print(f"Device: {args.device}")
    print(f"Output: {output_dir}")
    print("="*80)
    
    # Load image
    print("\n[1/3] Loading image...")
    img = Image.open(image_path).convert('L')
    img_array = np.array(img).astype(np.float32)
    img_array = (img_array - img_array.min()) / (img_array.max() - img_array.min() + 1e-8)
    print(f"  ✓ Image shape: {img_array.shape}")
    print(f"  ✓ Value range: [{img_array.min():.3f}, {img_array.max():.3f}]")
    
    # Initialize diffusion volume generator
    print(f"\n[2/3] Initializing diffusion backend...")
    try:
        from slice_to_volume_generator import DiffusionVolumeGenerator
        
        generator = DiffusionVolumeGenerator(
            model_id=args.model_id,
            device=args.device,
            strength_min=0.15,
            strength_max=0.65,
            guidance=4.0,
            steps=20,
            seed=0
        )
        print(f"  ✓ Generator initialized")
        
    except Exception as e:
        print(f"  ✗ Failed to initialize: {e}")
        sys.exit(1)
    
    # Generate volume
    print(f"\n[3/3] Generating {args.num_slices}-slice volume...")
    try:
        volume_3d = generator.generate(
            slice_2d=img_array,
            num_slices=args.num_slices
        )
        
        print(f"\n  ✓ Volume generated successfully!")
        print(f"  ✓ Shape: {volume_3d.shape}")
        print(f"  ✓ Min: {volume_3d.min():.4f}")
        print(f"  ✓ Max: {volume_3d.max():.4f}")
        print(f"  ✓ Mean: {volume_3d.mean():.4f}")
        print(f"  ✓ Std: {volume_3d.std():.4f}")
        
    except Exception as e:
        print(f"  ✗ Generation failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Save volume as NIfTI
    print(f"\n[SAVE] Saving volume...")
    try:
        import nibabel as nib
        
        output_path = output_dir / f"{image_path.stem}_diffusion_volume.nii.gz"
        affine = np.eye(4, dtype=np.float32)
        img_nifti = nib.Nifti1Image(volume_3d.astype(np.float32), affine)
        nib.save(img_nifti, str(output_path))
        
        print(f"  ✓ Saved: {output_path}")
        print(f"  ✓ Size: {output_path.stat().st_size / 1024:.1f} KB")
        
    except Exception as e:
        print(f"  ✗ Save failed: {e}")
        sys.exit(1)
    
    print("\n" + "="*80)
    print("✓ SMOKE TEST PASSED")
    print("="*80)
    print(f"\nOutput: {output_path}")
    print(f"Volume shape: {volume_3d.shape}")
    print(f"Value range: [{volume_3d.min():.3f}, {volume_3d.max():.3f}]")
    print(f"Mean: {volume_3d.mean():.3f}, Std: {volume_3d.std():.3f}")


if __name__ == "__main__":
    main()

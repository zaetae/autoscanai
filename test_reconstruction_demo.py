#!/usr/bin/env python3
"""
Quick Demo: Test 3D Reconstruction on Sample Images

This script tests the 3D reconstruction system on a few sample MRI images
and creates visualizations to verify everything works.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

print("\n" + "="*80)
print("3D BRAIN RECONSTRUCTION - DEMO TEST")
print("="*80)

# Check dependencies
print("\n[STEP 1/4] Checking dependencies...")
try:
    import numpy as np
    import torch
    import nibabel as nib
    from PIL import Image
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    from skimage.measure import marching_cubes
    print("✓ All required packages installed")
except ImportError as e:
    print(f"✗ Missing dependency: {e}")
    print("\nPlease install:")
    print("  pip install numpy torch nibabel pillow matplotlib scikit-image")
    sys.exit(1)

# Import our modules
print("\n[STEP 2/4] Loading reconstruction modules...")
try:
    from brain_3d_reconstructor import Brain3DReconstructor
    from advanced_3d_visualizer import Advanced3DVisualizer
    print("✓ Modules loaded successfully")
except ImportError as e:
    print(f"✗ Failed to import modules: {e}")
    sys.exit(1)

# Find sample images
print("\n[STEP 3/4] Finding sample MRI images...")
data_dir = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI/data")

# Try to find a few good sample images
sample_images = []

# Look for meningioma samples
meningioma_dir = data_dir / "Testing" / "meningioma"
if meningioma_dir.exists():
    meningioma_samples = list(meningioma_dir.glob("*.jpg"))[:2]
    sample_images.extend(meningioma_samples)

# Look for glioma samples
glioma_dir = data_dir / "maxwell_brain_tumor" / "multi_class_dataset" / "glioma"
if glioma_dir.exists():
    glioma_samples = list(glioma_dir.glob("*.png"))[:1]
    sample_images.extend(glioma_samples)

if not sample_images:
    print("✗ No sample images found in data directory")
    print("  Please ensure you have MRI images in data/Testing/ or data/maxwell_brain_tumor/")
    sys.exit(1)

print(f"✓ Found {len(sample_images)} sample images to test")
for img in sample_images:
    print(f"  • {img.name}")

# Run reconstruction on samples
print("\n[STEP 4/4] Running 3D reconstruction...")
print("-"*80)

output_base = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI/results/demo_test")
output_base.mkdir(parents=True, exist_ok=True)

# Initialize reconstructor (CPU mode for compatibility)
reconstructor = Brain3DReconstructor(device='cpu', use_pretrained=False)
visualizer = Advanced3DVisualizer(output_dir=output_base / "visualizations")

print("\nProcessing images (this may take 1-2 minutes per image)...\n")

for idx, image_path in enumerate(sample_images, 1):
    print(f"\n{'='*80}")
    print(f"IMAGE {idx}/{len(sample_images)}: {image_path.name}")
    print('='*80)
    
    try:
        # Create output directory for this image
        image_stem = image_path.stem
        output_dir = output_base / image_stem
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Run reconstruction (quick mode with 32 slices for speed)
        print(f"\n[INFO] Reconstructing 3D volume...")
        results = reconstructor.reconstruct_from_mri(
            image_path=image_path,
            output_dir=output_dir,
            num_slices=32,  # Reduced for speed
            save_intermediate=True
        )
        
        # Create visualizations
        print(f"\n[INFO] Creating visualizations...")
        
        # Multi-view slices
        visualizer.output_dir = output_dir
        visualizer.create_multi_view_slices(
            results['brain_volume'],
            results['tumor_mask_3d'],
            output_path=output_dir / f"{image_stem}_multiview.png",
            title=f"3D Reconstruction: {image_stem}"
        )
        
        # Pipeline overview
        visualizer.visualize_reconstruction_pipeline(
            results['original_image'],
            results['depth_map'],
            results['tumor_mask_2d'],
            results['brain_volume'],
            results['tumor_mask_3d'],
            output_path=output_dir / f"{image_stem}_pipeline.png"
        )
        
        print(f"\n✓ Completed: {image_stem}")
        print(f"  Output directory: {output_dir}")
        print(f"  Files created:")
        print(f"    • {image_stem}_brain_3d.nii.gz")
        print(f"    • {image_stem}_tumor_mask_3d.nii.gz")
        print(f"    • {image_stem}_multiview.png")
        print(f"    • {image_stem}_pipeline.png")
        
    except Exception as e:
        print(f"\n✗ Error processing {image_path.name}: {e}")
        import traceback
        traceback.print_exc()
        continue

# Summary
print("\n" + "="*80)
print("DEMO TEST COMPLETE")
print("="*80)
print(f"\nAll results saved to: {output_base}")
print("\nTo view results:")
print(f"  1. Open Finder: open {output_base}")
print(f"  2. View visualizations in each image folder")
print(f"  3. View 3D volumes with: python src/view_3d_mri.py <path_to_nii_file>")
print("\nNext steps:")
print("  • Try full pipeline: python src/reconstruct_3d_pipeline.py <image> --full-pipeline")
print("  • Run on more images with higher resolution (--num-slices 64 or 128)")
print("  • Explore the generated visualizations and 3D volumes")
print("\n" + "="*80 + "\n")

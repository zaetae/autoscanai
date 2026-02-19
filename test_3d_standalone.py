#!/usr/bin/env python3
"""
Standalone 3D Brain Reconstruction Test

Test the 3D reconstruction independently before integrating into the main app.
"""

import sys
from pathlib import Path
import numpy as np
from PIL import Image

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

print("\n" + "="*80)
print("🧠 TESTING 3D BRAIN RECONSTRUCTION")
print("="*80 + "\n")

# Step 1: Test imports
print("[1/5] Testing imports...")
try:
    from atlas_brain_3d import AtlasBrain3D
    import nibabel as nib
    from skimage.measure import marching_cubes
    from scipy.ndimage import gaussian_filter
    print("  ✓ All imports successful")
except ImportError as e:
    print(f"  ✗ Import failed: {e}")
    print("\nInstall missing packages:")
    print("  pip install nibabel scikit-image scipy")
    sys.exit(1)

# Step 2: Initialize reconstructor
print("\n[2/5] Initializing 3D reconstructor...")
try:
    reconstructor = AtlasBrain3D()
    print("  ✓ Reconstructor initialized")
except Exception as e:
    print(f"  ✗ Initialization failed: {e}")
    sys.exit(1)

# Step 3: Test with sample image
print("\n[3/5] Testing with sample MRI image...")
test_image = Path("data/Testing/meningioma/Te-me_0304.jpg")

if not test_image.exists():
    print(f"  ✗ Test image not found: {test_image}")
    print("\nPlease provide a test image path:")
    test_image = input("  Path: ").strip()
    test_image = Path(test_image)
    if not test_image.exists():
        print("  ✗ Image still not found. Exiting.")
        sys.exit(1)

print(f"  Using: {test_image}")

# Create output directory
output_dir = Path("test_3d_output")
output_dir.mkdir(exist_ok=True)
print(f"  Output: {output_dir}")

# Step 4: Run reconstruction
print("\n[4/5] Running 3D reconstruction...")
print("  This may take 10-30 seconds...")

try:
    results = reconstructor.reconstruct_3d_brain(
        image_path=str(test_image),
        output_dir=output_dir,
        atlas_size=128  # Smaller for faster testing
    )
    
    print("  ✓ Reconstruction complete!")
    print(f"    - NIfTI file: {results.get('nifti_path', 'N/A')}")
    print(f"    - Overview: {results.get('overview_png', results.get('overview_path', 'N/A'))}")
    
except Exception as e:
    print(f"  ✗ Reconstruction failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 5: Extract mesh data
print("\n[5/5] Extracting mesh for visualization...")

def extract_mesh_data(nifti_path, threshold_percentile=35):
    """Extract mesh from NIfTI volume."""
    img = nib.load(str(nifti_path))
    volume = img.get_fdata()
    
    print(f"  Volume shape: {volume.shape}")
    print(f"  Value range: {volume.min():.3f} to {volume.max():.3f}")
    
    # Smooth
    volume = gaussian_filter(volume, sigma=3)
    
    # Threshold
    non_zero = volume[volume > 0]
    if len(non_zero) == 0:
        return None
    
    threshold = np.percentile(non_zero, threshold_percentile)
    print(f"  Threshold: {threshold:.4f} ({threshold_percentile}th percentile)")
    
    # Extract surface
    verts, faces, normals, values = marching_cubes(
        volume,
        level=threshold,
        spacing=(1.0, 1.0, 1.0),
        step_size=2
    )
    
    print(f"  Extracted mesh:")
    print(f"    - Vertices: {len(verts):,}")
    print(f"    - Faces: {len(faces):,}")
    
    # Reduce for web
    step = max(1, len(verts) // 50000)
    if step > 1:
        verts = verts[::step]
        print(f"    - Decimated to: {len(verts):,} vertices (step={step})")
    
    # Normalize
    center = verts.mean(axis=0)
    verts = verts - center
    max_dist = np.abs(verts).max()
    verts = verts / max_dist
    
    return {
        'vertices': verts,
        'faces': faces,
        'vertex_count': len(verts),
        'face_count': len(faces)
    }

try:
    mesh_data = extract_mesh_data(results['nifti_path'])
    
    if mesh_data:
        print("  ✓ Mesh extraction successful!")
        print(f"    - Final vertices: {mesh_data['vertex_count']:,}")
        print(f"    - Final faces: {mesh_data['face_count']:,}")
    else:
        print("  ✗ Mesh extraction returned None")
        
except Exception as e:
    print(f"  ✗ Mesh extraction failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Summary
print("\n" + "="*80)
print("✅ 3D RECONSTRUCTION TEST COMPLETE")
print("="*80)
print("\nGenerated files:")
print(f"  1. NIfTI volume: {output_dir}/brain_3d_atlas.nii.gz")
print(f"  2. Overview PNG: {output_dir}/reconstruction_overview.png")
print("\nMesh statistics:")
print(f"  - Vertices: {mesh_data['vertex_count']:,}")
print(f"  - Faces: {mesh_data['face_count']:,}")
print(f"  - Ready for web visualization: ✓")

print("\n" + "="*80)
print("🎉 READY TO INTEGRATE INTO STREAMLIT APP!")
print("="*80)
print("\nNext steps:")
print("  1. Review generated files in test_3d_output/")
print("  2. Check reconstruction_overview.png")
print("  3. If satisfied, integrate into notebooks/app.py")
print("\n")

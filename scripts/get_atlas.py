#!/usr/bin/env python3
"""
Download MNI152 Brain Atlas

Downloads the MNI152 T1-weighted brain atlas template for use in
reference 3D brain visualization.

Usage:
    python scripts/get_atlas.py
"""

import urllib.request
from pathlib import Path
import gzip
import shutil


def download_mni152_atlas():
    """
    Download MNI152 1mm brain atlas.
    
    Source: FSL (FMRIB Software Library)
    License: Free for non-commercial use
    """
    
    atlas_dir = Path("assets/atlases")
    atlas_dir.mkdir(parents=True, exist_ok=True)
    
    output_path = atlas_dir / "MNI152_T1_1mm_brain.nii.gz"
    
    if output_path.exists():
        print(f"✓ Atlas already exists: {output_path}")
        print(f"  Size: {output_path.stat().st_size / 1024 / 1024:.1f} MB")
        return output_path
    
    print("Downloading MNI152 brain atlas...")
    print("Source: FSL (FMRIB Software Library)")
    print()
    
    # MNI152 T1 1mm brain template from FSL
    url = "https://ndownloader.figshare.com/files/3133832"
    
    print(f"URL: {url}")
    print(f"Destination: {output_path}")
    print()
    
    try:
        # Download with progress
        def progress_hook(count, block_size, total_size):
            percent = int(count * block_size * 100 / total_size)
            print(f"\rProgress: {percent}%", end='', flush=True)
        
        urllib.request.urlretrieve(url, output_path, progress_hook)
        print()  # New line after progress
        
        print(f"\n✓ Download complete!")
        print(f"  Saved to: {output_path}")
        print(f"  Size: {output_path.stat().st_size / 1024 / 1024:.1f} MB")
        
        return output_path
        
    except Exception as e:
        print(f"\n❌ Download failed: {e}")
        print("\nManual download instructions:")
        print("1. Visit: https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/Atlases")
        print("2. Download MNI152_T1_1mm_brain.nii.gz")
        print(f"3. Place in: {atlas_dir}/")
        return None


def verify_atlas(atlas_path):
    """Verify atlas file is valid NIfTI."""
    try:
        import nibabel as nib
        
        print(f"\nVerifying atlas...")
        nifti = nib.load(str(atlas_path))
        data = nifti.get_fdata()
        
        print(f"✓ Valid NIfTI file")
        print(f"  Shape: {data.shape}")
        print(f"  Data type: {data.dtype}")
        print(f"  Value range: {data.min():.1f} to {data.max():.1f}")
        print(f"  Non-zero voxels: {(data > 0).sum():,}")
        
        return True
        
    except Exception as e:
        print(f"❌ Verification failed: {e}")
        return False


if __name__ == "__main__":
    print("="*60)
    print("MNI152 BRAIN ATLAS DOWNLOADER")
    print("="*60)
    print()
    
    atlas_path = download_mni152_atlas()
    
    if atlas_path and atlas_path.exists():
        verify_atlas(atlas_path)
        
        print()
        print("="*60)
        print("✓ SETUP COMPLETE")
        print("="*60)
        print()
        print("You can now use the real atlas in your pipeline:")
        print(f"  python src/run_reference_3d_from_2d.py input.jpg --atlas {atlas_path}")
        print()
    else:
        print()
        print("="*60)
        print("❌ SETUP FAILED")
        print("="*60)
        print()
        print("Please download the atlas manually and place it in:")
        print(f"  assets/atlases/MNI152_T1_1mm_brain.nii.gz")
        print()

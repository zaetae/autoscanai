# src/make_dummy_brain_nifti.py

from pathlib import Path

import numpy as np
import nibabel as nib

ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")
OUT_DIR = ROOT / "data" / "mri_3d"
OUT_DIR.mkdir(parents=True, exist_ok=True)

out_path = OUT_DIR / "dummy_brain_with_tumor.nii.gz"

# --- Create a fake 3D volume ---
# Size: 128 x 128 x 64
shape = (128, 128, 64)
volume = np.zeros(shape, dtype=np.float32)

# Add a "brain" as a big sphere of intensity 80
cx, cy, cz = 64, 64, 32
radius_brain = 40
for x in range(shape[0]):
    for y in range(shape[1]):
        for z in range(shape[2]):
            if (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 < radius_brain**2:
                volume[x, y, z] = 80.0

# Add a "tumor" as a smaller, brighter blob
tx, ty, tz = 80, 50, 30
radius_tumor = 10
for x in range(shape[0]):
    for y in range(shape[1]):
        for z in range(shape[2]):
            if (x - tx) ** 2 + (y - ty) ** 2 + (z - tz) ** 2 < radius_tumor**2:
                volume[x, y, z] = 140.0

# Create a NIfTI image with an identity affine
affine = np.eye(4, dtype=np.float32)
img = nib.Nifti1Image(volume, affine)

nib.save(img, out_path)
print(f"Saved dummy 3D MRI to: {out_path}")
print("Shape:", shape)
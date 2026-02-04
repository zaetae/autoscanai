# src/future_tumor_simulator.py
"""
Toy 2D → 3D tumor progression simulator.

Given:
  - a single 2D MRI slice (JPG/PNG)
It will:
  1) Build a synthetic 3D volume by stacking the slice.
  2) Detect a "tumor-like" region based on bright intensities.
  3) Create two future scenarios in 3D:
       - no_treatment (tumor grows)
       - treatment    (tumor shrinks)
  4) Save baseline + future volumes as NIfTI .nii.gz files.
  5) ALSO save tumor mask volumes (baseline / no_treatment / treatment) as NIfTI
     so you can render real 3D meshes (marching cubes / PyVista / 3D Slicer).

⚠️ This is a research / visualization toy model.
    Not anatomically or clinically accurate.
"""

import argparse
import re
from pathlib import Path

import numpy as np
from PIL import Image

import nibabel as nib
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    gaussian_filter,
    binary_opening,
    binary_closing,
)


# ---------- Paths ----------
ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")
OUT_DIR = ROOT / "data" / "mri_3d"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------- Helpers ----------

def sanitize_stem(name: str) -> str:
    """
    Make a filesystem-safe stem:
    - replace spaces with underscores
    - keep letters/numbers/_/-
    """
    name = name.strip().replace(" ", "_")
    name = re.sub(r"[^A-Za-z0-9_\-]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name or "mri_slice"


def load_slice_gray(path: Path) -> np.ndarray:
    """Load 2D image as float32 array in [0, 1], shape (H, W)."""
    img = Image.open(path).convert("L")
    arr = np.array(img).astype(np.float32)
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
    return arr


def build_synthetic_volume(slice2d: np.ndarray, depth: int = 32) -> np.ndarray:
    """
    Build a synthetic 3D volume from a single slice.
    We stack the slice along Z and add a tiny smooth variation
    so slices aren't exactly identical.
    Output shape: (H, W, D)
    """
    vol = np.stack([slice2d for _ in range(depth)], axis=-1)  # H, W, D

    # small smooth variation along depth
    z_coords = np.linspace(-1, 1, depth).reshape(1, 1, depth)
    vol = vol * (1.0 + 0.05 * z_coords)  # ±5% intensity change
    return np.clip(vol, 0.0, 1.0)


def estimate_tumor_mask_2d(slice2d: np.ndarray, percentile: float = 95.0) -> np.ndarray:
    """
    Naive "tumor" mask: brightest pixels in the slice.
    1) Threshold at high percentile (e.g., 95th).
    2) Smooth a bit to avoid salt-and-pepper.
    3) Morphological open/close to cleanup small islands.
    Output: bool mask (H, W).
    """
    thr = np.percentile(slice2d, percentile)
    mask = slice2d >= thr

    # smooth via gaussian then rethreshold
    mask_smooth = gaussian_filter(mask.astype(np.float32), sigma=1.0)
    mask = mask_smooth > 0.3

    # cleanup (remove tiny specks, fill small holes)
    mask = binary_opening(mask, iterations=1)
    mask = binary_closing(mask, iterations=1)

    return mask.astype(bool)


def extrude_mask_to_3d(mask2d: np.ndarray, depth: int = 32) -> np.ndarray:
    """
    Copy 2D mask along depth with a Gaussian keep profile so the blob
    is concentrated in the middle slices.
    Output: bool mask (H, W, D).
    """
    H, W = mask2d.shape
    mask3d = np.zeros((H, W, depth), dtype=bool)

    center = depth // 2
    max_radius = max(center, 1)

    for z in range(depth):
        dz = abs(z - center) / max_radius
        keep_factor = np.exp(-(dz**2) * 4.0)  # Gaussian in depth
        if keep_factor < 0.2:
            continue
        mask3d[:, :, z] = mask2d

    return mask3d


def simulate_growth(mask3d: np.ndarray, steps: int = 3) -> np.ndarray:
    """Simulate tumor growth by repeated 3D dilation."""
    grown = mask3d.copy()
    for _ in range(steps):
        grown = binary_dilation(grown)
    return grown


def simulate_shrink(mask3d: np.ndarray, steps: int = 2) -> np.ndarray:
    """Simulate tumor shrinkage by repeated 3D erosion."""
    shrunk = mask3d.copy()
    for _ in range(steps):
        shrunk = binary_erosion(shrunk)
    return shrunk


def apply_tumor_intensity(volume: np.ndarray, tumor_mask: np.ndarray, base_boost: float = 0.4) -> np.ndarray:
    """
    Make tumor region brighter than surrounding tissue.
    volume: (H, W, D) in [0, 1]
    tumor_mask: bool (H, W, D)
    """
    vol = volume.copy()
    if tumor_mask is not None and tumor_mask.any():
        vol[tumor_mask] = np.clip(vol[tumor_mask] + base_boost, 0.0, 1.0)
    return vol


def save_nifti(volume: np.ndarray, out_path: Path, dtype=np.float32):
    """
    Save volume as NIfTI .nii.gz using identity affine.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    affine = np.eye(4, dtype=np.float32)
    vol = volume.astype(dtype)
    img = nib.Nifti1Image(vol, affine)
    nib.save(img, str(out_path))
    print(f"[INFO] Saved NIfTI: {out_path}  shape={vol.shape}")


# ---------- Main pipeline ----------

def run_simulation(input_image: Path, depth: int = 32, percentile: float = 95.0):
    print("\n================ 2D → 3D Tumor Progression Simulator ================")
    print(f"[INFO] Input 2D slice: {input_image}")
    print(f"[INFO] Output directory: {OUT_DIR}")
    print("---------------------------------------------------------------------")

    if not input_image.exists():
        raise FileNotFoundError(f"Input image not found: {input_image}")

    # 1) Load 2D slice
    slice2d = load_slice_gray(input_image)
    print(f"[INFO] Loaded slice with shape: {slice2d.shape}")

    # 2) Build synthetic 3D volume
    baseline_vol = build_synthetic_volume(slice2d, depth=depth)
    print(f"[INFO] Built synthetic baseline volume: {baseline_vol.shape}")

    # 3) Estimate a 2D tumor mask
    tumor_mask_2d = estimate_tumor_mask_2d(slice2d, percentile=percentile)
    tumor_pixels = int(tumor_mask_2d.sum())
    print(f"[INFO] Estimated 2D tumor mask pixels: {tumor_pixels}")

    if tumor_pixels == 0:
        print("[WARN] Tumor mask is empty. Try lowering --percentile (e.g., 92 or 90).")

    # 4) Extrude into 3D
    tumor_mask3d = extrude_mask_to_3d(tumor_mask_2d, depth=depth)
    print(f"[INFO] Tumor mask 3D shape: {tumor_mask3d.shape}, voxels={int(tumor_mask3d.sum())}")

    # 5) Baseline with tumor highlighted
    baseline_with_tumor = apply_tumor_intensity(baseline_vol, tumor_mask3d, base_boost=0.40)

    # 6) No-treatment progression (growth)
    tumor_mask_growth = simulate_growth(tumor_mask3d, steps=4)
    vol_no_treatment = apply_tumor_intensity(baseline_vol, tumor_mask_growth, base_boost=0.50)

    # 7) Treatment progression (shrink)
    tumor_mask_shrink = simulate_shrink(tumor_mask3d, steps=3)
    vol_treatment = apply_tumor_intensity(baseline_vol, tumor_mask_shrink, base_boost=0.30)

    # 8) Save volumes + masks
    stem = sanitize_stem(input_image.stem)

    out_baseline = OUT_DIR / f"{stem}_3d_baseline.nii.gz"
    out_no_treat = OUT_DIR / f"{stem}_3d_no_treatment.nii.gz"
    out_treat    = OUT_DIR / f"{stem}_3d_treatment.nii.gz"

    out_mask_baseline = OUT_DIR / f"{stem}_mask_baseline.nii.gz"
    out_mask_no_treat = OUT_DIR / f"{stem}_mask_no_treatment.nii.gz"
    out_mask_treat    = OUT_DIR / f"{stem}_mask_treatment.nii.gz"

    save_nifti(baseline_with_tumor, out_baseline, dtype=np.float32)
    save_nifti(vol_no_treatment, out_no_treat, dtype=np.float32)
    save_nifti(vol_treatment, out_treat, dtype=np.float32)

    # masks as uint8 0/1
    save_nifti(tumor_mask3d.astype(np.uint8), out_mask_baseline, dtype=np.uint8)
    save_nifti(tumor_mask_growth.astype(np.uint8), out_mask_no_treat, dtype=np.uint8)
    save_nifti(tumor_mask_shrink.astype(np.uint8), out_mask_treat, dtype=np.uint8)

    print("\n[SUMMARY]")
    print(f"  Baseline volume          → {out_baseline.name}")
    print(f"  No-treatment progression → {out_no_treat.name}")
    print(f"  Treatment progression    → {out_treat.name}")
    print(f"  Mask baseline            → {out_mask_baseline.name}")
    print(f"  Mask no-treatment        → {out_mask_no_treat.name}")
    print(f"  Mask treatment           → {out_mask_treat.name}")
    print("\n⚠️ These are synthetic 3D scenarios for visualization only,")
    print("   not anatomically faithful or clinically validated.")
    print("=====================================================================")


def main():
    parser = argparse.ArgumentParser(description="Toy 2D → 3D tumor progression simulator.")
    parser.add_argument("image_path", type=str, help="Path to a 2D MRI slice (JPG/PNG).")
    parser.add_argument("--depth", type=int, default=32, help="Synthetic 3D depth (default: 32).")
    parser.add_argument(
        "--percentile",
        type=float,
        default=95.0,
        help="Threshold percentile for tumor mask (lower = larger mask). Default: 95.",
    )
    args = parser.parse_args()

    img_path = Path(args.image_path)
    run_simulation(img_path, depth=args.depth, percentile=args.percentile)


if __name__ == "__main__":
    main()
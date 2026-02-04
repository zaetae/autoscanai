# src/visualize_future_tumor.py

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt


ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")
VOL_DIR = ROOT / "data" / "mri_3d"
OUT_DIR = ROOT / "results" / "future_brain"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_volume(path: Path) -> np.ndarray:
    img = nib.load(str(path))
    data = img.get_fdata().astype(np.float32)
    return data  # shape (H, W, D)


def center_axial_slice(volume: np.ndarray) -> np.ndarray:
    """Take the central slice along the depth axis (axial view)."""
    H, W, D = volume.shape
    z = D // 2
    slice2d = volume[:, :, z]
    # normalize for display
    vmin, vmax = slice2d.min(), slice2d.max()
    if vmax > vmin:
        slice2d = (slice2d - vmin) / (vmax - vmin)
    return slice2d


def make_triplet_figure(baseline_path: Path):
    """
    Given the *baseline* NIfTI path, infer no_treatment and treatment paths,
    then plot central slices from all three in one PNG.
    """
    name = baseline_path.name
    if "_3d_baseline" not in name:
        raise ValueError(
            f"Expected baseline file name to contain '_3d_baseline', got: {name}"
        )

    prefix = name.replace("_3d_baseline.nii.gz", "")
    no_treat_path = VOL_DIR / f"{prefix}_3d_no_treatment.nii.gz"
    treat_path = VOL_DIR / f"{prefix}_3d_treatment.nii.gz"

    if not no_treat_path.exists():
        raise FileNotFoundError(f"No-treatment file not found: {no_treat_path}")
    if not treat_path.exists():
        raise FileNotFoundError(f"Treatment file not found: {treat_path}")

    print(f"[INFO] Baseline   : {baseline_path}")
    print(f"[INFO] No-treat   : {no_treat_path}")
    print(f"[INFO] Treatment  : {treat_path}")

    vol_base = load_volume(baseline_path)
    vol_no   = load_volume(no_treat_path)
    vol_tr   = load_volume(treat_path)

    sl_base = center_axial_slice(vol_base)
    sl_no   = center_axial_slice(vol_no)
    sl_tr   = center_axial_slice(vol_tr)

    # ---- Plot triplet ----
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    for ax, sl, title in zip(
        axes,
        [sl_base, sl_no, sl_tr],
        ["Baseline", "Future (no treatment)", "Future (with treatment)"],
    ):
        ax.imshow(sl, cmap="gray")
        ax.set_title(title)
        ax.axis("off")

    fig.tight_layout()

    out_path = OUT_DIR / f"{prefix}_triplet.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"[INFO] Saved visualization: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize baseline / no-treatment / treatment 3D volumes as 2D triplet."
    )
    parser.add_argument(
        "baseline_nifti",
        type=str,
        help="Path to *_3d_baseline.nii.gz file in data/mri_3d.",
    )
    args = parser.parse_args()

    baseline_path = Path(args.baseline_nifti)
    if not baseline_path.exists():
        raise FileNotFoundError(f"Baseline file not found: {baseline_path}")

    make_triplet_figure(baseline_path)


if __name__ == "__main__":
    main()
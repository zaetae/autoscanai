# src/render_tumor_3d.py
import argparse
from pathlib import Path

import numpy as np
import nibabel as nib
from skimage.measure import marching_cubes

import pyvista as pv


def load_mask(mask_path: Path) -> np.ndarray:
    nii = nib.load(str(mask_path))
    vol = nii.get_fdata()
    vol = (vol > 0.5).astype(np.uint8)
    return vol


def make_mesh_from_mask(mask: np.ndarray):
    # marching cubes expects float/bool-like volume
    verts, faces, normals, values = marching_cubes(mask.astype(np.float32), level=0.5)

    # skimage returns faces as (N, 3). PyVista wants "faces" as:
    # [3, i0, i1, i2, 3, j0, j1, j2, ...]
    faces_pv = np.hstack([np.full((faces.shape[0], 1), 3), faces]).astype(np.int64).ravel()

    mesh = pv.PolyData(verts, faces_pv)
    mesh.compute_normals(inplace=True)
    return mesh


def render(mesh, out_png: Path, out_gif: Path, show: bool):
    plotter = pv.Plotter(off_screen=not show)
    plotter.add_mesh(mesh, opacity=0.55)
    plotter.add_axes()

    # Save PNG (single view)
    plotter.show(screenshot=str(out_png), auto_close=False)

    # Save spinning GIF
    plotter.open_gif(str(out_gif))
    for _ in range(90):
        plotter.camera.azimuth(4)
        plotter.write_frame()
    plotter.close()

    if show:
        # If show=True, open an interactive window
        pv.Plotter().add_mesh(mesh, opacity=0.55).show()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mask_nii", type=str, help="Path to tumor mask NIfTI (.nii/.nii.gz)")
    ap.add_argument("--out_dir", type=str, default="results/future_brain_3d", help="Output folder")
    ap.add_argument("--show", action="store_true", help="Open interactive 3D window")
    args = ap.parse_args()

    mask_path = Path(args.mask_nii).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading mask: {mask_path}")
    mask = load_mask(mask_path)
    print(f"[INFO] Mask shape: {mask.shape}, voxels={int(mask.sum())}")

    mesh = make_mesh_from_mask(mask)

    stem = mask_path.stem.replace(".nii", "")
    out_png = out_dir / f"{stem}_3d.png"
    out_gif = out_dir / f"{stem}_spin.gif"

    print(f"[INFO] Saving PNG: {out_png}")
    print(f"[INFO] Saving GIF: {out_gif}")

    render(mesh, out_png, out_gif, show=args.show)

    print("[DONE] 3D render complete.")


if __name__ == "__main__":
    main()
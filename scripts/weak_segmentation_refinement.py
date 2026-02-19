#!/usr/bin/env python3
"""
Weak Segmentation Refinement with GrabCut / Random-Walker

Refine GradCAM-based tumor masks using classical segmentation methods:
  1. Extract foreground seeds from top 5% GradCAM activation
  2. Extract background seeds from low 20% activation + outside brain mask
  3. Apply GrabCut (primary) or random-walker (fallback) refinement
  4. Post-process: morphological closing, hole filling, largest-CC
  5. Export side-by-side panels: original, CAM, seeds, refined mask

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage.morphology import closing, disk, opening
from skimage.measure import label, regionprops

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from brain_mask import extract_brain_mask
from inference_policy import CLASS_NAMES


# -- Model -------------------------------------------------------------------

class DiverseModel(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


# -- GradCAM -----------------------------------------------------------------

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(
            lambda m, i, o: setattr(self, "activations", o.detach()))
        target_layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "gradients", go[0].detach()))

    def generate(self, x, target_class=None):
        self.model.zero_grad()
        out = self.model(x)
        if target_class is None:
            target_class = out.argmax(dim=1)
        oh = torch.zeros_like(out)
        for i, tc in enumerate(target_class):
            oh[i, tc] = 1
        out.backward(gradient=oh, retain_graph=True)
        w = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        cmin = cam.view(cam.size(0), -1).min(1)[0].view(-1, 1, 1, 1)
        cmax = cam.view(cam.size(0), -1).max(1)[0].view(-1, 1, 1, 1)
        cam = (cam - cmin) / (cmax - cmin + 1e-8)
        return cam.squeeze(1), out


# -- Seed extraction ---------------------------------------------------------

def extract_seeds(cam_np, brain_mask, fg_percentile=95, bg_percentile=20):
    """Extract foreground/background seeds from GradCAM.

    Foreground: top 5% of CAM activation within brain
    Background: bottom 20% of CAM activation + outside brain mask
    """
    fg_thresh = np.percentile(cam_np, fg_percentile)
    bg_thresh = np.percentile(cam_np, bg_percentile)

    fg_seeds = (cam_np >= fg_thresh) & brain_mask
    bg_seeds = ((cam_np <= bg_thresh) & brain_mask) | (~brain_mask)

    return fg_seeds, bg_seeds


# -- GrabCut refinement ------------------------------------------------------

def grabcut_refine(img_gray, fg_seeds, bg_seeds, n_iter=5):
    """Apply GrabCut using fg/bg seeds as initialization.

    Args:
        img_gray: (H, W) uint8 grayscale image
        fg_seeds: bool mask of definite foreground
        bg_seeds: bool mask of definite background

    Returns:
        Refined binary mask
    """
    # Convert to 3-channel (GrabCut requires BGR)
    img_bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

    # Build GrabCut mask
    # 0=BG, 1=FG, 2=PR_BG, 3=PR_FG
    gc_mask = np.full(img_gray.shape, cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[fg_seeds] = cv2.GC_FGD
    gc_mask[bg_seeds] = cv2.GC_BGD

    # Probable foreground: between seeds
    pr_fg = ~(fg_seeds | bg_seeds)
    gc_mask[pr_fg] = cv2.GC_PR_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(img_bgr, gc_mask, None, bgd_model, fgd_model,
                     n_iter, cv2.GC_INIT_WITH_MASK)
        result = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD),
                          True, False)
    except cv2.error:
        # Fallback if GrabCut fails
        result = fg_seeds.copy()

    return result


# -- Random-walker refinement ------------------------------------------------

def random_walker_refine(img_gray, fg_seeds, bg_seeds):
    """Apply random-walker segmentation using seeds.

    Falls back to thresholded CAM if skimage is not available.
    """
    try:
        from skimage.segmentation import random_walker
    except ImportError:
        # Fallback: just return fg seeds dilated
        return ndimage.binary_dilation(fg_seeds, iterations=3)

    # Build label image: 0=unknown, 1=bg, 2=fg
    labels = np.zeros(img_gray.shape, dtype=np.int32)
    labels[bg_seeds] = 1
    labels[fg_seeds] = 2

    # Ensure at least some seeds of each type
    if labels[labels == 2].sum() < 5 or labels[labels == 1].sum() < 5:
        return fg_seeds.copy()

    img_float = img_gray.astype(np.float64) / 255.0

    try:
        result = random_walker(img_float, labels, beta=100, mode="bf")
        return result == 2
    except Exception:
        return fg_seeds.copy()


# -- Post-processing ---------------------------------------------------------

def postprocess_mask(mask, min_area=50):
    """Clean up refined mask: close, fill holes, keep largest CC."""
    # Morphological closing
    selem = disk(3)
    mask = closing(mask, selem)

    # Fill holes
    mask = ndimage.binary_fill_holes(mask)

    # Keep largest connected component
    labeled = label(mask.astype(int))
    if labeled.max() == 0:
        return mask

    regions = regionprops(labeled)
    if not regions:
        return mask

    # Filter by minimum area
    valid = [r for r in regions if r.area >= min_area]
    if not valid:
        return mask

    largest = max(valid, key=lambda r: r.area)
    return (labeled == largest.label).astype(bool)


# -- Metrics -----------------------------------------------------------------

def compute_mask_metrics(cam_mask, refined_mask, brain_mask):
    """Compute comparison metrics between CAM-threshold and refined masks."""
    # IoU
    inter = (cam_mask & refined_mask).sum()
    union = (cam_mask | refined_mask).sum()
    iou = float(inter / union) if union > 0 else 0.0

    # Dice
    dice = float(2 * inter / (cam_mask.sum() + refined_mask.sum())) \
        if (cam_mask.sum() + refined_mask.sum()) > 0 else 0.0

    # Boundary smoothness (perimeter / sqrt(area))
    contours_cam, _ = cv2.findContours(
        cam_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours_ref, _ = cv2.findContours(
        refined_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    def smoothness(contours, mask):
        if not contours or mask.sum() == 0:
            return 0.0
        perim = sum(cv2.arcLength(c, True) for c in contours)
        return perim / np.sqrt(mask.sum())

    cam_smoothness = smoothness(contours_cam, cam_mask)
    ref_smoothness = smoothness(contours_ref, refined_mask)

    # Brain coverage
    cam_brain = float(cam_mask.sum()) / max(brain_mask.sum(), 1) * 100
    ref_brain = float(refined_mask.sum()) / max(brain_mask.sum(), 1) * 100

    return {
        "iou": iou,
        "dice": dice,
        "cam_smoothness": cam_smoothness,
        "ref_smoothness": ref_smoothness,
        "cam_brain_pct": cam_brain,
        "ref_brain_pct": ref_brain,
        "cam_area": int(cam_mask.sum()),
        "ref_area": int(refined_mask.sum()),
    }


# -- Visualisation -----------------------------------------------------------

def create_panel(img, cam_np, fg_seeds, bg_seeds, cam_mask, refined_mask,
                 method_name, save_path):
    """Create side-by-side panel for one sample."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Row 1
    axes[0, 0].imshow(img, cmap="gray")
    axes[0, 0].set_title("Original")

    axes[0, 1].imshow(img, cmap="gray")
    axes[0, 1].imshow(cam_np, cmap="jet", alpha=0.5)
    axes[0, 1].set_title("GradCAM Overlay")

    seed_vis = np.zeros((*img.shape, 3), dtype=np.uint8)
    seed_vis[fg_seeds] = [0, 255, 0]  # green = FG
    seed_vis[bg_seeds] = [255, 0, 0]  # red = BG
    axes[0, 2].imshow(img, cmap="gray")
    axes[0, 2].imshow(seed_vis, alpha=0.4)
    axes[0, 2].set_title("Seeds (green=FG, red=BG)")

    # Row 2
    axes[1, 0].imshow(img, cmap="gray")
    axes[1, 0].imshow(cam_mask.astype(float), cmap="Reds", alpha=0.4)
    axes[1, 0].set_title("CAM Threshold Mask")

    axes[1, 1].imshow(img, cmap="gray")
    axes[1, 1].imshow(refined_mask.astype(float), cmap="Greens", alpha=0.4)
    axes[1, 1].set_title(f"Refined ({method_name})")

    # Diff
    diff = np.zeros((*img.shape, 3), dtype=np.uint8)
    added = refined_mask & ~cam_mask
    removed = cam_mask & ~refined_mask
    kept = cam_mask & refined_mask
    diff[added] = [0, 255, 0]
    diff[removed] = [255, 0, 0]
    diff[kept] = [200, 200, 200]
    axes[1, 2].imshow(diff)
    axes[1, 2].set_title("Diff (green=added, red=removed)")

    for ax in axes.ravel():
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight", facecolor="white")
    plt.close()


# -- Main --------------------------------------------------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print("WEAK SEGMENTATION REFINEMENT")
    print("=" * 70)

    ckpt_path = ROOT / "models" / "autoscanai_diverse_trained.pth"
    model = DiverseModel(4)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model = model.to(device).eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    target_layer = model.backbone.layer4[-1]

    def to_tensor(arr):
        rgb = np.stack([arr] * 3, axis=-1).astype(np.uint8)
        pil = Image.fromarray(rgb)
        return transform(pil).unsqueeze(0).to(device)

    # Collect tumor samples (not notumor)
    test_dir = ROOT / "data" / "Testing"
    tumor_classes = ["glioma", "meningioma", "pituitary"]
    samples = []
    for cn in tumor_classes:
        cd = test_dir / cn
        if cd.exists():
            for p in sorted(cd.glob("*.jpg"))[:30]:  # 30 per class
                samples.append(p)

    print(f"Processing {len(samples)} tumor samples\n")

    out_dir = ROOT / "docs" / "dicom_pipeline" / "segmentation_refinement"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_metrics_gc = []
    all_metrics_rw = []
    n_panels = 0

    for p in tqdm(samples, desc="Refining"):
        img = np.array(Image.open(p).convert("L"))
        img = cv2.resize(img, (224, 224))
        img_eq = cv2.equalizeHist(img)

        # GradCAM
        gradcam = GradCAM(model, target_layer)
        t = to_tensor(img_eq)
        with torch.enable_grad():
            cam, logits = gradcam.generate(t)
        cam_np = cam.detach().cpu().numpy()[0]
        pred = logits.argmax(1).item()

        # Skip notumor predictions
        if CLASS_NAMES[pred] == "notumor":
            continue

        # Brain mask
        brain_mask = extract_brain_mask(img_eq, method="otsu")
        if brain_mask.shape != (224, 224):
            from skimage.transform import resize as sk_resize
            brain_mask = sk_resize(brain_mask, (224, 224)) > 0.5

        # CAM threshold mask (baseline)
        cam_thresh = 0.5
        cam_mask = (cam_np >= cam_thresh) & brain_mask

        # Seeds
        fg_seeds, bg_seeds = extract_seeds(cam_np, brain_mask)

        # GrabCut refinement
        gc_mask = grabcut_refine(img_eq, fg_seeds, bg_seeds)
        gc_mask = gc_mask & brain_mask
        gc_mask = postprocess_mask(gc_mask)

        # Random-walker refinement
        rw_mask = random_walker_refine(img_eq, fg_seeds, bg_seeds)
        rw_mask = rw_mask & brain_mask
        rw_mask = postprocess_mask(rw_mask)

        # Metrics
        m_gc = compute_mask_metrics(cam_mask, gc_mask, brain_mask)
        m_rw = compute_mask_metrics(cam_mask, rw_mask, brain_mask)
        all_metrics_gc.append(m_gc)
        all_metrics_rw.append(m_rw)

        # Save panels (first 15)
        if n_panels < 15:
            create_panel(img_eq, cam_np, fg_seeds, bg_seeds, cam_mask, gc_mask,
                         "GrabCut", out_dir / f"panel_gc_{p.stem}.png")
            create_panel(img_eq, cam_np, fg_seeds, bg_seeds, cam_mask, rw_mask,
                         "Random-Walker", out_dir / f"panel_rw_{p.stem}.png")
            n_panels += 1

    if not all_metrics_gc:
        print("No tumor samples processed.")
        return

    # -- Summary statistics
    print(f"\n{'GRABCUT REFINEMENT':=^50}")
    print(f"  IoU (cam vs refined) : {np.mean([m['iou'] for m in all_metrics_gc]):.3f}")
    print(f"  Dice                 : {np.mean([m['dice'] for m in all_metrics_gc]):.3f}")
    print(f"  Smoothness (cam)     : {np.mean([m['cam_smoothness'] for m in all_metrics_gc]):.2f}")
    print(f"  Smoothness (refined) : {np.mean([m['ref_smoothness'] for m in all_metrics_gc]):.2f}")

    print(f"\n{'RANDOM-WALKER REFINEMENT':=^50}")
    print(f"  IoU (cam vs refined) : {np.mean([m['iou'] for m in all_metrics_rw]):.3f}")
    print(f"  Dice                 : {np.mean([m['dice'] for m in all_metrics_rw]):.3f}")
    print(f"  Smoothness (cam)     : {np.mean([m['cam_smoothness'] for m in all_metrics_rw]):.2f}")
    print(f"  Smoothness (refined) : {np.mean([m['ref_smoothness'] for m in all_metrics_rw]):.2f}")

    # -- Summary visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. IoU comparison
    ax = axes[0, 0]
    gc_ious = [m["iou"] for m in all_metrics_gc]
    rw_ious = [m["iou"] for m in all_metrics_rw]
    ax.boxplot([gc_ious, rw_ious], labels=["GrabCut", "Random-Walker"])
    ax.set_ylabel("IoU with CAM Mask")
    ax.set_title("IoU: CAM vs Refined", fontweight="bold")
    ax.grid(True, alpha=0.3)

    # 2. Smoothness comparison
    ax = axes[0, 1]
    cam_sm = [m["cam_smoothness"] for m in all_metrics_gc]
    gc_sm = [m["ref_smoothness"] for m in all_metrics_gc]
    rw_sm = [m["ref_smoothness"] for m in all_metrics_rw]
    ax.boxplot([cam_sm, gc_sm, rw_sm],
               labels=["CAM Threshold", "GrabCut", "Random-Walker"])
    ax.set_ylabel("Perimeter / sqrt(Area)")
    ax.set_title("Boundary Smoothness (lower = smoother)", fontweight="bold")
    ax.grid(True, alpha=0.3)

    # 3. Area comparison
    ax = axes[1, 0]
    cam_areas = [m["cam_area"] for m in all_metrics_gc]
    gc_areas = [m["ref_area"] for m in all_metrics_gc]
    rw_areas = [m["ref_area"] for m in all_metrics_rw]
    ax.boxplot([cam_areas, gc_areas, rw_areas],
               labels=["CAM", "GrabCut", "Random-Walker"])
    ax.set_ylabel("Mask Area (pixels)")
    ax.set_title("Mask Area Distribution", fontweight="bold")
    ax.grid(True, alpha=0.3)

    # 4. Summary
    ax = axes[1, 1]
    ax.axis("off")
    gc_smooth_imp = np.mean(cam_sm) - np.mean(gc_sm)
    rw_smooth_imp = np.mean(cam_sm) - np.mean(rw_sm)
    txt = (
        f"SEGMENTATION REFINEMENT SUMMARY\n"
        f"{'=' * 34}\n\n"
        f"Samples: {len(all_metrics_gc)}\n\n"
        f"GrabCut:\n"
        f"  IoU with CAM : {np.mean(gc_ious):.3f}\n"
        f"  Dice         : {np.mean([m['dice'] for m in all_metrics_gc]):.3f}\n"
        f"  Smooth delta : {gc_smooth_imp:+.2f}\n\n"
        f"Random-Walker:\n"
        f"  IoU with CAM : {np.mean(rw_ious):.3f}\n"
        f"  Dice         : {np.mean([m['dice'] for m in all_metrics_rw]):.3f}\n"
        f"  Smooth delta : {rw_smooth_imp:+.2f}\n\n"
        f"Panels saved: {n_panels}\n"
    )
    ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=10,
            va="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))

    plt.suptitle("Weak Segmentation Refinement: GrabCut vs Random-Walker",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    png_path = ROOT / "docs" / "dicom_pipeline" / "segmentation_refinement_summary.png"
    plt.savefig(png_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"\nPNG saved: {png_path}")
    print(f"Panels saved to: {out_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
3D Pipeline Plausibility Checks

Before meshing, validate:
  1. Volume within [min, max] voxels
  2. Connected components <= 2
  3. Centroid inside brain mask
  4. Thickness proportional to confidence

Block mesh generation if any check fails.

Runs on simulated 3D volumes built from 2D test slices + GradCAM masks.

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
from skimage.measure import label, regionprops
from dataclasses import dataclass
from typing import List, Optional

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from brain_mask import extract_brain_mask
from inference_policy import CLASS_NAMES, _softmax, DomainTemperatureScaler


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


# -- Plausibility checks ----------------------------------------------------

@dataclass
class PlausibilityResult:
    """Result of plausibility validation."""
    passed: bool
    checks: dict  # check_name -> (passed, reason)
    volume_voxels: int
    n_components: int
    centroid_in_brain: bool
    thickness_ratio: float
    confidence: float


def check_volume(mask_3d, min_voxels=100, max_voxels=50000):
    """Volume within [min, max] voxels."""
    vol = int(mask_3d.sum())
    if vol < min_voxels:
        return False, f"Too small: {vol} < {min_voxels} voxels"
    if vol > max_voxels:
        return False, f"Too large: {vol} > {max_voxels} voxels"
    return True, f"OK: {vol} voxels"


def check_components(mask_3d, max_components=2, min_component_size=20):
    """Connected components <= max_components (after filtering small ones)."""
    labeled = label(mask_3d.astype(int))
    regions = regionprops(labeled)
    significant = [r for r in regions if r.area >= min_component_size]
    n = len(significant)
    if n > max_components:
        return False, f"Too fragmented: {n} components > {max_components}"
    return True, f"OK: {n} component(s)"


def check_centroid_in_brain(mask_3d, brain_mask_3d):
    """Centroid of tumor must be inside brain mask."""
    if mask_3d.sum() == 0:
        return False, "Empty mask"

    coords = np.argwhere(mask_3d > 0)
    centroid = coords.mean(axis=0).astype(int)

    # Clamp to valid range
    centroid = np.clip(centroid, 0, np.array(brain_mask_3d.shape) - 1)

    inside = bool(brain_mask_3d[tuple(centroid)])
    if not inside:
        return False, f"Centroid at {tuple(centroid)} outside brain"
    return True, f"OK: centroid at {tuple(centroid)}"


def check_thickness(mask_3d, confidence, min_ratio=0.3):
    """Thickness (z-extent) must be proportional to confidence.

    Low confidence → thinner allowed; high confidence → thicker expected.
    """
    if mask_3d.sum() == 0:
        return False, "Empty mask"

    # Find z-extent
    z_slices = np.any(mask_3d, axis=(1, 2))
    if not z_slices.any():
        return False, "No z-extent"

    z_min = np.argmax(z_slices)
    z_max = len(z_slices) - 1 - np.argmax(z_slices[::-1])
    thickness = z_max - z_min + 1
    max_thickness = mask_3d.shape[0]

    # Thickness ratio
    ratio = thickness / max_thickness

    # For low confidence, allow any thickness
    # For high confidence (>0.9), expect ratio >= min_ratio
    expected_min = min_ratio * confidence

    if ratio < expected_min:
        return False, (f"Too thin: {thickness}/{max_thickness} "
                       f"(ratio={ratio:.2f} < {expected_min:.2f})")
    return True, f"OK: thickness={thickness} (ratio={ratio:.2f})"


def run_plausibility_checks(mask_3d, brain_mask_3d, confidence):
    """Run all plausibility checks. Return PlausibilityResult."""
    checks = {}

    # 1. Volume
    checks["volume"] = check_volume(mask_3d)

    # 2. Components
    checks["components"] = check_components(mask_3d)

    # 3. Centroid
    checks["centroid"] = check_centroid_in_brain(mask_3d, brain_mask_3d)

    # 4. Thickness
    checks["thickness"] = check_thickness(mask_3d, confidence)

    all_passed = all(v[0] for v in checks.values())

    # Compute stats
    vol = int(mask_3d.sum())
    labeled = label(mask_3d.astype(int))
    n_comp = len([r for r in regionprops(labeled) if r.area >= 20])

    coords = np.argwhere(mask_3d > 0) if vol > 0 else np.array([[0, 0, 0]])
    centroid = coords.mean(axis=0).astype(int)
    centroid_in = bool(brain_mask_3d[tuple(np.clip(centroid, 0, np.array(brain_mask_3d.shape) - 1))]) if vol > 0 else False

    z_slices = np.any(mask_3d, axis=(1, 2))
    if z_slices.any():
        z_min = np.argmax(z_slices)
        z_max = len(z_slices) - 1 - np.argmax(z_slices[::-1])
        thickness = (z_max - z_min + 1) / mask_3d.shape[0]
    else:
        thickness = 0.0

    return PlausibilityResult(
        passed=all_passed,
        checks=checks,
        volume_voxels=vol,
        n_components=n_comp,
        centroid_in_brain=centroid_in,
        thickness_ratio=thickness,
        confidence=confidence,
    )


# -- Simulated 3D volume builder --------------------------------------------

def build_simulated_volume(img, model, device, transform, n_slices=5):
    """Build a simulated 3D volume from a single 2D image.

    Returns (volume_3d, mask_3d, brain_mask_3d, confidence).
    """
    h, w = 224, 224
    target_layer = model.backbone.layer4[-1]
    temp_scaler = DomainTemperatureScaler()

    def to_tensor(arr):
        rgb = np.stack([arr] * 3, axis=-1).astype(np.uint8)
        pil = Image.fromarray(rgb)
        return transform(pil).unsqueeze(0).to(device)

    volume = np.zeros((n_slices, h, w), dtype=np.uint8)
    mask_3d = np.zeros((n_slices, h, w), dtype=bool)
    brain_3d = np.zeros((n_slices, h, w), dtype=bool)

    # Simulate slices with intensity variation
    img_f = img.astype(np.float32)
    factors = np.linspace(0.90, 1.10, n_slices)

    confidences = []

    for i, factor in enumerate(factors):
        sl = np.clip(img_f * factor, 0, 255).astype(np.uint8)
        dx = int((i - n_slices // 2) * 1.5)
        M = np.float32([[1, 0, dx], [0, 1, 0]])
        sl = cv2.warpAffine(sl, M, (w, h))
        sl = cv2.equalizeHist(sl)

        volume[i] = sl

        # Brain mask
        bm = extract_brain_mask(sl, method="otsu")
        if bm.shape != (h, w):
            from skimage.transform import resize as sk_resize
            bm = sk_resize(bm, (h, w)) > 0.5
        brain_3d[i] = bm

        # GradCAM
        gradcam = GradCAM(model, target_layer)
        t = to_tensor(sl)
        with torch.enable_grad():
            cam, logits = gradcam.generate(t)
        cam_np = cam.detach().cpu().numpy()[0]

        logits_np = logits.detach().cpu().numpy()[0]
        T = temp_scaler.get_temperature(sl)
        probs = _softmax(logits_np / T)
        confidences.append(float(probs.max()))

        # Threshold CAM
        mask_3d[i] = (cam_np >= 0.5) & bm

    avg_conf = np.mean(confidences)
    return volume, mask_3d, brain_3d, avg_conf


# -- Main --------------------------------------------------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print("3D PIPELINE PLAUSIBILITY CHECKS")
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

    # Collect tumor samples
    test_dir = ROOT / "data" / "Testing"
    tumor_classes = ["glioma", "meningioma", "pituitary"]
    samples = []
    for cn in tumor_classes:
        cd = test_dir / cn
        if cd.exists():
            for p in sorted(cd.glob("*.jpg"))[:50]:
                samples.append((p, cn))

    print(f"Processing {len(samples)} tumor samples\n")

    results = []
    for p, cls_name in tqdm(samples, desc="Checking"):
        img = np.array(Image.open(p).convert("L"))
        img = cv2.resize(img, (224, 224))

        volume, mask_3d, brain_3d, conf = build_simulated_volume(
            img, model, device, transform, n_slices=5)

        r = run_plausibility_checks(mask_3d, brain_3d, conf)
        r_dict = {
            "path": str(p),
            "class": cls_name,
            "passed": r.passed,
            "volume": r.volume_voxels,
            "components": r.n_components,
            "centroid_in": r.centroid_in_brain,
            "thickness": r.thickness_ratio,
            "confidence": r.confidence,
            "checks": {k: v for k, v in r.checks.items()},
        }
        results.append(r_dict)

    # Summary
    n = len(results)
    n_passed = sum(1 for r in results if r["passed"])
    n_failed = n - n_passed

    print(f"\n{'PLAUSIBILITY CHECK RESULTS':=^50}")
    print(f"  Passed: {n_passed}/{n} ({n_passed/n:.1%})")
    print(f"  Failed: {n_failed}/{n} ({n_failed/n:.1%})")

    # Per-check failure rates
    check_names = ["volume", "components", "centroid", "thickness"]
    print(f"\n{'PER-CHECK FAILURE RATES':=^50}")
    for cn in check_names:
        n_fail = sum(1 for r in results if not r["checks"][cn][0])
        print(f"  {cn:15s}: {n_fail}/{n} failed ({n_fail/n:.1%})")

    # Stats
    volumes = [r["volume"] for r in results]
    comps = [r["components"] for r in results]
    thicknesses = [r["thickness"] for r in results]
    confs = [r["confidence"] for r in results]

    print(f"\n{'STATISTICS':=^50}")
    print(f"  Volume: mean={np.mean(volumes):.0f}, "
          f"median={np.median(volumes):.0f}, "
          f"min={np.min(volumes)}, max={np.max(volumes)}")
    print(f"  Components: mean={np.mean(comps):.1f}, max={np.max(comps)}")
    print(f"  Thickness: mean={np.mean(thicknesses):.2f}")
    print(f"  Confidence: mean={np.mean(confs):.3f}")

    # Failure examples
    failed = [r for r in results if not r["passed"]]
    if failed:
        print(f"\n{'FAILURE EXAMPLES (first 5)':=^50}")
        for r in failed[:5]:
            reasons = [f"{k}: {v[1]}" for k, v in r["checks"].items() if not v[0]]
            print(f"  {Path(r['path']).name} [{r['class']}]: {'; '.join(reasons)}")

    # -- Visualisation
    out_dir = ROOT / "docs" / "dicom_pipeline"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # 1. Pass/fail distribution
    ax = axes[0, 0]
    ax.bar(["Passed", "Failed"], [n_passed, n_failed],
           color=["mediumseagreen", "tomato"], edgecolor="black")
    ax.set_title("Plausibility Check Results", fontweight="bold")
    ax.set_ylabel("Count")
    for i, v in enumerate([n_passed, n_failed]):
        ax.text(i, v + 1, str(v), ha="center", fontweight="bold")

    # 2. Per-check failure rates
    ax = axes[0, 1]
    fails = [sum(1 for r in results if not r["checks"][cn][0]) for cn in check_names]
    ax.barh(check_names, fails, color="tomato", edgecolor="black")
    ax.set_xlabel("# Failures")
    ax.set_title("Per-Check Failure Counts", fontweight="bold")

    # 3. Volume distribution
    ax = axes[0, 2]
    ax.hist(volumes, bins=30, color="steelblue", edgecolor="black", alpha=0.7)
    ax.axvline(100, color="red", linestyle="--", label="Min threshold (100)")
    ax.axvline(50000, color="red", linestyle="--", label="Max threshold (50000)")
    ax.set_xlabel("Volume (voxels)")
    ax.set_ylabel("Count")
    ax.set_title("Tumor Volume Distribution", fontweight="bold")
    ax.legend(fontsize=8)

    # 4. Components histogram
    ax = axes[1, 0]
    ax.hist(comps, bins=range(0, max(comps) + 3), color="gold",
            edgecolor="black", alpha=0.7, align="left")
    ax.axvline(2.5, color="red", linestyle="--", label="Max=2")
    ax.set_xlabel("# Connected Components")
    ax.set_ylabel("Count")
    ax.set_title("Component Count Distribution", fontweight="bold")
    ax.legend()

    # 5. Thickness vs confidence
    ax = axes[1, 1]
    passed_mask = [r["passed"] for r in results]
    c_colors = ["mediumseagreen" if p else "tomato" for p in passed_mask]
    ax.scatter(confs, thicknesses, c=c_colors, alpha=0.5, s=20)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Thickness Ratio")
    ax.set_title("Thickness vs Confidence (green=pass)", fontweight="bold")
    ax.grid(True, alpha=0.3)

    # 6. Summary
    ax = axes[1, 2]
    ax.axis("off")
    txt = (
        f"PLAUSIBILITY CHECK SUMMARY\n"
        f"{'=' * 30}\n\n"
        f"Samples: {n}\n"
        f"Passed: {n_passed} ({n_passed/n:.1%})\n"
        f"Failed: {n_failed} ({n_failed/n:.1%})\n\n"
        f"Check thresholds:\n"
        f"  Volume: [100, 50000] voxels\n"
        f"  Components: <= 2\n"
        f"  Centroid: inside brain\n"
        f"  Thickness: >= 0.3 * conf\n\n"
        f"Failure breakdown:\n"
    )
    for cn in check_names:
        n_f = sum(1 for r in results if not r["checks"][cn][0])
        txt += f"  {cn:12s}: {n_f}\n"

    ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=10,
            va="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))

    plt.suptitle("3D Pipeline Plausibility Checks",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    png_path = out_dir / "plausibility_checks.png"
    plt.savefig(png_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"\nPNG saved: {png_path}")


if __name__ == "__main__":
    main()

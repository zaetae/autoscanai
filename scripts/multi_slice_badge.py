#!/usr/bin/env python3
"""
Multi-Slice Badge with CAM Stability

Computes slice agreement (i-1, i, i+1) and CAM stability overlap, then
combines with 4-preprocessing agreement into a unified badge:

  HIGH   : 3-slice agree AND 4-preproc unanimous AND CAM overlap >= 0.6
  MEDIUM : (3-slice agree OR 4-preproc unanimous) AND conf >= 0.7
  LOW    : otherwise

Displays badge + reason (disagreement / unstable CAM / low conf).

Author: AutoScanAI Team
"""

import sys, csv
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
from collections import Counter
from dataclasses import dataclass
from typing import Optional, List

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from inference_policy import (
    CLASS_NAMES, get_view_images, _softmax,
    DomainTemperatureScaler, compute_agreement,
    BADGE_HIGH, BADGE_MEDIUM, BADGE_LOW,
)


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


# -- Helpers -----------------------------------------------------------------

def cam_overlap_iou(cam1, cam2, threshold=0.5):
    m1 = (cam1 > threshold).astype(np.float32)
    m2 = (cam2 > threshold).astype(np.float32)
    inter = (m1 * m2).sum()
    union = ((m1 + m2) > 0).sum()
    return float(inter / union) if union > 0 else 1.0


def simulate_adjacent(img_np):
    """Return (prev, center, next) simulated slices."""
    h, w = img_np.shape[:2]
    img_f = img_np.astype(np.float32)
    prev = np.clip(img_f * 0.95, 0, 255).astype(np.uint8)
    M_p = np.float32([[1, 0, -2], [0, 1, -1]])
    prev = cv2.warpAffine(prev, M_p, (w, h))
    prev = cv2.equalizeHist(prev)

    nxt = np.clip(img_f * 1.05, 0, 255).astype(np.uint8)
    M_n = np.float32([[1, 0, 2], [0, 1, 1]])
    nxt = cv2.warpAffine(nxt, M_n, (w, h))
    nxt = cv2.equalizeHist(nxt)

    center = cv2.equalizeHist(img_np.astype(np.uint8))
    return prev, center, nxt


# -- Badge logic -------------------------------------------------------------

@dataclass
class UnifiedBadgeResult:
    # Slice-level
    slice_preds: List[int]
    slice_agree: bool        # all 3 slices same class
    cam_overlap: float       # mean pairwise IoU

    # Preproc-level
    preproc_preds: List[int]
    preproc_unanimous: bool

    # Unified
    primary_pred: int
    primary_conf: float
    badge: str
    reasons: List[str]
    label: int
    correct: bool


def determine_unified_badge(
    slice_agree: bool,
    preproc_unanimous: bool,
    cam_overlap: float,
    primary_conf: float,
    cam_threshold: float = 0.6,
    conf_threshold: float = 0.7,
) -> tuple:
    """Return (badge, list_of_reasons)."""
    reasons = []

    # HIGH: all three conditions
    if slice_agree and preproc_unanimous and cam_overlap >= cam_threshold:
        return BADGE_HIGH, reasons

    # MEDIUM: at least one agreement dimension AND conf >= 0.7
    has_agree = slice_agree or preproc_unanimous
    if has_agree and primary_conf >= conf_threshold:
        if not slice_agree:
            reasons.append("slice disagreement")
        if not preproc_unanimous:
            reasons.append("preproc disagreement")
        if cam_overlap < cam_threshold:
            reasons.append(f"unstable CAM (IoU={cam_overlap:.2f})")
        return BADGE_MEDIUM, reasons

    # LOW
    if not slice_agree:
        reasons.append("slice disagreement")
    if not preproc_unanimous:
        reasons.append("preproc disagreement")
    if cam_overlap < cam_threshold:
        reasons.append(f"unstable CAM (IoU={cam_overlap:.2f})")
    if primary_conf < conf_threshold:
        reasons.append(f"low conf ({primary_conf:.2f})")
    return BADGE_LOW, reasons


# -- Pipeline ----------------------------------------------------------------

class UnifiedBadgePipeline:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.temp_scaler = DomainTemperatureScaler()
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])

    def _to_tensor(self, img_np):
        rgb = np.stack([img_np] * 3, axis=-1).astype(np.uint8)
        pil = Image.fromarray(rgb)
        return self.transform(pil).unsqueeze(0).to(self.device)

    def _predict(self, img_np):
        t = self._to_tensor(img_np)
        with torch.no_grad():
            logits = self.model(t)
        return logits.cpu().numpy()[0]

    def run(self, img_raw, label):
        self.model.eval()
        img = cv2.resize(img_raw, (224, 224))
        img_eq = cv2.equalizeHist(img.astype(np.uint8))

        # 1. Primary prediction with temp scaling
        logits = self._predict(img_eq)
        T = self.temp_scaler.get_temperature(img_eq)
        probs = _softmax(logits / T)
        primary_pred = int(probs.argmax())
        primary_conf = float(probs.max())

        # 2. 4-preproc agreement
        views = get_view_images(img_eq)
        preproc_preds = []
        for name in ["original", "histeq", "clahe", "blur0.5"]:
            vl = self._predict(views[name])
            preproc_preds.append(int(vl.argmax()))
        preproc_count, preproc_agree_cls = compute_agreement(preproc_preds)
        preproc_unanimous = (preproc_count == 4)

        # 3. 3-slice agreement
        prev, center, nxt = simulate_adjacent(img)
        slice_preds = []
        for sl in [prev, center, nxt]:
            sl_logits = self._predict(sl)
            slice_preds.append(int(sl_logits.argmax()))
        slice_count = Counter(slice_preds).most_common(1)[0][1]
        slice_agree = (slice_count == 3)

        # 4. CAM overlap across slices
        target_layer = self.model.backbone.layer4[-1]
        gradcam = GradCAM(self.model, target_layer)

        slices_t = torch.cat([
            self._to_tensor(prev),
            self._to_tensor(center),
            self._to_tensor(nxt),
        ], dim=0)

        with torch.enable_grad():
            cams, _ = gradcam.generate(slices_t)
        cams_np = cams.detach().cpu().numpy()

        iou_01 = cam_overlap_iou(cams_np[0], cams_np[1])
        iou_12 = cam_overlap_iou(cams_np[1], cams_np[2])
        iou_02 = cam_overlap_iou(cams_np[0], cams_np[2])
        cam_overlap = (iou_01 + iou_12 + iou_02) / 3.0

        # 5. Badge
        badge, reasons = determine_unified_badge(
            slice_agree, preproc_unanimous, cam_overlap, primary_conf,
        )

        return UnifiedBadgeResult(
            slice_preds=slice_preds,
            slice_agree=slice_agree,
            cam_overlap=cam_overlap,
            preproc_preds=preproc_preds,
            preproc_unanimous=preproc_unanimous,
            primary_pred=primary_pred,
            primary_conf=primary_conf,
            badge=badge,
            reasons=reasons,
            label=label,
            correct=(primary_pred == label),
        )


# -- Main --------------------------------------------------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print("UNIFIED MULTI-SLICE + PREPROC BADGE EVALUATION")
    print("=" * 70)

    # Load model
    ckpt_path = ROOT / "models" / "autoscanai_diverse_trained.pth"
    model = DiverseModel(4)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model = model.to(device).eval()

    pipeline = UnifiedBadgePipeline(model, device)

    # Collect samples
    test_dir = ROOT / "data" / "Testing"
    samples = []
    for ci, cn in enumerate(CLASS_NAMES):
        cd = test_dir / cn
        if cd.exists():
            for p in sorted(cd.glob("*.jpg")):
                samples.append((p, ci))
    print(f"Loaded {len(samples)} test samples\n")

    # Run
    results = []
    for p, label in tqdm(samples, desc="Evaluating"):
        img = np.array(Image.open(p).convert("L"))
        r = pipeline.run(img, label)
        results.append(r)

    # -- Analysis
    high = [r for r in results if r.badge == BADGE_HIGH]
    med = [r for r in results if r.badge == BADGE_MEDIUM]
    low = [r for r in results if r.badge == BADGE_LOW]

    def acc(rs):
        return sum(r.correct for r in rs) / max(len(rs), 1)

    print(f"\n{'BADGE DISTRIBUTION':=^50}")
    print(f"  HIGH  : {len(high):>5} ({len(high)/len(results):.1%})  acc={acc(high):.1%}")
    print(f"  MEDIUM: {len(med):>5} ({len(med)/len(results):.1%})  acc={acc(med):.1%}")
    print(f"  LOW   : {len(low):>5} ({len(low)/len(results):.1%})  acc={acc(low):.1%}")

    # Reason breakdown
    reason_counts = {}
    for r in results:
        for reason in r.reasons:
            tag = reason.split("(")[0].strip()  # normalize
            reason_counts[tag] = reason_counts.get(tag, 0) + 1

    print(f"\n{'REASON BREAKDOWN':=^50}")
    for k, v in sorted(reason_counts.items(), key=lambda x: -x[1]):
        print(f"  {k:30s}: {v}")

    # CAM overlap stats
    overlaps = [r.cam_overlap for r in results]
    print(f"\n{'CAM OVERLAP STATS':=^50}")
    print(f"  mean={np.mean(overlaps):.3f}  median={np.median(overlaps):.3f}"
          f"  min={np.min(overlaps):.3f}  max={np.max(overlaps):.3f}")

    # Error capture
    errors = [r for r in results if not r.correct]
    flagged_errors = [r for r in errors if r.badge == BADGE_LOW]
    if errors:
        print(f"\n{'ERROR CAPTURE':=^50}")
        print(f"  Total errors: {len(errors)}")
        print(f"  Flagged by LOW badge: {len(flagged_errors)} "
              f"({len(flagged_errors)/len(errors):.1%})")

    # -- Save CSV
    out_dir = ROOT / "docs" / "dicom_pipeline"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "unified_badge_results.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file_idx", "label", "pred", "conf", "badge",
                     "slice_agree", "preproc_unan", "cam_overlap",
                     "correct", "reasons"])
        for i, r in enumerate(results):
            w.writerow([i, r.label, r.primary_pred, f"{r.primary_conf:.4f}",
                        r.badge, r.slice_agree, r.preproc_unanimous,
                        f"{r.cam_overlap:.4f}", r.correct,
                        "; ".join(r.reasons)])
    print(f"\nCSV saved: {csv_path}")

    # -- Visualisation --------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # 1. Badge distribution
    ax = axes[0, 0]
    badge_names = ["HIGH", "MEDIUM", "LOW"]
    badge_counts = [len(high), len(med), len(low)]
    colors = ["mediumseagreen", "gold", "tomato"]
    ax.bar(badge_names, badge_counts, color=colors, edgecolor="black")
    ax.set_title("Badge Distribution", fontweight="bold")
    ax.set_ylabel("Count")
    for i, (n, c) in enumerate(zip(badge_names, badge_counts)):
        ax.text(i, c + 5, str(c), ha="center", fontweight="bold")

    # 2. Accuracy by badge
    ax = axes[0, 1]
    badge_accs = [acc(high) * 100, acc(med) * 100, acc(low) * 100]
    bars = ax.bar(badge_names, badge_accs, color=colors, edgecolor="black")
    ax.set_title("Accuracy by Badge", fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    for bar, a in zip(bars, badge_accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{a:.1f}%", ha="center", fontsize=10)

    # 3. CAM overlap histogram
    ax = axes[0, 2]
    ax.hist(overlaps, bins=30, color="steelblue", edgecolor="black", alpha=0.7)
    ax.axvline(0.6, color="red", linestyle="--", lw=2, label="Threshold (0.6)")
    ax.axvline(np.mean(overlaps), color="green", linestyle="-", lw=2,
               label=f"Mean ({np.mean(overlaps):.2f})")
    ax.set_xlabel("CAM IoU")
    ax.set_ylabel("Count")
    ax.set_title("CAM Overlap Distribution", fontweight="bold")
    ax.legend()

    # 4. Reason breakdown
    ax = axes[1, 0]
    if reason_counts:
        labels = list(reason_counts.keys())
        vals = list(reason_counts.values())
        ax.barh(labels, vals, color="steelblue", edgecolor="black")
        ax.set_xlabel("Count")
        ax.set_title("Reason Breakdown", fontweight="bold")
    else:
        ax.text(0.5, 0.5, "No reasons\n(all HIGH)", ha="center", va="center",
                transform=ax.transAxes, fontsize=14)
        ax.set_title("Reason Breakdown", fontweight="bold")

    # 5. Slice agreement vs preproc agreement scatter
    ax = axes[1, 1]
    sa = [int(r.slice_agree) for r in results]
    pa = [int(r.preproc_unanimous) for r in results]
    corr = [r.correct for r in results]
    # Jitter for visibility
    rng = np.random.RandomState(0)
    sa_j = np.array(sa) + rng.uniform(-0.15, 0.15, len(sa))
    pa_j = np.array(pa) + rng.uniform(-0.15, 0.15, len(pa))
    c_colors = ["mediumseagreen" if c else "tomato" for c in corr]
    ax.scatter(sa_j, pa_j, c=c_colors, alpha=0.3, s=10)
    ax.set_xlabel("3-Slice Agree")
    ax.set_ylabel("4-Preproc Unanimous")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No", "Yes"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["No", "Yes"])
    ax.set_title("Agreement Scatter (green=correct)", fontweight="bold")

    # 6. Summary text
    ax = axes[1, 2]
    ax.axis("off")
    txt = (
        f"UNIFIED BADGE SUMMARY\n"
        f"{'=' * 30}\n\n"
        f"Badge Rules:\n"
        f"  HIGH : 3-slice agree AND\n"
        f"         4-preproc unan AND\n"
        f"         CAM IoU >= 0.6\n"
        f"  MED  : (slice OR preproc) AND\n"
        f"         conf >= 0.7\n"
        f"  LOW  : otherwise\n\n"
        f"Results (n={len(results)}):\n"
        f"  HIGH : {len(high):>4} ({acc(high):.1%} acc)\n"
        f"  MED  : {len(med):>4} ({acc(med):.1%} acc)\n"
        f"  LOW  : {len(low):>4} ({acc(low):.1%} acc)\n\n"
    )
    if errors:
        txt += (
            f"Error capture:\n"
            f"  {len(flagged_errors)}/{len(errors)} errors flagged LOW\n"
            f"  = {len(flagged_errors)/len(errors):.1%} capture rate\n"
        )
    ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=10,
            va="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))

    plt.suptitle("Unified Multi-Slice + Preproc Badge Analysis",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    png_path = out_dir / "unified_badge_analysis.png"
    plt.savefig(png_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"PNG saved: {png_path}")


if __name__ == "__main__":
    main()

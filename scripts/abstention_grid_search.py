#!/usr/bin/env python3
"""
Grid Search Abstention Thresholds

Search over:
  - primary_conf
  - 4-preproc agreement count
  - 3-slice agreement (bool)
  - CAM stability overlap

Objective: minimize unflagged error rate
Constraint: abstain rate <= 12%

Output:
  - best rule set
  - confusion matrix for flagged vs unflagged
  - ROC-like curve of abstain_rate vs unflagged_error

Save: abstention_tradeoff.png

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
from collections import Counter

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from inference_policy import CLASS_NAMES, get_view_images, _softmax, DomainTemperatureScaler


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


def cam_iou(c1, c2, th=0.5):
    m1 = (c1 > th).astype(np.float32)
    m2 = (c2 > th).astype(np.float32)
    inter = (m1 * m2).sum()
    union = ((m1 + m2) > 0).sum()
    return float(inter / union) if union > 0 else 1.0


# -- Feature extraction ------------------------------------------------------

def extract_features(model, device, transform, temp_scaler, test_dir):
    """Extract (features, label, correct) for every sample."""
    records = []
    test_dir = Path(test_dir)

    target_layer = model.backbone.layer4[-1]

    def to_tensor(arr):
        rgb = np.stack([arr] * 3, axis=-1).astype(np.uint8)
        pil = Image.fromarray(rgb)
        return transform(pil).unsqueeze(0).to(device)

    def predict(arr):
        with torch.no_grad():
            return model(to_tensor(arr)).cpu().numpy()[0]

    for ci, cn in enumerate(CLASS_NAMES):
        cd = test_dir / cn
        if not cd.exists():
            continue
        for p in tqdm(sorted(cd.glob("*.jpg")), desc=f"  {cn}"):
            img = np.array(Image.open(p).convert("L"))
            img = cv2.resize(img, (224, 224))
            img_eq = cv2.equalizeHist(img)

            # Primary
            logits = predict(img_eq)
            T = temp_scaler.get_temperature(img_eq)
            probs = _softmax(logits / T)
            primary_pred = int(probs.argmax())
            primary_conf = float(probs.max())

            # 4-preproc
            views = get_view_images(img_eq)
            preproc_preds = []
            for name in ["original", "histeq", "clahe", "blur0.5"]:
                vl = predict(views[name])
                preproc_preds.append(int(vl.argmax()))
            preproc_agree = Counter(preproc_preds).most_common(1)[0][1]

            # 3-slice
            img_f = img.astype(np.float32)
            prev = np.clip(img_f * 0.95, 0, 255).astype(np.uint8)
            prev = cv2.warpAffine(prev, np.float32([[1, 0, -2], [0, 1, -1]]),
                                  (224, 224))
            prev = cv2.equalizeHist(prev)
            nxt = np.clip(img_f * 1.05, 0, 255).astype(np.uint8)
            nxt = cv2.warpAffine(nxt, np.float32([[1, 0, 2], [0, 1, 1]]),
                                 (224, 224))
            nxt = cv2.equalizeHist(nxt)
            slice_preds = [int(predict(s).argmax()) for s in [prev, img_eq, nxt]]
            slice_agree_count = Counter(slice_preds).most_common(1)[0][1]
            slice_all_agree = (slice_agree_count == 3)

            # CAM overlap
            gradcam = GradCAM(model, target_layer)
            slices_t = torch.cat([to_tensor(prev), to_tensor(img_eq), to_tensor(nxt)])
            with torch.enable_grad():
                cams, _ = gradcam.generate(slices_t)
            cn_np = cams.detach().cpu().numpy()
            iou_01 = cam_iou(cn_np[0], cn_np[1])
            iou_12 = cam_iou(cn_np[1], cn_np[2])
            iou_02 = cam_iou(cn_np[0], cn_np[2])
            cam_overlap = (iou_01 + iou_12 + iou_02) / 3.0

            records.append({
                "label": ci,
                "pred": primary_pred,
                "conf": primary_conf,
                "correct": primary_pred == ci,
                "preproc_agree": preproc_agree,
                "slice_all_agree": slice_all_agree,
                "cam_overlap": cam_overlap,
            })

    return records


# -- Grid search -------------------------------------------------------------

def grid_search(records, max_abstain=0.12):
    """Find the rule set that minimizes unflagged error rate.

    Rule: abstain if ANY condition fires:
      conf < conf_thresh OR
      preproc_agree < preproc_thresh OR
      NOT slice_all_agree (when require_slice is True) OR
      cam_overlap < cam_thresh
    """
    n = len(records)
    best = {"unflagged_err": 1.0}

    conf_grid = np.arange(0.5, 1.001, 0.05)
    preproc_grid = [1, 2, 3, 4]
    slice_grid = [False, True]
    cam_grid = np.arange(0.0, 0.81, 0.1)

    total_combos = len(conf_grid) * len(preproc_grid) * len(slice_grid) * len(cam_grid)
    print(f"  Searching {total_combos} combinations...")

    all_results = []

    for ct in conf_grid:
        for pt in preproc_grid:
            for sr in slice_grid:
                for camt in cam_grid:
                    abstained = 0
                    unflagged_errors = 0
                    unflagged_total = 0

                    for r in records:
                        flag = (
                            r["conf"] < ct
                            or r["preproc_agree"] < pt
                            or (sr and not r["slice_all_agree"])
                            or r["cam_overlap"] < camt
                        )
                        if flag:
                            abstained += 1
                        else:
                            unflagged_total += 1
                            if not r["correct"]:
                                unflagged_errors += 1

                    abstain_rate = abstained / n
                    unflagged_err = (unflagged_errors / unflagged_total
                                     if unflagged_total > 0 else 0.0)

                    combo = {
                        "conf_thresh": ct,
                        "preproc_thresh": pt,
                        "require_slice": sr,
                        "cam_thresh": camt,
                        "abstain_rate": abstain_rate,
                        "unflagged_err": unflagged_err,
                        "abstained": abstained,
                        "unflagged_total": unflagged_total,
                        "unflagged_errors": unflagged_errors,
                    }
                    all_results.append(combo)

                    if abstain_rate <= max_abstain and unflagged_err < best["unflagged_err"]:
                        best = combo

    return best, all_results


# -- Main --------------------------------------------------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print("ABSTENTION THRESHOLD GRID SEARCH")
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
    temp_scaler = DomainTemperatureScaler()

    test_dir = ROOT / "data" / "Testing"

    # Extract features
    print("\nExtracting features...")
    records = extract_features(model, device, transform, temp_scaler, test_dir)
    n = len(records)
    total_errors = sum(1 for r in records if not r["correct"])
    print(f"\n  {n} samples, {total_errors} errors ({total_errors/n:.1%} error rate)\n")

    # Grid search
    print("Running grid search (constraint: abstain_rate <= 12%)...")
    best, all_results = grid_search(records)

    print(f"\n{'BEST RULE SET':=^50}")
    print(f"  conf_thresh    : {best['conf_thresh']:.2f}")
    print(f"  preproc_thresh : {best['preproc_thresh']}")
    print(f"  require_slice  : {best['require_slice']}")
    print(f"  cam_thresh     : {best['cam_thresh']:.2f}")
    print(f"  abstain_rate   : {best['abstain_rate']:.1%}")
    print(f"  unflagged_err  : {best['unflagged_err']:.1%}")
    print(f"  abstained      : {best['abstained']}")
    print(f"  unflagged_total: {best['unflagged_total']}")
    print(f"  unflagged_errs : {best['unflagged_errors']}")

    # Confusion matrix
    flagged_correct = best["abstained"] - (total_errors - best["unflagged_errors"])
    flagged_wrong = total_errors - best["unflagged_errors"]
    unflagged_correct = best["unflagged_total"] - best["unflagged_errors"]
    unflagged_wrong = best["unflagged_errors"]
    # Clamp negatives (can happen with arithmetic)
    flagged_correct = max(0, flagged_correct)
    flagged_wrong = max(0, flagged_wrong)

    print(f"\n{'CONFUSION MATRIX':=^50}")
    print(f"                  Flagged    Unflagged")
    print(f"  Correct      : {flagged_correct:>7}    {unflagged_correct:>7}")
    print(f"  Wrong        : {flagged_wrong:>7}    {unflagged_wrong:>7}")

    # -- Build Pareto front for visualization
    # Group by abstain_rate, find min unflagged_err at each level
    rate_bins = {}
    for r in all_results:
        rate = round(r["abstain_rate"], 3)
        if rate not in rate_bins or r["unflagged_err"] < rate_bins[rate]:
            rate_bins[rate] = r["unflagged_err"]

    pareto_rates = sorted(rate_bins.keys())
    pareto_errs = [rate_bins[r] for r in pareto_rates]

    # -- Visualisation --------------------------------------------------------
    out_dir = ROOT / "docs" / "dicom_pipeline"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. ROC-like curve
    ax = axes[0, 0]
    ax.plot([r * 100 for r in pareto_rates],
            [e * 100 for e in pareto_errs],
            "b-", alpha=0.7, lw=2)
    ax.axvline(12, color="red", linestyle="--", lw=1.5, label="12% abstain limit")
    ax.axhline(best["unflagged_err"] * 100, color="green", linestyle=":",
               lw=1.5, label=f"Best = {best['unflagged_err']:.1%}")
    ax.scatter([best["abstain_rate"] * 100], [best["unflagged_err"] * 100],
               color="red", s=100, zorder=5, label="Best rule set")
    ax.set_xlabel("Abstain Rate (%)")
    ax.set_ylabel("Unflagged Error Rate (%)")
    ax.set_title("Abstain Rate vs Unflagged Error Rate", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 2. Confusion matrix heatmap
    ax = axes[0, 1]
    cm = np.array([[flagged_correct, unflagged_correct],
                    [flagged_wrong, unflagged_wrong]])
    im = ax.imshow(cm, cmap="YlOrRd", aspect="auto")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Flagged", "Unflagged"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Correct", "Wrong"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=16, fontweight="bold")
    ax.set_title("Confusion Matrix (Best Rules)", fontweight="bold")
    plt.colorbar(im, ax=ax)

    # 3. Feature distributions (correct vs wrong)
    ax = axes[1, 0]
    confs_correct = [r["conf"] for r in records if r["correct"]]
    confs_wrong = [r["conf"] for r in records if not r["correct"]]
    ax.hist(confs_correct, bins=30, alpha=0.6, color="mediumseagreen",
            label="Correct", density=True)
    ax.hist(confs_wrong, bins=30, alpha=0.6, color="tomato",
            label="Wrong", density=True)
    ax.axvline(best["conf_thresh"], color="black", linestyle="--", lw=2,
               label=f"Best thresh ({best['conf_thresh']:.2f})")
    ax.set_xlabel("Primary Confidence")
    ax.set_ylabel("Density")
    ax.set_title("Confidence Distribution", fontweight="bold")
    ax.legend(fontsize=9)

    # 4. Summary
    ax = axes[1, 1]
    ax.axis("off")
    baseline_err = total_errors / n
    txt = (
        f"ABSTENTION GRID SEARCH\n"
        f"{'=' * 30}\n\n"
        f"Baseline error rate: {baseline_err:.1%}\n"
        f"Constraint: abstain <= 12%\n\n"
        f"Best Rule Set:\n"
        f"  conf_thresh   : {best['conf_thresh']:.2f}\n"
        f"  preproc_agree : >= {best['preproc_thresh']}\n"
        f"  require_slice : {best['require_slice']}\n"
        f"  cam_overlap   : >= {best['cam_thresh']:.2f}\n\n"
        f"Results:\n"
        f"  Abstain rate  : {best['abstain_rate']:.1%}\n"
        f"  Unflagged err : {best['unflagged_err']:.1%}\n"
        f"  Error reduction: "
        f"{(baseline_err - best['unflagged_err'])/baseline_err:.0%}\n\n"
        f"Confusion:\n"
        f"  Flagged errors : {flagged_wrong}\n"
        f"  Missed errors  : {unflagged_wrong}\n"
    )
    ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=10,
            va="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))

    plt.suptitle("Abstention Threshold Optimization",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    png_path = out_dir / "abstention_tradeoff.png"
    plt.savefig(png_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"\nPNG saved: {png_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Ambiguity Scoring for Failure Reports

For each failure, compute an Ambiguity Score (0-100) from:
  - low margin (top1 - top2)
  - high entropy
  - disagreement rate (preproc + multi-slice)
  - occlusion sensitivity (how much pred flips under occlusion)

Add to HTML:
  - numeric ambiguity score
  - label: "ambiguous" if score >= threshold

Summarize all failures:
  - histogram of scores
  - percent truly ambiguous by threshold

Save: ambiguity_score_summary.png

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


# -- Ambiguity components ---------------------------------------------------

def margin_score(probs):
    """Low margin → high ambiguity. Returns 0-25."""
    s = np.sort(probs)[::-1]
    margin = s[0] - s[1]
    # margin 0 → 25, margin >= 0.5 → 0
    return max(0, min(25, 25 * (1 - margin / 0.5)))


def entropy_score(probs):
    """High entropy → high ambiguity. Returns 0-25."""
    eps = 1e-10
    H = -np.sum(probs * np.log(probs + eps))
    max_H = np.log(len(probs))  # uniform distribution
    normalized = H / max_H
    return min(25, 25 * normalized)


def disagreement_score(preproc_preds, slice_preds):
    """Disagreement across views → high ambiguity. Returns 0-25.

    preproc_preds: list of 4 class indices (4-view preprocessing)
    slice_preds: list of 3 class indices (3-slice)
    """
    # Preproc disagreement: fraction of views that disagree with mode
    pc = Counter(preproc_preds)
    preproc_disagree = 1.0 - pc.most_common(1)[0][1] / len(preproc_preds)

    # Slice disagreement
    sc = Counter(slice_preds)
    slice_disagree = 1.0 - sc.most_common(1)[0][1] / len(slice_preds)

    combined = 0.5 * preproc_disagree + 0.5 * slice_disagree
    return min(25, 25 * combined / 0.5)  # 50% disagreement → 25


def occlusion_score(model, img_tensor, primary_pred, device,
                    patch_size=28, stride=28):
    """How often does occluding a patch flip the prediction? Returns 0-25."""
    model.eval()
    _, _, H, W = img_tensor.shape
    flips = 0
    total = 0
    mean_val = img_tensor.mean().item()

    with torch.no_grad():
        for y in range(0, H - patch_size + 1, stride):
            for x in range(0, W - patch_size + 1, stride):
                occluded = img_tensor.clone()
                occluded[:, :, y:y + patch_size, x:x + patch_size] = mean_val
                out = model(occluded.to(device))
                pred = out.argmax(1).item()
                if pred != primary_pred:
                    flips += 1
                total += 1

    flip_rate = flips / max(total, 1)
    return min(25, 25 * flip_rate / 0.3)  # 30% flip rate → 25


# -- Pipeline ----------------------------------------------------------------

def compute_ambiguity(model, img_np, label, device, transform, temp_scaler):
    """Compute the full ambiguity score for one image."""
    img = cv2.resize(img_np, (224, 224))
    img_eq = cv2.equalizeHist(img.astype(np.uint8))

    def to_tensor(arr):
        rgb = np.stack([arr] * 3, axis=-1).astype(np.uint8)
        pil = Image.fromarray(rgb)
        return transform(pil).unsqueeze(0).to(device)

    def predict(arr):
        with torch.no_grad():
            return model(to_tensor(arr)).cpu().numpy()[0]

    # Primary
    logits = predict(img_eq)
    T = temp_scaler.get_temperature(img_eq)
    probs = _softmax(logits / T)
    primary_pred = int(probs.argmax())

    # 4-preproc
    views = get_view_images(img_eq)
    preproc_preds = []
    for name in ["original", "histeq", "clahe", "blur0.5"]:
        vl = predict(views[name])
        preproc_preds.append(int(vl.argmax()))

    # 3-slice simulation
    img_f = img.astype(np.float32)
    prev = np.clip(img_f * 0.95, 0, 255).astype(np.uint8)
    M_p = np.float32([[1, 0, -2], [0, 1, -1]])
    prev = cv2.warpAffine(prev, M_p, (224, 224))
    prev = cv2.equalizeHist(prev)

    nxt = np.clip(img_f * 1.05, 0, 255).astype(np.uint8)
    M_n = np.float32([[1, 0, 2], [0, 1, 1]])
    nxt = cv2.warpAffine(nxt, M_n, (224, 224))
    nxt = cv2.equalizeHist(nxt)

    slice_preds = [int(predict(s).argmax()) for s in [prev, img_eq, nxt]]

    # Components
    s_margin = margin_score(probs)
    s_entropy = entropy_score(probs)
    s_disagree = disagreement_score(preproc_preds, slice_preds)
    s_occlusion = occlusion_score(model, to_tensor(img_eq), primary_pred, device)

    total = s_margin + s_entropy + s_disagree + s_occlusion

    return {
        "label": label,
        "primary_pred": primary_pred,
        "primary_conf": float(probs.max()),
        "correct": primary_pred == label,
        "margin_score": s_margin,
        "entropy_score": s_entropy,
        "disagree_score": s_disagree,
        "occlusion_score": s_occlusion,
        "ambiguity_score": total,
        "is_ambiguous": total >= 50,
    }


# -- HTML generation --------------------------------------------------------

def generate_failure_html(results, out_dir):
    """Generate an HTML index page with ambiguity scores."""
    html = [
        "<!DOCTYPE html>",
        "<html><head><title>Failure Ambiguity Scores</title>",
        "<style>",
        "body { font-family: monospace; margin: 20px; background: #f5f5f5; }",
        "table { border-collapse: collapse; width: 100%; }",
        "th, td { border: 1px solid #ccc; padding: 6px 10px; text-align: center; }",
        "th { background: #333; color: white; }",
        "tr:nth-child(even) { background: #e9e9e9; }",
        ".high { background: #ffcccc; font-weight: bold; }",
        ".low { background: #ccffcc; }",
        "</style></head><body>",
        "<h1>Failure Ambiguity Scores</h1>",
        f"<p>Total failures: {len(results)} | "
        f"Ambiguous (score >= 50): {sum(1 for r in results if r['is_ambiguous'])}</p>",
        "<table><tr>",
        "<th>#</th><th>Label</th><th>Pred</th><th>Conf</th>",
        "<th>Margin</th><th>Entropy</th><th>Disagree</th><th>Occlusion</th>",
        "<th>Total Score</th><th>Ambiguous?</th></tr>",
    ]

    for i, r in enumerate(sorted(results, key=lambda x: -x["ambiguity_score"])):
        cls = "high" if r["is_ambiguous"] else "low"
        html.append(
            f"<tr class='{cls}'>"
            f"<td>{i+1}</td>"
            f"<td>{CLASS_NAMES[r['label']]}</td>"
            f"<td>{CLASS_NAMES[r['primary_pred']]}</td>"
            f"<td>{r['primary_conf']:.3f}</td>"
            f"<td>{r['margin_score']:.1f}</td>"
            f"<td>{r['entropy_score']:.1f}</td>"
            f"<td>{r['disagree_score']:.1f}</td>"
            f"<td>{r['occlusion_score']:.1f}</td>"
            f"<td><b>{r['ambiguity_score']:.1f}</b></td>"
            f"<td>{'YES' if r['is_ambiguous'] else 'no'}</td>"
            f"</tr>"
        )
    html.append("</table></body></html>")

    html_path = out_dir / "ambiguity_scores.html"
    html_path.write_text("\n".join(html))
    print(f"HTML saved: {html_path}")


# -- Main --------------------------------------------------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print("AMBIGUITY SCORING FOR FAILURE CASES")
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

    # Collect failures
    test_dir = ROOT / "data" / "Testing"
    failures = []
    print("Collecting failures...")
    for ci, cn in enumerate(CLASS_NAMES):
        cd = test_dir / cn
        if not cd.exists():
            continue
        for p in sorted(cd.glob("*.jpg")):
            img = np.array(Image.open(p).convert("L"))
            img = cv2.resize(img, (224, 224))
            img_eq = cv2.equalizeHist(img)

            rgb = np.stack([img_eq] * 3, axis=-1).astype(np.uint8)
            pil = Image.fromarray(rgb)
            t = transform(pil).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = model(t).argmax(1).item()
            if pred != ci:
                failures.append((p, img, ci))

    print(f"Found {len(failures)} failures\n")

    # Compute ambiguity scores
    results = []
    for p, img, label in tqdm(failures, desc="Scoring"):
        r = compute_ambiguity(model, img, label, device, transform, temp_scaler)
        r["path"] = str(p)
        results.append(r)

    # Stats
    scores = [r["ambiguity_score"] for r in results]
    n_ambig = sum(1 for s in scores if s >= 50)

    print(f"\n{'AMBIGUITY SCORE STATS':=^50}")
    print(f"  mean={np.mean(scores):.1f}  median={np.median(scores):.1f}"
          f"  min={np.min(scores):.1f}  max={np.max(scores):.1f}")
    print(f"  Ambiguous (>=50): {n_ambig}/{len(scores)} ({n_ambig/len(scores):.1%})")

    # Component breakdown
    print(f"\n{'COMPONENT BREAKDOWN (mean):':=^50}")
    print(f"  Margin   : {np.mean([r['margin_score'] for r in results]):.1f}/25")
    print(f"  Entropy  : {np.mean([r['entropy_score'] for r in results]):.1f}/25")
    print(f"  Disagree : {np.mean([r['disagree_score'] for r in results]):.1f}/25")
    print(f"  Occlusion: {np.mean([r['occlusion_score'] for r in results]):.1f}/25")

    # HTML
    out_dir = ROOT / "docs" / "dicom_pipeline"
    out_dir.mkdir(parents=True, exist_ok=True)
    generate_failure_html(results, out_dir)

    # -- Visualisation --------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Score histogram
    ax = axes[0, 0]
    ax.hist(scores, bins=20, color="steelblue", edgecolor="black", alpha=0.7)
    ax.axvline(50, color="red", linestyle="--", lw=2, label="Threshold (50)")
    ax.axvline(np.mean(scores), color="green", linestyle="-", lw=2,
               label=f"Mean ({np.mean(scores):.1f})")
    ax.set_xlabel("Ambiguity Score")
    ax.set_ylabel("Count")
    ax.set_title("Ambiguity Score Distribution", fontweight="bold")
    ax.legend()

    # 2. Component stacked bar
    ax = axes[0, 1]
    indices = np.arange(len(results))
    sorted_idx = np.argsort(scores)[::-1]
    ms = [results[i]["margin_score"] for i in sorted_idx]
    es = [results[i]["entropy_score"] for i in sorted_idx]
    ds = [results[i]["disagree_score"] for i in sorted_idx]
    os_ = [results[i]["occlusion_score"] for i in sorted_idx]

    ax.bar(indices, ms, label="Margin", color="steelblue")
    ax.bar(indices, es, bottom=ms, label="Entropy", color="coral")
    ax.bar(indices, ds, bottom=[m + e for m, e in zip(ms, es)],
           label="Disagree", color="gold")
    ax.bar(indices, os_, bottom=[m + e + d for m, e, d in zip(ms, es, ds)],
           label="Occlusion", color="mediumseagreen")
    ax.axhline(50, color="red", linestyle="--", lw=1)
    ax.set_xlabel("Failure cases (sorted by score)")
    ax.set_ylabel("Score")
    ax.set_title("Score Component Breakdown", fontweight="bold")
    ax.legend(fontsize=8)

    # 3. Threshold sensitivity
    ax = axes[1, 0]
    thresholds = np.arange(0, 101, 5)
    pcts = [sum(1 for s in scores if s >= t) / len(scores) * 100 for t in thresholds]
    ax.plot(thresholds, pcts, "b-o", markersize=4)
    ax.axvline(50, color="red", linestyle="--", alpha=0.5, label="Default threshold")
    ax.set_xlabel("Ambiguity Threshold")
    ax.set_ylabel("% Failures Labeled Ambiguous")
    ax.set_title("Threshold Sensitivity", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 4. Summary
    ax = axes[1, 1]
    ax.axis("off")
    txt = (
        f"AMBIGUITY SCORING SUMMARY\n"
        f"{'=' * 30}\n\n"
        f"Total failures: {len(results)}\n"
        f"Score range: [{np.min(scores):.0f}, {np.max(scores):.0f}]\n"
        f"Mean: {np.mean(scores):.1f}\n"
        f"Median: {np.median(scores):.1f}\n\n"
        f"Components (mean):\n"
        f"  Margin   : {np.mean([r['margin_score'] for r in results]):.1f}/25\n"
        f"  Entropy  : {np.mean([r['entropy_score'] for r in results]):.1f}/25\n"
        f"  Disagree : {np.mean([r['disagree_score'] for r in results]):.1f}/25\n"
        f"  Occlusion: {np.mean([r['occlusion_score'] for r in results]):.1f}/25\n\n"
        f"Ambiguous at threshold:\n"
        f"  >=30: {sum(1 for s in scores if s >= 30)}/{len(scores)}\n"
        f"  >=50: {sum(1 for s in scores if s >= 50)}/{len(scores)}\n"
        f"  >=70: {sum(1 for s in scores if s >= 70)}/{len(scores)}\n"
    )
    ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=10,
            va="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))

    plt.suptitle("Ambiguity Score Analysis for Failure Cases",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    png_path = out_dir / "ambiguity_score_summary.png"
    plt.savefig(png_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"PNG saved: {png_path}")


if __name__ == "__main__":
    main()

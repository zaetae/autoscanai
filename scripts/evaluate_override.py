#!/usr/bin/env python3
"""
Evaluate the safe-override rule on normal + blurred test sets.

Outputs:
  - docs/dicom_pipeline/override_analysis.png   (summary chart)
  - docs/dicom_pipeline/overridden_cases.csv     (per-case log)

Author: AutoScanAI Team
"""

import sys, csv
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from inference_policy import InferencePolicy, CLASS_NAMES, BADGE_HIGH, BADGE_MEDIUM, BADGE_LOW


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


# -- Helpers -----------------------------------------------------------------

def apply_edge_blur(image, level="light"):
    cfg = {"light": (0.5, 5), "medium": (1.0, 9), "heavy": (1.5, 11)}
    sigma, d = cfg[level]
    out = cv2.bilateralFilter(image.astype(np.uint8), d, 75, 75)
    return cv2.GaussianBlur(out, (3, 3), sigma)


def collect_samples(data_dir):
    samples = []
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = data_dir / cls_name
        if cls_dir.exists():
            for p in sorted(cls_dir.glob("*.jpg")):
                samples.append((p, cls_idx))
    return samples


def run_eval(policy, samples, prep_fn, desc):
    """Run policy on all samples, return list of row-dicts."""
    rows = []
    for img_path, label in tqdm(samples, desc=desc):
        img = np.array(Image.open(img_path).convert("L"))
        img = cv2.resize(img, (224, 224))
        img = cv2.equalizeHist(img)
        img = prep_fn(img)

        r = policy.run(img)

        rows.append({
            "file": img_path.name,
            "label": label,
            "label_name": CLASS_NAMES[label],
            "primary_pred": r.primary_pred,
            "primary_name": r.primary_pred_name,
            "primary_conf": r.primary_conf,
            "primary_margin": r.primary_margin,
            "agreement_count": r.agreement_count,
            "agreement_pred": r.agreement_pred,
            "final_pred": r.final_pred,
            "final_name": r.final_pred_name,
            "was_overridden": r.was_overridden,
            "override_reason": r.override_reason or "",
            "badge": r.reliability_badge,
            "primary_correct": int(r.primary_pred == label),
            "final_correct": int(r.final_pred == label),
        })
    return rows


def summarise(rows, tag):
    """Return a summary dict for one evaluation set."""
    n = len(rows)
    primary_correct = sum(r["primary_correct"] for r in rows)
    final_correct = sum(r["final_correct"] for r in rows)
    overrides = [r for r in rows if r["was_overridden"]]
    n_override = len(overrides)
    override_helped = sum(1 for r in overrides if r["final_correct"] and not r["primary_correct"])
    override_hurt  = sum(1 for r in overrides if not r["final_correct"] and r["primary_correct"])
    override_neutral = n_override - override_helped - override_hurt

    return {
        "tag": tag,
        "n": n,
        "primary_acc": primary_correct / n,
        "final_acc": final_correct / n,
        "delta": (final_correct - primary_correct) / n,
        "n_override": n_override,
        "override_rate": n_override / n,
        "override_helped": override_helped,
        "override_hurt": override_hurt,
        "override_neutral": override_neutral,
        "override_precision": (
            override_helped / n_override if n_override else float("nan")
        ),
    }


# -- Main --------------------------------------------------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print("SAFE-OVERRIDE EVALUATION")
    print("=" * 70)

    # Load model
    ckpt_path = ROOT / "models" / "autoscanai_diverse_trained.pth"
    model = DiverseModel(4)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model = model.to(device).eval()

    policy = InferencePolicy(model, device)
    samples = collect_samples(ROOT / "data" / "Testing")
    print(f"Loaded {len(samples)} test samples\n")

    # Evaluation sets
    sets = [
        ("normal",       lambda img: img),
        ("blur_light",   lambda img: apply_edge_blur(img, "light")),
        ("blur_medium",  lambda img: apply_edge_blur(img, "medium")),
        ("blur_heavy",   lambda img: apply_edge_blur(img, "heavy")),
    ]

    all_rows = []
    summaries = []

    for tag, prep in sets:
        rows = run_eval(policy, samples, prep, tag)
        all_rows.extend(rows)
        s = summarise(rows, tag)
        summaries.append(s)

        print(f"\n--- {tag} ---")
        print(f"  primary_acc : {s['primary_acc']:.1%}")
        print(f"  final_acc   : {s['final_acc']:.1%}  ({s['delta']:+.2%})")
        print(f"  overrides   : {s['n_override']} ({s['override_rate']:.1%})")
        print(f"    helped    : {s['override_helped']}")
        print(f"    hurt      : {s['override_hurt']}")
        print(f"    neutral   : {s['override_neutral']}")

    # ---- Diagnostic: near-miss analysis ----
    # Show cases where primary != view consensus but override didn't fire
    disagree_rows = [
        r for r in all_rows
        if r["agreement_pred"] is not None and r["primary_pred"] != r["agreement_pred"]
    ]
    if disagree_rows:
        confs   = [r["primary_conf"] for r in disagree_rows]
        margins = [r["primary_margin"] for r in disagree_rows]
        print(f"\n--- Disagree cases (primary != unanimous consensus): {len(disagree_rows)} ---")
        print(f"  primary_conf  min={min(confs):.3f}  median={np.median(confs):.3f}  max={max(confs):.3f}")
        print(f"  primary_margin min={min(margins):.3f}  median={np.median(margins):.3f}  max={max(margins):.3f}")
        # count how many would be overridden at various thresholds
        for ct in [0.6, 0.7, 0.8, 0.9]:
            for mt in [0.08, 0.15, 0.20]:
                n_over = sum(1 for r in disagree_rows
                             if r["primary_conf"] < ct or r["primary_margin"] < mt)
                helped = sum(1 for r in disagree_rows
                             if (r["primary_conf"] < ct or r["primary_margin"] < mt)
                             and r["agreement_pred"] == r["label"])
                print(f"    conf<{ct}, margin<{mt}: {n_over} overrides, {helped} correct")
    else:
        print("\nNo cases where primary disagrees with unanimous consensus.")

    # ---- CSV of overridden cases ----
    out_dir = ROOT / "docs" / "dicom_pipeline"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "overridden_cases.csv"
    overridden_rows = [r for r in all_rows if r["was_overridden"]]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(overridden_rows)
    print(f"\nCSV saved: {csv_path}  ({len(overridden_rows)} rows)")

    # ---- Visualisation ----
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    tags = [s["tag"] for s in summaries]
    x = np.arange(len(tags))
    w = 0.35

    # Panel 1 — accuracy comparison
    ax = axes[0]
    primary_accs = [s["primary_acc"] * 100 for s in summaries]
    final_accs   = [s["final_acc"] * 100 for s in summaries]
    b1 = ax.bar(x - w / 2, primary_accs, w, label="Primary", color="steelblue")
    b2 = ax.bar(x + w / 2, final_accs,   w, label="After Override", color="coral")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy: Primary vs After Override", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(tags, rotation=15)
    ax.legend()
    ax.set_ylim(0, 100)
    for bar in b1 + b2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                f"{bar.get_height():.1f}", ha="center", fontsize=8)

    # Panel 2 — override breakdown
    ax = axes[1]
    helped  = [s["override_helped"] for s in summaries]
    hurt    = [s["override_hurt"] for s in summaries]
    neutral = [s["override_neutral"] for s in summaries]

    ax.bar(x, helped,  0.6, label="Helped (fix → correct)", color="mediumseagreen")
    ax.bar(x, neutral, 0.6, bottom=helped, label="Neutral", color="gold")
    ax.bar(x, hurt,    0.6, bottom=[h + n for h, n in zip(helped, neutral)],
           label="Hurt (correct → wrong)", color="tomato")
    ax.set_ylabel("Count")
    ax.set_title("Override Breakdown", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(tags, rotation=15)
    ax.legend(fontsize=8)

    # Panel 3 — summary text
    ax = axes[2]
    ax.axis("off")
    total_overrides = sum(s["n_override"] for s in summaries)
    total_helped = sum(s["override_helped"] for s in summaries)
    total_hurt = sum(s["override_hurt"] for s in summaries)
    total_neutral = sum(s["override_neutral"] for s in summaries)
    net = total_helped - total_hurt

    txt = (
        f"SAFE-OVERRIDE SUMMARY\n"
        f"{'=' * 30}\n\n"
        f"Total overrides:  {total_overrides}\n"
        f"  Helped:         {total_helped}\n"
        f"  Hurt:           {total_hurt}\n"
        f"  Neutral:        {total_neutral}\n"
        f"  Net gain:       {net:+d} correct preds\n\n"
        f"Override precision:\n"
        f"  (helped / total) = "
        f"{total_helped / total_overrides:.1%}\n" if total_overrides else ""
    )
    if total_overrides == 0:
        txt = (
            f"SAFE-OVERRIDE SUMMARY\n"
            f"{'=' * 30}\n\n"
            f"No overrides triggered.\n"
            f"Primary prediction was always\n"
            f"confident or agreed with views.\n"
        )

    ax.text(0.05, 0.95, txt, transform=ax.transAxes,
            fontsize=11, va="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))

    plt.suptitle("Safe-Override Analysis", fontsize=14, fontweight="bold")
    plt.tight_layout()
    png_path = out_dir / "override_analysis.png"
    plt.savefig(png_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"PNG saved: {png_path}")


if __name__ == "__main__":
    main()

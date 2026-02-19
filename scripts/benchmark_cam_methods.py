#!/usr/bin/env python3
"""
Benchmark CAM Methods
======================

For the same model and inputs, computes:
  - GradCAM
  - GradCAM++
  - LayerCAM
  - ScoreCAM (optional, slower — uses top-K channels for speed)

Scores each by:
  - Compactness
  - Center alignment (with brain mask)
  - Brain mask overlap
  - Peakiness
  - Composite (weighted average)

Reports per-method and per-class averages, picks default per domain.
Saves visual comparison for sample images.

Usage:
    python scripts/benchmark_cam_methods.py
    python scripts/benchmark_cam_methods.py --no-scorecam    # skip ScoreCAM
    python scripts/benchmark_cam_methods.py --top-k 64       # ScoreCAM channels

Author: AutoScanAI Team
"""

import sys, json, time
from pathlib import Path
from collections import defaultdict

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from inference_policy import CLASS_NAMES, _softmax, DomainTemperatureScaler
from brain_mask import extract_brain_mask
from cam_methods import compute_cam
from cam_benchmark import (
    score_cam_quality,
    compute_scorecam,
    CAMScores,
    BenchmarkResult,
)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class DiverseModel(nn.Module):
    def __init__(self, num_classes=4, dropout=0.0):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        in_feat = self.backbone.fc.in_features
        if dropout > 0:
            self.backbone.fc = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_feat, num_classes),
            )
        else:
            self.backbone.fc = nn.Linear(in_feat, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


# ---------------------------------------------------------------------------
# Multi-method GradCAM runner
# ---------------------------------------------------------------------------

class MultiMethodCAM:
    """Generates GradCAM, GradCAM++, and LayerCAM in a single pass."""

    def __init__(self, model, device):
        self.model = model
        self.device = device
        self._activation = None
        self._gradient = None
        target = model.backbone.layer4[-1]
        target.register_forward_hook(self._fwd_hook)
        target.register_full_backward_hook(self._bwd_hook)

    def _fwd_hook(self, module, inp, out):
        self._activation = out

    def _bwd_hook(self, module, grad_in, grad_out):
        self._gradient = grad_out[0]

    def generate_all(self, input_tensor, target_class=None):
        """Generate GradCAM, GradCAM++, LayerCAM for one input.

        Returns dict of method_name → (cam_224, info).
        Also returns (predicted_class, logits).
        """
        self.model.zero_grad()
        x = input_tensor.clone().requires_grad_(True).to(self.device)
        logits = self.model(x)
        pred = logits.argmax(1).item()
        tc = target_class if target_class is not None else pred

        # Backward for target class
        one_hot = torch.zeros_like(logits)
        one_hot[0, tc] = 1.0
        logits.backward(gradient=one_hot, retain_graph=False)

        act = self._activation[0].detach().cpu().numpy()  # (C, h, w)
        grad = self._gradient[0].detach().cpu().numpy()    # (C, h, w)

        results = {}
        for method in ["gradcam", "gradcampp", "layercam"]:
            cam_small, info = compute_cam(act, grad, method=method)
            cam_224 = cv2.resize(cam_small, (224, 224),
                                  interpolation=cv2.INTER_LINEAR)
            cam_224 = np.clip(cam_224, 0, 1).astype(np.float32)
            results[method] = cam_224

        return results, pred, logits.detach().cpu().numpy()[0]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Benchmark CAM Methods")
    parser.add_argument("--no-scorecam", action="store_true",
                        help="Skip ScoreCAM (much faster)")
    parser.add_argument("--top-k", type=int, default=64,
                        help="ScoreCAM: use top-K activation channels")
    parser.add_argument("--scorecam-batch", type=int, default=32,
                        help="ScoreCAM: batch size for forward passes")
    parser.add_argument("--max-samples", type=int, default=0,
                        help="Limit samples per class (0 = all)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    do_scorecam = not args.no_scorecam

    print("=" * 70)
    print("CAM METHOD BENCHMARK")
    print("=" * 70)
    print(f"Device       : {device}")
    print(f"ScoreCAM     : {'ON (top-K=' + str(args.top_k) + ')' if do_scorecam else 'OFF'}")
    print(f"Max samples  : {'all' if args.max_samples <= 0 else args.max_samples}")
    print()

    # Load model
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

    methods = ["gradcam", "gradcampp", "layercam"]
    if do_scorecam:
        methods.append("scorecam")

    cam_runner = MultiMethodCAM(model, device)

    # For ScoreCAM, we need a model forward function
    def model_fn(batch_tensor):
        with torch.no_grad():
            return model(batch_tensor.to(device))

    # Activation hook for ScoreCAM
    scorecam_activation = {}
    if do_scorecam:
        model.backbone.layer4[-1].register_forward_hook(
            lambda m, i, o: scorecam_activation.update({"act": o.detach().cpu().numpy()})
        )

    # -----------------------------------------------------------------------
    # Benchmark loop
    # -----------------------------------------------------------------------
    print("BENCHMARKING...")
    print("=" * 70)

    all_records = []
    per_method = {m: defaultdict(list) for m in methods}
    per_class_method = {cn: {m: defaultdict(list) for m in methods}
                        for cn in CLASS_NAMES}
    timing = defaultdict(float)
    timing_count = defaultdict(int)

    # Save sample images for visualization
    sample_results = []

    for ci, cn in enumerate(CLASS_NAMES):
        cd = test_dir / cn
        if not cd.exists():
            continue
        files = sorted(cd.glob("*.jpg"))
        if args.max_samples > 0:
            files = files[:args.max_samples]

        for p in tqdm(files, desc=f"  {cn}"):
            img_gray = np.array(Image.open(p).convert("L"))
            img_resized = cv2.resize(img_gray, (224, 224))
            img_eq = cv2.equalizeHist(img_resized)

            # Brain mask
            try:
                brain_mask = extract_brain_mask(img_resized, method="otsu")
            except Exception:
                brain_mask = np.ones((224, 224), dtype=bool)

            # Prepare tensor
            rgb = np.stack([img_eq] * 3, axis=-1).astype(np.uint8)
            pil = Image.fromarray(rgb)
            tensor = transform(pil).unsqueeze(0)

            # Get all gradient-based CAMs
            t0 = time.time()
            cams, pred, logits = cam_runner.generate_all(tensor)
            grad_time = time.time() - t0

            for m in ["gradcam", "gradcampp", "layercam"]:
                timing[m] += grad_time / 3.0  # share the time
                timing_count[m] += 1

            # ScoreCAM
            if do_scorecam:
                # Need a fresh forward for the activation hook
                with torch.no_grad():
                    _ = model(tensor.to(device))
                act = scorecam_activation["act"][0]  # (C, h, w)

                t0 = time.time()
                cam_score = compute_scorecam(
                    model_fn,
                    tensor.numpy(),
                    act,
                    target_class=pred,
                    batch_size=args.scorecam_batch,
                    top_k=args.top_k,
                )
                cams["scorecam"] = cam_score
                timing["scorecam"] += time.time() - t0
                timing_count["scorecam"] += 1

            # Score all methods
            T = temp_scaler.get_temperature(img_eq)
            probs = _softmax(logits / T)
            conf = float(probs.max())
            is_correct = (pred == ci)

            record = {
                "path": str(p),
                "true_class": ci,
                "pred": pred,
                "confidence": conf,
                "correct": is_correct,
            }

            for m in methods:
                s = score_cam_quality(cams[m], m, brain_mask)
                record[f"{m}_compactness"] = s.compactness
                record[f"{m}_center_align"] = s.center_alignment
                record[f"{m}_brain_overlap"] = s.brain_overlap
                record[f"{m}_peakiness"] = s.peakiness
                record[f"{m}_composite"] = s.composite

                per_method[m]["compactness"].append(s.compactness)
                per_method[m]["center_alignment"].append(s.center_alignment)
                per_method[m]["brain_overlap"].append(s.brain_overlap)
                per_method[m]["peakiness"].append(s.peakiness)
                per_method[m]["composite"].append(s.composite)

                per_class_method[cn][m]["composite"].append(s.composite)

            all_records.append(record)

            # Save first 3 samples per class for visualization
            if len(sample_results) < 12 and len(
                [r for r in sample_results if r["true_class"] == ci]) < 3:
                sample_results.append({
                    "path": str(p),
                    "true_class": ci,
                    "class_name": cn,
                    "img": img_eq,
                    "brain_mask": brain_mask,
                    "cams": {m: cams[m].copy() for m in methods},
                    "correct": is_correct,
                    "confidence": conf,
                })

    # -----------------------------------------------------------------------
    # Aggregate results
    # -----------------------------------------------------------------------
    print(f"\n{'AGGREGATE RESULTS':=^70}")
    print(f"  {'Method':<12} {'Compact':>10} {'Center':>10} "
          f"{'BrainOvlp':>10} {'Peakiness':>10} {'Composite':>10}")
    print(f"  {'-' * 62}")

    summary = {}
    for m in methods:
        agg = {}
        for metric in ["compactness", "center_alignment", "brain_overlap",
                        "peakiness", "composite"]:
            vals = per_method[m][metric]
            agg[metric] = float(np.mean(vals))
        summary[m] = agg

        print(f"  {m:<12} {agg['compactness']:10.4f} "
              f"{agg['center_alignment']:10.4f} "
              f"{agg['brain_overlap']:10.4f} "
              f"{agg['peakiness']:10.4f} "
              f"{agg['composite']:10.4f}")

    # Best method overall
    best_method = max(summary.items(), key=lambda x: x[1]["composite"])
    print(f"\n  BEST OVERALL: {best_method[0].upper()} "
          f"(composite={best_method[1]['composite']:.4f})")

    # Per-class breakdown
    print(f"\n{'PER-CLASS COMPOSITE SCORES':=^70}")
    print(f"  {'Class':<15}", end="")
    for m in methods:
        print(f" {m:>12}", end="")
    print(f" {'Best':>12}")
    print(f"  {'-' * (15 + 12 * (len(methods) + 1))}")

    class_best = {}
    for cn in CLASS_NAMES:
        print(f"  {cn:<15}", end="")
        best_score = -1
        best_m = ""
        for m in methods:
            vals = per_class_method[cn][m]["composite"]
            mean_val = float(np.mean(vals)) if vals else 0.0
            print(f" {mean_val:12.4f}", end="")
            if mean_val > best_score:
                best_score = mean_val
                best_m = m
        class_best[cn] = best_m
        print(f" {best_m:>12}")

    # Timing
    print(f"\n{'TIMING':=^70}")
    for m in methods:
        count = timing_count[m]
        if count > 0:
            avg_ms = timing[m] / count * 1000
            print(f"  {m:<12}: {avg_ms:8.1f} ms/image "
                  f"({timing[m]:.1f}s total, {count} images)")

    # Per-domain recommendation
    print(f"\n{'PER-CLASS RECOMMENDATION':=^70}")
    for cn in CLASS_NAMES:
        print(f"  {cn:<15} → {class_best[cn]}")

    all_same = len(set(class_best.values())) == 1
    if all_same:
        print(f"\n  DEFAULT: {list(class_best.values())[0].upper()} "
              f"(same winner for all classes)")
    else:
        print(f"\n  DEFAULT: {best_method[0].upper()} "
              f"(best overall composite)")

    # -----------------------------------------------------------------------
    # Win rate: how often each method ranks #1 per image
    # -----------------------------------------------------------------------
    print(f"\n{'WIN RATE (% images where method has best composite)':=^70}")
    wins = {m: 0 for m in methods}
    total_imgs = len(all_records)
    for rec in all_records:
        best = max(methods, key=lambda m: rec[f"{m}_composite"])
        wins[best] += 1
    for m in methods:
        pct = wins[m] / total_imgs * 100 if total_imgs else 0
        print(f"  {m:<12}: {wins[m]:5d} / {total_imgs} ({pct:5.1f}%)")

    # -----------------------------------------------------------------------
    # Save
    # -----------------------------------------------------------------------
    print(f"\n{'SAVE RESULTS':=^70}")

    report = {
        "methods": methods,
        "total_images": total_imgs,
        "aggregate": summary,
        "best_overall": best_method[0],
        "best_overall_composite": best_method[1]["composite"],
        "per_class_best": class_best,
        "win_rate": {m: wins[m] / total_imgs for m in methods},
        "timing_ms_per_image": {m: timing[m] / timing_count[m] * 1000
                                 if timing_count[m] > 0 else 0
                                 for m in methods},
    }

    metrics_path = ROOT / "baselines" / "v1" / "cam_method_benchmark.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Metrics: {metrics_path}")

    # -----------------------------------------------------------------------
    # Visualization: sample comparison grid
    # -----------------------------------------------------------------------
    n_samples = min(len(sample_results), 8)
    if n_samples > 0:
        n_cols = len(methods) + 2  # image + brain mask + methods
        fig, axes = plt.subplots(n_samples, n_cols,
                                  figsize=(3 * n_cols, 3 * n_samples))
        if n_samples == 1:
            axes = axes[np.newaxis, :]

        for row, sr in enumerate(sample_results[:n_samples]):
            # Original image
            ax = axes[row, 0]
            ax.imshow(sr["img"], cmap="gray")
            ax.set_title(f"{sr['class_name']}\n"
                         f"{'OK' if sr['correct'] else 'WRONG'} "
                         f"({sr['confidence']:.0%})",
                         fontsize=8)
            ax.axis("off")

            # Brain mask
            ax = axes[row, 1]
            ax.imshow(sr["brain_mask"], cmap="gray")
            ax.set_title("Brain Mask", fontsize=8)
            ax.axis("off")

            # CAM methods
            for col, m in enumerate(methods):
                ax = axes[row, col + 2]
                cam_img = sr["cams"][m]
                # Overlay CAM on image
                heatmap = cv2.applyColorMap(
                    (cam_img * 255).astype(np.uint8), cv2.COLORMAP_JET)
                heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
                overlay = (0.5 * sr["img"][:, :, np.newaxis] / 255.0 +
                           0.5 * heatmap / 255.0)
                overlay = np.clip(overlay, 0, 1)
                ax.imshow(overlay)

                s = score_cam_quality(cam_img, m, sr["brain_mask"])
                ax.set_title(f"{m}\nC={s.composite:.2f}", fontsize=8)
                ax.axis("off")

        plt.suptitle("CAM Method Comparison", fontsize=14, fontweight="bold")
        plt.tight_layout()
        fig_path = ROOT / "docs" / "dicom_pipeline" / "cam_method_benchmark.png"
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(fig_path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"  Figure: {fig_path}")

    # -----------------------------------------------------------------------
    # Summary bar chart
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel 1: Metric comparison
    ax = axes[0]
    metrics_plot = ["compactness", "center_alignment", "brain_overlap", "peakiness"]
    labels_plot = ["Compact", "Center", "Brain Ovlp", "Peakiness"]
    x = np.arange(len(labels_plot))
    width = 0.8 / len(methods)
    colors = ["steelblue", "coral", "seagreen", "goldenrod"]

    for i, m in enumerate(methods):
        vals = [summary[m][met] for met in metrics_plot]
        ax.bar(x + i * width - 0.4 + width / 2, vals, width,
               label=m, color=colors[i % len(colors)])
    ax.set_ylabel("Score")
    ax.set_title("Quality Metrics by Method", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_plot)
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)

    # Panel 2: Composite per class
    ax = axes[1]
    x_cls = np.arange(len(CLASS_NAMES))
    for i, m in enumerate(methods):
        vals = [np.mean(per_class_method[cn][m]["composite"])
                for cn in CLASS_NAMES]
        ax.bar(x_cls + i * width - 0.4 + width / 2, vals, width,
               label=m, color=colors[i % len(colors)])
    ax.set_ylabel("Composite Score")
    ax.set_title("Composite Score by Class", fontweight="bold")
    ax.set_xticks(x_cls)
    ax.set_xticklabels(CLASS_NAMES, fontsize=9)
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)

    # Panel 3: Win rate pie
    ax = axes[2]
    win_vals = [wins[m] for m in methods]
    ax.pie(win_vals, labels=methods, autopct="%1.1f%%",
           colors=colors[:len(methods)])
    ax.set_title("Win Rate (per-image best composite)", fontweight="bold")

    plt.suptitle("CAM Method Benchmark Summary", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig2_path = ROOT / "docs" / "dicom_pipeline" / "cam_method_benchmark_summary.png"
    plt.savefig(fig2_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Summary: {fig2_path}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()

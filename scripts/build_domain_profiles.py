#!/usr/bin/env python3
"""
Build Domain Profiles for AutoScanAI
======================================

Scans two image domains and computes their average intensity profiles:

  1. Training JPEGs  (data/Training/*/*.jpg)
  2. Diverse / clinical images (data/diverse/*_skulls/*.jpg + notumor_diverse/*.jpg)
     Falls back to DICOM samples in data/diverse/dicom_samples/ if present.

Outputs:
  configs/domain_profiles.json   — average profiles for each domain
  demofeb/12b_domain_profiles.png — side-by-side comparison visualization

Usage:
    python scripts/build_domain_profiles.py [--max-per-domain 500] [--seed 42]

Author: AutoScanAI Team
Date: February 2026
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.domain_normalization import compute_intensity_profile

# ═══════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════

TRAINING_DIR = ROOT / "data" / "Training"
DIVERSE_DIR = ROOT / "data" / "diverse"
DICOM_DIR = DIVERSE_DIR / "dicom_samples"

CONFIGS_DIR = ROOT / "configs"
DEMOFEB_DIR = ROOT / "demofeb"
OUTPUT_JSON = CONFIGS_DIR / "domain_profiles.json"
OUTPUT_PNG = DEMOFEB_DIR / "12b_domain_profiles.png"

PROFILE_KEYS = ("p2", "p10", "p50", "p90", "p98", "gradient_p95")


# ═══════════════════════════════════════════════════════════════════════
# IMAGE COLLECTION
# ═══════════════════════════════════════════════════════════════════════


def _collect_jpgs(directory: Path, max_files: int, rng: np.random.RandomState) -> list:
    """Recursively collect JPG/PNG paths from a directory tree."""
    paths = []
    if not directory.exists():
        return paths
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        paths.extend(directory.rglob(ext))
    paths.sort()
    if len(paths) > max_files:
        idx = rng.choice(len(paths), max_files, replace=False)
        paths = [paths[i] for i in sorted(idx)]
    return paths


def _collect_training_images(max_files: int, rng: np.random.RandomState) -> list:
    """Collect labeled training JPEGs (data/Training/<class>/*.jpg)."""
    return _collect_jpgs(TRAINING_DIR, max_files, rng)


def _collect_diverse_images(max_files: int, rng: np.random.RandomState) -> list:
    """Collect clinical / diverse domain images.

    Priority:
      1. DICOM samples (data/diverse/dicom_samples/) if any files exist
      2. Diverse skull/clinical JPEGs (data/diverse/*_skulls/ + notumor_diverse/)
    """
    # Try DICOM first
    dicom_paths = _collect_jpgs(DICOM_DIR, max_files, rng)
    if dicom_paths:
        return dicom_paths

    # Fall back to diverse JPEGs (skulls + notumor_diverse)
    paths = []
    if DIVERSE_DIR.exists():
        for sub in sorted(DIVERSE_DIR.iterdir()):
            if sub.is_dir() and sub.name != "dicom_samples":
                for ext in ("*.jpg", "*.jpeg", "*.png"):
                    paths.extend(sub.glob(ext))
    paths.sort()
    if len(paths) > max_files:
        idx = rng.choice(len(paths), max_files, replace=False)
        paths = [paths[i] for i in sorted(idx)]
    return paths


# ═══════════════════════════════════════════════════════════════════════
# PROFILE COMPUTATION
# ═══════════════════════════════════════════════════════════════════════


def _load_gray(path: Path) -> np.ndarray | None:
    """Load an image as grayscale uint8, return None on failure."""
    try:
        import cv2
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is not None and img.size > 0:
            return img
    except Exception:
        pass
    return None


def compute_average_profile(
    paths: list,
    label: str,
) -> dict:
    """Compute the element-wise mean profile over a list of images.

    Returns dict with mean and std for each profile key, plus metadata.
    """
    all_profiles = {k: [] for k in PROFILE_KEYS}
    loaded = 0

    for p in paths:
        img = _load_gray(p)
        if img is None:
            continue
        prof = compute_intensity_profile(img)
        for k in PROFILE_KEYS:
            all_profiles[k].append(prof[k])
        loaded += 1

    if loaded == 0:
        return {
            "domain": label,
            "num_images": 0,
            "mean": {k: None for k in PROFILE_KEYS},
            "std": {k: None for k in PROFILE_KEYS},
        }

    mean = {k: float(np.mean(all_profiles[k])) for k in PROFILE_KEYS}
    std = {k: float(np.std(all_profiles[k])) for k in PROFILE_KEYS}

    return {
        "domain": label,
        "num_images": loaded,
        "mean": mean,
        "std": std,
    }


# ═══════════════════════════════════════════════════════════════════════
# VISUALIZATION
# ═══════════════════════════════════════════════════════════════════════


def generate_comparison_figure(training_prof: dict, diverse_prof: dict):
    """Create a 6-panel comparison figure of the two domain profiles."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import matplotlib.gridspec as gridspec

    C_BLUE = "#1565C0"
    C_GREEN = "#2E7D32"
    C_RED = "#C62828"
    C_ORANGE = "#E65100"
    C_PURPLE = "#6A1B9A"
    C_GRAY = "#616161"
    C_DARK = "#212121"

    fig = plt.figure(figsize=(16, 10), facecolor="white")
    gs = gridspec.GridSpec(2, 3, hspace=0.35, wspace=0.35,
                           left=0.06, right=0.95, top=0.91, bottom=0.06)

    pctile_keys = ("p2", "p10", "p50", "p90", "p98")
    pctile_labels = ["p2", "p10", "p50", "p90", "p98"]
    tr_mean = training_prof["mean"]
    dv_mean = diverse_prof["mean"]
    tr_std = training_prof["std"]
    dv_std = diverse_prof["std"]

    # --- Panel A: Grouped bar chart of percentiles ---
    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(pctile_keys))
    w = 0.35
    tr_vals = [tr_mean[k] for k in pctile_keys]
    dv_vals = [dv_mean[k] for k in pctile_keys]
    tr_errs = [tr_std[k] for k in pctile_keys]
    dv_errs = [dv_std[k] for k in pctile_keys]

    ax1.bar(x - w / 2, tr_vals, w, yerr=tr_errs, label="Training JPEGs",
            color=f"{C_BLUE}88", edgecolor=C_BLUE, linewidth=1.5, capsize=3)
    ax1.bar(x + w / 2, dv_vals, w, yerr=dv_errs, label="Diverse / Clinical",
            color=f"{C_GREEN}88", edgecolor=C_GREEN, linewidth=1.5, capsize=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(pctile_labels, fontsize=10)
    ax1.set_ylabel("Intensity (0–1)", fontsize=10)
    ax1.set_title("Percentile Comparison", fontsize=12,
                   fontweight="bold", color="#0D47A1")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.set_ylim(0, 1.05)
    ax1.grid(axis="y", alpha=0.3)

    # --- Panel B: Delta (diverse − training) ---
    ax2 = fig.add_subplot(gs[0, 1])
    deltas = [dv_mean[k] - tr_mean[k] for k in pctile_keys]
    colors_delta = [C_GREEN if d >= 0 else C_RED for d in deltas]
    bars = ax2.bar(pctile_labels, deltas, color=[f"{c}88" for c in colors_delta],
                   edgecolor=colors_delta, linewidth=1.5)
    ax2.axhline(0, color=C_GRAY, linewidth=0.8, linestyle="--")
    ax2.set_ylabel("Diverse − Training", fontsize=10)
    ax2.set_title("Per-Percentile Shift", fontsize=12,
                   fontweight="bold", color="#0D47A1")
    for bar, d in zip(bars, deltas):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + (0.005 if d >= 0 else -0.015),
                 f"{d:+.3f}", ha="center", fontsize=9, fontweight="bold",
                 color=C_DARK)
    ax2.grid(axis="y", alpha=0.3)

    # --- Panel C: Gradient p95 comparison ---
    ax3 = fig.add_subplot(gs[0, 2])
    domains = ["Training\nJPEGs", "Diverse /\nClinical"]
    grad_means = [tr_mean["gradient_p95"], dv_mean["gradient_p95"]]
    grad_stds = [tr_std["gradient_p95"], dv_std["gradient_p95"]]
    bar_colors = [C_BLUE, C_GREEN]
    bars3 = ax3.bar(domains, grad_means, yerr=grad_stds,
                    color=[f"{c}88" for c in bar_colors],
                    edgecolor=bar_colors, linewidth=1.5, capsize=5, width=0.5)
    ax3.set_ylabel("Sobel Gradient p95", fontsize=10)
    ax3.set_title("Texture Sharpness", fontsize=12,
                   fontweight="bold", color="#0D47A1")
    for bar, val in zip(bars3, grad_means):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                 f"{val:.4f}", ha="center", fontsize=10, fontweight="bold",
                 color=C_DARK)
    ax3.grid(axis="y", alpha=0.3)

    # --- Panel D: Radar / spider chart ---
    ax4 = fig.add_subplot(gs[1, 0], polar=True)
    all_keys = list(pctile_keys) + ["gradient_p95"]
    labels_radar = ["p2", "p10", "p50", "p90", "p98", "grad_p95"]
    N = len(all_keys)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    tr_radar = [tr_mean[k] for k in all_keys]
    dv_radar = [dv_mean[k] for k in all_keys]
    # Normalize gradient_p95 to [0,1] scale for visibility
    max_grad = max(tr_radar[-1], dv_radar[-1], 0.001)
    tr_radar[-1] /= max_grad
    dv_radar[-1] /= max_grad
    tr_radar += tr_radar[:1]
    dv_radar += dv_radar[:1]

    ax4.plot(angles, tr_radar, "o-", color=C_BLUE, linewidth=2, label="Training")
    ax4.fill(angles, tr_radar, alpha=0.15, color=C_BLUE)
    ax4.plot(angles, dv_radar, "s-", color=C_GREEN, linewidth=2, label="Diverse")
    ax4.fill(angles, dv_radar, alpha=0.15, color=C_GREEN)
    ax4.set_xticks(angles[:-1])
    ax4.set_xticklabels(labels_radar, fontsize=9)
    ax4.set_title("Profile Overlay", fontsize=12, fontweight="bold",
                   color="#0D47A1", pad=20)
    ax4.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.3, 1.1))

    # --- Panel E: Spread (p98-p2) comparison ---
    ax5 = fig.add_subplot(gs[1, 1])
    tr_spread = tr_mean["p98"] - tr_mean["p2"]
    dv_spread = dv_mean["p98"] - dv_mean["p2"]
    bars5 = ax5.bar(["Training\nJPEGs", "Diverse /\nClinical"],
                    [tr_spread, dv_spread],
                    color=[f"{C_BLUE}88", f"{C_GREEN}88"],
                    edgecolor=[C_BLUE, C_GREEN], linewidth=1.5, width=0.5)
    ax5.set_ylabel("Dynamic Range (p98 − p2)", fontsize=10)
    ax5.set_title("Contrast / Dynamic Range", fontsize=12,
                   fontweight="bold", color="#0D47A1")
    for bar, val in zip(bars5, [tr_spread, dv_spread]):
        ax5.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                 f"{val:.3f}", ha="center", fontsize=11, fontweight="bold",
                 color=C_DARK)
    ax5.grid(axis="y", alpha=0.3)

    # --- Panel F: Summary table ---
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_xlim(0, 10)
    ax6.set_ylim(0, 10)
    ax6.axis("off")
    ax6.set_title("Profile Summary", fontsize=12,
                   fontweight="bold", color="#0D47A1")

    # Header
    ax6.text(0.5, 9.3, "Metric", fontsize=10, fontweight="bold", color=C_DARK)
    ax6.text(4.5, 9.3, "Training", fontsize=10, fontweight="bold", color=C_BLUE)
    ax6.text(7.5, 9.3, "Diverse", fontsize=10, fontweight="bold", color=C_GREEN)
    ax6.plot([0.3, 9.7], [9.05, 9.05], color=C_GRAY, linewidth=0.8)

    rows = [
        ("p2", C_DARK),
        ("p10", C_DARK),
        ("p50", C_PURPLE),
        ("p90", C_DARK),
        ("p98", C_DARK),
        ("gradient_p95", C_ORANGE),
    ]
    for i, (key, color) in enumerate(rows):
        y = 8.4 - i * 1.1
        display_key = "grad_p95" if key == "gradient_p95" else key
        ax6.text(0.5, y, display_key, fontsize=10, color=color, fontweight="bold")
        ax6.text(4.5, y, f"{tr_mean[key]:.4f}", fontsize=10, color=C_BLUE)
        ax6.text(7.5, y, f"{dv_mean[key]:.4f}", fontsize=10, color=C_GREEN)

    # Image counts
    ax6.text(0.5, 1.5, f"N images:", fontsize=9, color=C_GRAY)
    ax6.text(4.5, 1.5, f"{training_prof['num_images']}", fontsize=9,
             fontweight="bold", color=C_BLUE)
    ax6.text(7.5, 1.5, f"{diverse_prof['num_images']}", fontsize=9,
             fontweight="bold", color=C_GREEN)

    fig.suptitle("Domain Intensity Profiles: Training vs Diverse / Clinical",
                 fontsize=16, fontweight="bold", color="#0D47A1", y=0.97)
    DEMOFEB_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_PNG, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {OUTPUT_PNG} ({OUTPUT_PNG.stat().st_size // 1024} KB)")


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(description="Build domain intensity profiles")
    parser.add_argument("--max-per-domain", type=int, default=500,
                        help="Max images to sample per domain (default: 500)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for sampling (default: 42)")
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)
    t0 = time.time()

    print("=" * 60)
    print("BUILD DOMAIN PROFILES")
    print("=" * 60)
    print(f"  Max per domain: {args.max_per_domain}")
    print(f"  Seed          : {args.seed}")

    # --- Collect images ---
    print("\nCollecting training images...")
    training_paths = _collect_training_images(args.max_per_domain, rng)
    print(f"  Found: {len(training_paths)} images")

    print("Collecting diverse / clinical images...")
    diverse_paths = _collect_diverse_images(args.max_per_domain, rng)
    print(f"  Found: {len(diverse_paths)} images")

    if not training_paths:
        print("ERROR: No training images found. Exiting.")
        sys.exit(1)
    if not diverse_paths:
        print("WARNING: No diverse/clinical images found. Diverse profile will be empty.")

    # --- Compute profiles ---
    print("\nComputing training profile...")
    training_prof = compute_average_profile(training_paths, "training_jpeg")
    print(f"  Processed: {training_prof['num_images']} images")
    for k in PROFILE_KEYS:
        print(f"    {k:15s}: {training_prof['mean'][k]:.4f} +/- {training_prof['std'][k]:.4f}")

    print("\nComputing diverse / clinical profile...")
    diverse_prof = compute_average_profile(diverse_paths, "diverse_clinical")
    print(f"  Processed: {diverse_prof['num_images']} images")
    if diverse_prof["num_images"] > 0:
        for k in PROFILE_KEYS:
            print(f"    {k:15s}: {diverse_prof['mean'][k]:.4f} +/- {diverse_prof['std'][k]:.4f}")

    # --- Save JSON ---
    CONFIGS_DIR.mkdir(exist_ok=True)
    output = {
        "training_jpeg": training_prof,
        "diverse_clinical": diverse_prof,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": {
            "max_per_domain": args.max_per_domain,
            "seed": args.seed,
        },
    }
    with open(OUTPUT_JSON, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Saved: {OUTPUT_JSON}")

    # --- Generate visualization ---
    print("\nGenerating comparison figure...")
    if training_prof["num_images"] > 0 and diverse_prof["num_images"] > 0:
        generate_comparison_figure(training_prof, diverse_prof)
    else:
        print("  Skipped: need both domains to have images")

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()

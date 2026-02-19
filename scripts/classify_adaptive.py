#!/usr/bin/env python3
"""
AutoScanAI Adaptive Brain MRI Classifier
==========================================

Automatically detects image domain (training-like vs clinical/DICOM) and
applies percentile-based intensity normalization from the matching
reference profile in configs/domain_profiles.json.

Flow:
  1. Load image (JPEG or DICOM)
  2. Compute intensity profile (p2…p98, gradient_p95)
  3. Select closest domain profile via L1 distance
  4. Apply piecewise-linear intensity matching
  5. Standard resize / tensor / normalize → model → prediction

Author: AutoScanAI Team
"""

import json
import logging
import sys
from pathlib import Path
import argparse

import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model_factory import load_model
from domain_normalization import compute_intensity_profile, match_to_reference
from brain_mask import get_brain_mask

# ── constants ────────────────────────────────────────────────────────
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
DOMAIN_PROFILES_PATH = ROOT / "configs" / "domain_profiles.json"

# Project-standard normalization (from transforms_config.py)
NORMALIZE_MEAN = [0.485]
NORMALIZE_STD = [0.229]

# Keys used for domain distance calculation (intensity percentiles only;
# gradient_p95 is on a different scale so we exclude it from the L1 metric)
_DISTANCE_KEYS = ("p2", "p10", "p50", "p90", "p98")

log = logging.getLogger("classify_adaptive")


# ── domain profiles ─────────────────────────────────────────────────


def load_domain_profiles(path: Path = DOMAIN_PROFILES_PATH) -> dict:
    """Load the domain profiles JSON.

    Returns dict mapping domain name → {"mean": {...}, "std": {...}, ...}.
    """
    if not path.exists():
        log.warning("Domain profiles not found at %s — run "
                    "scripts/build_domain_profiles.py first", path)
        return {}
    with open(path) as f:
        data = json.load(f)
    profiles = {}
    for key in ("training_jpeg", "diverse_clinical"):
        if key in data and data[key].get("num_images", 0) > 0:
            profiles[key] = data[key]
    log.info("Loaded %d domain profiles from %s", len(profiles), path)
    return profiles


def detect_domain(img_array: np.ndarray, profiles: dict) -> tuple:
    """Detect which domain an image belongs to.

    Computes the image's intensity profile, then picks the domain whose
    mean profile has the smallest L1 distance over the five percentile keys.

    Returns (domain_name, image_profile, distance).
    """
    img_profile = compute_intensity_profile(img_array)

    if not profiles:
        log.warning("No domain profiles available — defaulting to 'training_jpeg'")
        return "training_jpeg", img_profile, float("inf")

    best_domain = None
    best_dist = float("inf")
    for domain_name, domain_data in profiles.items():
        ref_mean = domain_data["mean"]
        dist = sum(
            abs(img_profile[k] - ref_mean[k]) for k in _DISTANCE_KEYS
        )
        log.debug("  L1(%s) = %.4f", domain_name, dist)
        if dist < best_dist:
            best_dist = dist
            best_domain = domain_name

    log.info("Domain detected: %s  (L1=%.4f)", best_domain, best_dist)
    return best_domain, img_profile, best_dist


# ── image loading ────────────────────────────────────────────────────


def load_image(filepath):
    """Load image from file (DICOM or standard format)."""
    filepath = Path(filepath)

    # Check if DICOM
    is_dicom = False
    try:
        with open(filepath, "rb") as f:
            f.seek(128)
            if f.read(4) == b"DICM":
                is_dicom = True
    except Exception:
        pass

    if is_dicom:
        try:
            from dicom_loader import DICOMLoader
            loader = DICOMLoader(verbose=False)
            image, _ = loader.load_file(filepath)
            img_uint8 = (image * 255).astype(np.uint8)
            if img_uint8.ndim == 3:
                img_uint8 = img_uint8[:, :, 0]
            return img_uint8, "dicom"
        except Exception:
            import pydicom
            ds = pydicom.dcmread(str(filepath))
            pixel_array = ds.pixel_array.astype(np.float32)
            pixel_array = (
                (pixel_array - pixel_array.min())
                / (pixel_array.max() - pixel_array.min() + 1e-8)
            )
            return (pixel_array * 255).astype(np.uint8), "dicom"
    else:
        img = np.array(Image.open(filepath).convert("L"))
        return img, "standard"


# ── preprocessing ────────────────────────────────────────────────────


def preprocess_adaptive(img_array: np.ndarray, profiles: dict):
    """Preprocess an image using domain-aware percentile normalization.

    1. Extract brain mask and zero out background pixels
    2. Detect domain (training-like vs clinical/DICOM)
    3. Apply piecewise-linear intensity matching to the detected profile
    4. Resize → tensor → normalize

    Returns (tensor, domain_name, image_profile, distance, brain_mask).
    """
    # Step 1: Brain mask — zero out non-brain pixels BEFORE normalization
    brain_mask = get_brain_mask(img_array, method="auto")
    img_masked = img_array.copy()
    img_masked[~brain_mask] = 0
    brain_coverage = brain_mask.sum() / brain_mask.size
    log.info("Brain mask applied: coverage=%.1f%%, zeroed %d background pixels",
             100 * brain_coverage,
             (~brain_mask).sum())

    # Step 2: Domain detection (on masked image)
    domain_name, img_profile, dist = detect_domain(img_masked, profiles)

    # Step 3: Percentile-based normalization (on masked image)
    if domain_name in profiles:
        ref_mean = profiles[domain_name]["mean"]
        img_matched = match_to_reference(img_masked, ref_mean)
        log.info("Applied percentile normalization using '%s' profile", domain_name)
    else:
        img_matched = img_masked
        log.warning("No profile for '%s' — skipping intensity matching", domain_name)

    # Step 4: Convert to PIL → standard transforms
    img_rgb = np.stack([img_matched] * 3, axis=-1)
    pil_img = Image.fromarray(img_rgb)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZE_MEAN, std=NORMALIZE_STD),
    ])

    tensor = transform(pil_img).unsqueeze(0)
    return tensor, domain_name, img_profile, dist, brain_mask


# ── classification ───────────────────────────────────────────────────


def classify(model, img_tensor, temperature, device):
    """Run classification."""
    img_tensor = img_tensor.to(device)

    with torch.no_grad():
        logits = model(img_tensor)
        probs = F.softmax(logits / temperature, dim=1)[0].cpu().numpy()

    pred_idx = probs.argmax()

    return {
        "prediction": CLASS_NAMES[pred_idx],
        "confidence": float(probs[pred_idx]),
        "probabilities": {CLASS_NAMES[i]: float(probs[i]) for i in range(4)},
    }


# ── debug visualization ──────────────────────────────────────────────


def save_debug_visualization(
    img_original: np.ndarray,
    brain_mask: np.ndarray,
    img_type: str,
    domain_name: str,
    result: dict,
    output_path: Path,
):
    """Save a debug panel comparing masked vs unmasked input.

    Creates a 2×2 figure:
      [Original image]    [Brain mask]
      [Masked input]      [Mask overlay + prediction]
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    fig.suptitle(
        f"Brain Mask Debug — {result['prediction'].upper()} "
        f"({result['confidence']:.1%})",
        fontsize=14, fontweight="bold",
    )

    # Normalize for display
    disp = img_original.astype(np.float32)
    if disp.max() > 1:
        disp = disp / 255.0

    # Panel 1: Original image
    ax = axes[0, 0]
    ax.imshow(disp, cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"Original ({img_type})\nmean={disp.mean():.3f}")
    ax.axis("off")

    # Panel 2: Brain mask
    ax = axes[0, 1]
    ax.imshow(brain_mask.astype(np.float32), cmap="gray", vmin=0, vmax=1)
    coverage = brain_mask.sum() / brain_mask.size
    ax.set_title(f"Brain Mask\ncoverage={coverage:.1%}")
    ax.axis("off")

    # Panel 3: Masked input (background zeroed)
    masked = disp.copy()
    masked[~brain_mask] = 0.0
    ax = axes[1, 0]
    ax.imshow(masked, cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"Masked Input (bg=0)\nmean(brain)={disp[brain_mask].mean():.3f}")
    ax.axis("off")

    # Panel 4: Overlay + prediction info
    ax = axes[1, 1]
    ax.imshow(disp, cmap="gray", vmin=0, vmax=1, alpha=0.7)
    # Red overlay where mask is False (removed)
    removed = np.zeros((*disp.shape, 4), dtype=np.float32)
    removed[~brain_mask] = [1.0, 0.0, 0.0, 0.3]
    ax.imshow(removed)
    ax.contour(brain_mask, levels=[0.5], colors=["cyan"], linewidths=1.5)
    ax.set_title(f"Removed pixels (red)\nDomain: {domain_name}")
    ax.axis("off")

    # Add probability text
    probs_text = "\n".join(
        f"  {cls}: {prob:.1%}" + (" ◄" if cls == result["prediction"] else "")
        for cls, prob in sorted(
            result["probabilities"].items(), key=lambda x: -x[1]
        )
    )
    fig.text(
        0.02, 0.02, probs_text,
        fontsize=9, fontfamily="monospace",
        verticalalignment="bottom",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.7),
    )

    plt.tight_layout(rect=[0, 0.06, 1, 0.95])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("Debug visualization saved to %s", output_path)


# ── main ─────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Adaptive Brain MRI Classifier")
    parser.add_argument("image", type=str, help="Path to image")
    parser.add_argument("--model", type=str,
                        default="models/autoscanai_resnet18_finetuned.pth",
                        help="Model checkpoint")
    parser.add_argument("--threshold", type=float, default=0.6,
                        help="Confidence threshold")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--verbose", action="store_true",
                        help="Show debug-level logging")
    parser.add_argument("--debug-dir", type=str, default=None,
                        help="Save masked-vs-unmasked debug visualization to this directory")
    args = parser.parse_args()

    # ── logging setup ────────────────────────────────────────────────
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        format="  [%(name)s] %(levelname)s: %(message)s",
        level=level,
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Load model
    model_path = ROOT / args.model
    model, temperature, _ = load_model(str(model_path), num_classes=4, device=str(device))
    model.eval()
    temperature = temperature if temperature else 1.0

    # Load domain profiles
    profiles = load_domain_profiles()

    # Load image
    img_array, img_type = load_image(args.image)
    log.info("Loaded image: %s  (type=%s, shape=%s, mean=%.1f)",
             args.image, img_type, img_array.shape, img_array.mean())

    # Preprocess with domain-aware normalization (includes brain masking)
    img_tensor, domain_name, img_profile, dist, brain_mask = preprocess_adaptive(
        img_array, profiles
    )

    # Classify
    result = classify(model, img_tensor, temperature, device)

    # ── debug visualization ───────────────────────────────────────────
    if args.debug_dir:
        image_stem = Path(args.image).stem
        debug_path = Path(args.debug_dir) / f"{image_stem}_mask_debug.png"
        save_debug_visualization(
            img_original=img_array,
            brain_mask=brain_mask,
            img_type=img_type,
            domain_name=domain_name,
            result=result,
            output_path=debug_path,
        )

    # ── results ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("ADAPTIVE CLASSIFICATION RESULT")
    print("=" * 60)

    print(f"\n  Image type       : {img_type}")
    print(f"  Detected domain  : {domain_name}")
    print(f"  Profile distance : {dist:.4f}")
    print(f"  Brain mask       : {brain_mask.sum()/brain_mask.size:.1%} coverage")
    print(f"  Normalization    : percentile-matched to '{domain_name}'")

    # Show profile details
    print(f"\n  Image profile:")
    for k in ("p2", "p10", "p50", "p90", "p98", "gradient_p95"):
        ref_val = ""
        if domain_name in profiles:
            ref_val = f"  (ref: {profiles[domain_name]['mean'][k]:.4f})"
        print(f"    {k:15s}: {img_profile[k]:.4f}{ref_val}")

    pred = result["prediction"]
    conf = result["confidence"]
    is_uncertain = conf < args.threshold

    print(f"\n  Prediction  : {pred.upper()}")
    print(f"  Confidence  : {conf:.1%}")

    if is_uncertain:
        print(f"\n  WARNING: UNCERTAIN (below {args.threshold:.0%} threshold)")
    else:
        print(f"\n  CONFIDENT")

    print("\n  Probabilities:")
    for cls, prob in sorted(result["probabilities"].items(), key=lambda x: -x[1]):
        bar = "█" * int(prob * 25)
        marker = " ◄" if cls == pred else ""
        print(f"    {cls:12}: {prob:5.1%} {bar}{marker}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

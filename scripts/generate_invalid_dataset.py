#!/usr/bin/env python3
"""
Generate Invalid / Non-Diagnostic Dataset
==========================================

Creates synthetic "invalid" images for training a 5th rejection class:
  1. Skull-only  — real MRI with brain masked out (inverted brain mask)
  2. Corner crops — 112x112 corner of real MRI resized to 224x224
  3. Random noise — uniform and Gaussian noise
  4. Blank images — near-zero intensity

Output:
  data/Training/invalid/  (1400 images)
  data/Testing/invalid/   (350 images)

Usage:
    python scripts/generate_invalid_dataset.py

Author: AutoScanAI Team
"""

import sys
import random
import warnings
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from brain_mask import extract_brain_mask

# ── Configuration ──
SEED = 42
IMG_SIZE = 224
CLASS_NAMES_4 = ["glioma", "meningioma", "notumor", "pituitary"]

TRAIN_COUNTS = {"skull": 560, "corner": 420, "noise": 280, "blank": 140}
TEST_COUNTS = {"skull": 140, "corner": 105, "noise": 70, "blank": 35}


# =============================================================================
# Generation functions
# =============================================================================

def collect_source_images(data_dir: Path) -> list:
    """Collect all source image paths from the 4 real class directories."""
    paths = []
    for cn in CLASS_NAMES_4:
        cd = data_dir / cn
        if cd.exists():
            paths.extend(sorted(cd.glob("*.jpg")))
    return paths


def load_grayscale(path: Path) -> np.ndarray:
    """Load image as grayscale 224x224."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to load: {path}")
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE))


def generate_skull_only(
    src_paths: list, count: int, output_dir: Path, rng: random.Random,
):
    """Generate skull-only images by inverting brain masks on real MRIs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sampled = rng.sample(src_paths, min(count, len(src_paths)))
    # If we need more than available, allow repeats
    while len(sampled) < count:
        sampled.extend(rng.sample(src_paths, min(count - len(sampled), len(src_paths))))

    generated = 0
    for i, src in enumerate(sampled[:count]):
        try:
            img = load_grayscale(src)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mask = extract_brain_mask(img, method="otsu")
            # Invert: keep skull/background, zero out brain
            skull_only = img.copy()
            skull_only[mask] = 0
            # Skip if result is nearly all black (bad mask)
            if skull_only.sum() < 100:
                continue
            out_path = output_dir / f"skull_{generated:04d}.jpg"
            cv2.imwrite(str(out_path), skull_only)
            generated += 1
        except Exception:
            continue

    print(f"  skull-only: {generated}/{count}")
    return generated


def generate_corner_crops(
    src_paths: list, count: int, output_dir: Path, rng: random.Random,
):
    """Generate corner crops of real MRIs, resized to 224x224."""
    output_dir.mkdir(parents=True, exist_ok=True)
    crop_size = 112
    corners = ["tl", "tr", "bl", "br"]

    sampled = rng.sample(src_paths, min(count, len(src_paths)))
    while len(sampled) < count:
        sampled.extend(rng.sample(src_paths, min(count - len(sampled), len(src_paths))))

    generated = 0
    for i, src in enumerate(sampled[:count]):
        try:
            img = load_grayscale(src)
            corner = rng.choice(corners)
            if corner == "tl":
                crop = img[:crop_size, :crop_size]
            elif corner == "tr":
                crop = img[:crop_size, IMG_SIZE - crop_size:]
            elif corner == "bl":
                crop = img[IMG_SIZE - crop_size:, :crop_size]
            else:
                crop = img[IMG_SIZE - crop_size:, IMG_SIZE - crop_size:]
            # Resize back to 224x224
            resized = cv2.resize(crop, (IMG_SIZE, IMG_SIZE))
            out_path = output_dir / f"corner_{generated:04d}.jpg"
            cv2.imwrite(str(out_path), resized)
            generated += 1
        except Exception:
            continue

    print(f"  corner:     {generated}/{count}")
    return generated


def generate_random_noise(count: int, output_dir: Path, rng: random.Random):
    """Generate random noise images."""
    output_dir.mkdir(parents=True, exist_ok=True)
    np_rng = np.random.RandomState(rng.randint(0, 2**31))

    for i in range(count):
        r = np_rng.random()
        if r < 0.5:
            # Uniform random
            img = np_rng.randint(0, 256, (IMG_SIZE, IMG_SIZE), dtype=np.uint8)
        elif r < 0.8:
            # Gaussian noise
            noise = np_rng.normal(128, 50, (IMG_SIZE, IMG_SIZE))
            img = np.clip(noise, 0, 255).astype(np.uint8)
        else:
            # Structured noise (low-frequency)
            small = np_rng.randint(0, 256, (32, 32), dtype=np.uint8)
            img = cv2.resize(small, (IMG_SIZE, IMG_SIZE),
                             interpolation=cv2.INTER_LINEAR)

        out_path = output_dir / f"noise_{i:04d}.jpg"
        cv2.imwrite(str(out_path), img)

    print(f"  noise:      {count}/{count}")
    return count


def generate_blank_images(count: int, output_dir: Path, rng: random.Random):
    """Generate blank / near-zero intensity images."""
    output_dir.mkdir(parents=True, exist_ok=True)
    np_rng = np.random.RandomState(rng.randint(0, 2**31))

    for i in range(count):
        r = np_rng.random()
        if r < 0.5:
            # Pure black
            img = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
        elif r < 0.8:
            # Very low intensity uniform
            val = np_rng.randint(0, 10)
            img = np.full((IMG_SIZE, IMG_SIZE), val, dtype=np.uint8)
        else:
            # Constant + tiny noise
            base = np_rng.randint(0, 8)
            noise = np_rng.randint(0, 3, (IMG_SIZE, IMG_SIZE), dtype=np.uint8)
            img = np.clip(base + noise, 0, 255).astype(np.uint8)

        out_path = output_dir / f"blank_{i:04d}.jpg"
        cv2.imwrite(str(out_path), img)

    print(f"  blank:      {count}/{count}")
    return count


# =============================================================================
# Main
# =============================================================================

def generate_split(data_dir: Path, counts: dict, split_name: str, rng: random.Random):
    """Generate all invalid types for one split (Training or Testing)."""
    output_dir = data_dir / "invalid"
    print(f"\n{split_name} → {output_dir}")

    src_paths = collect_source_images(data_dir)
    print(f"  Source images: {len(src_paths)}")

    total = 0
    total += generate_skull_only(src_paths, counts["skull"], output_dir, rng)
    total += generate_corner_crops(src_paths, counts["corner"], output_dir, rng)
    total += generate_random_noise(counts["noise"], output_dir, rng)
    total += generate_blank_images(counts["blank"], output_dir, rng)
    print(f"  Total: {total}")
    return total


def main():
    print("=" * 60)
    print("GENERATE INVALID / NON-DIAGNOSTIC DATASET")
    print("=" * 60)

    train_dir = ROOT / "data" / "Training"
    test_dir = ROOT / "data" / "Testing"

    assert train_dir.exists(), f"Training dir not found: {train_dir}"
    assert test_dir.exists(), f"Testing dir not found: {test_dir}"

    rng = random.Random(SEED)

    train_total = generate_split(train_dir, TRAIN_COUNTS, "Training", rng)
    test_total = generate_split(test_dir, TEST_COUNTS, "Testing", rng)

    print(f"\n{'=' * 60}")
    print(f"DONE: {train_total} training + {test_total} testing invalid images")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()

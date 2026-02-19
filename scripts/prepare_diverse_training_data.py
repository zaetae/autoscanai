#!/usr/bin/env python3
"""
Prepare Diverse Training Data for Domain-Robust Model

Creates training data with:
1. More normal brain samples with diverse augmentations
2. Intensity-normalized versions of all samples
3. Domain-mixed training set

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import shutil
import random
import numpy as np
from PIL import Image
import cv2

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

DICOM_DIR = ROOT / 'sample_data' / 'dicom_samples'
TRAIN_DIR = ROOT / 'data' / 'Training'
OUTPUT_DIR = ROOT / 'data' / 'diverse_training'

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


def apply_diverse_augmentations(img_array, num_augments=5):
    """
    Apply diverse augmentations to create multiple versions of an image.

    This increases data diversity and helps the model learn
    intensity-invariant features.
    """
    augmented = [img_array]  # Original

    for i in range(num_augments):
        img = img_array.copy().astype(np.float32)

        # Random augmentation combination
        augments = random.sample([
            'histeq', 'clahe', 'brightness', 'contrast',
            'gamma', 'blur', 'noise', 'invert_partial'
        ], k=random.randint(1, 3))

        for aug in augments:
            if aug == 'histeq':
                img = cv2.equalizeHist(img.astype(np.uint8)).astype(np.float32)

            elif aug == 'clahe':
                clahe = cv2.createCLAHE(clipLimit=random.uniform(1.0, 4.0),
                                         tileGridSize=(8, 8))
                img = clahe.apply(img.astype(np.uint8)).astype(np.float32)

            elif aug == 'brightness':
                shift = random.uniform(-60, 60)
                img = np.clip(img + shift, 0, 255)

            elif aug == 'contrast':
                factor = random.uniform(0.5, 1.5)
                mean = img.mean()
                img = np.clip((img - mean) * factor + mean, 0, 255)

            elif aug == 'gamma':
                gamma = random.uniform(0.5, 2.0)
                img = np.clip(255 * (img / 255) ** gamma, 0, 255)

            elif aug == 'blur':
                ksize = random.choice([3, 5])
                img = cv2.GaussianBlur(img.astype(np.uint8), (ksize, ksize), 0).astype(np.float32)

            elif aug == 'noise':
                noise = np.random.normal(0, random.uniform(5, 20), img.shape)
                img = np.clip(img + noise, 0, 255)

            elif aug == 'invert_partial':
                if random.random() < 0.5:
                    # Full inversion
                    img = 255 - img
                else:
                    # Partial inversion around mean
                    mean = img.mean()
                    mask = img > mean
                    img[mask] = 255 - img[mask]

        augmented.append(img.astype(np.uint8))

    return augmented


def extract_dicom_brain_samples():
    """Extract brain samples from DICOM with diverse augmentations."""
    print("\nExtracting DICOM brain samples with augmentation...")

    try:
        import pydicom
        from dicom_loader import DICOMLoader
    except ImportError as e:
        print(f"  Import error: {e}")
        return []

    loader = DICOMLoader(verbose=False)

    def is_dicom(f):
        try:
            with open(f, 'rb') as fp:
                fp.seek(128)
                return fp.read(4) == b'DICM'
        except:
            return False

    def is_brain_scan(ds):
        body = str(getattr(ds, 'BodyPartExamined', '')).upper()
        study = str(getattr(ds, 'StudyDescription', '')).upper()
        series = str(getattr(ds, 'SeriesDescription', '')).upper()
        return any(['BRAIN' in body, 'HEAD' in body, 'BRAIN' in study, 'BRAIN' in series])

    samples = []
    seen_series = set()

    for f in DICOM_DIR.rglob('*'):
        if not f.is_file() or not is_dicom(f):
            continue

        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True)

            if getattr(ds, 'Modality', '') != 'MR':
                continue

            if not is_brain_scan(ds):
                continue

            # Avoid duplicates from same series
            series_uid = getattr(ds, 'SeriesInstanceUID', f.parent.name)
            if series_uid in seen_series:
                continue
            seen_series.add(series_uid)

            # Load image
            image, _ = loader.load_file(f)
            img_uint8 = (image * 255).astype(np.uint8)

            if img_uint8.ndim == 3:
                img_uint8 = img_uint8[:, :, 0]

            # Create multiple augmented versions
            augmented = apply_diverse_augmentations(img_uint8, num_augments=8)

            for i, aug_img in enumerate(augmented):
                samples.append(aug_img)

        except Exception as e:
            continue

    print(f"  Created {len(samples)} augmented samples from DICOM")
    return samples


def augment_existing_training_data():
    """Create intensity-normalized versions of existing training data."""
    print("\nCreating intensity-normalized training data...")

    augmented_data = {cls: [] for cls in CLASS_NAMES}

    for cls in CLASS_NAMES:
        cls_dir = TRAIN_DIR / cls
        if not cls_dir.exists():
            continue

        images = list(cls_dir.glob('*.jpg'))[:200]  # Limit for speed

        for img_path in images:
            try:
                img = np.array(Image.open(img_path).convert('L'))

                # Original
                augmented_data[cls].append(('orig', img))

                # Histogram equalized version
                img_eq = cv2.equalizeHist(img)
                augmented_data[cls].append(('histeq', img_eq))

                # CLAHE version
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                img_clahe = clahe.apply(img)
                augmented_data[cls].append(('clahe', img_clahe))

                # Inverted (if tumor class, this simulates different contrast)
                if cls != 'notumor':
                    img_inv = 255 - img
                    augmented_data[cls].append(('inv', img_inv))

            except Exception as e:
                continue

        print(f"  {cls}: {len(augmented_data[cls])} samples")

    return augmented_data


def create_diverse_dataset():
    """Create the final diverse training dataset."""
    print("\n" + "#" * 60)
    print("# Creating Diverse Training Dataset")
    print("#" * 60)

    # Clean output directory
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    for split in ['train', 'val']:
        for cls in CLASS_NAMES:
            (OUTPUT_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    # Step 1: Get DICOM brain samples (for notumor class)
    dicom_samples = extract_dicom_brain_samples()

    # Step 2: Get augmented training data
    augmented_data = augment_existing_training_data()

    # Step 3: Add DICOM samples to notumor class
    print(f"\nAdding {len(dicom_samples)} DICOM samples to notumor class")
    for i, img in enumerate(dicom_samples):
        augmented_data['notumor'].append(('dicom', img))

    # Step 4: Balance classes
    print("\nBalancing classes...")
    max_samples = max(len(augmented_data[cls]) for cls in CLASS_NAMES)

    for cls in CLASS_NAMES:
        current = len(augmented_data[cls])
        if current < max_samples:
            # Oversample with augmentation
            needed = max_samples - current
            original_samples = augmented_data[cls].copy()

            for i in range(needed):
                src_type, src_img = random.choice(original_samples)
                # Apply random augmentation
                aug_imgs = apply_diverse_augmentations(src_img, num_augments=1)
                augmented_data[cls].append(('oversample', aug_imgs[-1]))

        print(f"  {cls}: {len(augmented_data[cls])} samples (was {current})")

    # Step 5: Split into train/val and save
    print("\nSaving dataset...")
    stats = {'train': {cls: 0 for cls in CLASS_NAMES}, 'val': {cls: 0 for cls in CLASS_NAMES}}

    for cls in CLASS_NAMES:
        samples = augmented_data[cls]
        random.shuffle(samples)

        split_idx = int(len(samples) * 0.85)
        train_samples = samples[:split_idx]
        val_samples = samples[split_idx:]

        for i, (aug_type, img) in enumerate(train_samples):
            if img.ndim == 3:
                img = img[:, :, 0]
            img_pil = Image.fromarray(img)
            img_pil.save(OUTPUT_DIR / 'train' / cls / f'{cls}_{aug_type}_{i:04d}.png')
            stats['train'][cls] += 1

        for i, (aug_type, img) in enumerate(val_samples):
            if img.ndim == 3:
                img = img[:, :, 0]
            img_pil = Image.fromarray(img)
            img_pil.save(OUTPUT_DIR / 'val' / cls / f'{cls}_{aug_type}_{i:04d}.png')
            stats['val'][cls] += 1

    # Print summary
    print("\n" + "=" * 60)
    print("Dataset Summary")
    print("=" * 60)

    total_train = sum(stats['train'].values())
    total_val = sum(stats['val'].values())

    print(f"\nTrain: {total_train} samples")
    for cls in CLASS_NAMES:
        print(f"  {cls}: {stats['train'][cls]}")

    print(f"\nVal: {total_val} samples")
    for cls in CLASS_NAMES:
        print(f"  {cls}: {stats['val'][cls]}")

    print(f"\nOutput directory: {OUTPUT_DIR}")

    return stats


if __name__ == '__main__':
    random.seed(42)
    np.random.seed(42)
    create_diverse_dataset()

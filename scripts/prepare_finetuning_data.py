#!/usr/bin/env python3
"""
Prepare Fine-Tuning Data for AutoScanAI

This script:
1. Organizes existing training data
2. Adds normal brain samples from DICOM collection
3. Creates train/val splits
4. Generates data statistics

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import shutil
import random
import numpy as np
from PIL import Image
import json

# Add src to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

# Directories
DICOM_DIR = ROOT / 'sample_data' / 'dicom_samples'
ORIGINAL_DATA_DIR = ROOT / 'data'
OUTPUT_DIR = ROOT / 'data' / 'finetune_dataset'

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


def prepare_normal_brain_samples():
    """Extract normal brain samples from DICOM collection."""
    print("\n" + "="*60)
    print("Step 1: Preparing Normal Brain Samples from DICOM")
    print("="*60)

    try:
        import pydicom
        import cv2
        from dicom_loader import DICOMLoader
    except ImportError as e:
        print(f"Import error: {e}")
        return []

    loader = DICOMLoader(verbose=False)
    normal_samples = []

    def is_dicom(f):
        try:
            with open(f, 'rb') as fp:
                fp.seek(128)
                return fp.read(4) == b'DICM'
        except:
            return False

    # Find all MR DICOM files
    mr_files = []
    for f in DICOM_DIR.rglob('*'):
        if f.is_file() and is_dicom(f):
            try:
                ds = pydicom.dcmread(str(f), stop_before_pixels=True)
                if getattr(ds, 'Modality', '') == 'MR':
                    # Check if it's a brain scan (by description or body part)
                    desc = str(getattr(ds, 'SeriesDescription', '')).lower()
                    body = str(getattr(ds, 'BodyPartExamined', '')).lower()
                    if 'brain' in desc or 'head' in desc or 'brain' in body or 'head' in body or not body:
                        mr_files.append(f)
            except:
                pass

    print(f"  Found {len(mr_files)} potential brain MR files")

    # Convert to normalized images
    output_normal_dir = OUTPUT_DIR / 'train' / 'notumor'
    output_normal_dir.mkdir(parents=True, exist_ok=True)

    for i, dcm_path in enumerate(mr_files[:100]):  # Limit to 100 samples
        try:
            image, metadata = loader.load_file(dcm_path)

            # Convert to 224x224
            img_resized = cv2.resize(image, (224, 224))

            # Normalize with histogram equalization
            img_uint8 = (img_resized * 255).astype(np.uint8)
            img_eq = cv2.equalizeHist(img_uint8)

            # Save
            output_path = output_normal_dir / f'normal_dicom_{i:04d}.png'
            cv2.imwrite(str(output_path), img_eq)
            normal_samples.append(output_path)

        except Exception as e:
            pass

    print(f"  Saved {len(normal_samples)} normal brain samples")
    return normal_samples


def copy_existing_tumor_data():
    """Copy existing tumor data to finetune dataset."""
    print("\n" + "="*60)
    print("Step 2: Copying Existing Tumor Data")
    print("="*60)

    # Look for existing dataset
    possible_dirs = [
        ROOT / 'data' / 'brain_tumor_mri',
        ROOT / 'data' / 'Training',
        ROOT / 'data' / 'tumor_dataset',
        Path('/data/users/zaineb/brain_tumor_mri_dataset'),
    ]

    source_dir = None
    for d in possible_dirs:
        if d.exists():
            source_dir = d
            break

    if not source_dir:
        print("  No existing tumor dataset found. Checking for any image data...")
        # Create synthetic examples or use placeholders
        return create_placeholder_data()

    print(f"  Found dataset at: {source_dir}")

    stats = {cls: 0 for cls in CLASS_NAMES}

    for class_name in CLASS_NAMES:
        src_class_dir = source_dir / class_name
        if not src_class_dir.exists():
            src_class_dir = source_dir / class_name.capitalize()

        if src_class_dir.exists():
            dst_class_dir = OUTPUT_DIR / 'train' / class_name
            dst_class_dir.mkdir(parents=True, exist_ok=True)

            for img_path in list(src_class_dir.glob('*.jpg'))[:500] + list(src_class_dir.glob('*.png'))[:500]:
                dst_path = dst_class_dir / img_path.name
                if not dst_path.exists():
                    shutil.copy2(img_path, dst_path)
                    stats[class_name] += 1

    print("  Copied samples per class:")
    for cls, count in stats.items():
        print(f"    {cls}: {count}")

    return stats


def create_placeholder_data():
    """Create placeholder data structure when no dataset exists."""
    print("  Creating placeholder data structure...")

    for class_name in CLASS_NAMES:
        class_dir = OUTPUT_DIR / 'train' / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        # Create a README explaining what's needed
        readme = class_dir / 'README.txt'
        readme.write_text(f"""
Place {class_name} brain MRI images here.

Expected format:
- PNG or JPG images
- 224x224 pixels (will be resized if different)
- Grayscale or RGB

Recommended sources:
- Kaggle Brain Tumor MRI Dataset
- Figshare Brain Tumor Dataset
- TCIA (The Cancer Imaging Archive)
""")

    return {cls: 0 for cls in CLASS_NAMES}


def create_validation_split(val_ratio=0.15):
    """Create validation split from training data."""
    print("\n" + "="*60)
    print("Step 3: Creating Validation Split")
    print("="*60)

    train_dir = OUTPUT_DIR / 'train'
    val_dir = OUTPUT_DIR / 'val'

    stats = {'train': {}, 'val': {}}

    for class_name in CLASS_NAMES:
        train_class_dir = train_dir / class_name
        val_class_dir = val_dir / class_name
        val_class_dir.mkdir(parents=True, exist_ok=True)

        if train_class_dir.exists():
            images = list(train_class_dir.glob('*.png')) + list(train_class_dir.glob('*.jpg'))
            random.shuffle(images)

            n_val = int(len(images) * val_ratio)
            val_images = images[:n_val]

            for img_path in val_images:
                shutil.move(str(img_path), str(val_class_dir / img_path.name))

            stats['train'][class_name] = len(images) - n_val
            stats['val'][class_name] = n_val

    print("  Train/Val split:")
    for cls in CLASS_NAMES:
        train_n = stats['train'].get(cls, 0)
        val_n = stats['val'].get(cls, 0)
        print(f"    {cls}: {train_n} train, {val_n} val")

    return stats


def generate_dataset_stats():
    """Generate and save dataset statistics."""
    print("\n" + "="*60)
    print("Step 4: Generating Dataset Statistics")
    print("="*60)

    stats = {
        'classes': CLASS_NAMES,
        'train': {},
        'val': {},
        'total': {'train': 0, 'val': 0}
    }

    for split in ['train', 'val']:
        split_dir = OUTPUT_DIR / split
        if split_dir.exists():
            for class_name in CLASS_NAMES:
                class_dir = split_dir / class_name
                if class_dir.exists():
                    count = len(list(class_dir.glob('*.png'))) + len(list(class_dir.glob('*.jpg')))
                    stats[split][class_name] = count
                    stats['total'][split] += count

    # Save stats
    stats_path = OUTPUT_DIR / 'dataset_stats.json'
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)

    print(f"  Dataset statistics saved to: {stats_path}")
    print(f"\n  Total samples:")
    print(f"    Train: {stats['total']['train']}")
    print(f"    Val: {stats['total']['val']}")

    return stats


def main():
    """Main function to prepare fine-tuning data."""
    print("\n" + "#"*60)
    print("# AutoScanAI Fine-Tuning Data Preparation")
    print("#"*60)

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: Prepare normal brain samples from DICOM
    normal_samples = prepare_normal_brain_samples()

    # Step 2: Copy existing tumor data
    tumor_stats = copy_existing_tumor_data()

    # Step 3: Create validation split
    split_stats = create_validation_split()

    # Step 4: Generate statistics
    final_stats = generate_dataset_stats()

    print("\n" + "#"*60)
    print("# Data Preparation Complete")
    print("#"*60)
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"\nNext step: Run fine-tuning with:")
    print(f"  python scripts/finetune_model.py --data-dir {OUTPUT_DIR}")

    return 0


if __name__ == '__main__':
    random.seed(42)
    sys.exit(main())

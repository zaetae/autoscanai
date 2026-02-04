#!/usr/bin/env python3
"""
Dataset Availability Checker
=============================

Checks which datasets are available for fine-tuning.

Author: AutoScanAI Team
Date: December 27, 2024
"""

from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

def count_images(directory):
    """Count images in directory recursively."""
    if not directory.exists():
        return 0
    
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    count = 0
    
    for ext in extensions:
        count += len(list(directory.rglob(f'*{ext}')))
        count += len(list(directory.rglob(f'*{ext.upper()}')))
    
    return count


def check_dataset_structure(directory):
    """Check if directory has proper class structure."""
    if not directory.exists():
        return False, []
    
    # Check for class subdirectories
    subdirs = [d for d in directory.iterdir() if d.is_dir() and not d.name.startswith('.')]
    
    if not subdirs:
        return False, []
    
    # Count samples per class
    class_counts = {}
    for subdir in subdirs:
        count = count_images(subdir)
        if count > 0:
            class_counts[subdir.name] = count
    
    return len(class_counts) > 0, class_counts


def main():
    print("="*70)
    print("📊 DATASET AVAILABILITY CHECK")
    print("="*70)
    print(f"\nData directory: {DATA_DIR}\n")
    
    datasets_info = {}
    
    # 1. Original Training data
    print("1️⃣  Original Training Dataset")
    train_dir = DATA_DIR / "Training"
    has_data, classes = check_dataset_structure(train_dir)
    if has_data:
        total = sum(classes.values())
        print(f"   ✅ Available: {total:,} samples")
        for cls, count in sorted(classes.items()):
            print(f"      - {cls}: {count:,}")
        datasets_info["original_train"] = {"path": str(train_dir), "samples": total, "classes": classes}
    else:
        print(f"   ❌ Not found or empty")
    print()
    
    # 2. Original Testing data
    print("2️⃣  Original Testing Dataset")
    test_dir = DATA_DIR / "Testing"
    has_data, classes = check_dataset_structure(test_dir)
    if has_data:
        total = sum(classes.values())
        print(f"   ✅ Available: {total:,} samples")
        for cls, count in sorted(classes.items()):
            print(f"      - {cls}: {count:,}")
        datasets_info["original_test"] = {"path": str(test_dir), "samples": total, "classes": classes}
    else:
        print(f"   ❌ Not found or empty")
    print()
    
    # 3. Kaggle RM1000
    print("3️⃣  Kaggle RM1000 Dataset")
    kaggle_rm1000 = DATA_DIR / "kaggle_rm1000"
    has_data, classes = check_dataset_structure(kaggle_rm1000)
    if has_data:
        total = sum(classes.values())
        print(f"   ✅ Available: {total:,} samples")
        for cls, count in sorted(classes.items()):
            print(f"      - {cls}: {count:,}")
        datasets_info["kaggle_rm1000"] = {"path": str(kaggle_rm1000), "samples": total, "classes": classes}
    else:
        print(f"   ❌ Not found or empty")
    print()
    
    # 4. Kaggle Sartaj
    print("4️⃣  Kaggle Sartaj Dataset")
    kaggle_sartaj = DATA_DIR / "kaggle_sartaj"
    has_data, classes = check_dataset_structure(kaggle_sartaj)
    if has_data:
        total = sum(classes.values())
        print(f"   ✅ Available: {total:,} samples")
        for cls, count in sorted(classes.items()):
            print(f"      - {cls}: {count:,}")
        datasets_info["kaggle_sartaj"] = {"path": str(kaggle_sartaj), "samples": total, "classes": classes}
    else:
        print(f"   ❌ Not found or empty")
    print()
    
    # 5. Noisy Dataset
    print("5️⃣  Noisy Dataset (Robustness Training)")
    noisy_dir = DATA_DIR / "Testing_noisy"
    has_data, classes = check_dataset_structure(noisy_dir)
    if has_data:
        total = sum(classes.values())
        print(f"   ✅ Available: {total:,} samples")
        for cls, count in sorted(classes.items()):
            print(f"      - {cls}: {count:,}")
        datasets_info["noisy"] = {"path": str(noisy_dir), "samples": total, "classes": classes}
    else:
        print(f"   ❌ Not found or empty")
    print()
    
    # 6. Abouali Dataset
    print("6️⃣  Abouali Brain Tumor Dataset")
    abouali_train = DATA_DIR / "abouali_brain_tumor" / "BT-MRI Dataset" / "BT-MRI Dataset" / "Training"
    has_data, classes = check_dataset_structure(abouali_train)
    if has_data:
        total = sum(classes.values())
        print(f"   ✅ Available: {total:,} samples")
        for cls, count in sorted(classes.items()):
            print(f"      - {cls}: {count:,}")
        datasets_info["abouali"] = {"path": str(abouali_train), "samples": total, "classes": classes}
    else:
        print(f"   ❌ Not found or empty")
    print()
    
    # Summary
    print("="*70)
    print("📈 SUMMARY")
    print("="*70)
    
    if datasets_info:
        total_samples = sum(info["samples"] for info in datasets_info.values())
        print(f"\n✅ {len(datasets_info)} dataset(s) available")
        print(f"📊 Total samples: {total_samples:,}")
        print(f"\nDatasets ready for fine-tuning:")
        for name, info in datasets_info.items():
            print(f"  • {name}: {info['samples']:,} samples")
        
        print(f"\n🚀 Ready to run fine-tuning!")
        print(f"\nCommand:")
        print(f"  python src/train_unified_ft.py")
    else:
        print(f"\n❌ No datasets found!")
        print(f"\nPlease ensure datasets are in: {DATA_DIR}")
        print(f"\nExpected structure:")
        print(f"  data/")
        print(f"    Training/")
        print(f"      glioma/")
        print(f"      meningioma/")
        print(f"      notumor/")
        print(f"      pituitary/")
        print(f"    Testing/")
        print(f"      ...")
    
    print()


if __name__ == "__main__":
    main()

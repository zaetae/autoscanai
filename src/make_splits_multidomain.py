# src/make_splits_multidomain.py

import json
import random
from pathlib import Path

import torch

ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")

# ---- Data roots ----
MAXWELL_ROOT = ROOT / "data" / "maxwell_brain_tumor" / "multi_class_dataset"

ABOUALI_CLEAN = (
    ROOT
    / "data"
    / "abouali_brain_tumor"
    / "BT-MRI Dataset"
    / "BT-MRI Dataset"
    / "Testing"
)

ABOUALI_BLUR = (
    ROOT
    / "data"
    / "abouali_brain_tumor"
    / "Challenging Datasets"
    / "Challenging Datasets"
    / "Blurred Dataset"
)

ABOUALI_NOISE = (
    ROOT
    / "data"
    / "abouali_brain_tumor"
    / "Challenging Datasets"
    / "Challenging Datasets"
    / "Noisy Dataset"
)

ABOUALI_MOTION = (
    ROOT
    / "data"
    / "abouali_brain_tumor"
    / "Challenging Datasets"
    / "Challenging Datasets"
    / "Patient Motion Artifact Dataset"
)

OUT_PATH = ROOT / "data" / "splits" / "multidomain_resnet50.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Canonical class mapping
CANONICAL_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CANONICAL_CLASSES)}


def scan_root(root: Path, domain_name: str, is_abouali: bool) -> list[dict]:
    """
    Scan a dataset root and return a list of item dicts:
    {
      "path": "relative/path/to/image.png",
      "label": int (0..3),
      "domain": str
    }
    """
    items = []
    if not root.exists():
        print(f"[WARN] Root does not exist: {root}")
        return items

    # Abouali class folder names have capitals and 'No-tumor'
    if is_abouali:
        mapping = {
            "Glioma": "glioma",
            "Meningioma": "meningioma",
            "No-tumor": "notumor",
            "Pituitary": "pituitary",
        }
    else:
        # Maxwell: 'glioma', 'meningioma', 'notumor', 'pituitary'
        mapping = {
            "glioma": "glioma",
            "meningioma": "meningioma",
            "notumor": "notumor",
            "pituitary": "pituitary",
        }

    print(f"\nScanning {domain_name} at: {root}")
    count = 0
    for class_folder, canonical in mapping.items():
        class_dir = root / class_folder
        if not class_dir.exists():
            print(f"  [WARN] Missing class dir: {class_dir}")
            continue

        label_idx = CLASS_TO_IDX[canonical]
        for img_path in class_dir.rglob("*"):
            if not img_path.is_file():
                continue
            if img_path.suffix.lower() not in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
                continue

            rel_path = img_path.relative_to(ROOT).as_posix()
            items.append(
                {
                    "path": rel_path,
                    "label": int(label_idx),
                    "domain": domain_name,
                }
            )
            count += 1

    print(f"  → Found {count} images in domain '{domain_name}'")
    return items


def main():
    all_items: list[dict] = []

    all_items.extend(scan_root(MAXWELL_ROOT, "maxwell", is_abouali=False))
    all_items.extend(scan_root(ABOUALI_CLEAN, "abouali_clean", is_abouali=True))
    all_items.extend(scan_root(ABOUALI_BLUR, "abouali_blur", is_abouali=True))
    all_items.extend(scan_root(ABOUALI_NOISE, "abouali_noise", is_abouali=True))
    all_items.extend(scan_root(ABOUALI_MOTION, "abouali_motion", is_abouali=True))

    n_total = len(all_items)
    print(f"\nTotal multi-domain samples: {n_total}")

    # Simple 80/20 split for train/val
    indices = list(range(n_total))
    g = torch.Generator().manual_seed(42)
    indices = torch.randperm(n_total, generator=g).tolist()

    n_val = int(0.2 * n_total)
    n_train = n_total - n_val

    train_idx = indices[:n_train]
    val_idx = indices[n_train:]

    splits = {
        "train": train_idx,
        "val": val_idx,
    }

    out_obj = {
        "root": str(ROOT),
        "classes": CANONICAL_CLASSES,
        "items": all_items,
        "splits": splits,
    }

    with open(OUT_PATH, "w") as f:
        json.dump(out_obj, f, indent=2)

    print(f"\nSaved multi-domain split to: {OUT_PATH}")
    print(f"  train: {len(train_idx)}")
    print(f"  val  : {len(val_idx)}")


if __name__ == "__main__":
    main()
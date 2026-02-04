# src/make_splits_maxwell.py

from pathlib import Path
import json
import torch
from torchvision.datasets import ImageFolder

# --------- SETTINGS ----------
ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")
DATA_MAXWELL = ROOT / "data" / "maxwell_brain_tumor" / "multi_class_dataset"
SPLIT_OUT = ROOT / "data" / "splits" / "maxwell_splits.json"

TRAIN_FRAC = 0.70
VAL_FRAC   = 0.20   # test = 0.10
SEED = 42

print(f"\nScanning dataset at: {DATA_MAXWELL}")
base_ds = ImageFolder(str(DATA_MAXWELL))
n_total = len(base_ds)
print(f"Found {n_total} images in {DATA_MAXWELL}")

# --------- RANDOM SHUFFLE OF INDICES ----------
g = torch.Generator().manual_seed(SEED)
indices = torch.randperm(n_total, generator=g).tolist()

n_train = int(n_total * TRAIN_FRAC)
n_val   = int(n_total * VAL_FRAC)
n_test  = n_total - n_train - n_val

print("Splitting into:")
print(f"  train: {n_train}")
print(f"  val  : {n_val}")
print(f"  test : {n_test}")

train_idx = indices[:n_train]
val_idx   = indices[n_train:n_train + n_val]
test_idx  = indices[n_train + n_val:]


def idx_to_rel_path(i: int) -> str:
    """
    Convert dataset index -> relative path like 'glioma/xxx.png'
    relative to DATA_MAXWELL.
    """
    path, _ = base_ds.samples[i]  # absolute path to file
    rel = Path(path).relative_to(DATA_MAXWELL)  # make it relative
    return rel.as_posix()  # so json is clean


train_paths = [idx_to_rel_path(i) for i in train_idx]
val_paths   = [idx_to_rel_path(i) for i in val_idx]
test_paths  = [idx_to_rel_path(i) for i in test_idx]

splits = {
    "train": train_paths,
    "val":   val_paths,
    "test":  test_paths,
}

SPLIT_OUT.parent.mkdir(parents=True, exist_ok=True)
with open(SPLIT_OUT, "w") as f:
    json.dump(splits, f, indent=2)

print(f"Saved split to {SPLIT_OUT}")
print(f"  train: {len(train_paths)}")
print(f"  val  : {len(val_paths)}")
print(f"  test : {len(test_paths)}")

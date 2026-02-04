#!/usr/bin/env python3
"""
Evaluate ResNet18 model on Kaggle Sartaj brain tumor dataset.
Produces comprehensive metrics, confusion matrix, and per-class accuracy.
"""

from pathlib import Path
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm

# Device
DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)

# Paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "kaggle_sartaj" / "Testing"
CKPT = ROOT / "models" / "autoscanai_resnet18_best.pth"
OUTPUT_DIR = ROOT / "results" / "external_kaggle_sartaj"

# Constants
IMG_SIZE = 224
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

# Create output directory
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Transforms
test_tfms = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])

# Dataset
print(f"\n[Loading Dataset]")
print(f"  Path: {DATA_DIR}")
dataset = ImageFolder(str(DATA_DIR), transform=test_tfms)
loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)

# Verify class order
print(f"  Classes: {dataset.classes}")
print(f"  Expected: {CLASS_NAMES}")
assert dataset.classes == CLASS_NAMES, f"Class order mismatch! Got {dataset.classes}, expected {CLASS_NAMES}"

# Count samples per class
class_counts = {}
for class_name in CLASS_NAMES:
    class_idx = dataset.class_to_idx[class_name]
    count = sum(1 for _, label in dataset.samples if label == class_idx)
    class_counts[class_name] = count
    print(f"  {class_name}: {count} images")

print(f"  Total: {len(dataset)} images")

# Load model
def load_model():
    print(f"\n[Loading Model]")
    print(f"  Checkpoint: {CKPT}")
    ckpt = torch.load(CKPT, map_location=DEVICE)
    state_dict = ckpt["state_dict"]

    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    print(f"  Device: {DEVICE}")
    return model

model = load_model()

# Evaluate
@torch.no_grad()
def evaluate(model, loader):
    print(f"\n[Evaluating]")
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    for x, y in tqdm(loader, desc="Evaluating"):
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(1)
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
    
    return np.array(all_preds), np.array(all_labels), np.array(all_probs)

preds, labels, probs = evaluate(model, loader)

# Compute metrics
print(f"\n[Computing Metrics]")

# Overall accuracy
overall_acc = (preds == labels).mean()
print(f"  Overall Accuracy: {overall_acc:.4f} ({overall_acc*100:.2f}%)")

# Per-class accuracy
per_class_acc = {}
for i, class_name in enumerate(CLASS_NAMES):
    mask = labels == i
    if mask.sum() > 0:
        acc = (preds[mask] == labels[mask]).mean()
        per_class_acc[class_name] = acc
        print(f"  {class_name}: {acc:.4f} ({acc*100:.2f}%)")
    else:
        per_class_acc[class_name] = 0.0
        print(f"  {class_name}: No samples")

# Confusion matrix
cm = confusion_matrix(labels, preds)
print(f"\n[Confusion Matrix]")
print(cm)

# Classification report
print(f"\n[Classification Report]")
report = classification_report(labels, preds, target_names=CLASS_NAMES, digits=4)
print(report)

# Save metrics
metrics = {
    "dataset": "kaggle_sartaj",
    "model": "autoscanai_resnet18_best.pth",
    "total_samples": len(dataset),
    "class_counts": class_counts,
    "overall_accuracy": float(overall_acc),
    "per_class_accuracy": {k: float(v) for k, v in per_class_acc.items()},
    "confusion_matrix": cm.tolist(),
}

metrics_file = OUTPUT_DIR / "metrics.json"
with open(metrics_file, "w") as f:
    json.dump(metrics, f, indent=2)
print(f"\n[Saved] {metrics_file}")

# Save confusion matrix plot
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title(f'Confusion Matrix - Kaggle Sartaj Dataset\nOverall Accuracy: {overall_acc*100:.2f}%')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
cm_file = OUTPUT_DIR / "confusion_matrix.png"
plt.savefig(cm_file, dpi=150, bbox_inches='tight')
print(f"[Saved] {cm_file}")

# Save summary text
summary_file = OUTPUT_DIR / "summary.txt"
with open(summary_file, "w") as f:
    f.write("=" * 60 + "\n")
    f.write("External Validation Results - Kaggle Sartaj Dataset\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Dataset: {DATA_DIR}\n")
    f.write(f"Model: {CKPT}\n")
    f.write(f"Total Samples: {len(dataset)}\n\n")
    
    f.write("Class Distribution:\n")
    for class_name, count in class_counts.items():
        f.write(f"  {class_name}: {count}\n")
    f.write("\n")
    
    f.write(f"Overall Accuracy: {overall_acc*100:.2f}%\n\n")
    
    f.write("Per-Class Accuracy:\n")
    for class_name, acc in per_class_acc.items():
        f.write(f"  {class_name}: {acc*100:.2f}%\n")
    f.write("\n")
    
    f.write("Confusion Matrix:\n")
    f.write("              " + "  ".join([f"{c:>10}" for c in CLASS_NAMES]) + "\n")
    for i, row in enumerate(cm):
        f.write(f"{CLASS_NAMES[i]:>10}    " + "  ".join([f"{v:>10}" for v in row]) + "\n")
    f.write("\n")
    
    f.write("Classification Report:\n")
    f.write(report)
    f.write("\n")

print(f"[Saved] {summary_file}")

# Create dataset samples visualization
print(f"\n[Creating Sample Visualization]")
fig, axes = plt.subplots(4, 4, figsize=(12, 12))
fig.suptitle('Kaggle Sartaj Dataset - Sample Images', fontsize=16)

for i, class_name in enumerate(CLASS_NAMES):
    class_idx = dataset.class_to_idx[class_name]
    class_samples = [idx for idx, (_, label) in enumerate(dataset.samples) if label == class_idx]
    
    # Get 4 random samples
    sample_indices = np.random.choice(class_samples, min(4, len(class_samples)), replace=False)
    
    for j, idx in enumerate(sample_indices):
        img_path, _ = dataset.samples[idx]
        img = plt.imread(img_path)
        
        axes[i, j].imshow(img, cmap='gray')
        axes[i, j].axis('off')
        if j == 0:
            axes[i, j].set_title(f'{class_name}\n({class_counts[class_name]} images)', 
                                fontsize=10, fontweight='bold')

plt.tight_layout()
samples_file = OUTPUT_DIR / "dataset_samples.png"
plt.savefig(samples_file, dpi=150, bbox_inches='tight')
print(f"[Saved] {samples_file}")

print(f"\n{'='*60}")
print(f"✓ Evaluation complete!")
print(f"  Dataset: kaggle_sartaj")
print(f"  Accuracy: {overall_acc*100:.2f}%")
print(f"  Results: {OUTPUT_DIR}")
print(f"{'='*60}\n")

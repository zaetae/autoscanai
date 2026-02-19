#!/usr/bin/env python3
"""
Simple External Dataset Test

One-off manual validation on external Kaggle brain MRI dataset.
Evaluation only - no training, no calibration, just generalization check.

Usage:
    python scripts/test_external_dataset.py \\
        --data_root /path/to/kaggle/dataset \\
        --model_path models/autoscanai_resnet18_best.pth
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18, resnet50
from tqdm import tqdm


# Class names in order (must match training)
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


def build_model(arch='resnet50'):
    """Build ResNet with 1-channel input, 4-class output (matches training architecture)"""
    if arch == 'resnet50':
        model = resnet50(pretrained=False)
    else:
        model = resnet18(pretrained=False)
    
    # Grayscale input
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    # 4-class output with dropout (matches training)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 4)
    )
    return model


def load_model(model_path, device):
    """Load trained model"""
    print(f"\n[Loading Model]")
    print(f"  Path: {model_path}")
    
    checkpoint = torch.load(model_path, map_location=device)
    
    # Detect architecture from model path
    if 'resnet50' in str(model_path).lower():
        arch = 'resnet50'
        print(f"  Architecture: ResNet50")
    else:
        arch = 'resnet18'
        print(f"  Architecture: ResNet18")
    
    model = build_model(arch=arch)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    print(f"  Device: {device}")
    print(f"  ✓ Model loaded")
    
    return model


def create_dataloader(data_root, batch_size=64):
    """Create dataloader with same preprocessing as training"""
    print(f"\n[Loading Dataset]")
    print(f"  Root: {data_root}")
    
    # Same preprocessing as training pipeline
    transform = T.Compose([
        T.Grayscale(num_output_channels=1),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229]),
    ])
    
    dataset = ImageFolder(str(data_root), transform=transform)
    
    print(f"  Total images: {len(dataset)}")
    print(f"  Classes found: {dataset.classes}")
    print(f"  Class mapping: {dataset.class_to_idx}")
    
    # Diagnostic check
    print(f"\n  [Diagnostic Check]")
    print(f"  CLASS_NAMES: {CLASS_NAMES}")
    print(f"  dataset.class_to_idx: {dataset.class_to_idx}")
    
    expected = {"glioma": 0, "meningioma": 1, "notumor": 2, "pituitary": 3}
    if dataset.class_to_idx == expected:
        print(f"  ✓ Class mapping matches expected order")
    else:
        print(f"  ⚠️  Mismatch! {dataset.class_to_idx} != {expected}")
    
    # Verify class order matches our expected order
    if dataset.classes != CLASS_NAMES:
        print(f"\n  ⚠️  Warning: Class order mismatch!")
        print(f"    Expected: {CLASS_NAMES}")
        print(f"    Found: {dataset.classes}")
        print(f"    Attempting to remap...")
        
        # Create remapping if needed
        remap = {}
        for cls_name, idx in dataset.class_to_idx.items():
            if cls_name in CLASS_NAMES:
                remap[idx] = CLASS_NAMES.index(cls_name)
            elif cls_name.lower() in CLASS_NAMES:
                remap[idx] = CLASS_NAMES.index(cls_name.lower())
            elif cls_name == "no_tumor" or cls_name == "no tumor":
                remap[idx] = CLASS_NAMES.index("notumor")
        
        if len(remap) == len(dataset.classes):
            print(f"    ✓ Remapping successful")
            dataset.remap = remap
        else:
            print(f"    ✗ Could not remap all classes")
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    return dataset, loader


@torch.no_grad()
def evaluate(model, loader, dataset, device):
    """Run evaluation"""
    print(f"\n[Evaluating]")
    
    all_preds = []
    all_labels = []
    
    correct = 0
    total = 0
    
    # Per-class tracking
    class_correct = [0] * 4
    class_total = [0] * 4
    
    pbar = tqdm(loader, desc="Testing")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        # Remap labels if needed
        if hasattr(dataset, 'remap'):
            labels = torch.tensor([dataset.remap[l.item()] for l in labels], device=device)
        
        # Forward pass
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        
        # Accumulate
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
        # Update counts
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
        # Per-class counts
        for label, pred in zip(labels, preds):
            class_total[label] += 1
            if label == pred:
                class_correct[label] += 1
        
        pbar.set_postfix({"acc": f"{correct/total:.4f}"})
    
    # Calculate metrics
    overall_acc = correct / total
    
    per_class_acc = {}
    for i, cls_name in enumerate(CLASS_NAMES):
        if class_total[i] > 0:
            per_class_acc[cls_name] = class_correct[i] / class_total[i]
        else:
            per_class_acc[cls_name] = 0.0
    
    return {
        "overall_accuracy": overall_acc,
        "per_class_accuracy": per_class_acc,
        "class_counts": {CLASS_NAMES[i]: class_total[i] for i in range(4)},
        "predictions": np.array(all_preds),
        "labels": np.array(all_labels),
    }


def plot_confusion_matrix(y_true, y_pred, output_path):
    """Create confusion matrix visualization"""
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ax=ax,
        square=True,
        cbar_kws={'label': 'Count'}
    )
    
    ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
    ax.set_title('Confusion Matrix - External Dataset Test', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  ✓ Confusion matrix saved: {output_path}")


def save_results(results, output_dir):
    """Save results to files"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n[Saving Results]")
    print(f"  Output: {output_dir}")
    
    # 1. Confusion matrix
    cm_path = output_dir / "confusion_matrix.png"
    plot_confusion_matrix(results["labels"], results["predictions"], cm_path)
    
    # 2. Metrics JSON
    metrics_path = output_dir / "metrics.json"
    metrics = {
        "overall_accuracy": float(results["overall_accuracy"]),
        "per_class_accuracy": {k: float(v) for k, v in results["per_class_accuracy"].items()},
        "class_counts": results["class_counts"],
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  ✓ Metrics saved: {metrics_path}")
    
    # 3. Summary text
    summary_path = output_dir / "summary.txt"
    with open(summary_path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("External Dataset Validation - Summary\n")
        f.write("=" * 60 + "\n\n")
        
        f.write(f"Overall Accuracy: {results['overall_accuracy']:.4f}\n\n")
        
        f.write("Per-Class Accuracy:\n")
        for cls_name in CLASS_NAMES:
            acc = results['per_class_accuracy'][cls_name]
            count = results['class_counts'][cls_name]
            f.write(f"  {cls_name:12s}: {acc:.4f} ({count:4d} samples)\n")
        
        f.write("\n" + "=" * 60 + "\n")
    
    print(f"  ✓ Summary saved: {summary_path}")


def print_summary(results):
    """Print summary to console"""
    print(f"\n{'='*60}")
    print(f"EXTERNAL DATASET VALIDATION - RESULTS")
    print(f"{'='*60}")
    
    print(f"\nOverall Accuracy: {results['overall_accuracy']:.4f}")
    
    print(f"\nPer-Class Accuracy:")
    for cls_name in CLASS_NAMES:
        acc = results['per_class_accuracy'][cls_name]
        count = results['class_counts'][cls_name]
        print(f"  {cls_name:12s}: {acc:.4f} ({count:4d} samples)")
    
    print(f"\n{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Simple external dataset validation test"
    )
    parser.add_argument(
        "--data_root",
        type=str,
        required=True,
        help="Root directory of external dataset (folder structure)",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="models/autoscanai_resnet50_multidomain_aug_ft_calibrated.pth",
        help="Path to trained model checkpoint",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/external_single_test",
        help="Output directory for results",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for evaluation",
    )
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    
    # Load model
    model = load_model(args.model_path, device)
    
    # Load dataset
    dataset, loader = create_dataloader(args.data_root, args.batch_size)
    
    # Evaluate
    results = evaluate(model, loader, dataset, device)
    
    # Print summary
    print_summary(results)
    
    # Save results
    save_results(results, args.output_dir)
    
    print(f"✓ External validation complete!")
    print(f"  Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()

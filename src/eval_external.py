#!/usr/bin/env python3
"""
External Dataset Evaluation

Evaluate calibrated ResNet50 model on external Kaggle datasets.
Produces comprehensive evaluation package with metrics, visualizations, and predictions.

Usage:
    python src/eval_external.py \\
        --data_root /path/to/dataset \\
        --tag kaggle_dataset_1 \\
        --format folders \\
        --label_map_json configs/label_maps/dataset1.json
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import resnet50
from tqdm import tqdm

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).parent))

from datasets.external_dataset import ExternalBrainMRIDataset, create_default_label_map
from metrics.calibration_metrics import (
    expected_calibration_error,
    reliability_diagram,
    confusion_matrix_png,
    predictive_entropy,
    compute_per_class_metrics,
)


# Constants
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
IMG_SIZE = 224


def build_resnet50_gray4():
    """Build ResNet50 with 1-channel input and 4-class output"""
    model = resnet50(weights=None)
    # 1-channel input (grayscale)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    # 4-class output
    in_feats = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return model


def load_calibrated_model(ckpt_path: Path, device: torch.device):
    """
    Load calibrated ResNet50 model.
    
    Returns:
        model: Loaded model
        T_cal: Temperature scaling parameter
    """
    print(f"\n[Loading Model]")
    print(f"  Checkpoint: {ckpt_path}")
    
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt["state_dict"]
    T_cal = float(ckpt.get("temperature", 1.0))
    
    model = build_resnet50_gray4()
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    
    print(f"  Temperature T = {T_cal:.4f}")
    print(f"  Device: {device}")
    
    return model, T_cal


@torch.no_grad()
def evaluate_external_dataset(
    model: nn.Module,
    T_cal: float,
    loader: DataLoader,
    dataset: ExternalBrainMRIDataset,
    device: torch.device,
) -> Dict:
    """
    Run evaluation on external dataset.
    
    Returns:
        Dict with all predictions, probabilities, and metadata
    """
    print(f"\n[Evaluating]")
    print(f"  Samples: {len(dataset)}")
    print(f"  Batches: {len(loader)}")
    
    all_probs = []
    all_preds = []
    all_labels = []
    all_filepaths = []
    
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc="Evaluating")
    for images, labels, filepaths in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        logits = model(images)
        
        # Apply temperature scaling
        probs = torch.softmax(logits / T_cal, dim=1)  # [B, 4]
        preds = probs.argmax(dim=1)
        
        # Accumulate
        all_probs.append(probs.cpu())
        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())
        all_filepaths.extend(filepaths)
        
        # Update accuracy
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        
        pbar.set_postfix({"acc": f"{correct/total:.4f}"})
    
    # Concatenate all batches
    all_probs = torch.cat(all_probs, dim=0)  # [N, 4]
    all_preds = torch.cat(all_preds, dim=0)  # [N]
    all_labels = torch.cat(all_labels, dim=0)  # [N]
    
    return {
        "probs": all_probs,
        "preds": all_preds,
        "labels": all_labels,
        "filepaths": all_filepaths,
        "accuracy": correct / total,
        "n_samples": total,
    }


def compute_metrics(results: Dict, dataset: ExternalBrainMRIDataset) -> Dict:
    """Compute all evaluation metrics"""
    print(f"\n[Computing Metrics]")
    
    probs = results["probs"]
    preds = results["preds"]
    labels = results["labels"]
    
    # Overall accuracy
    accuracy = results["accuracy"]
    
    # ECE
    ece, ece_detail = expected_calibration_error(probs, labels, n_bins=15)
    
    # Per-class metrics
    per_class = compute_per_class_metrics(
        labels.numpy(),
        preds.numpy(),
        n_classes=4
    )
    
    # Predictive entropy
    entropy = predictive_entropy(probs)
    
    # Confidence
    confidences, _ = probs.max(dim=1)
    
    metrics = {
        "accuracy": float(accuracy),
        "ece": float(ece),
        "per_class_accuracy": {
            CLASS_NAMES[i]: float(per_class["accuracy"][i]) if per_class["accuracy"][i] is not None else None
            for i in range(4)
        },
        "per_class_correct": {
            CLASS_NAMES[i]: int(per_class["correct"][i])
            for i in range(4)
        },
        "per_class_total": {
            CLASS_NAMES[i]: int(per_class["total"][i])
            for i in range(4)
        },
        "n_samples": results["n_samples"],
        "skipped_samples": dataset.skipped,
        "mean_confidence": float(confidences.mean()),
        "mean_entropy": float(entropy.mean()),
        "ece_detail": {
            "bin_conf": ece_detail["bin_conf"].tolist(),
            "bin_acc": ece_detail["bin_acc"].tolist(),
            "bin_frac": ece_detail["bin_frac"].tolist(),
            "bin_count": ece_detail["bin_count"].tolist(),
            "bin_edges": ece_detail["bin_edges"].tolist(),
        },
    }
    
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  ECE: {ece:.4f}")
    print(f"  Mean Confidence: {confidences.mean():.4f}")
    print(f"  Mean Entropy: {entropy.mean():.4f}")
    
    return metrics, entropy


def save_results(
    results: Dict,
    metrics: Dict,
    entropy: torch.Tensor,
    dataset: ExternalBrainMRIDataset,
    output_dir: Path,
    tag: str,
    data_root: Path,
    label_map: Optional[Dict],
):
    """Save all results to output directory"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n[Saving Results]")
    print(f"  Output directory: {output_dir}")
    
    # 1. Save metrics.json
    metrics_path = output_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "tag": tag,
                "data_root": str(data_root),
                "label_map": label_map,
                "metrics": metrics,
            },
            f,
            indent=2,
        )
    print(f"  ✓ metrics.json")
    
    # 2. Save confusion matrix
    cm_path = output_dir / "confusion_matrix.png"
    confusion_matrix_png(
        results["labels"].numpy(),
        results["preds"].numpy(),
        CLASS_NAMES,
        cm_path,
        title=f"Confusion Matrix - {tag}",
    )
    
    # 3. Save reliability diagram
    reliability_path = output_dir / "reliability.png"
    reliability_diagram(
        results["probs"],
        results["labels"],
        reliability_path,
        title=f"Reliability Diagram - {tag}",
    )
    
    # 4. Save predictions.csv
    predictions_path = output_dir / "predictions.csv"
    confidences, _ = results["probs"].max(dim=1)
    
    df = pd.DataFrame({
        "filepath": results["filepaths"],
        "y_true": [CLASS_NAMES[i] for i in results["labels"].numpy()],
        "y_pred": [CLASS_NAMES[i] for i in results["preds"].numpy()],
        "confidence": confidences.numpy(),
        "entropy": entropy.numpy(),
        "correct": (results["preds"] == results["labels"]).numpy(),
    })
    df.to_csv(predictions_path, index=False)
    print(f"  ✓ predictions.csv ({len(df)} rows)")
    
    # 5. Save README.txt
    readme_path = output_dir / "README.txt"
    with open(readme_path, "w") as f:
        f.write(f"External Dataset Evaluation Results\n")
        f.write(f"=" * 60 + "\n\n")
        f.write(f"Tag: {tag}\n")
        f.write(f"Data Root: {data_root}\n")
        f.write(f"Format: {dataset.format}\n")
        f.write(f"Total Samples: {metrics['n_samples']}\n")
        f.write(f"Skipped Samples: {metrics['skipped_samples']}\n\n")
        
        f.write(f"Label Mapping:\n")
        if label_map:
            for k, v in label_map.items():
                f.write(f"  {k} -> {v}\n")
        else:
            f.write(f"  (automatic/default mapping)\n")
        f.write(f"\n")
        
        f.write(f"Metrics:\n")
        f.write(f"  Accuracy: {metrics['accuracy']:.4f}\n")
        f.write(f"  ECE: {metrics['ece']:.4f}\n")
        f.write(f"  Mean Confidence: {metrics['mean_confidence']:.4f}\n")
        f.write(f"  Mean Entropy: {metrics['mean_entropy']:.4f}\n\n")
        
        f.write(f"Per-Class Accuracy:\n")
        for cls in CLASS_NAMES:
            acc = metrics['per_class_accuracy'][cls]
            total = metrics['per_class_total'][cls]
            if acc is not None:
                f.write(f"  {cls:12s}: {acc:.4f} ({total} samples)\n")
            else:
                f.write(f"  {cls:12s}: N/A (0 samples)\n")
        
        f.write(f"\nFiles:\n")
        f.write(f"  - metrics.json: Complete metrics in JSON format\n")
        f.write(f"  - confusion_matrix.png: Confusion matrix visualization\n")
        f.write(f"  - reliability.png: Reliability diagram with ECE\n")
        f.write(f"  - predictions.csv: Per-sample predictions and confidences\n")
        f.write(f"  - README.txt: This file\n")
    
    print(f"  ✓ README.txt")
    print(f"\n✓ All results saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate calibrated ResNet50 on external brain MRI datasets"
    )
    parser.add_argument(
        "--data_root",
        type=str,
        required=True,
        help="Root directory of the dataset",
    )
    parser.add_argument(
        "--tag",
        type=str,
        required=True,
        help="Tag/name for this evaluation (e.g., kaggle_dataset_1)",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="auto",
        choices=["auto", "folders", "csv"],
        help="Dataset format (auto-detect by default)",
    )
    parser.add_argument(
        "--csv_path",
        type=str,
        default=None,
        help="Path to CSV file (for CSV format)",
    )
    parser.add_argument(
        "--label_map_json",
        type=str,
        default=None,
        help="Path to JSON file with label mapping",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="models/autoscanai_resnet50_multidomain_aug_ft_calibrated.pth",
        help="Path to calibrated model checkpoint",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for evaluation",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of data loading workers",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (default: results/external/<tag>)",
    )
    
    args = parser.parse_args()
    
    # Setup paths
    data_root = Path(args.data_root)
    ckpt_path = Path(args.ckpt)
    
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path("results/external") / args.tag
    
    # Load label map if provided
    label_map = None
    if args.label_map_json:
        with open(args.label_map_json, "r") as f:
            label_map = json.load(f)
        print(f"\n[Label Map]")
        print(f"  Loaded from: {args.label_map_json}")
        for k, v in label_map.items():
            print(f"    {k} -> {v}")
    else:
        # Use default mappings
        label_map = create_default_label_map(args.tag)
    
    # Setup device
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"\n[Device] {device}")
    
    # Load model
    model, T_cal = load_calibrated_model(ckpt_path, device)
    
    # Create dataset
    dataset = ExternalBrainMRIDataset(
        data_root=str(data_root),
        format=args.format,
        csv_path=args.csv_path,
        label_map=label_map,
    )
    
    # Create dataloader
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    
    # Run evaluation
    results = evaluate_external_dataset(model, T_cal, loader, dataset, device)
    
    # Compute metrics
    metrics, entropy = compute_metrics(results, dataset)
    
    # Save results
    save_results(
        results,
        metrics,
        entropy,
        dataset,
        output_dir,
        args.tag,
        data_root,
        label_map,
    )
    
    print(f"\n{'='*60}")
    print(f"✓ Evaluation complete!")
    print(f"  Tag: {args.tag}")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  ECE: {metrics['ece']:.4f}")
    print(f"  Results: {output_dir}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

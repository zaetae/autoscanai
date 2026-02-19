#!/usr/bin/env python3
"""
Model Evaluation and Comparison Script
=======================================

Loads saved checkpoints for ResNet-18, ResNet-50, and Ensemble,
evaluates on the same test split, and generates comparison artifacts.

Outputs:
    perf/summary_table.csv    - Accuracy, Macro-F1, per-class F1, ECE
    perf/perf_bar_chart.png   - Bar chart comparing models
    perf/confusion_matrices.png - Side-by-side confusion matrices
    perf/calibration_curve.png  - Calibration (reliability) diagrams
    perf/calibration_summary.json - ECE metrics for each model

Usage:
    python scripts/eval_and_plot_comparison.py
    python scripts/eval_and_plot_comparison.py --outdir demo_artifacts/latest
    python scripts/eval_and_plot_comparison.py --test-dir data/Testing

Author: AutoScanAI Team
Date: February 2025
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import json

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model_factory import (
    load_model,
    get_checkpoint_path,
    EnsembleClassifier,
    MODELS_DIR,
)


# =============================================================================
# CONFIGURATION
# =============================================================================

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']
IMG_SIZE = 224

# Device setup
DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)


# =============================================================================
# DATA LOADING
# =============================================================================

def get_test_transforms() -> T.Compose:
    """Get test transforms (no augmentation)."""
    return T.Compose([
        T.Grayscale(num_output_channels=1),
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229]),
    ])


def load_test_data(test_dir: Path, batch_size: int = 64) -> Tuple[DataLoader, ImageFolder]:
    """Load test dataset."""
    transforms = get_test_transforms()
    dataset = ImageFolder(str(test_dir), transform=transforms)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True if DEVICE.type == "cuda" else False,
    )

    return dataloader, dataset


# =============================================================================
# EVALUATION
# =============================================================================

@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    temperature: float = 1.0,
) -> Dict:
    """
    Evaluate a single model on the test set.

    Returns:
        Dict with predictions, labels, probabilities, and metrics
    """
    model.eval()
    model.to(DEVICE)

    all_preds = []
    all_labels = []
    all_probs = []

    for images, labels in dataloader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        logits = model(images)

        # Apply temperature scaling
        scaled_logits = logits / temperature
        probs = F.softmax(scaled_logits, dim=1)

        _, predicted = probs.max(1)

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Compute metrics
    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    per_class_f1 = f1_score(all_labels, all_preds, average=None)
    cm = confusion_matrix(all_labels, all_preds)

    # Compute ECE and calibration data
    ece, calibration_data = compute_ece(all_probs, all_labels)

    return {
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs,
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'per_class_f1': dict(zip(CLASS_NAMES, per_class_f1)),
        'confusion_matrix': cm,
        'ece': ece,
        'calibration_data': calibration_data,
    }


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, Dict]:
    """
    Compute Expected Calibration Error (ECE).

    ECE measures how well predicted probabilities match actual accuracy.
    A perfectly calibrated model has ECE = 0.

    Args:
        probs: Predicted probabilities (N, num_classes)
        labels: True labels (N,)
        n_bins: Number of bins for calibration

    Returns:
        ece: Expected Calibration Error (0-1)
        calibration_data: Dict with bin statistics for plotting
    """
    # Get confidence (max probability) and predictions
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(float)

    # Bin boundaries
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    bin_accuracies = []
    bin_confidences = []
    bin_counts = []

    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Find samples in this bin
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.mean()

        if prop_in_bin > 0:
            # Average accuracy and confidence in this bin
            avg_accuracy = accuracies[in_bin].mean()
            avg_confidence = confidences[in_bin].mean()

            # ECE contribution
            ece += np.abs(avg_accuracy - avg_confidence) * prop_in_bin

            bin_accuracies.append(float(avg_accuracy))
            bin_confidences.append(float(avg_confidence))
            bin_counts.append(int(in_bin.sum()))
        else:
            bin_accuracies.append(0.0)
            bin_confidences.append((bin_lower + bin_upper) / 2)
            bin_counts.append(0)

    calibration_data = {
        'bin_accuracies': bin_accuracies,
        'bin_confidences': bin_confidences,
        'bin_counts': bin_counts,
        'bin_edges': bin_boundaries.tolist(),
        'n_bins': n_bins,
    }

    return float(ece), calibration_data


@torch.no_grad()
def evaluate_ensemble(
    ensemble: EnsembleClassifier,
    dataloader: DataLoader,
) -> Dict:
    """
    Evaluate ensemble classifier on the test set.

    Returns:
        Dict with predictions, labels, probabilities, and metrics
    """
    all_preds = []
    all_labels = []
    all_probs = []

    for images, labels in dataloader:
        images = images.to(DEVICE)

        result = ensemble.predict(images)

        all_preds.extend(result['prediction'].cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(result['probs'].cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Compute metrics
    accuracy = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    per_class_f1 = f1_score(all_labels, all_preds, average=None)
    cm = confusion_matrix(all_labels, all_preds)

    # Compute ECE and calibration data
    ece, calibration_data = compute_ece(all_probs, all_labels)

    return {
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs,
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'per_class_f1': dict(zip(CLASS_NAMES, per_class_f1)),
        'confusion_matrix': cm,
        'ece': ece,
        'calibration_data': calibration_data,
    }


# =============================================================================
# VISUALIZATION
# =============================================================================

def create_summary_table(
    results: Dict[str, Dict],
    output_path: Path,
):
    """
    Create summary CSV table with metrics for all models.

    Columns: Model, Accuracy, Macro-F1, ECE, F1_glioma, F1_meningioma, F1_notumor, F1_pituitary
    """
    rows = []

    for model_name, metrics in results.items():
        row = {
            'Model': model_name,
            'Accuracy': f"{metrics['accuracy']:.4f}",
            'Macro_F1': f"{metrics['macro_f1']:.4f}",
            'ECE': f"{metrics['ece']:.4f}",
        }

        # Add per-class F1
        for class_name in CLASS_NAMES:
            row[f'F1_{class_name}'] = f"{metrics['per_class_f1'][class_name]:.4f}"

        rows.append(row)

    # Write CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Header
    headers = ['Model', 'Accuracy', 'Macro_F1', 'ECE'] + [f'F1_{c}' for c in CLASS_NAMES]

    with open(output_path, 'w') as f:
        f.write(','.join(headers) + '\n')
        for row in rows:
            values = [row.get(h, '') for h in headers]
            f.write(','.join(values) + '\n')

    print(f"Saved summary table: {output_path}")


def create_bar_chart(
    results: Dict[str, Dict],
    output_path: Path,
):
    """
    Create bar chart comparing Accuracy and Macro-F1 across models.
    """
    model_names = list(results.keys())
    accuracies = [results[m]['accuracy'] * 100 for m in model_names]
    macro_f1s = [results[m]['macro_f1'] * 100 for m in model_names]

    # Setup figure
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(model_names))
    width = 0.35

    # Color scheme
    colors = {
        'Accuracy': '#3b82f6',  # Blue
        'Macro-F1': '#10b981',  # Green
    }

    # Create bars
    bars1 = ax.bar(x - width/2, accuracies, width, label='Accuracy', color=colors['Accuracy'], edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width/2, macro_f1s, width, label='Macro-F1', color=colors['Macro-F1'], edgecolor='black', linewidth=0.5)

    # Add value labels on bars
    def add_labels(bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f'{height:.1f}%',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha='center', va='bottom',
                fontsize=10, fontweight='bold',
            )

    add_labels(bars1)
    add_labels(bars2)

    # Styling
    ax.set_ylabel('Score (%)', fontsize=12, fontweight='bold')
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=11)
    ax.legend(loc='lower right', fontsize=10)

    # Set y-axis range
    ax.set_ylim(0, 105)
    ax.axhline(y=90, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax.axhline(y=95, color='gray', linestyle='--', alpha=0.3, linewidth=1)

    # Grid
    ax.yaxis.grid(True, linestyle='--', alpha=0.3)
    ax.set_axisbelow(True)

    # Remove top and right spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"Saved bar chart: {output_path}")


def create_confusion_matrices(
    results: Dict[str, Dict],
    output_path: Path,
):
    """
    Create side-by-side confusion matrices for all models.
    """
    n_models = len(results)

    # Create figure with subplots
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))

    if n_models == 1:
        axes = [axes]

    # Color palette
    cmap = sns.color_palette("Blues", as_cmap=True)

    for idx, (model_name, metrics) in enumerate(results.items()):
        ax = axes[idx]
        cm = metrics['confusion_matrix']

        # Normalize confusion matrix (percentage)
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

        # Create heatmap
        sns.heatmap(
            cm_normalized,
            annot=True,
            fmt='.1f',
            cmap=cmap,
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            ax=ax,
            cbar=idx == n_models - 1,  # Only show colorbar on last
            cbar_kws={'label': 'Percentage (%)'} if idx == n_models - 1 else {},
            square=True,
            linewidths=0.5,
            linecolor='white',
            annot_kws={'size': 9},
        )

        # Title with accuracy
        accuracy = metrics['accuracy'] * 100
        ax.set_title(f'{model_name}\nAccuracy: {accuracy:.1f}%', fontsize=12, fontweight='bold', pad=10)

        # Labels
        ax.set_xlabel('Predicted', fontsize=10, fontweight='bold')
        ax.set_ylabel('Actual', fontsize=10, fontweight='bold')

        # Rotate x labels
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=9)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)

    # Overall title
    fig.suptitle('Confusion Matrices Comparison', fontsize=14, fontweight='bold', y=1.02)

    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"Saved confusion matrices: {output_path}")


def create_calibration_curves(
    results: Dict[str, Dict],
    output_path: Path,
):
    """
    Create calibration (reliability) diagrams for all models.

    A calibration curve shows predicted confidence vs actual accuracy.
    A perfectly calibrated model lies on the diagonal.
    """
    n_models = len(results)

    # Create figure with subplots
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 5))

    if n_models == 1:
        axes = [axes]

    # Colors for each model
    colors = ['#3b82f6', '#ef4444', '#10b981', '#f59e0b']

    for idx, (model_name, metrics) in enumerate(results.items()):
        ax = axes[idx]
        cal_data = metrics['calibration_data']
        ece = metrics['ece']

        bin_accuracies = cal_data['bin_accuracies']
        bin_confidences = cal_data['bin_confidences']
        bin_counts = cal_data['bin_counts']
        n_bins = cal_data['n_bins']

        # Plot perfect calibration line
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Perfect calibration', alpha=0.7)

        # Plot calibration curve
        # Only plot bins with samples
        valid_bins = [i for i, c in enumerate(bin_counts) if c > 0]
        if valid_bins:
            x_vals = [bin_confidences[i] for i in valid_bins]
            y_vals = [bin_accuracies[i] for i in valid_bins]

            ax.plot(x_vals, y_vals, 'o-', color=colors[idx % len(colors)],
                   linewidth=2, markersize=8, label=f'{model_name}')

            # Fill the gap area (shows calibration error)
            ax.fill_between(x_vals, x_vals, y_vals, alpha=0.2, color=colors[idx % len(colors)])

        # Plot histogram of predictions (secondary y-axis)
        ax2 = ax.twinx()
        bin_edges = cal_data['bin_edges']
        ax2.bar(
            [(bin_edges[i] + bin_edges[i+1]) / 2 for i in range(n_bins)],
            bin_counts,
            width=1.0 / n_bins * 0.8,
            alpha=0.3,
            color='gray',
            label='Sample count'
        )
        ax2.set_ylabel('Sample Count', fontsize=9, color='gray')
        ax2.tick_params(axis='y', labelcolor='gray', labelsize=8)
        ax2.set_ylim(0, max(bin_counts) * 1.5 if bin_counts else 1)

        # Styling
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel('Mean Predicted Confidence', fontsize=10, fontweight='bold')
        ax.set_ylabel('Fraction of Positives (Accuracy)', fontsize=10, fontweight='bold')
        ax.set_title(f'{model_name}\nECE = {ece:.4f}', fontsize=12, fontweight='bold', pad=10)

        ax.legend(loc='upper left', fontsize=9)
        ax.grid(True, linestyle='--', alpha=0.3)

        # Add ECE annotation
        ax.text(0.95, 0.05, f'ECE: {ece*100:.2f}%',
               transform=ax.transAxes, fontsize=10, fontweight='bold',
               ha='right', va='bottom',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='gray'))

    # Overall title
    fig.suptitle('Calibration Curves (Reliability Diagrams)', fontsize=14, fontweight='bold', y=1.02)

    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"Saved calibration curves: {output_path}")


def create_calibration_summary(
    results: Dict[str, Dict],
    output_path: Path,
):
    """
    Create calibration summary JSON with ECE metrics for each model.
    """
    summary = {}

    for model_name, metrics in results.items():
        summary[model_name] = {
            'ece': float(metrics['ece']),
            'ece_percent': float(metrics['ece'] * 100),
            'accuracy': float(metrics['accuracy']),
            'calibration_quality': get_calibration_quality(metrics['ece']),
            'bin_data': {
                'bin_accuracies': metrics['calibration_data']['bin_accuracies'],
                'bin_confidences': metrics['calibration_data']['bin_confidences'],
                'bin_counts': metrics['calibration_data']['bin_counts'],
            }
        }

    # Add comparative summary
    ece_values = {m: r['ece'] for m, r in results.items()}
    best_model = min(ece_values, key=ece_values.get)
    worst_model = max(ece_values, key=ece_values.get)

    summary['_comparison'] = {
        'best_calibrated': best_model,
        'best_ece': float(ece_values[best_model]),
        'worst_calibrated': worst_model,
        'worst_ece': float(ece_values[worst_model]),
        'ece_spread': float(max(ece_values.values()) - min(ece_values.values())),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"Saved calibration summary: {output_path}")


def get_calibration_quality(ece: float) -> str:
    """
    Get qualitative calibration quality label.

    Args:
        ece: Expected Calibration Error (0-1)

    Returns:
        Quality label string
    """
    if ece < 0.02:
        return "Excellent"
    elif ece < 0.05:
        return "Good"
    elif ece < 0.10:
        return "Moderate"
    elif ece < 0.20:
        return "Poor"
    else:
        return "Very Poor"


# =============================================================================
# MAIN EVALUATION PIPELINE
# =============================================================================

def run_evaluation(
    test_dir: Path,
    output_dir: Path,
    resnet18_ckpt: Optional[Path] = None,
    resnet50_ckpt: Optional[Path] = None,
    include_ensemble: bool = True,
):
    """
    Run full evaluation pipeline.

    Args:
        test_dir: Path to test data directory
        output_dir: Base output directory (will create perf/ subdirectory)
        resnet18_ckpt: Optional custom ResNet-18 checkpoint
        resnet50_ckpt: Optional custom ResNet-50 checkpoint
        include_ensemble: Whether to include ensemble evaluation
    """
    print("=" * 70)
    print("Model Evaluation and Comparison")
    print("=" * 70)
    print(f"Test data: {test_dir}")
    print(f"Output dir: {output_dir}")
    print(f"Device: {DEVICE}")
    print("=" * 70)

    # Create output directory
    perf_dir = output_dir / "perf"
    perf_dir.mkdir(parents=True, exist_ok=True)

    # Load test data
    print("\nLoading test data...")
    dataloader, dataset = load_test_data(test_dir)
    print(f"  Samples: {len(dataset)}")
    print(f"  Classes: {dataset.classes}")

    # Results storage
    results = {}

    # Evaluate ResNet-18
    if resnet18_ckpt is None:
        resnet18_ckpt = get_checkpoint_path(purpose='tumor_4class', backbone='resnet18')

    if resnet18_ckpt.exists():
        print(f"\nEvaluating ResNet-18...")
        print(f"  Checkpoint: {resnet18_ckpt.name}")

        model18, temp18, _ = load_model(
            checkpoint_path=resnet18_ckpt,
            num_classes=4,
            device=str(DEVICE),
        )
        temp18 = temp18 if temp18 is not None else 1.0
        print(f"  Temperature: {temp18:.4f}")

        results['ResNet-18'] = evaluate_model(model18, dataloader, temperature=temp18)
        print(f"  Accuracy: {results['ResNet-18']['accuracy']:.4f}")
        print(f"  Macro-F1: {results['ResNet-18']['macro_f1']:.4f}")
        print(f"  ECE: {results['ResNet-18']['ece']:.4f}")

        del model18
        torch.cuda.empty_cache() if DEVICE.type == "cuda" else None
    else:
        print(f"\nResNet-18 checkpoint not found: {resnet18_ckpt}")

    # Evaluate ResNet-50
    if resnet50_ckpt is None:
        resnet50_ckpt = get_checkpoint_path(purpose='tumor_4class', backbone='resnet50')

    if resnet50_ckpt.exists():
        print(f"\nEvaluating ResNet-50...")
        print(f"  Checkpoint: {resnet50_ckpt.name}")

        model50, temp50, _ = load_model(
            checkpoint_path=resnet50_ckpt,
            num_classes=4,
            device=str(DEVICE),
        )
        temp50 = temp50 if temp50 is not None else 1.0
        print(f"  Temperature: {temp50:.4f}")

        results['ResNet-50'] = evaluate_model(model50, dataloader, temperature=temp50)
        print(f"  Accuracy: {results['ResNet-50']['accuracy']:.4f}")
        print(f"  Macro-F1: {results['ResNet-50']['macro_f1']:.4f}")
        print(f"  ECE: {results['ResNet-50']['ece']:.4f}")

        del model50
        torch.cuda.empty_cache() if DEVICE.type == "cuda" else None
    else:
        print(f"\nResNet-50 checkpoint not found: {resnet50_ckpt}")

    # Evaluate Ensemble
    if include_ensemble and len(results) >= 2:
        print(f"\nEvaluating Ensemble...")

        try:
            ensemble = EnsembleClassifier(
                checkpoints=[resnet18_ckpt, resnet50_ckpt],
                device=str(DEVICE),
            )
            print(f"  Weights: {ensemble.weights}")

            results['Ensemble'] = evaluate_ensemble(ensemble, dataloader)
            print(f"  Accuracy: {results['Ensemble']['accuracy']:.4f}")
            print(f"  Macro-F1: {results['Ensemble']['macro_f1']:.4f}")
            print(f"  ECE: {results['Ensemble']['ece']:.4f}")

            del ensemble
        except Exception as e:
            print(f"  Error creating ensemble: {e}")
    elif include_ensemble:
        print("\nSkipping ensemble (need both ResNet-18 and ResNet-50)")

    # Check we have results
    if not results:
        print("\nNo models evaluated! Check checkpoint paths.")
        return None

    # Generate outputs
    print("\n" + "=" * 70)
    print("Generating Outputs")
    print("=" * 70)

    # 1. Summary table (CSV)
    create_summary_table(results, perf_dir / "summary_table.csv")

    # 2. Bar chart
    create_bar_chart(results, perf_dir / "perf_bar_chart.png")

    # 3. Confusion matrices
    create_confusion_matrices(results, perf_dir / "confusion_matrices.png")

    # 4. Calibration curves
    create_calibration_curves(results, perf_dir / "calibration_curve.png")

    # 5. Calibration summary JSON
    create_calibration_summary(results, perf_dir / "calibration_summary.json")

    # 6. Save detailed results as JSON
    results_json = {}
    for model_name, metrics in results.items():
        results_json[model_name] = {
            'accuracy': float(metrics['accuracy']),
            'macro_f1': float(metrics['macro_f1']),
            'ece': float(metrics['ece']),
            'per_class_f1': {k: float(v) for k, v in metrics['per_class_f1'].items()},
            'confusion_matrix': metrics['confusion_matrix'].tolist(),
        }

    json_path = perf_dir / "detailed_results.json"
    with open(json_path, 'w') as f:
        json.dump(results_json, f, indent=2)
    print(f"Saved detailed results: {json_path}")

    # Print summary
    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)
    print(f"\nOutputs saved to: {perf_dir}")
    print("  - summary_table.csv")
    print("  - perf_bar_chart.png")
    print("  - confusion_matrices.png")
    print("  - calibration_curve.png")
    print("  - calibration_summary.json")
    print("  - detailed_results.json")

    print("\n" + "-" * 70)
    print("Summary:")
    print("-" * 70)
    print(f"{'Model':<15} {'Accuracy':<12} {'Macro-F1':<12} {'ECE':<12}")
    print("-" * 70)
    for model_name, metrics in results.items():
        print(f"{model_name:<15} {metrics['accuracy']*100:>10.2f}% {metrics['macro_f1']*100:>10.2f}% {metrics['ece']*100:>10.2f}%")
    print("=" * 70)

    return results


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Evaluate and compare ResNet-18, ResNet-50, and Ensemble models',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/eval_and_plot_comparison.py
    python scripts/eval_and_plot_comparison.py --outdir demo_artifacts/latest
    python scripts/eval_and_plot_comparison.py --test-dir data/Testing
    python scripts/eval_and_plot_comparison.py --no-ensemble
        """
    )

    parser.add_argument(
        '--outdir',
        type=str,
        default=None,
        help='Output directory (default: demo_artifacts/<timestamp>)'
    )

    parser.add_argument(
        '--test-dir',
        type=str,
        default=None,
        help='Test data directory (default: data/Testing or data/maxwell_brain_tumor)'
    )

    parser.add_argument(
        '--resnet18-ckpt',
        type=str,
        default=None,
        help='Custom ResNet-18 checkpoint path'
    )

    parser.add_argument(
        '--resnet50-ckpt',
        type=str,
        default=None,
        help='Custom ResNet-50 checkpoint path'
    )

    parser.add_argument(
        '--no-ensemble',
        action='store_true',
        help='Skip ensemble evaluation'
    )

    parser.add_argument(
        '--batch-size',
        type=int,
        default=64,
        help='Batch size for evaluation (default: 64)'
    )

    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()

    # Determine output directory
    if args.outdir:
        output_dir = Path(args.outdir)
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = ROOT / 'demo_artifacts' / timestamp

    # Determine test directory
    if args.test_dir:
        test_dir = Path(args.test_dir)
    else:
        # Try common locations
        test_dir = ROOT / 'data' / 'Testing'
        if not test_dir.exists():
            test_dir = ROOT / 'data' / 'maxwell_brain_tumor'
        if not test_dir.exists():
            print("ERROR: Could not find test data directory.")
            print("Please specify with --test-dir")
            return 1

    if not test_dir.exists():
        print(f"ERROR: Test directory not found: {test_dir}")
        return 1

    # Custom checkpoints
    resnet18_ckpt = Path(args.resnet18_ckpt) if args.resnet18_ckpt else None
    resnet50_ckpt = Path(args.resnet50_ckpt) if args.resnet50_ckpt else None

    # Run evaluation
    results = run_evaluation(
        test_dir=test_dir,
        output_dir=output_dir,
        resnet18_ckpt=resnet18_ckpt,
        resnet50_ckpt=resnet50_ckpt,
        include_ensemble=not args.no_ensemble,
    )

    return 0 if results else 1


if __name__ == '__main__':
    sys.exit(main())

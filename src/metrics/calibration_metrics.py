#!/usr/bin/env python3
"""
Calibration Metrics and Visualization

Provides:
- Expected Calibration Error (ECE)
- Reliability diagrams
- Confusion matrices
- Predictive entropy
"""

from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix as sklearn_cm


def expected_calibration_error(
    probs: torch.Tensor,
    labels: torch.Tensor,
    n_bins: int = 15
) -> tuple[float, dict]:
    """
    Compute Expected Calibration Error (ECE).
    
    Args:
        probs: [N, C] softmax probabilities
        labels: [N] ground-truth class indices
        n_bins: Number of bins for calibration
    
    Returns:
        ece: Scalar ECE value
        detail: Dict with bin statistics
    """
    probs = probs.detach().cpu()
    labels = labels.detach().cpu()
    
    confidences, predictions = probs.max(dim=1)  # [N]
    accuracies = (predictions == labels).float()
    
    bin_boundaries = torch.linspace(0.0, 1.0, n_bins + 1)
    ece = torch.zeros(1)
    
    per_bin_conf = []
    per_bin_acc = []
    per_bin_frac = []
    per_bin_count = []
    
    for i in range(n_bins):
        # Bin: (bin_lower, bin_upper]
        mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        bin_count = mask.sum().item()
        
        if bin_count > 0:
            bin_conf = confidences[mask].mean()
            bin_acc = accuracies[mask].mean()
            bin_frac = mask.float().mean()
            
            ece += (bin_frac * (bin_acc - bin_conf).abs())
            
            per_bin_conf.append(bin_conf.item())
            per_bin_acc.append(bin_acc.item())
            per_bin_frac.append(bin_frac.item())
            per_bin_count.append(bin_count)
        else:
            per_bin_conf.append(0.0)
            per_bin_acc.append(0.0)
            per_bin_frac.append(0.0)
            per_bin_count.append(0)
    
    return ece.item(), {
        "bin_conf": np.array(per_bin_conf),
        "bin_acc": np.array(per_bin_acc),
        "bin_frac": np.array(per_bin_frac),
        "bin_count": np.array(per_bin_count),
        "bin_edges": bin_boundaries.numpy(),
    }


def reliability_diagram(
    probs: torch.Tensor,
    labels: torch.Tensor,
    out_png: Path,
    n_bins: int = 15,
    title: str = "Reliability Diagram"
):
    """
    Generate and save reliability diagram.
    
    Args:
        probs: [N, C] softmax probabilities
        labels: [N] ground-truth class indices
        out_png: Output path for PNG file
        n_bins: Number of bins
        title: Plot title
    """
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    
    # Compute ECE and bin statistics
    ece, detail = expected_calibration_error(probs, labels, n_bins)
    
    bin_conf = detail["bin_conf"]
    bin_acc = detail["bin_acc"]
    bin_count = detail["bin_count"]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(7, 7))
    
    # Perfect calibration line
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=2, label="Perfect Calibration")
    
    # Model's calibration curve (only non-empty bins)
    non_empty = bin_count > 0
    ax.plot(
        bin_conf[non_empty],
        bin_acc[non_empty],
        marker="o",
        markersize=8,
        linestyle="-",
        linewidth=2,
        label="Model",
        color="tab:blue"
    )
    
    # Add bin counts as text
    for i in range(len(bin_conf)):
        if bin_count[i] > 0:
            ax.text(
                bin_conf[i],
                bin_acc[i],
                f"{int(bin_count[i])}",
                fontsize=8,
                ha="center",
                va="bottom",
                alpha=0.7
            )
    
    # Add ECE to title
    ax.set_title(f"{title}\nECE = {ece:.4f}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Confidence", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, linestyle=":")
    ax.set_aspect("equal")
    
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    
    print(f"  Saved reliability diagram: {out_png}")


def confusion_matrix_png(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    out_png: Path,
    title: str = "Confusion Matrix",
    normalize: bool = False
):
    """
    Generate and save confusion matrix visualization.
    
    Args:
        y_true: Ground truth labels [N]
        y_pred: Predicted labels [N]
        class_names: List of class names
        out_png: Output path for PNG file
        title: Plot title
        normalize: If True, normalize by row (true class)
    """
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    
    # Compute confusion matrix
    cm = sklearn_cm(y_true, y_pred, labels=range(len(class_names)))
    
    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
        fmt = ".2f"
        cmap = "Blues"
    else:
        fmt = "d"
        cmap = "Blues"
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plot heatmap
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Proportion" if normalize else "Count"},
        ax=ax,
        square=True,
        linewidths=0.5,
        linecolor="gray"
    )
    
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Predicted Label", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=12, fontweight="bold")
    
    # Rotate labels for better readability
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    plt.setp(ax.get_yticklabels(), rotation=0)
    
    fig.tight_layout()
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    
    print(f"  Saved confusion matrix: {out_png}")


def predictive_entropy(probs: torch.Tensor) -> torch.Tensor:
    """
    Compute predictive entropy for each sample.
    
    Args:
        probs: [N, C] softmax probabilities
    
    Returns:
        entropy: [N] entropy values
    """
    # H(p) = -sum(p * log(p))
    # Add small epsilon to avoid log(0)
    eps = 1e-10
    entropy = -(probs * torch.log(probs + eps)).sum(dim=1)
    return entropy


def compute_per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int
) -> dict:
    """
    Compute per-class accuracy and counts.
    
    Args:
        y_true: Ground truth labels [N]
        y_pred: Predicted labels [N]
        n_classes: Number of classes
    
    Returns:
        Dict with per-class metrics
    """
    correct_per_class = np.zeros(n_classes, dtype=int)
    total_per_class = np.zeros(n_classes, dtype=int)
    
    for t, p in zip(y_true, y_pred):
        total_per_class[t] += 1
        if t == p:
            correct_per_class[t] += 1
    
    per_class_acc = {}
    for i in range(n_classes):
        if total_per_class[i] > 0:
            per_class_acc[i] = correct_per_class[i] / total_per_class[i]
        else:
            per_class_acc[i] = None
    
    return {
        "accuracy": per_class_acc,
        "correct": correct_per_class.tolist(),
        "total": total_per_class.tolist(),
    }

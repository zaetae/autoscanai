# src/calibration_utils.py

from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn


# -----------------------------
# Basic helpers
# -----------------------------
def softmax_with_temperature(logits: torch.Tensor, T: float = 1.0) -> torch.Tensor:
    """
    Apply temperature scaling and softmax.

    logits: [N, C] tensor
    T: scalar temperature > 0
    """
    return torch.softmax(logits / T, dim=1)


# -----------------------------
# ECE computation
# -----------------------------
def compute_ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15):
    """
    Expected Calibration Error (ECE).

    probs: [N, C] softmax probabilities (torch tensor on any device)
    labels: [N] ground-truth class indices (same device or CPU)
    """
    probs = probs.detach().cpu()
    labels = labels.detach().cpu()

    confidences, predictions = probs.max(dim=1)   # [N]
    accuracies = (predictions == labels).float()

    bin_boundaries = torch.linspace(0.0, 1.0, n_bins + 1)
    ece = torch.zeros(1)
    per_bin_conf = []
    per_bin_acc = []
    per_bin_frac = []

    for i in range(n_bins):
        # bin: (bin_lower, bin_upper]
        mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        if mask.sum() > 0:
            bin_conf = confidences[mask].mean()
            bin_acc  = accuracies[mask].mean()
            bin_frac = mask.float().mean()

            ece += (bin_frac * (bin_acc - bin_conf).abs())

            per_bin_conf.append(bin_conf.item())
            per_bin_acc.append(bin_acc.item())
            per_bin_frac.append(bin_frac.item())
        else:
            per_bin_conf.append(0.0)
            per_bin_acc.append(0.0)
            per_bin_frac.append(0.0)

    return ece.item(), {
        "bin_conf": np.array(per_bin_conf),
        "bin_acc":  np.array(per_bin_acc),
        "bin_frac": np.array(per_bin_frac),
        "bin_edges": bin_boundaries.numpy(),
    }


def ece_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    T: float = 1.0,
    n_bins: int = 15,
) -> Tuple[float, Dict[str, Any]]:
    """
    Convenience function: apply temperature T, compute softmax, then ECE.
    """
    probs = softmax_with_temperature(logits, T)
    return compute_ece(probs, labels, n_bins=n_bins)


# -----------------------------
# Reliability diagram
# -----------------------------
def plot_reliability_diagram(
    bin_conf: np.ndarray,
    bin_acc: np.ndarray,
    out_path: Path,
    title: str = "Reliability Diagram",
):
    """
    Save a reliability diagram figure to out_path.
    bin_conf, bin_acc: 1D numpy arrays of length n_bins
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5, 5))

    # Perfect calibration line
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect")

    # Our model's curve (only non-zero bins)
    ax.plot(bin_conf, bin_acc, marker="o", linestyle="-", label="Model")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# -----------------------------
# Temperature optimization
# -----------------------------
def optimize_temperature(
    logits: torch.Tensor,
    labels: torch.Tensor,
    n_bins: int = 15,
    max_iter: int = 50,
) -> Dict[str, Any]:
    """
    Fit a scalar temperature T on a validation set by minimizing NLL.

    logits: [N, C] (on any device)
    labels: [N]    (same device or will be moved)
    Returns a dict with:
      {
        "T": float,
        "ece_before": float,
        "ece_after": float,
        "stats_before": {...},
        "stats_after": {...},
      }
    """
    device = logits.device
    labels = labels.to(device)

    # Initial ECE with T=1
    ece_before, stats_before = ece_from_logits(logits, labels, T=1.0, n_bins=n_bins)

    # Temperature parameter (start at 1.0)
    T_param = nn.Parameter(torch.ones(1, device=device))
    optimizer = torch.optim.LBFGS([T_param], lr=0.01, max_iter=max_iter)

    nll_criterion = nn.CrossEntropyLoss()

    def _eval():
        optimizer.zero_grad()
        scaled_logits = logits / T_param
        loss = nll_criterion(scaled_logits, labels)
        loss.backward()
        return loss

    optimizer.step(_eval)

    T_opt = float(T_param.item())

    # ECE after calibration
    ece_after, stats_after = ece_from_logits(logits, labels, T=T_opt, n_bins=n_bins)

    return {
        "T": T_opt,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "stats_before": stats_before,
        "stats_after": stats_after,
    }

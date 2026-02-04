#!/usr/bin/env python3
"""
Test-Time Augmentation (TTA) for AutoScanAI
=============================================

Implements TTA at inference time to improve prediction robustness:
- Multi-scale inference (0.9x, 1.0x, 1.1x)
- Horizontal flip (optional, valid for brain MRI)
- Probability averaging across augmentations

Usage:
    from tta_inference import TTAPredictor

    predictor = TTAPredictor(model, scales=[0.9, 1.0, 1.1], use_flip=True)
    probs = predictor.predict(image_tensor)

Author: AutoScanAI Team
Date: January 2025
"""

import time
from typing import List, Tuple, Optional, Dict, Any
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
import numpy as np


class TTAPredictor:
    """
    Test-Time Augmentation predictor.

    Applies multiple augmentations at inference time and averages predictions.
    """

    def __init__(
        self,
        model: nn.Module,
        scales: List[float] = [0.9, 1.0, 1.1],
        use_flip: bool = True,
        img_size: int = 224,
        device: str = "cuda",
    ):
        """
        Initialize TTA predictor.

        Args:
            model: PyTorch model for inference
            scales: List of scale factors for multi-scale inference
            use_flip: Whether to include horizontal flip
            img_size: Target image size for model input
            device: Device to run inference on
        """
        self.model = model
        self.scales = scales
        self.use_flip = use_flip
        self.img_size = img_size
        self.device = device

        # Count number of augmentations
        self.n_augmentations = len(scales) * (2 if use_flip else 1)

        # Base normalization (same as training)
        self.normalize = T.Normalize(mean=[0.485], std=[0.229])

        self.model.eval()

    def _get_augmented_tensors(
        self,
        image: torch.Tensor,
    ) -> List[torch.Tensor]:
        """
        Generate all augmented versions of an image.

        Args:
            image: Input tensor (1, C, H, W) or (C, H, W)

        Returns:
            List of augmented tensors, each (1, C, img_size, img_size)
        """
        if image.dim() == 3:
            image = image.unsqueeze(0)

        augmented = []

        for scale in self.scales:
            # Calculate scaled size
            scaled_size = int(self.img_size * scale)

            # Resize to scaled size
            scaled = F.interpolate(
                image,
                size=(scaled_size, scaled_size),
                mode='bilinear',
                align_corners=False
            )

            # Center crop or pad to target size
            if scale > 1.0:
                # Center crop
                start = (scaled_size - self.img_size) // 2
                cropped = scaled[:, :, start:start+self.img_size, start:start+self.img_size]
            elif scale < 1.0:
                # Pad to target size
                pad_total = self.img_size - scaled_size
                pad_left = pad_total // 2
                pad_right = pad_total - pad_left
                cropped = F.pad(scaled, (pad_left, pad_right, pad_left, pad_right), mode='reflect')
            else:
                cropped = scaled

            augmented.append(cropped)

            # Add horizontal flip
            if self.use_flip:
                flipped = TF.hflip(cropped)
                augmented.append(flipped)

        return augmented

    @torch.no_grad()
    def predict(
        self,
        image: torch.Tensor,
        return_all: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """
        Predict with TTA.

        Args:
            image: Input tensor (1, C, H, W) or (C, H, W)
            return_all: If True, also return individual predictions

        Returns:
            averaged_probs: Averaged probabilities (1, num_classes)
            all_probs: List of individual predictions (if return_all=True)
        """
        # Get all augmented versions
        augmented_tensors = self._get_augmented_tensors(image)

        all_probs = []
        for aug_tensor in augmented_tensors:
            aug_tensor = aug_tensor.to(self.device)
            logits = self.model(aug_tensor)
            probs = F.softmax(logits, dim=1)
            all_probs.append(probs)

        # Average probabilities
        stacked = torch.stack(all_probs, dim=0)  # (n_aug, batch, classes)
        averaged_probs = stacked.mean(dim=0)  # (batch, classes)

        if return_all:
            return averaged_probs, all_probs
        return averaged_probs, None

    @torch.no_grad()
    def predict_batch(
        self,
        images: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict a batch of images with TTA.

        Args:
            images: Batch of images (B, C, H, W)

        Returns:
            averaged_probs: Averaged probabilities (B, num_classes)
        """
        batch_size = images.size(0)
        all_batch_probs = []

        for i in range(batch_size):
            probs, _ = self.predict(images[i:i+1])
            all_batch_probs.append(probs)

        return torch.cat(all_batch_probs, dim=0)


class TTAEvaluator:
    """Evaluate TTA performance vs baseline."""

    def __init__(
        self,
        model: nn.Module,
        scales: List[float] = [0.9, 1.0, 1.1],
        use_flip: bool = True,
        img_size: int = 224,
        device: str = "cuda",
    ):
        self.model = model
        self.scales = scales
        self.use_flip = use_flip
        self.img_size = img_size
        self.device = device

        self.tta_predictor = TTAPredictor(
            model, scales, use_flip, img_size, device
        )

        self.model.eval()

    @torch.no_grad()
    def evaluate(
        self,
        dataloader,
        class_names: List[str] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate both baseline and TTA predictions.

        Returns dict with metrics for both methods and timing info.
        """
        all_labels = []
        all_baseline_probs = []
        all_tta_probs = []

        baseline_times = []
        tta_times = []

        print(f"\nEvaluating TTA (scales={self.scales}, flip={self.use_flip})")
        print(f"Total augmentations per image: {self.tta_predictor.n_augmentations}")

        for images, labels in dataloader:
            images = images.to(self.device)
            all_labels.extend(labels.numpy())

            # Baseline prediction (single forward pass)
            start = time.perf_counter()
            baseline_logits = self.model(images)
            baseline_probs = F.softmax(baseline_logits, dim=1)
            baseline_times.append(time.perf_counter() - start)
            all_baseline_probs.extend(baseline_probs.cpu().numpy())

            # TTA prediction
            start = time.perf_counter()
            for i in range(images.size(0)):
                tta_probs, _ = self.tta_predictor.predict(images[i:i+1])
                all_tta_probs.append(tta_probs.cpu().numpy()[0])
            tta_times.append(time.perf_counter() - start)

        all_labels = np.array(all_labels)
        all_baseline_probs = np.array(all_baseline_probs)
        all_tta_probs = np.array(all_tta_probs)

        # Compute metrics
        results = {
            'baseline': self._compute_metrics(all_baseline_probs, all_labels),
            'tta': self._compute_metrics(all_tta_probs, all_labels),
            'timing': {
                'baseline_total_sec': sum(baseline_times),
                'tta_total_sec': sum(tta_times),
                'baseline_per_sample_ms': sum(baseline_times) / len(all_labels) * 1000,
                'tta_per_sample_ms': sum(tta_times) / len(all_labels) * 1000,
                'slowdown_factor': sum(tta_times) / sum(baseline_times),
            },
            'config': {
                'scales': self.scales,
                'use_flip': self.use_flip,
                'n_augmentations': self.tta_predictor.n_augmentations,
            }
        }

        return results

    def _compute_metrics(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
    ) -> Dict[str, float]:
        """Compute classification metrics."""
        preds = probs.argmax(axis=1)
        confidences = probs.max(axis=1)

        accuracy = (preds == labels).mean()

        # Balanced accuracy
        from sklearn.metrics import balanced_accuracy_score
        balanced_acc = balanced_accuracy_score(labels, preds)

        # ECE
        ece = self._compute_ece(probs, labels)

        # Mean confidence
        mean_conf = confidences.mean()

        # Per-class accuracy
        per_class_acc = {}
        for c in range(probs.shape[1]):
            mask = labels == c
            if mask.sum() > 0:
                per_class_acc[c] = (preds[mask] == labels[mask]).mean()

        return {
            'accuracy': float(accuracy),
            'balanced_accuracy': float(balanced_acc),
            'ece': float(ece),
            'mean_confidence': float(mean_conf),
            'per_class_accuracy': per_class_acc,
            'predictions': preds,
            'probabilities': probs,
        }

    def _compute_ece(
        self,
        probs: np.ndarray,
        labels: np.ndarray,
        n_bins: int = 15,
    ) -> float:
        """Compute Expected Calibration Error."""
        confidences = probs.max(axis=1)
        predictions = probs.argmax(axis=1)
        accuracies = (predictions == labels).astype(float)

        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        ece = 0.0

        for i in range(n_bins):
            in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
            prop_in_bin = in_bin.mean()

            if prop_in_bin > 0:
                avg_confidence = confidences[in_bin].mean()
                avg_accuracy = accuracies[in_bin].mean()
                ece += np.abs(avg_accuracy - avg_confidence) * prop_in_bin

        return ece


def evaluate_tta_on_dataset(
    model_path: Path,
    data_dir: Path,
    scales: List[float] = [0.9, 1.0, 1.1],
    use_flip: bool = True,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """
    Evaluate TTA on a test dataset.

    Args:
        model_path: Path to model checkpoint
        data_dir: Path to data directory (with Testing folder)
        scales: Scale factors for TTA
        use_flip: Whether to use horizontal flip
        batch_size: Batch size for evaluation

    Returns:
        Dictionary with evaluation results
    """
    import sys
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "src"))

    from model_factory import load_model
    from torchvision.datasets import ImageFolder
    from torch.utils.data import DataLoader

    # Device
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    print(f"Device: {device}")

    # Load model
    print(f"Loading model: {model_path.name}")
    model, temperature, backbone = load_model(
        model_path, num_classes=4, device=str(device)
    )
    print(f"  Backbone: {backbone}, Temperature: {temperature}")

    # Load test data
    test_dir = data_dir / "Testing"
    if not test_dir.exists():
        raise FileNotFoundError(f"Test directory not found: {test_dir}")

    transform = T.Compose([
        T.Grayscale(1),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229]),
    ])

    test_dataset = ImageFolder(str(test_dir), transform=transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    print(f"Test samples: {len(test_dataset)}")

    # Evaluate
    evaluator = TTAEvaluator(
        model, scales=scales, use_flip=use_flip, device=str(device)
    )
    results = evaluator.evaluate(test_loader)

    return results


def print_comparison(results: Dict[str, Any], class_names: List[str] = None):
    """Print formatted comparison of baseline vs TTA."""
    if class_names is None:
        class_names = ["glioma", "meningioma", "notumor", "pituitary"]

    baseline = results['baseline']
    tta = results['tta']
    timing = results['timing']
    config = results['config']

    print("\n" + "=" * 70)
    print("TEST-TIME AUGMENTATION (TTA) EVALUATION RESULTS")
    print("=" * 70)

    print(f"\nConfiguration:")
    print(f"  Scales: {config['scales']}")
    print(f"  Horizontal flip: {config['use_flip']}")
    print(f"  Total augmentations: {config['n_augmentations']}")

    print(f"\n{'Metric':<25} {'Baseline':<15} {'TTA':<15} {'Improvement':<15}")
    print("-" * 70)

    # Accuracy
    acc_diff = (tta['accuracy'] - baseline['accuracy']) * 100
    print(f"{'Accuracy':<25} {baseline['accuracy']*100:>12.2f}% {tta['accuracy']*100:>12.2f}% {acc_diff:>+12.2f}%")

    # Balanced accuracy
    bal_diff = (tta['balanced_accuracy'] - baseline['balanced_accuracy']) * 100
    print(f"{'Balanced Accuracy':<25} {baseline['balanced_accuracy']*100:>12.2f}% {tta['balanced_accuracy']*100:>12.2f}% {bal_diff:>+12.2f}%")

    # ECE
    ece_diff = (tta['ece'] - baseline['ece']) * 100
    print(f"{'ECE (calibration)':<25} {baseline['ece']*100:>12.2f}% {tta['ece']*100:>12.2f}% {ece_diff:>+12.2f}%")

    # Mean confidence
    conf_diff = (tta['mean_confidence'] - baseline['mean_confidence']) * 100
    print(f"{'Mean Confidence':<25} {baseline['mean_confidence']*100:>12.2f}% {tta['mean_confidence']*100:>12.2f}% {conf_diff:>+12.2f}%")

    print(f"\n{'Timing':<25} {'Value':<15}")
    print("-" * 40)
    print(f"{'Baseline (per sample)':<25} {timing['baseline_per_sample_ms']:>12.2f} ms")
    print(f"{'TTA (per sample)':<25} {timing['tta_per_sample_ms']:>12.2f} ms")
    print(f"{'Slowdown factor':<25} {timing['slowdown_factor']:>12.2f}x")

    print(f"\nPer-class Accuracy:")
    print("-" * 50)
    print(f"{'Class':<15} {'Baseline':<15} {'TTA':<15} {'Diff':<10}")
    for c, name in enumerate(class_names):
        base_acc = baseline['per_class_accuracy'].get(c, 0)
        tta_acc = tta['per_class_accuracy'].get(c, 0)
        diff = (tta_acc - base_acc) * 100
        print(f"{name:<15} {base_acc*100:>12.2f}% {tta_acc*100:>12.2f}% {diff:>+8.2f}%")

    print("\n" + "=" * 70)
    if acc_diff > 0:
        print(f"[IMPROVED] TTA improved accuracy by {acc_diff:.2f}%")
    elif acc_diff < 0:
        print(f"[DEGRADED] TTA decreased accuracy by {abs(acc_diff):.2f}%")
    else:
        print(f"[SAME] No change in accuracy")
    print(f"[RUNTIME] TTA is {timing['slowdown_factor']:.1f}x slower than baseline")
    print("=" * 70)


def main():
    """Main entry point for TTA evaluation."""
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate Test-Time Augmentation")
    parser.add_argument("--model", type=str, default=None,
                       help="Path to model checkpoint (default: calibrated baseline)")
    parser.add_argument("--scales", type=float, nargs="+", default=[0.9, 1.0, 1.1],
                       help="Scale factors for TTA")
    parser.add_argument("--no_flip", action="store_true",
                       help="Disable horizontal flip")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="Batch size for evaluation")
    parser.add_argument("--save_report", type=str, default=None,
                       help="Path to save JSON report")

    args = parser.parse_args()

    ROOT = Path(__file__).resolve().parents[1]
    data_dir = ROOT / "data"

    # Default model
    if args.model is None:
        model_path = ROOT / "models" / "autoscanai_resnet18_maxwell_aug_ft_calibrated.pth"
    else:
        model_path = Path(args.model)

    if not model_path.exists():
        print(f"Error: Model not found: {model_path}")
        return

    # Run evaluation
    results = evaluate_tta_on_dataset(
        model_path=model_path,
        data_dir=data_dir,
        scales=args.scales,
        use_flip=not args.no_flip,
        batch_size=args.batch_size,
    )

    # Print comparison
    print_comparison(results)

    # Save report
    if args.save_report:
        import json
        report_path = Path(args.save_report)

        # Remove numpy arrays for JSON serialization
        report = {
            'model': str(model_path),
            'baseline': {
                'accuracy': results['baseline']['accuracy'],
                'balanced_accuracy': results['baseline']['balanced_accuracy'],
                'ece': results['baseline']['ece'],
                'mean_confidence': results['baseline']['mean_confidence'],
                'per_class_accuracy': {
                    k: float(v) for k, v in results['baseline']['per_class_accuracy'].items()
                },
            },
            'tta': {
                'accuracy': results['tta']['accuracy'],
                'balanced_accuracy': results['tta']['balanced_accuracy'],
                'ece': results['tta']['ece'],
                'mean_confidence': results['tta']['mean_confidence'],
                'per_class_accuracy': {
                    k: float(v) for k, v in results['tta']['per_class_accuracy'].items()
                },
            },
            'timing': results['timing'],
            'config': results['config'],
        }

        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()

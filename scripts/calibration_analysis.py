#!/usr/bin/env python3
"""
Calibration Analysis: Reliability Diagrams and ECE

Compare calibration for:
- Original (single-pass) inference
- Ensemble (multi-preprocessing) inference
- ROI-refined (two-stage) inference

Separate analysis by:
- Training-like images (high contrast, clean)
- DICOM-like images (edge-blurred, varied)

Outputs:
- Reliability diagrams
- ECE (Expected Calibration Error)
- Summary table

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
from collections import defaultdict
import argparse

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


class DiverseModel(nn.Module):
    """Diverse-trained model architecture."""
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


class GradCAM:
    """GradCAM for ROI extraction."""
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor, target_class=None):
        self.model.zero_grad()
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1)

        one_hot = torch.zeros_like(output)
        for i, tc in enumerate(target_class):
            one_hot[i, tc] = 1
        output.backward(gradient=one_hot, retain_graph=True)

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode='bilinear', align_corners=False)

        cam_min = cam.view(cam.size(0), -1).min(dim=1)[0].view(-1, 1, 1, 1)
        cam_max = cam.view(cam.size(0), -1).max(dim=1)[0].view(-1, 1, 1, 1)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return cam.squeeze(1), output


def compute_ece(confidences, accuracies, n_bins=15):
    """
    Compute Expected Calibration Error.

    Args:
        confidences: Array of prediction confidences
        accuracies: Array of correctness (0 or 1)
        n_bins: Number of bins

    Returns:
        ECE value, bin_data for plotting
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    bin_data = []

    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.mean()

        if prop_in_bin > 0:
            avg_confidence = confidences[in_bin].mean()
            avg_accuracy = accuracies[in_bin].mean()
            ece += np.abs(avg_accuracy - avg_confidence) * prop_in_bin
            bin_data.append({
                'lower': bin_lower,
                'upper': bin_upper,
                'confidence': avg_confidence,
                'accuracy': avg_accuracy,
                'count': in_bin.sum()
            })
        else:
            bin_data.append({
                'lower': bin_lower,
                'upper': bin_upper,
                'confidence': (bin_lower + bin_upper) / 2,
                'accuracy': 0,
                'count': 0
            })

    return ece, bin_data


def compute_mce(confidences, accuracies, n_bins=15):
    """Compute Maximum Calibration Error."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    mce = 0.0

    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)

        if in_bin.sum() > 0:
            avg_confidence = confidences[in_bin].mean()
            avg_accuracy = accuracies[in_bin].mean()
            mce = max(mce, np.abs(avg_accuracy - avg_confidence))

    return mce


def is_dicom_like(image_np):
    """
    Detect if image looks more DICOM-like (blurry edges, lower contrast).

    Returns True if image appears DICOM-like, False if training-like.
    """
    # Compute edge strength using Sobel
    sobelx = cv2.Sobel(image_np, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(image_np, cv2.CV_64F, 0, 1, ksize=3)
    edge_magnitude = np.sqrt(sobelx**2 + sobely**2)

    # Compute contrast
    contrast = image_np.std()

    # DICOM-like: lower edge strength, potentially lower contrast
    edge_score = edge_magnitude.mean()

    # Threshold based on typical training images
    # Training images typically have sharper edges
    return edge_score < 30 or contrast < 50


def apply_edge_blur(image, level='light'):
    """Apply edge blur to simulate DICOM-like images."""
    if level == 'light':
        sigma = 0.5
        d = 5
    elif level == 'medium':
        sigma = 1.0
        d = 9
    else:  # heavy
        sigma = 1.5
        d = 11

    # Bilateral filter preserves structure while blurring edges
    blurred = cv2.bilateralFilter(image.astype(np.uint8), d, 75, 75)

    # Additional light Gaussian
    blurred = cv2.GaussianBlur(blurred, (3, 3), sigma)

    return blurred


class InferenceMethods:
    """Collection of inference methods to compare."""

    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.gradcam = GradCAM(model, model.backbone.layer4[-1])

        self.preprocess_fns = {
            'original': lambda x: x,
            'histeq': lambda x: cv2.equalizeHist(x.astype(np.uint8)),
            'clahe': lambda x: cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(x.astype(np.uint8)),
            'blur': lambda x: cv2.GaussianBlur(x.astype(np.uint8), (3, 3), 0.5),
        }

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

    def _to_tensor(self, img_np):
        """Convert numpy image to tensor."""
        img_rgb = np.stack([img_np] * 3, axis=-1)
        pil = Image.fromarray(img_rgb.astype(np.uint8))
        return self.transform(pil).unsqueeze(0).to(self.device)

    def original_inference(self, img_np):
        """Single-pass inference on original image."""
        tensor = self._to_tensor(img_np)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1)

        pred = probs.argmax(dim=1).item()
        conf = probs.max(dim=1)[0].item()

        return pred, conf, probs.cpu().numpy()[0]

    def ensemble_inference(self, img_np):
        """Multi-preprocessing ensemble inference."""
        all_probs = []

        with torch.no_grad():
            for name, preprocess_fn in self.preprocess_fns.items():
                processed = preprocess_fn(img_np)
                tensor = self._to_tensor(processed)
                logits = self.model(tensor)
                probs = F.softmax(logits, dim=1)
                all_probs.append(probs.cpu().numpy()[0])

        # Entropy-weighted averaging
        weights = []
        for p in all_probs:
            entropy = -np.sum(p * np.log(p + 1e-10))
            weight = 1.0 / (entropy + 1e-10)
            weights.append(weight)

        weights = np.array(weights)
        weights = weights / weights.sum()

        ensemble_probs = np.zeros(4)
        for w, p in zip(weights, all_probs):
            ensemble_probs += w * p

        pred = ensemble_probs.argmax()
        conf = ensemble_probs.max()

        return pred, conf, ensemble_probs

    def roi_inference(self, img_np):
        """Two-stage ROI-refined inference."""
        tensor = self._to_tensor(img_np)

        # Stage 1: Full image + GradCAM
        with torch.enable_grad():
            cam, logits = self.gradcam.generate(tensor)

        probs_full = F.softmax(logits, dim=1).detach()
        cam_np = cam.cpu().numpy()[0]

        # Extract ROI from top 20% activation
        threshold = np.percentile(cam_np, 80)
        roi_mask = (cam_np > threshold).astype(np.uint8)

        # Find bounding box
        coords = np.where(roi_mask > 0)
        if len(coords[0]) > 0:
            y_min, y_max = coords[0].min(), coords[0].max()
            x_min, x_max = coords[1].min(), coords[1].max()

            # Add padding
            pad = 10
            y_min = max(0, y_min - pad)
            y_max = min(223, y_max + pad)
            x_min = max(0, x_min - pad)
            x_max = min(223, x_max + pad)

            # Crop and resize ROI
            img_resized = cv2.resize(img_np, (224, 224))
            roi_crop = img_resized[y_min:y_max+1, x_min:x_max+1]
            roi_resized = cv2.resize(roi_crop, (224, 224))

            # Stage 2: ROI classification
            roi_tensor = self._to_tensor(roi_resized)
            with torch.no_grad():
                roi_logits = self.model(roi_tensor)
                probs_roi = F.softmax(roi_logits, dim=1)
        else:
            probs_roi = probs_full

        # Aggregate: 0.6 * full + 0.4 * roi
        probs_combined = 0.6 * probs_full.cpu().numpy()[0] + 0.4 * probs_roi.cpu().numpy()[0]

        pred = probs_combined.argmax()
        conf = probs_combined.max()

        return pred, conf, probs_combined


def run_calibration_analysis(model, data_dir, device, create_dicom_variants=True):
    """Run calibration analysis for all methods and domains."""

    inference = InferenceMethods(model, device)

    # Collect samples
    samples = []
    data_dir = Path(data_dir)

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = data_dir / cls_name
        if cls_dir.exists():
            for img_path in cls_dir.glob('*.jpg'):
                samples.append((img_path, cls_idx))

    print(f"Loaded {len(samples)} samples")

    # Results storage
    results = {
        'original': {'training': defaultdict(list), 'dicom': defaultdict(list)},
        'ensemble': {'training': defaultdict(list), 'dicom': defaultdict(list)},
        'roi': {'training': defaultdict(list), 'dicom': defaultdict(list)},
    }

    for img_path, label in tqdm(samples, desc="Analyzing"):
        img = np.array(Image.open(img_path).convert('L'))
        img = cv2.resize(img, (224, 224))
        img_eq = cv2.equalizeHist(img)

        # Process training-like version
        for method_name, method_fn in [
            ('original', inference.original_inference),
            ('ensemble', inference.ensemble_inference),
            ('roi', inference.roi_inference),
        ]:
            pred, conf, probs = method_fn(img_eq)
            correct = int(pred == label)

            results[method_name]['training']['confidences'].append(conf)
            results[method_name]['training']['accuracies'].append(correct)
            results[method_name]['training']['predictions'].append(pred)
            results[method_name]['training']['labels'].append(label)

        # Process DICOM-like version (edge-blurred)
        if create_dicom_variants:
            img_dicom = apply_edge_blur(img_eq, level='light')

            for method_name, method_fn in [
                ('original', inference.original_inference),
                ('ensemble', inference.ensemble_inference),
                ('roi', inference.roi_inference),
            ]:
                pred, conf, probs = method_fn(img_dicom)
                correct = int(pred == label)

                results[method_name]['dicom']['confidences'].append(conf)
                results[method_name]['dicom']['accuracies'].append(correct)
                results[method_name]['dicom']['predictions'].append(pred)
                results[method_name]['dicom']['labels'].append(label)

    # Convert to numpy arrays
    for method in results:
        for domain in results[method]:
            for key in results[method][domain]:
                results[method][domain][key] = np.array(results[method][domain][key])

    return results


def plot_reliability_diagram(confidences, accuracies, title, ax, n_bins=15):
    """Plot reliability diagram on given axis."""
    ece, bin_data = compute_ece(confidences, accuracies, n_bins)

    # Plot bars
    bin_centers = []
    bin_accs = []
    bin_counts = []

    for bd in bin_data:
        center = (bd['lower'] + bd['upper']) / 2
        bin_centers.append(center)
        bin_accs.append(bd['accuracy'])
        bin_counts.append(bd['count'])

    # Bar plot
    width = 1.0 / n_bins * 0.8
    bars = ax.bar(bin_centers, bin_accs, width=width, alpha=0.7,
                  color='steelblue', edgecolor='black', label='Accuracy')

    # Perfect calibration line
    ax.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect calibration')

    # Gap shading
    for center, acc in zip(bin_centers, bin_accs):
        if acc > 0:
            ax.fill_between([center - width/2, center + width/2],
                          [acc, acc], [center, center],
                          alpha=0.2, color='red')

    ax.set_xlabel('Confidence')
    ax.set_ylabel('Accuracy')
    ax.set_title(f'{title}\nECE: {ece:.3f}')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc='upper left')
    ax.set_aspect('equal')


def create_calibration_report(results, save_dir):
    """Create comprehensive calibration report."""

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. Reliability diagrams (2x3 grid)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    methods = ['original', 'ensemble', 'roi']
    method_names = ['Original\n(Single-Pass)', 'Ensemble\n(Multi-Preprocess)', 'ROI-Refined\n(Two-Stage)']
    domains = ['training', 'dicom']
    domain_names = ['Training-Like', 'DICOM-Like']

    for i, domain in enumerate(domains):
        for j, (method, method_name) in enumerate(zip(methods, method_names)):
            ax = axes[i, j]
            data = results[method][domain]

            title = f'{method_name}\n{domain_names[i]} Images'
            plot_reliability_diagram(
                data['confidences'],
                data['accuracies'],
                title, ax
            )

    plt.suptitle('Calibration Analysis: Reliability Diagrams', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_dir / 'reliability_diagrams.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: reliability_diagrams.png")

    # 2. Summary table
    summary_data = []

    for method in methods:
        for domain in domains:
            data = results[method][domain]

            confs = data['confidences']
            accs = data['accuracies']

            ece, _ = compute_ece(confs, accs)
            mce = compute_mce(confs, accs)
            accuracy = accs.mean()
            avg_conf = confs.mean()

            summary_data.append({
                'Method': method.capitalize(),
                'Domain': domain.capitalize(),
                'Accuracy': accuracy,
                'Avg Confidence': avg_conf,
                'ECE': ece,
                'MCE': mce,
                'Overconfident': avg_conf > accuracy,
            })

    # 3. Summary visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # ECE comparison
    ax1 = axes[0]
    x = np.arange(len(methods))
    width = 0.35

    ece_training = [results[m]['training']['confidences'].mean() for m in methods]
    ece_dicom = [results[m]['dicom']['confidences'].mean() for m in methods]

    # Compute ECE for each
    ece_training = []
    ece_dicom = []
    for m in methods:
        e1, _ = compute_ece(results[m]['training']['confidences'], results[m]['training']['accuracies'])
        e2, _ = compute_ece(results[m]['dicom']['confidences'], results[m]['dicom']['accuracies'])
        ece_training.append(e1)
        ece_dicom.append(e2)

    bars1 = ax1.bar(x - width/2, ece_training, width, label='Training-Like', color='steelblue')
    bars2 = ax1.bar(x + width/2, ece_dicom, width, label='DICOM-Like', color='coral')

    ax1.set_ylabel('ECE (lower is better)')
    ax1.set_title('Expected Calibration Error', fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(['Original', 'Ensemble', 'ROI'])
    ax1.legend()

    for bar in bars1 + bars2:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{bar.get_height():.3f}', ha='center', fontsize=9)

    # Accuracy comparison
    ax2 = axes[1]
    acc_training = [results[m]['training']['accuracies'].mean() * 100 for m in methods]
    acc_dicom = [results[m]['dicom']['accuracies'].mean() * 100 for m in methods]

    bars1 = ax2.bar(x - width/2, acc_training, width, label='Training-Like', color='steelblue')
    bars2 = ax2.bar(x + width/2, acc_dicom, width, label='DICOM-Like', color='coral')

    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Classification Accuracy', fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(['Original', 'Ensemble', 'ROI'])
    ax2.legend()
    ax2.set_ylim(0, 100)

    for bar in bars1 + bars2:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{bar.get_height():.1f}%', ha='center', fontsize=9)

    # Confidence vs Accuracy gap
    ax3 = axes[2]

    conf_training = [results[m]['training']['confidences'].mean() * 100 for m in methods]
    conf_dicom = [results[m]['dicom']['confidences'].mean() * 100 for m in methods]

    gap_training = [c - a for c, a in zip(conf_training, acc_training)]
    gap_dicom = [c - a for c, a in zip(conf_dicom, acc_dicom)]

    bars1 = ax3.bar(x - width/2, gap_training, width, label='Training-Like',
                   color='steelblue' if gap_training[0] < 0 else 'tomato')
    bars2 = ax3.bar(x + width/2, gap_dicom, width, label='DICOM-Like',
                   color='coral')

    ax3.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax3.set_ylabel('Confidence - Accuracy (%)')
    ax3.set_title('Calibration Gap\n(+ overconfident, - underconfident)', fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(['Original', 'Ensemble', 'ROI'])
    ax3.legend()

    for bar in bars1:
        y_pos = bar.get_height() + 0.5 if bar.get_height() > 0 else bar.get_height() - 1.5
        ax3.text(bar.get_x() + bar.get_width()/2, y_pos,
                f'{bar.get_height():+.1f}', ha='center', fontsize=9)
    for bar in bars2:
        y_pos = bar.get_height() + 0.5 if bar.get_height() > 0 else bar.get_height() - 1.5
        ax3.text(bar.get_x() + bar.get_width()/2, y_pos,
                f'{bar.get_height():+.1f}', ha='center', fontsize=9)

    plt.suptitle('Calibration Summary', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_dir / 'calibration_summary.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: calibration_summary.png")

    # 4. Print summary table
    print("\n" + "=" * 80)
    print("CALIBRATION SUMMARY TABLE")
    print("=" * 80)
    print(f"{'Method':<12} {'Domain':<12} {'Accuracy':<10} {'Avg Conf':<10} {'ECE':<8} {'MCE':<8}")
    print("-" * 80)

    for row in summary_data:
        print(f"{row['Method']:<12} {row['Domain']:<12} {row['Accuracy']*100:>8.1f}% "
              f"{row['Avg Confidence']*100:>8.1f}% {row['ECE']:>7.3f} {row['MCE']:>7.3f}")

    return summary_data


def main():
    parser = argparse.ArgumentParser(description='Calibration Analysis')
    parser.add_argument('--model', default='models/autoscanai_diverse_trained.pth',
                       help='Model checkpoint path')
    parser.add_argument('--data', default='data/Testing',
                       help='Test data directory')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 70)
    print("CALIBRATION ANALYSIS: ECE AND RELIABILITY DIAGRAMS")
    print("=" * 70)
    print(f"\nDevice: {device}")

    # Load model
    model_path = ROOT / args.model
    print(f"Loading model: {model_path.name}")

    model = DiverseModel(num_classes=4)
    checkpoint = torch.load(str(model_path), map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model = model.to(device)
    model.eval()

    # Run analysis
    print("\nRunning calibration analysis...")
    results = run_calibration_analysis(model, ROOT / args.data, device)

    # Create report
    save_dir = ROOT / 'docs' / 'dicom_pipeline'
    summary = create_calibration_report(results, save_dir)

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)

    return 0


if __name__ == '__main__':
    sys.exit(main())

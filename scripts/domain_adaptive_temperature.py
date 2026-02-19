#!/usr/bin/env python3
"""
Domain-Adaptive Temperature Scaling

Learn separate temperature scalars for:
- Training-like domain (high contrast, sharp edges)
- DICOM-like domain (lower contrast, blurry edges)

Apply dynamically based on adaptive domain detection.

Measure ECE and confidence-accuracy alignment.

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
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


class DomainDetector:
    """
    Detect whether an image is training-like or DICOM-like.

    Uses multiple features:
    - Edge sharpness (Sobel gradient magnitude)
    - Contrast (standard deviation)
    - Histogram characteristics
    """

    def __init__(self, edge_threshold=35, contrast_threshold=55):
        self.edge_threshold = edge_threshold
        self.contrast_threshold = contrast_threshold

        # Learned thresholds (will be calibrated)
        self.calibrated = False

    def compute_features(self, image_np):
        """Compute domain detection features."""
        # Ensure uint8
        if image_np.dtype != np.uint8:
            image_np = (image_np * 255).astype(np.uint8)

        # Edge sharpness
        sobelx = cv2.Sobel(image_np, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(image_np, cv2.CV_64F, 0, 1, ksize=3)
        edge_magnitude = np.sqrt(sobelx**2 + sobely**2)
        edge_score = edge_magnitude.mean()

        # Contrast
        contrast = image_np.std()

        # Histogram entropy
        hist, _ = np.histogram(image_np, bins=256, range=(0, 256))
        hist = hist / hist.sum()
        hist = hist[hist > 0]
        entropy = -np.sum(hist * np.log2(hist))

        # Laplacian variance (sharpness)
        laplacian = cv2.Laplacian(image_np, cv2.CV_64F)
        laplacian_var = laplacian.var()

        return {
            'edge_score': edge_score,
            'contrast': contrast,
            'entropy': entropy,
            'laplacian_var': laplacian_var,
        }

    def detect_domain(self, image_np):
        """
        Detect domain and return confidence score.

        Returns:
            domain: 'training' or 'dicom'
            confidence: float in [0, 1]
        """
        features = self.compute_features(image_np)

        # Simple rule-based detection
        # Training-like: high edge score, high contrast
        # DICOM-like: lower edge score, potentially lower contrast

        training_score = 0.0

        if features['edge_score'] > self.edge_threshold:
            training_score += 0.4
        if features['contrast'] > self.contrast_threshold:
            training_score += 0.3
        if features['laplacian_var'] > 500:
            training_score += 0.3

        dicom_score = 1.0 - training_score

        if training_score > dicom_score:
            return 'training', training_score
        else:
            return 'dicom', dicom_score

    def get_domain_weight(self, image_np):
        """
        Get soft domain weight for interpolation.

        Returns weight in [0, 1] where:
        - 0 = pure DICOM-like
        - 1 = pure training-like
        """
        features = self.compute_features(image_np)

        # Normalize features to [0, 1]
        edge_norm = np.clip(features['edge_score'] / 50, 0, 1)
        contrast_norm = np.clip(features['contrast'] / 70, 0, 1)
        laplacian_norm = np.clip(features['laplacian_var'] / 1000, 0, 1)

        # Weighted combination
        weight = 0.4 * edge_norm + 0.35 * contrast_norm + 0.25 * laplacian_norm

        return weight


class TemperatureScaler:
    """
    Temperature scaling for calibration.
    """

    def __init__(self):
        self.temperature = 1.0

    def fit(self, logits, labels):
        """
        Find optimal temperature using grid search NLL minimization.

        Args:
            logits: Model logits (N, C)
            labels: Ground truth labels (N,)
        """
        logits = torch.tensor(logits, dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.long)

        def nll_loss(T):
            scaled_logits = logits / T
            loss = F.cross_entropy(scaled_logits, labels)
            return loss.item()

        # Grid search for optimal temperature
        best_T = 1.0
        best_loss = float('inf')

        for T in np.linspace(0.1, 5.0, 100):
            loss = nll_loss(T)
            if loss < best_loss:
                best_loss = loss
                best_T = T

        # Fine-grained search around best
        for T in np.linspace(max(0.1, best_T - 0.5), best_T + 0.5, 50):
            loss = nll_loss(T)
            if loss < best_loss:
                best_loss = loss
                best_T = T

        self.temperature = best_T

        return self.temperature

    def scale(self, logits):
        """Apply temperature scaling to logits."""
        return logits / self.temperature


class DomainAdaptiveTemperatureScaler:
    """
    Domain-adaptive temperature scaling.

    Learns separate temperatures for training-like and DICOM-like domains,
    then interpolates based on detected domain.
    """

    def __init__(self):
        self.temp_training = 1.0
        self.temp_dicom = 1.0
        self.domain_detector = DomainDetector()
        self.fitted = False

    def fit(self, logits_training, labels_training, logits_dicom, labels_dicom):
        """
        Fit separate temperatures for each domain.
        """
        # Fit training domain
        scaler_training = TemperatureScaler()
        self.temp_training = scaler_training.fit(logits_training, labels_training)

        # Fit DICOM domain
        scaler_dicom = TemperatureScaler()
        self.temp_dicom = scaler_dicom.fit(logits_dicom, labels_dicom)

        self.fitted = True

        print(f"Fitted temperatures:")
        print(f"  Training domain: {self.temp_training:.4f}")
        print(f"  DICOM domain: {self.temp_dicom:.4f}")

        return self.temp_training, self.temp_dicom

    def get_temperature(self, image_np):
        """
        Get interpolated temperature based on domain detection.
        """
        if not self.fitted:
            return 1.0

        # Get soft domain weight
        weight = self.domain_detector.get_domain_weight(image_np)

        # Interpolate temperature
        temperature = weight * self.temp_training + (1 - weight) * self.temp_dicom

        return temperature

    def scale(self, logits, image_np):
        """
        Apply domain-adaptive temperature scaling.
        """
        temperature = self.get_temperature(image_np)
        return logits / temperature


def compute_ece(confidences, accuracies, n_bins=15):
    """Compute Expected Calibration Error."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0

    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.mean()

        if prop_in_bin > 0:
            avg_confidence = confidences[in_bin].mean()
            avg_accuracy = accuracies[in_bin].mean()
            ece += np.abs(avg_accuracy - avg_confidence) * prop_in_bin

    return ece


def apply_edge_blur(image, level='light'):
    """Apply edge blur to simulate DICOM-like images."""
    if level == 'light':
        sigma = 0.5
        d = 5
    elif level == 'medium':
        sigma = 1.0
        d = 9
    else:
        sigma = 1.5
        d = 11

    blurred = cv2.bilateralFilter(image.astype(np.uint8), d, 75, 75)
    blurred = cv2.GaussianBlur(blurred, (3, 3), sigma)

    return blurred


def main():
    parser = argparse.ArgumentParser(description='Domain-Adaptive Temperature Scaling')
    parser.add_argument('--model', default='models/autoscanai_diverse_trained.pth',
                       help='Model checkpoint path')
    parser.add_argument('--data', default='data/Testing',
                       help='Test data directory')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 70)
    print("DOMAIN-ADAPTIVE TEMPERATURE SCALING")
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

    # Setup transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    def to_tensor(img_np):
        img_rgb = np.stack([img_np] * 3, axis=-1)
        pil = Image.fromarray(img_rgb.astype(np.uint8))
        return transform(pil).unsqueeze(0).to(device)

    # Collect samples
    data_dir = Path(ROOT / args.data)
    samples = []

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = data_dir / cls_name
        if cls_dir.exists():
            for img_path in cls_dir.glob('*.jpg'):
                samples.append((img_path, cls_idx))

    print(f"Loaded {len(samples)} samples")

    # Split into calibration and test sets
    np.random.seed(42)
    indices = np.random.permutation(len(samples))
    n_cal = len(samples) // 3

    cal_indices = indices[:n_cal]
    test_indices = indices[n_cal:]

    print(f"Calibration set: {len(cal_indices)} samples")
    print(f"Test set: {len(test_indices)} samples")

    # Collect calibration data for both domains
    print("\nCollecting calibration data...")

    logits_training_cal = []
    labels_training_cal = []
    logits_dicom_cal = []
    labels_dicom_cal = []

    for idx in tqdm(cal_indices, desc="Calibration"):
        img_path, label = samples[idx]
        img = np.array(Image.open(img_path).convert('L'))
        img = cv2.resize(img, (224, 224))
        img_eq = cv2.equalizeHist(img)

        # Training-like
        tensor = to_tensor(img_eq)
        with torch.no_grad():
            logits = model(tensor)
        logits_training_cal.append(logits.cpu().numpy()[0])
        labels_training_cal.append(label)

        # DICOM-like
        img_dicom = apply_edge_blur(img_eq, level='light')
        tensor = to_tensor(img_dicom)
        with torch.no_grad():
            logits = model(tensor)
        logits_dicom_cal.append(logits.cpu().numpy()[0])
        labels_dicom_cal.append(label)

    logits_training_cal = np.array(logits_training_cal)
    labels_training_cal = np.array(labels_training_cal)
    logits_dicom_cal = np.array(logits_dicom_cal)
    labels_dicom_cal = np.array(labels_dicom_cal)

    # Fit domain-adaptive temperature scaler
    print("\nFitting temperature scalers...")
    scaler = DomainAdaptiveTemperatureScaler()
    scaler.fit(logits_training_cal, labels_training_cal, logits_dicom_cal, labels_dicom_cal)

    # Also fit a single global temperature for comparison
    all_logits = np.vstack([logits_training_cal, logits_dicom_cal])
    all_labels = np.concatenate([labels_training_cal, labels_dicom_cal])
    global_scaler = TemperatureScaler()
    temp_global = global_scaler.fit(all_logits, all_labels)
    print(f"  Global temperature: {temp_global:.4f}")

    # Evaluate on test set
    print("\nEvaluating on test set...")

    results = {
        'uncalibrated': {'training': [], 'dicom': []},
        'global_temp': {'training': [], 'dicom': []},
        'domain_adaptive': {'training': [], 'dicom': []},
    }

    for idx in tqdm(test_indices, desc="Testing"):
        img_path, label = samples[idx]
        img = np.array(Image.open(img_path).convert('L'))
        img = cv2.resize(img, (224, 224))
        img_eq = cv2.equalizeHist(img)

        # Training-like domain
        tensor = to_tensor(img_eq)
        with torch.no_grad():
            logits = model(tensor).cpu().numpy()[0]

        # Uncalibrated
        probs_uncal = F.softmax(torch.tensor(logits), dim=0).numpy()
        pred = probs_uncal.argmax()
        conf = probs_uncal.max()
        correct = int(pred == label)
        results['uncalibrated']['training'].append((conf, correct))

        # Global temperature
        probs_global = F.softmax(torch.tensor(logits / temp_global), dim=0).numpy()
        conf = probs_global.max()
        results['global_temp']['training'].append((conf, correct))

        # Domain-adaptive
        temp_adaptive = scaler.get_temperature(img_eq)
        probs_adaptive = F.softmax(torch.tensor(logits / temp_adaptive), dim=0).numpy()
        conf = probs_adaptive.max()
        results['domain_adaptive']['training'].append((conf, correct))

        # DICOM-like domain
        img_dicom = apply_edge_blur(img_eq, level='light')
        tensor = to_tensor(img_dicom)
        with torch.no_grad():
            logits = model(tensor).cpu().numpy()[0]

        # Uncalibrated
        probs_uncal = F.softmax(torch.tensor(logits), dim=0).numpy()
        pred = probs_uncal.argmax()
        conf = probs_uncal.max()
        correct = int(pred == label)
        results['uncalibrated']['dicom'].append((conf, correct))

        # Global temperature
        probs_global = F.softmax(torch.tensor(logits / temp_global), dim=0).numpy()
        conf = probs_global.max()
        results['global_temp']['dicom'].append((conf, correct))

        # Domain-adaptive
        temp_adaptive = scaler.get_temperature(img_dicom)
        probs_adaptive = F.softmax(torch.tensor(logits / temp_adaptive), dim=0).numpy()
        conf = probs_adaptive.max()
        results['domain_adaptive']['dicom'].append((conf, correct))

    # Compute metrics
    print("\n" + "=" * 70)
    print("CALIBRATION RESULTS")
    print("=" * 70)

    summary = []

    for method_name in ['uncalibrated', 'global_temp', 'domain_adaptive']:
        for domain in ['training', 'dicom']:
            data = results[method_name][domain]
            confs = np.array([d[0] for d in data])
            accs = np.array([d[1] for d in data])

            accuracy = accs.mean()
            avg_conf = confs.mean()
            ece = compute_ece(confs, accs)
            conf_acc_gap = avg_conf - accuracy

            summary.append({
                'method': method_name,
                'domain': domain,
                'accuracy': accuracy,
                'avg_conf': avg_conf,
                'ece': ece,
                'gap': conf_acc_gap,
            })

    # Print summary table
    print(f"\n{'Method':<20} {'Domain':<10} {'Accuracy':<10} {'Avg Conf':<10} {'ECE':<8} {'Gap':<10}")
    print("-" * 70)

    for row in summary:
        print(f"{row['method']:<20} {row['domain']:<10} {row['accuracy']*100:>8.1f}% "
              f"{row['avg_conf']*100:>8.1f}% {row['ece']:>7.3f} {row['gap']*100:>+8.1f}%")

    # Create visualization
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    methods = ['uncalibrated', 'global_temp', 'domain_adaptive']
    method_names = ['Uncalibrated', 'Global Temperature', 'Domain-Adaptive']
    domains = ['training', 'dicom']

    for i, domain in enumerate(domains):
        for j, (method, method_name) in enumerate(zip(methods, method_names)):
            ax = axes[i, j]
            data = results[method][domain]
            confs = np.array([d[0] for d in data])
            accs = np.array([d[1] for d in data])

            # Reliability diagram
            n_bins = 10
            bin_boundaries = np.linspace(0, 1, n_bins + 1)
            bin_lowers = bin_boundaries[:-1]
            bin_uppers = bin_boundaries[1:]

            bin_centers = []
            bin_accs = []

            for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
                in_bin = (confs > bin_lower) & (confs <= bin_upper)
                if in_bin.sum() > 0:
                    bin_centers.append((bin_lower + bin_upper) / 2)
                    bin_accs.append(accs[in_bin].mean())

            if bin_centers:
                ax.bar(bin_centers, bin_accs, width=0.08, alpha=0.7,
                      color='steelblue', edgecolor='black')

            ax.plot([0, 1], [0, 1], 'r--', linewidth=2)
            ax.set_xlabel('Confidence')
            ax.set_ylabel('Accuracy')

            ece = compute_ece(confs, accs)
            domain_label = 'Training-Like' if domain == 'training' else 'DICOM-Like'
            ax.set_title(f'{method_name}\n{domain_label} (ECE: {ece:.3f})')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_aspect('equal')

    plt.suptitle('Domain-Adaptive Temperature Scaling: Reliability Diagrams',
                fontsize=14, fontweight='bold')
    plt.tight_layout()

    save_path = ROOT / 'docs' / 'dicom_pipeline' / 'domain_adaptive_temperature.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nSaved: {save_path}")

    # ECE improvement summary
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(methods))
    width = 0.35

    ece_training = [s['ece'] for s in summary if s['domain'] == 'training']
    ece_dicom = [s['ece'] for s in summary if s['domain'] == 'dicom']

    bars1 = ax.bar(x - width/2, ece_training, width, label='Training-Like', color='steelblue')
    bars2 = ax.bar(x + width/2, ece_dicom, width, label='DICOM-Like', color='coral')

    ax.set_ylabel('ECE (lower is better)')
    ax.set_title('ECE Comparison: Temperature Scaling Methods', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(method_names)
    ax.legend()

    for bar in bars1 + bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
               f'{bar.get_height():.3f}', ha='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(ROOT / 'docs' / 'dicom_pipeline' / 'temperature_scaling_ece.png',
               dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: temperature_scaling_ece.png")

    # Print key insights
    print("\n" + "=" * 70)
    print("KEY INSIGHTS")
    print("=" * 70)

    ece_improvement_training = ece_training[0] - ece_training[2]
    ece_improvement_dicom = ece_dicom[0] - ece_dicom[2]

    print(f"\nTemperatures learned:")
    print(f"  Training domain: {scaler.temp_training:.4f}")
    print(f"  DICOM domain: {scaler.temp_dicom:.4f}")
    print(f"  Global: {temp_global:.4f}")

    print(f"\nECE improvement with domain-adaptive scaling:")
    print(f"  Training-like: {ece_improvement_training*100:+.2f}% absolute")
    print(f"  DICOM-like: {ece_improvement_dicom*100:+.2f}% absolute")

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)

    return 0


if __name__ == '__main__':
    sys.exit(main())

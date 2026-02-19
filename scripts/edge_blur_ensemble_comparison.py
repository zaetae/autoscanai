#!/usr/bin/env python3
"""
Edge Blur Ensemble Comparison

Compare on edge-blurred test set:
- Single-pass Diverse
- Multi-preprocessing ensemble Diverse

Report:
- Accuracy drop per blur level
- Prediction change rate
- Errors caught by uncertainty flag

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
import matplotlib.pyplot as plt
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


class EdgeBlurTransform:
    """Apply edge-preserving blur."""

    def __init__(self, blur_strength='medium'):
        self.blur_strength = blur_strength
        self.params = {
            'light': {'bilateral_d': 5, 'sigma_color': 25, 'sigma_space': 25, 'edge_blur': 3},
            'medium': {'bilateral_d': 9, 'sigma_color': 50, 'sigma_space': 50, 'edge_blur': 5},
            'heavy': {'bilateral_d': 15, 'sigma_color': 75, 'sigma_space': 75, 'edge_blur': 7},
        }

    def __call__(self, image):
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        params = self.params[self.blur_strength]
        edges = cv2.Canny(image, 50, 150)
        edges_dilated = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)

        bilateral = cv2.bilateralFilter(image, params['bilateral_d'],
                                         params['sigma_color'], params['sigma_space'])

        edge_blur_kernel = params['edge_blur']
        if edge_blur_kernel % 2 == 0:
            edge_blur_kernel += 1
        blurred = cv2.GaussianBlur(bilateral, (edge_blur_kernel, edge_blur_kernel), 0)

        edge_mask = edges_dilated.astype(np.float32) / 255.0
        edge_mask = cv2.GaussianBlur(edge_mask, (5, 5), 0)
        result = (bilateral * (1 - edge_mask) + blurred * edge_mask).astype(np.uint8)

        return result


class MultiPreprocessor:
    """Apply multiple preprocessing methods."""

    def __init__(self):
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def get_all_preprocessed(self, image):
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        return {
            'original': image.copy(),
            'histeq': cv2.equalizeHist(image),
            'clahe': self.clahe.apply(image),
            'blur': cv2.GaussianBlur(image, (3, 3), 0.5),
        }


class DiverseModel(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


class EdgeBlurDataset(Dataset):
    def __init__(self, data_dir, blur_level=None):
        self.data_dir = Path(data_dir)
        self.blur_level = blur_level
        self.blur_transform = EdgeBlurTransform(blur_level) if blur_level else None
        self.preprocessor = MultiPreprocessor()

        self.samples = []
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            cls_dir = self.data_dir / cls_name
            if cls_dir.exists():
                for img_path in cls_dir.glob('*.jpg'):
                    self.samples.append((img_path, cls_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = np.array(Image.open(img_path).convert('L'))
        img = cv2.resize(img, (224, 224))

        # Apply blur if specified
        if self.blur_transform:
            img = self.blur_transform(img)

        # Get all preprocessed versions
        preprocessed = self.preprocessor.get_all_preprocessed(img)

        return {
            'preprocessed': preprocessed,
            'label': label,
            'name': img_path.name,
        }


def to_tensor(img, transform):
    img_rgb = np.stack([img] * 3, axis=-1)
    pil = Image.fromarray(img_rgb)
    return transform(pil)


def single_pass_predict(model, image, transform, device):
    """Single-pass inference with histeq."""
    img_eq = cv2.equalizeHist(image)
    tensor = to_tensor(img_eq, transform).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)[0].cpu().numpy()

    pred = probs.argmax()
    conf = probs[pred]

    return pred, conf, probs


def ensemble_predict(model, preprocessed, transform, device, uncertainty_threshold=0.15):
    """Multi-preprocessing ensemble prediction."""
    all_probs = []
    all_preds = []

    with torch.no_grad():
        for name in ['original', 'histeq', 'clahe', 'blur']:
            img = preprocessed[name]
            tensor = to_tensor(img, transform).unsqueeze(0).to(device)
            logits = model(tensor)
            probs = F.softmax(logits, dim=1)[0].cpu().numpy()
            all_probs.append(probs)
            all_preds.append(probs.argmax())

    all_probs = np.stack(all_probs)

    # Entropy-weighted aggregation
    entropies = []
    for probs in all_probs:
        entropy = -(probs * np.log(probs + 1e-8)).sum()
        entropies.append(entropy)
    entropies = np.array(entropies)

    max_entropy = np.log(len(CLASS_NAMES))
    weights = (max_entropy - entropies) / max_entropy
    weights = weights / weights.sum()

    weighted_probs = (all_probs * weights[:, np.newaxis]).sum(axis=0)
    pred = weighted_probs.argmax()
    conf = weighted_probs[pred]

    # Disagreement
    prob_std = all_probs.std(axis=0)
    disagreement = prob_std.mean()
    is_uncertain = disagreement > uncertainty_threshold

    # All agree?
    all_agree = len(set(all_preds)) == 1

    return pred, conf, weighted_probs, disagreement, is_uncertain, all_agree


def evaluate_blur_level(model, data_dir, blur_level, transform, device):
    """Evaluate on a specific blur level."""
    dataset = EdgeBlurDataset(data_dir, blur_level)

    single_correct = 0
    ensemble_correct = 0
    total = 0

    single_pred_changes = 0
    ensemble_pred_changes = 0

    uncertain_count = 0
    errors_flagged = 0
    errors_total = 0

    all_agree_count = 0
    all_agree_correct = 0

    single_confs = []
    ensemble_confs = []

    # Get original predictions for comparison
    original_dataset = EdgeBlurDataset(data_dir, None)

    for i in tqdm(range(len(dataset)), desc=f'Blur: {blur_level or "none"}'):
        sample = dataset[i]
        orig_sample = original_dataset[i]
        label = sample['label']

        # Original predictions (no blur)
        orig_single_pred, _, _ = single_pass_predict(
            model, orig_sample['preprocessed']['original'], transform, device)
        orig_ensemble_pred, _, _, _, _, _ = ensemble_predict(
            model, orig_sample['preprocessed'], transform, device)

        # Blurred predictions
        single_pred, single_conf, _ = single_pass_predict(
            model, sample['preprocessed']['original'], transform, device)
        ensemble_pred, ensemble_conf, _, disagreement, is_uncertain, all_agree = ensemble_predict(
            model, sample['preprocessed'], transform, device)

        total += 1
        single_confs.append(single_conf)
        ensemble_confs.append(ensemble_conf)

        # Accuracy
        if single_pred == label:
            single_correct += 1
        if ensemble_pred == label:
            ensemble_correct += 1

        # Prediction changes from original
        if single_pred != orig_single_pred:
            single_pred_changes += 1
        if ensemble_pred != orig_ensemble_pred:
            ensemble_pred_changes += 1

        # Uncertainty analysis
        if is_uncertain:
            uncertain_count += 1

        if ensemble_pred != label:
            errors_total += 1
            if is_uncertain:
                errors_flagged += 1

        # Agreement analysis
        if all_agree:
            all_agree_count += 1
            if ensemble_pred == label:
                all_agree_correct += 1

    return {
        'blur_level': blur_level or 'none',
        'total': total,
        'single_accuracy': single_correct / total,
        'ensemble_accuracy': ensemble_correct / total,
        'single_pred_change_rate': single_pred_changes / total,
        'ensemble_pred_change_rate': ensemble_pred_changes / total,
        'uncertain_rate': uncertain_count / total,
        'errors_total': errors_total,
        'errors_flagged': errors_flagged,
        'error_capture_rate': errors_flagged / errors_total if errors_total > 0 else 0,
        'all_agree_rate': all_agree_count / total,
        'all_agree_accuracy': all_agree_correct / all_agree_count if all_agree_count > 0 else 0,
        'avg_single_conf': np.mean(single_confs),
        'avg_ensemble_conf': np.mean(ensemble_confs),
    }


def main():
    print("=" * 70)
    print("EDGE BLUR ENSEMBLE COMPARISON")
    print("=" * 70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load model
    model_path = ROOT / 'models' / 'autoscanai_diverse_trained.pth'
    print(f"Loading: {model_path.name}")

    model = DiverseModel(num_classes=4)
    checkpoint = torch.load(str(model_path), map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    data_dir = ROOT / 'data' / 'Testing'

    # Evaluate at each blur level
    blur_levels = [None, 'light', 'medium', 'heavy']
    results = {}

    for blur_level in blur_levels:
        print(f"\n{'='*60}")
        result = evaluate_blur_level(model, data_dir, blur_level, transform, device)
        results[result['blur_level']] = result

        print(f"\nBlur Level: {result['blur_level'].upper()}")
        print(f"  Single-pass accuracy:  {result['single_accuracy']:.1%}")
        print(f"  Ensemble accuracy:     {result['ensemble_accuracy']:.1%}")
        print(f"  Single pred change:    {result['single_pred_change_rate']:.1%}")
        print(f"  Ensemble pred change:  {result['ensemble_pred_change_rate']:.1%}")
        print(f"  Errors flagged:        {result['error_capture_rate']:.1%}")
        print(f"  When all agree acc:    {result['all_agree_accuracy']:.1%}")

    # Create visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    blur_names = ['None', 'Light', 'Medium', 'Heavy']
    blur_keys = ['none', 'light', 'medium', 'heavy']

    # Accuracy comparison
    ax = axes[0, 0]
    single_accs = [results[k]['single_accuracy'] * 100 for k in blur_keys]
    ensemble_accs = [results[k]['ensemble_accuracy'] * 100 for k in blur_keys]

    x = np.arange(len(blur_names))
    width = 0.35

    ax.bar(x - width/2, single_accs, width, label='Single-pass', color='steelblue')
    ax.bar(x + width/2, ensemble_accs, width, label='Ensemble', color='coral')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Accuracy vs Edge Blur Level', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(blur_names)
    ax.legend()
    ax.set_ylim(0, 100)

    # Accuracy drop from baseline
    ax = axes[0, 1]
    baseline_single = results['none']['single_accuracy']
    baseline_ensemble = results['none']['ensemble_accuracy']

    single_drops = [(baseline_single - results[k]['single_accuracy']) * 100 for k in blur_keys]
    ensemble_drops = [(baseline_ensemble - results[k]['ensemble_accuracy']) * 100 for k in blur_keys]

    ax.bar(x - width/2, single_drops, width, label='Single-pass', color='steelblue')
    ax.bar(x + width/2, ensemble_drops, width, label='Ensemble', color='coral')
    ax.set_ylabel('Accuracy Drop (%)')
    ax.set_title('Accuracy Drop from Baseline', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(blur_names)
    ax.legend()

    # Prediction change rate
    ax = axes[0, 2]
    single_changes = [results[k]['single_pred_change_rate'] * 100 for k in blur_keys]
    ensemble_changes = [results[k]['ensemble_pred_change_rate'] * 100 for k in blur_keys]

    ax.bar(x - width/2, single_changes, width, label='Single-pass', color='steelblue')
    ax.bar(x + width/2, ensemble_changes, width, label='Ensemble', color='coral')
    ax.set_ylabel('Prediction Change Rate (%)')
    ax.set_title('Prediction Stability\n(lower = more stable)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(blur_names)
    ax.legend()

    # Error capture rate
    ax = axes[1, 0]
    capture_rates = [results[k]['error_capture_rate'] * 100 for k in blur_keys]
    colors = ['green' if r > 50 else 'orange' if r > 30 else 'red' for r in capture_rates]
    ax.bar(blur_names, capture_rates, color=colors)
    ax.set_ylabel('Error Capture Rate (%)')
    ax.set_title('Errors Caught by Uncertainty Flag', fontsize=14, fontweight='bold')
    ax.axhline(y=50, color='green', linestyle='--', label='Target 50%')
    ax.legend()
    ax.set_ylim(0, 100)

    # Agreement accuracy
    ax = axes[1, 1]
    agree_accs = [results[k]['all_agree_accuracy'] * 100 for k in blur_keys]
    agree_rates = [results[k]['all_agree_rate'] * 100 for k in blur_keys]

    ax.bar(x - width/2, agree_accs, width, label='Accuracy', color='green')
    ax.bar(x + width/2, agree_rates, width, label='Agreement %', color='lightblue')
    ax.set_ylabel('Percentage (%)')
    ax.set_title('When All Preprocess Methods Agree', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(blur_names)
    ax.legend()
    ax.set_ylim(0, 100)

    # Summary
    ax = axes[1, 2]
    ax.axis('off')

    summary = f"""
    EDGE BLUR ENSEMBLE COMPARISON SUMMARY
    =====================================

    At Heavy Edge Blur:

    Single-pass Diverse:
    • Accuracy: {results['heavy']['single_accuracy']:.1%}
    • Drop from baseline: {(baseline_single - results['heavy']['single_accuracy'])*100:.1f}%
    • Pred change rate: {results['heavy']['single_pred_change_rate']:.1%}

    Multi-preprocess Ensemble:
    • Accuracy: {results['heavy']['ensemble_accuracy']:.1%}
    • Drop from baseline: {(baseline_ensemble - results['heavy']['ensemble_accuracy'])*100:.1f}%
    • Pred change rate: {results['heavy']['ensemble_pred_change_rate']:.1%}
    • Errors flagged: {results['heavy']['error_capture_rate']:.1%}
    • When agree ({results['heavy']['all_agree_rate']:.1%}):
      accuracy = {results['heavy']['all_agree_accuracy']:.1%}

    WINNER: {'Ensemble' if results['heavy']['ensemble_accuracy'] > results['heavy']['single_accuracy'] else 'Single-pass'}
    (based on accuracy at heavy blur)
    """
    ax.text(0.05, 0.95, summary, transform=ax.transAxes,
            fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

    plt.suptitle('Edge Blur: Single-pass vs Multi-Preprocessing Ensemble',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()

    output_path = ROOT / 'docs' / 'dicom_pipeline' / 'edge_blur_ensemble_comparison.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nVisualization saved: {output_path}")

    return 0


if __name__ == '__main__':
    sys.exit(main())

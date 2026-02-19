#!/usr/bin/env python3
"""
Edge Blur Robustness Test

This test evaluates model robustness to edge blurring:
1. Apply edge-preserving blur that softens edges while keeping region structure
2. Compare predictions before/after
3. Log confidence drop
4. A robust model should maintain predictions despite blurred edges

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
    """
    Apply edge-preserving blur that softens edges while maintaining region structure.
    Uses bilateral filtering which smooths while preserving edges, then
    applies additional Gaussian blur specifically to edge regions.
    """

    def __init__(self, blur_strength='medium'):
        """
        Args:
            blur_strength: 'light', 'medium', or 'heavy'
        """
        self.blur_strength = blur_strength

        # Parameters for different blur strengths
        self.params = {
            'light': {'bilateral_d': 5, 'sigma_color': 25, 'sigma_space': 25, 'edge_blur': 3},
            'medium': {'bilateral_d': 9, 'sigma_color': 50, 'sigma_space': 50, 'edge_blur': 5},
            'heavy': {'bilateral_d': 15, 'sigma_color': 75, 'sigma_space': 75, 'edge_blur': 7},
        }

    def __call__(self, image):
        """
        Apply edge blur transform.

        Args:
            image: Grayscale numpy array (H, W)

        Returns:
            Edge-blurred image
        """
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        params = self.params[self.blur_strength]

        # Step 1: Detect edges
        edges = cv2.Canny(image, 50, 150)
        edges_dilated = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)

        # Step 2: Apply bilateral filter (edge-preserving smoothing)
        bilateral = cv2.bilateralFilter(
            image,
            params['bilateral_d'],
            params['sigma_color'],
            params['sigma_space']
        )

        # Step 3: Apply additional Gaussian blur to edge regions
        edge_blur_kernel = params['edge_blur']
        if edge_blur_kernel % 2 == 0:
            edge_blur_kernel += 1

        blurred = cv2.GaussianBlur(bilateral, (edge_blur_kernel, edge_blur_kernel), 0)

        # Step 4: Blend - more blur at edges, preserve structure elsewhere
        edge_mask = edges_dilated.astype(np.float32) / 255.0
        edge_mask = cv2.GaussianBlur(edge_mask, (5, 5), 0)  # Smooth mask

        result = (bilateral * (1 - edge_mask) + blurred * edge_mask).astype(np.uint8)

        return result


class TestDataset(Dataset):
    """Dataset for edge blur testing."""

    def __init__(self, data_dir, transform=None, use_histeq=True):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.use_histeq = use_histeq

        self.samples = []
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            cls_dir = self.data_dir / cls_name
            if cls_dir.exists():
                for img_path in cls_dir.glob('*.jpg'):
                    self.samples.append((img_path, cls_idx))

        print(f"Loaded {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        # Load image
        img = np.array(Image.open(img_path).convert('L'))
        img = cv2.resize(img, (224, 224))

        # Create edge-blurred versions
        edge_blur_light = EdgeBlurTransform('light')(img)
        edge_blur_medium = EdgeBlurTransform('medium')(img)
        edge_blur_heavy = EdgeBlurTransform('heavy')(img)

        # Apply histogram equalization
        if self.use_histeq:
            img = cv2.equalizeHist(img)
            edge_blur_light = cv2.equalizeHist(edge_blur_light)
            edge_blur_medium = cv2.equalizeHist(edge_blur_medium)
            edge_blur_heavy = cv2.equalizeHist(edge_blur_heavy)

        def to_tensor(arr):
            arr_rgb = np.stack([arr] * 3, axis=-1)
            pil = Image.fromarray(arr_rgb)
            if self.transform:
                return self.transform(pil)
            return transforms.ToTensor()(pil)

        return {
            'image': to_tensor(img),
            'blur_light': to_tensor(edge_blur_light),
            'blur_medium': to_tensor(edge_blur_medium),
            'blur_heavy': to_tensor(edge_blur_heavy),
            'label': label,
            'name': img_path.name,
        }


# Model classes for loading different checkpoints

class StandardModel(nn.Module):
    """Standard ResNet model."""
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


class DiverseModel(nn.Module):
    """Diverse-trained model."""
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


def load_model(model_path, device):
    """Load model from checkpoint."""
    model_path = Path(model_path)

    # Use model_factory for standard models
    if 'diverse' in model_path.name:
        model = DiverseModel(num_classes=4)
        checkpoint = torch.load(str(model_path), map_location='cpu', weights_only=False)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        model.load_state_dict(state_dict, strict=True)
        model = model.to(device)
        model.eval()
        return model
    else:
        # Use model_factory for finetuned model
        from model_factory import load_model as factory_load_model
        model, temperature, backbone = factory_load_model(
            str(model_path), num_classes=4, device=str(device)
        )
        model.eval()
        return model


def run_edge_blur_test(model, test_loader, device, model_name="Model"):
    """
    Run edge blur test on a model.

    Returns:
        Dictionary with test results
    """
    model.eval()

    results = {
        'original': {'correct': 0, 'total': 0, 'confidences': []},
        'blur_light': {'correct': 0, 'total': 0, 'confidences': [], 'conf_drops': []},
        'blur_medium': {'correct': 0, 'total': 0, 'confidences': [], 'conf_drops': []},
        'blur_heavy': {'correct': 0, 'total': 0, 'confidences': [], 'conf_drops': []},
        'prediction_changes': {'light': 0, 'medium': 0, 'heavy': 0},
    }

    with torch.no_grad():
        for batch in tqdm(test_loader, desc=f'Testing {model_name}'):
            images = batch['image'].to(device)
            blur_light = batch['blur_light'].to(device)
            blur_medium = batch['blur_medium'].to(device)
            blur_heavy = batch['blur_heavy'].to(device)
            labels = batch['label'].to(device)

            # Original predictions
            logits_orig = model(images)
            probs_orig = F.softmax(logits_orig, dim=1)
            conf_orig, pred_orig = probs_orig.max(dim=1)

            # Light blur predictions
            logits_light = model(blur_light)
            probs_light = F.softmax(logits_light, dim=1)
            conf_light, pred_light = probs_light.max(dim=1)

            # Medium blur predictions
            logits_medium = model(blur_medium)
            probs_medium = F.softmax(logits_medium, dim=1)
            conf_medium, pred_medium = probs_medium.max(dim=1)

            # Heavy blur predictions
            logits_heavy = model(blur_heavy)
            probs_heavy = F.softmax(logits_heavy, dim=1)
            conf_heavy, pred_heavy = probs_heavy.max(dim=1)

            for i in range(len(labels)):
                # Original
                results['original']['total'] += 1
                results['original']['confidences'].append(conf_orig[i].item())
                if pred_orig[i] == labels[i]:
                    results['original']['correct'] += 1

                # Light blur
                results['blur_light']['total'] += 1
                results['blur_light']['confidences'].append(conf_light[i].item())
                results['blur_light']['conf_drops'].append(conf_orig[i].item() - conf_light[i].item())
                if pred_light[i] == labels[i]:
                    results['blur_light']['correct'] += 1
                if pred_light[i] != pred_orig[i]:
                    results['prediction_changes']['light'] += 1

                # Medium blur
                results['blur_medium']['total'] += 1
                results['blur_medium']['confidences'].append(conf_medium[i].item())
                results['blur_medium']['conf_drops'].append(conf_orig[i].item() - conf_medium[i].item())
                if pred_medium[i] == labels[i]:
                    results['blur_medium']['correct'] += 1
                if pred_medium[i] != pred_orig[i]:
                    results['prediction_changes']['medium'] += 1

                # Heavy blur
                results['blur_heavy']['total'] += 1
                results['blur_heavy']['confidences'].append(conf_heavy[i].item())
                results['blur_heavy']['conf_drops'].append(conf_orig[i].item() - conf_heavy[i].item())
                if pred_heavy[i] == labels[i]:
                    results['blur_heavy']['correct'] += 1
                if pred_heavy[i] != pred_orig[i]:
                    results['prediction_changes']['heavy'] += 1

    # Compute summary statistics
    summary = {
        'model_name': model_name,
        'original_accuracy': results['original']['correct'] / results['original']['total'],
        'original_avg_conf': np.mean(results['original']['confidences']),
        'blur_light': {
            'accuracy': results['blur_light']['correct'] / results['blur_light']['total'],
            'avg_conf': np.mean(results['blur_light']['confidences']),
            'avg_conf_drop': np.mean(results['blur_light']['conf_drops']),
            'pred_change_rate': results['prediction_changes']['light'] / results['blur_light']['total'],
        },
        'blur_medium': {
            'accuracy': results['blur_medium']['correct'] / results['blur_medium']['total'],
            'avg_conf': np.mean(results['blur_medium']['confidences']),
            'avg_conf_drop': np.mean(results['blur_medium']['conf_drops']),
            'pred_change_rate': results['prediction_changes']['medium'] / results['blur_medium']['total'],
        },
        'blur_heavy': {
            'accuracy': results['blur_heavy']['correct'] / results['blur_heavy']['total'],
            'avg_conf': np.mean(results['blur_heavy']['confidences']),
            'avg_conf_drop': np.mean(results['blur_heavy']['conf_drops']),
            'pred_change_rate': results['prediction_changes']['heavy'] / results['blur_heavy']['total'],
        },
    }

    return summary, results


def print_results(summary):
    """Print test results."""
    print(f"\n{'='*60}")
    print(f"EDGE BLUR TEST RESULTS: {summary['model_name']}")
    print(f"{'='*60}")

    print(f"\nOriginal:")
    print(f"  Accuracy: {summary['original_accuracy']:.1%}")
    print(f"  Avg Confidence: {summary['original_avg_conf']:.3f}")

    for blur_level in ['blur_light', 'blur_medium', 'blur_heavy']:
        level_name = blur_level.replace('blur_', '').capitalize()
        data = summary[blur_level]
        print(f"\n{level_name} Edge Blur:")
        print(f"  Accuracy: {data['accuracy']:.1%}")
        print(f"  Avg Confidence: {data['avg_conf']:.3f}")
        print(f"  Avg Conf Drop: {data['avg_conf_drop']:+.3f}")
        print(f"  Prediction Change Rate: {data['pred_change_rate']:.1%}")


def create_visualization(summaries, output_path):
    """Create comparison visualization."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    model_names = [s['model_name'] for s in summaries]
    blur_levels = ['Original', 'Light', 'Medium', 'Heavy']

    # Accuracy comparison
    ax = axes[0, 0]
    x = np.arange(len(blur_levels))
    width = 0.35

    for i, summary in enumerate(summaries):
        accuracies = [
            summary['original_accuracy'],
            summary['blur_light']['accuracy'],
            summary['blur_medium']['accuracy'],
            summary['blur_heavy']['accuracy'],
        ]
        offset = (i - 0.5) * width
        bars = ax.bar(x + offset, [a*100 for a in accuracies], width, label=summary['model_name'])

    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Accuracy vs Edge Blur Level', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(blur_levels)
    ax.legend()
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)

    # Confidence comparison
    ax = axes[0, 1]
    for i, summary in enumerate(summaries):
        confidences = [
            summary['original_avg_conf'],
            summary['blur_light']['avg_conf'],
            summary['blur_medium']['avg_conf'],
            summary['blur_heavy']['avg_conf'],
        ]
        offset = (i - 0.5) * width
        ax.bar(x + offset, confidences, width, label=summary['model_name'])

    ax.set_ylabel('Confidence')
    ax.set_title('Confidence vs Edge Blur Level', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(blur_levels)
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3)

    # Confidence drop comparison
    ax = axes[0, 2]
    blur_only = ['Light', 'Medium', 'Heavy']
    x2 = np.arange(len(blur_only))

    for i, summary in enumerate(summaries):
        conf_drops = [
            summary['blur_light']['avg_conf_drop'],
            summary['blur_medium']['avg_conf_drop'],
            summary['blur_heavy']['avg_conf_drop'],
        ]
        offset = (i - 0.5) * width
        ax.bar(x2 + offset, conf_drops, width, label=summary['model_name'])

    ax.set_ylabel('Confidence Drop')
    ax.set_title('Confidence Drop from Original', fontsize=14, fontweight='bold')
    ax.set_xticks(x2)
    ax.set_xticklabels(blur_only)
    ax.legend()
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.grid(True, alpha=0.3)

    # Prediction change rate
    ax = axes[1, 0]
    for i, summary in enumerate(summaries):
        change_rates = [
            summary['blur_light']['pred_change_rate'] * 100,
            summary['blur_medium']['pred_change_rate'] * 100,
            summary['blur_heavy']['pred_change_rate'] * 100,
        ]
        offset = (i - 0.5) * width
        ax.bar(x2 + offset, change_rates, width, label=summary['model_name'])

    ax.set_ylabel('Prediction Change Rate (%)')
    ax.set_title('How Often Predictions Change\n(lower = more robust)', fontsize=14, fontweight='bold')
    ax.set_xticks(x2)
    ax.set_xticklabels(blur_only)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Robustness score (combined metric)
    ax = axes[1, 1]
    robustness_scores = []
    for summary in summaries:
        # Score = accuracy retention + stability (low change rate)
        acc_retention = (summary['blur_heavy']['accuracy'] / summary['original_accuracy']) if summary['original_accuracy'] > 0 else 0
        stability = 1 - summary['blur_heavy']['pred_change_rate']
        score = (acc_retention * 0.6 + stability * 0.4) * 100
        robustness_scores.append(score)

    colors = ['steelblue', 'coral'][:len(summaries)]
    bars = ax.bar(model_names, robustness_scores, color=colors)
    ax.set_ylabel('Robustness Score')
    ax.set_title('Edge Blur Robustness Score\n(higher = better)', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)

    for bar, score in zip(bars, robustness_scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{score:.1f}', ha='center', fontsize=12, fontweight='bold')

    # Winner determination
    ax = axes[1, 2]
    ax.axis('off')

    winner_idx = np.argmax(robustness_scores)
    winner = summaries[winner_idx]['model_name']

    summary_text = f"""
    EDGE BLUR ROBUSTNESS TEST SUMMARY
    ==================================

    Test: Apply progressive edge blurring
    Goal: Model should maintain predictions
          despite softened edges

    Results:
    """

    for i, summary in enumerate(summaries):
        summary_text += f"""
    {summary['model_name']}:
      • Original Accuracy: {summary['original_accuracy']:.1%}
      • Heavy Blur Accuracy: {summary['blur_heavy']['accuracy']:.1%}
      • Prediction Stability: {(1-summary['blur_heavy']['pred_change_rate'])*100:.1f}%
      • Robustness Score: {robustness_scores[i]:.1f}
    """

    summary_text += f"""

    ★ WINNER: {winner}
      (Higher robustness to edge changes)
    """

    ax.text(0.1, 0.95, summary_text, transform=ax.transAxes,
            fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

    plt.suptitle('Edge Blur Robustness Test: Model Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    return winner, robustness_scores


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Edge Blur Robustness Test')
    parser.add_argument('--data-dir', type=str, default='data/Testing')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    print("=" * 70)
    print("EDGE BLUR ROBUSTNESS TEST")
    print("=" * 70)
    print("\nThis test evaluates model robustness to edge blurring.")
    print("A good model should maintain predictions despite softened edges.")

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    # Data loader
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    test_dataset = TestDataset(ROOT / args.data_dir, val_transform, use_histeq=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                             shuffle=False, num_workers=4, pin_memory=True)

    # Models to compare
    models_to_test = [
        ('Finetuned', ROOT / 'models' / 'autoscanai_resnet18_finetuned.pth'),
        ('Diverse', ROOT / 'models' / 'autoscanai_diverse_trained.pth'),
    ]

    summaries = []

    for model_name, model_path in models_to_test:
        if not model_path.exists():
            print(f"\nSkipping {model_name}: model not found at {model_path}")
            continue

        print(f"\n{'='*60}")
        print(f"Testing: {model_name}")
        print(f"{'='*60}")

        model = load_model(model_path, device)
        summary, results = run_edge_blur_test(model, test_loader, device, model_name)
        summaries.append(summary)
        print_results(summary)

    if len(summaries) >= 2:
        # Create comparison visualization
        output_path = ROOT / 'docs' / 'dicom_pipeline' / 'edge_blur_test_results.png'
        winner, scores = create_visualization(summaries, output_path)

        print(f"\n{'='*70}")
        print("FINAL COMPARISON")
        print(f"{'='*70}")

        for i, summary in enumerate(summaries):
            print(f"\n{summary['model_name']}: Robustness Score = {scores[i]:.1f}")

        print(f"\n★ WINNER: {winner}")
        print(f"\nVisualization saved: {output_path}")

    return 0


if __name__ == '__main__':
    sys.exit(main())

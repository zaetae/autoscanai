#!/usr/bin/env python3
"""
Multi-Preprocessing Ensemble Inference

At inference time, run the same model on multiple preprocessed versions:
1. Original image
2. Histogram equalized
3. CLAHE (Contrast Limited Adaptive Histogram Equalization)
4. Light Gaussian blur (sigma=0.5)

Aggregate predictions using:
- Mean softmax probability
- Entropy-weighted voting

Returns:
- Final predicted class
- Ensemble confidence
- Disagreement score (std of probabilities)
- Uncertainty flag (if disagreement > threshold)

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
from typing import Dict, List, Tuple, Optional

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


class MultiPreprocessor:
    """
    Apply multiple preprocessing transforms to an image.
    """

    def __init__(self):
        # CLAHE parameters
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def preprocess_original(self, image: np.ndarray) -> np.ndarray:
        """Return image as-is (just ensure uint8)."""
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        return image

    def preprocess_histeq(self, image: np.ndarray) -> np.ndarray:
        """Apply standard histogram equalization."""
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        return cv2.equalizeHist(image)

    def preprocess_clahe(self, image: np.ndarray) -> np.ndarray:
        """Apply Contrast Limited Adaptive Histogram Equalization."""
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        return self.clahe.apply(image)

    def preprocess_blur(self, image: np.ndarray, sigma: float = 0.5) -> np.ndarray:
        """Apply light Gaussian blur."""
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)
        # Kernel size based on sigma (must be odd)
        ksize = max(3, int(2 * np.ceil(3 * sigma) + 1))
        if ksize % 2 == 0:
            ksize += 1
        return cv2.GaussianBlur(image, (ksize, ksize), sigma)

    def get_all_preprocessed(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Get all preprocessed versions of an image.

        Returns:
            Dictionary with preprocessing name -> preprocessed image
        """
        return {
            'original': self.preprocess_original(image),
            'histeq': self.preprocess_histeq(image),
            'clahe': self.preprocess_clahe(image),
            'blur': self.preprocess_blur(image, sigma=0.5),
        }


class MultiPreprocessDataset(Dataset):
    """Dataset that returns multiple preprocessed versions."""

    def __init__(self, data_dir, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.preprocessor = MultiPreprocessor()

        self.samples = []
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            cls_dir = self.data_dir / cls_name
            if cls_dir.exists():
                for img_path in cls_dir.glob('*.jpg'):
                    self.samples.append((img_path, cls_idx))

        print(f"Loaded {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def _to_tensor(self, img: np.ndarray) -> torch.Tensor:
        """Convert grayscale image to tensor."""
        img_rgb = np.stack([img] * 3, axis=-1)
        pil = Image.fromarray(img_rgb)
        if self.transform:
            return self.transform(pil)
        return transforms.ToTensor()(pil)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        # Load image
        img = np.array(Image.open(img_path).convert('L'))
        img = cv2.resize(img, (224, 224))

        # Get all preprocessed versions
        preprocessed = self.preprocessor.get_all_preprocessed(img)

        return {
            'original': self._to_tensor(preprocessed['original']),
            'histeq': self._to_tensor(preprocessed['histeq']),
            'clahe': self._to_tensor(preprocessed['clahe']),
            'blur': self._to_tensor(preprocessed['blur']),
            'label': label,
            'name': img_path.name,
        }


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


class MultiPreprocessInference:
    """
    Multi-preprocessing ensemble inference.

    Runs model on multiple preprocessed versions and aggregates predictions.
    """

    def __init__(self, model, device, uncertainty_threshold: float = 0.15):
        """
        Args:
            model: PyTorch model
            device: torch device
            uncertainty_threshold: Disagreement threshold for uncertainty flag
        """
        self.model = model
        self.device = device
        self.uncertainty_threshold = uncertainty_threshold
        self.preprocess_names = ['original', 'histeq', 'clahe', 'blur']

    def _compute_entropy(self, probs: torch.Tensor) -> torch.Tensor:
        """Compute entropy of probability distribution."""
        # Avoid log(0)
        probs = probs.clamp(min=1e-8)
        entropy = -(probs * probs.log()).sum(dim=-1)
        return entropy

    def predict_single(self, images_dict: Dict[str, torch.Tensor]) -> Dict:
        """
        Make prediction using multi-preprocessing ensemble.

        Args:
            images_dict: Dictionary with preprocessing name -> image tensor

        Returns:
            Dictionary with prediction results
        """
        self.model.eval()

        all_probs = []
        all_preds = []
        entropies = []

        with torch.no_grad():
            for name in self.preprocess_names:
                img = images_dict[name].unsqueeze(0).to(self.device)
                logits = self.model(img)
                probs = F.softmax(logits, dim=1)[0]

                all_probs.append(probs.cpu())
                all_preds.append(probs.argmax().item())
                entropies.append(self._compute_entropy(probs).item())

        # Stack probabilities: (num_preprocess, num_classes)
        all_probs = torch.stack(all_probs)
        entropies = torch.tensor(entropies)

        # === Aggregation Method 1: Mean Softmax ===
        mean_probs = all_probs.mean(dim=0)
        mean_pred = mean_probs.argmax().item()
        mean_conf = mean_probs[mean_pred].item()

        # === Aggregation Method 2: Entropy-Weighted Voting ===
        # Lower entropy = higher weight (more confident)
        max_entropy = np.log(len(CLASS_NAMES))  # Maximum possible entropy
        weights = (max_entropy - entropies) / max_entropy  # Higher weight for lower entropy
        weights = weights / weights.sum()  # Normalize

        weighted_probs = (all_probs * weights.unsqueeze(1)).sum(dim=0)
        weighted_pred = weighted_probs.argmax().item()
        weighted_conf = weighted_probs[weighted_pred].item()

        # === Disagreement Score ===
        # Standard deviation of probabilities across preprocessing methods
        prob_std = all_probs.std(dim=0)
        disagreement = prob_std.mean().item()

        # Per-class disagreement
        class_disagreement = {CLASS_NAMES[i]: prob_std[i].item() for i in range(len(CLASS_NAMES))}

        # === Uncertainty Flag ===
        is_uncertain = disagreement > self.uncertainty_threshold

        # === Individual predictions ===
        individual_preds = {
            name: {
                'pred': CLASS_NAMES[all_preds[i]],
                'conf': all_probs[i].max().item(),
                'entropy': entropies[i].item(),
            }
            for i, name in enumerate(self.preprocess_names)
        }

        # Check if all preprocessing methods agree
        all_agree = len(set(all_preds)) == 1

        return {
            # Mean aggregation
            'mean_prediction': CLASS_NAMES[mean_pred],
            'mean_confidence': mean_conf,
            'mean_probs': mean_probs.numpy(),

            # Entropy-weighted aggregation
            'weighted_prediction': CLASS_NAMES[weighted_pred],
            'weighted_confidence': weighted_conf,
            'weighted_probs': weighted_probs.numpy(),

            # Disagreement and uncertainty
            'disagreement': disagreement,
            'class_disagreement': class_disagreement,
            'is_uncertain': is_uncertain,
            'all_agree': all_agree,

            # Individual results
            'individual': individual_preds,
            'preprocessing_weights': weights.numpy(),
        }

    def predict_batch(self, batch: Dict[str, torch.Tensor]) -> List[Dict]:
        """Predict for a batch of samples."""
        batch_size = batch['original'].size(0)
        results = []

        for i in range(batch_size):
            sample_dict = {
                name: batch[name][i] for name in self.preprocess_names
            }
            result = self.predict_single(sample_dict)
            results.append(result)

        return results


def evaluate_multi_preprocess(model, data_loader, device, uncertainty_threshold=0.15):
    """
    Evaluate multi-preprocessing inference.

    Returns:
        Dictionary with evaluation metrics
    """
    inference = MultiPreprocessInference(model, device, uncertainty_threshold)

    # Metrics
    single_correct = {name: 0 for name in inference.preprocess_names}
    mean_correct = 0
    weighted_correct = 0
    total = 0

    uncertain_count = 0
    uncertain_correct = 0
    certain_correct = 0
    certain_count = 0

    all_agree_count = 0
    all_agree_correct = 0

    disagreements = []
    confidences_single = []
    confidences_ensemble = []

    for batch in tqdm(data_loader, desc='Evaluating'):
        labels = batch['label'].numpy()
        results = inference.predict_batch(batch)

        for i, (result, label) in enumerate(zip(results, labels)):
            total += 1

            # Single preprocessing accuracy
            for name in inference.preprocess_names:
                pred_idx = CLASS_NAMES.index(result['individual'][name]['pred'])
                if pred_idx == label:
                    single_correct[name] += 1
                confidences_single.append(result['individual'][name]['conf'])

            # Mean aggregation accuracy
            mean_pred_idx = CLASS_NAMES.index(result['mean_prediction'])
            if mean_pred_idx == label:
                mean_correct += 1

            # Weighted aggregation accuracy
            weighted_pred_idx = CLASS_NAMES.index(result['weighted_prediction'])
            if weighted_pred_idx == label:
                weighted_correct += 1

            confidences_ensemble.append(result['weighted_confidence'])
            disagreements.append(result['disagreement'])

            # Uncertainty analysis
            if result['is_uncertain']:
                uncertain_count += 1
                if weighted_pred_idx == label:
                    uncertain_correct += 1
            else:
                certain_count += 1
                if weighted_pred_idx == label:
                    certain_correct += 1

            # Agreement analysis
            if result['all_agree']:
                all_agree_count += 1
                if weighted_pred_idx == label:
                    all_agree_correct += 1

    return {
        'total': total,
        'single_accuracy': {name: single_correct[name] / total for name in inference.preprocess_names},
        'mean_accuracy': mean_correct / total,
        'weighted_accuracy': weighted_correct / total,

        'uncertain_count': uncertain_count,
        'uncertain_rate': uncertain_count / total,
        'uncertain_accuracy': uncertain_correct / uncertain_count if uncertain_count > 0 else 0,

        'certain_count': certain_count,
        'certain_accuracy': certain_correct / certain_count if certain_count > 0 else 0,

        'all_agree_count': all_agree_count,
        'all_agree_rate': all_agree_count / total,
        'all_agree_accuracy': all_agree_correct / all_agree_count if all_agree_count > 0 else 0,

        'avg_disagreement': np.mean(disagreements),
        'avg_confidence_single': np.mean(confidences_single),
        'avg_confidence_ensemble': np.mean(confidences_ensemble),
    }


def evaluate_on_edge_blur(model, data_dir, device, uncertainty_threshold=0.15):
    """Evaluate on edge-blurred test set."""
    from edge_blur_test import EdgeBlurTransform, TestDataset

    # Create edge-blurred dataset
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    test_dataset = TestDataset(data_dir, transform, use_histeq=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)

    inference = MultiPreprocessInference(model, device, uncertainty_threshold)
    preprocessor = MultiPreprocessor()

    # Evaluate on original and edge-blurred
    results = {'original': [], 'light': [], 'medium': [], 'heavy': []}
    blur_transforms = {
        'original': lambda x: x,
        'light': EdgeBlurTransform('light'),
        'medium': EdgeBlurTransform('medium'),
        'heavy': EdgeBlurTransform('heavy'),
    }

    for batch in tqdm(test_loader, desc='Edge blur eval'):
        # Get original images (before tensor conversion)
        # We need to reload and process manually
        pass  # Skip for now, just use the main evaluation

    return results


def print_results(results: Dict, title: str = "Results"):
    """Print evaluation results."""
    print(f"\n{'='*60}")
    print(f"{title}")
    print(f"{'='*60}")

    print(f"\nTotal samples: {results['total']}")

    print(f"\n--- Single Preprocessing Accuracy ---")
    for name, acc in results['single_accuracy'].items():
        print(f"  {name:12}: {acc:.1%}")

    print(f"\n--- Ensemble Accuracy ---")
    print(f"  Mean aggregation:     {results['mean_accuracy']:.1%}")
    print(f"  Weighted aggregation: {results['weighted_accuracy']:.1%}")

    print(f"\n--- Uncertainty Analysis ---")
    print(f"  Uncertain samples: {results['uncertain_count']} ({results['uncertain_rate']:.1%})")
    print(f"  Uncertain accuracy: {results['uncertain_accuracy']:.1%}")
    print(f"  Certain samples: {results['certain_count']} ({1-results['uncertain_rate']:.1%})")
    print(f"  Certain accuracy: {results['certain_accuracy']:.1%}")

    print(f"\n--- Agreement Analysis ---")
    print(f"  All methods agree: {results['all_agree_count']} ({results['all_agree_rate']:.1%})")
    print(f"  Agreement accuracy: {results['all_agree_accuracy']:.1%}")

    print(f"\n--- Confidence & Disagreement ---")
    print(f"  Avg single confidence: {results['avg_confidence_single']:.3f}")
    print(f"  Avg ensemble confidence: {results['avg_confidence_ensemble']:.3f}")
    print(f"  Avg disagreement: {results['avg_disagreement']:.4f}")


def create_visualization(results_single, results_multi, output_path):
    """Create comparison visualization."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # Accuracy comparison
    ax = axes[0, 0]
    methods = ['Original', 'HistEq', 'CLAHE', 'Blur', 'Mean Ens.', 'Weighted Ens.']
    accuracies = [
        results_multi['single_accuracy']['original'],
        results_multi['single_accuracy']['histeq'],
        results_multi['single_accuracy']['clahe'],
        results_multi['single_accuracy']['blur'],
        results_multi['mean_accuracy'],
        results_multi['weighted_accuracy'],
    ]
    colors = ['steelblue'] * 4 + ['coral', 'green']
    bars = ax.bar(methods, [a*100 for a in accuracies], color=colors)
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Accuracy: Single vs Ensemble', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 100)
    ax.axhline(y=results_single * 100, color='red', linestyle='--',
               label=f'Single-pass baseline: {results_single:.1%}')
    ax.legend()
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{acc:.1%}', ha='center', fontsize=9)
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')

    # Uncertainty analysis
    ax = axes[0, 1]
    categories = ['Certain\nPredictions', 'Uncertain\nPredictions']
    counts = [results_multi['certain_count'], results_multi['uncertain_count']]
    accuracies = [results_multi['certain_accuracy'], results_multi['uncertain_accuracy']]

    x = np.arange(len(categories))
    width = 0.35

    bars1 = ax.bar(x - width/2, counts, width, label='Count', color='steelblue')
    ax2 = ax.twinx()
    bars2 = ax2.bar(x + width/2, [a*100 for a in accuracies], width, label='Accuracy', color='coral')

    ax.set_ylabel('Count', color='steelblue')
    ax2.set_ylabel('Accuracy (%)', color='coral')
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_title('Uncertainty Detection', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left')
    ax2.legend(loc='upper right')

    # Agreement analysis
    ax = axes[0, 2]
    labels = ['All Agree', 'Disagree']
    sizes = [results_multi['all_agree_count'],
             results_multi['total'] - results_multi['all_agree_count']]
    colors = ['lightgreen', 'lightcoral']
    explode = (0.05, 0)

    ax.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%',
           shadow=True, startangle=90)
    ax.set_title(f'Preprocessing Agreement\n(Agree acc: {results_multi["all_agree_accuracy"]:.1%})',
                 fontsize=14, fontweight='bold')

    # Improvement breakdown
    ax = axes[1, 0]
    improvement = results_multi['weighted_accuracy'] - results_single
    ax.bar(['Single-pass', 'Multi-preprocess'],
           [results_single * 100, results_multi['weighted_accuracy'] * 100],
           color=['steelblue', 'green'])
    ax.set_ylabel('Accuracy (%)')
    ax.set_title(f'Accuracy Improvement: {improvement:+.1%}', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 100)

    # Confidence comparison
    ax = axes[1, 1]
    conf_types = ['Single Avg', 'Ensemble']
    confs = [results_multi['avg_confidence_single'], results_multi['avg_confidence_ensemble']]
    ax.bar(conf_types, confs, color=['steelblue', 'coral'])
    ax.set_ylabel('Confidence')
    ax.set_title('Confidence Comparison', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1)

    # Summary
    ax = axes[1, 2]
    ax.axis('off')

    summary = f"""
    MULTI-PREPROCESSING ENSEMBLE SUMMARY
    =====================================

    Single-pass Accuracy: {results_single:.1%}
    Ensemble Accuracy:    {results_multi['weighted_accuracy']:.1%}
    Improvement:          {improvement:+.1%}

    Uncertainty Detection:
    • Threshold: disagreement > 0.15
    • Uncertain samples: {results_multi['uncertain_count']} ({results_multi['uncertain_rate']:.1%})
    • Uncertain accuracy: {results_multi['uncertain_accuracy']:.1%}
    • Certain accuracy:   {results_multi['certain_accuracy']:.1%}

    When all methods agree ({results_multi['all_agree_rate']:.1%} of samples):
    • Accuracy: {results_multi['all_agree_accuracy']:.1%}

    Preprocessing Methods:
    • Original, HistEq, CLAHE, Light Blur
    • Aggregation: Entropy-weighted voting
    """
    ax.text(0.05, 0.95, summary, transform=ax.transAxes,
            fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

    plt.suptitle('Multi-Preprocessing Ensemble Inference Results',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Multi-Preprocessing Ensemble Inference')
    parser.add_argument('--model', type=str, default='models/autoscanai_diverse_trained.pth')
    parser.add_argument('--data-dir', type=str, default='data/Testing')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--uncertainty-threshold', type=float, default=0.15)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    print("=" * 70)
    print("MULTI-PREPROCESSING ENSEMBLE INFERENCE")
    print("=" * 70)
    print("\nPreprocessing methods:")
    print("  1. Original image")
    print("  2. Histogram equalization")
    print("  3. CLAHE")
    print("  4. Light Gaussian blur (sigma=0.5)")
    print(f"\nUncertainty threshold: {args.uncertainty_threshold}")

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load model
    model_path = ROOT / args.model
    print(f"\nLoading model: {model_path.name}")

    model = DiverseModel(num_classes=4)
    checkpoint = torch.load(str(model_path), map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    # Data loader
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    test_dataset = MultiPreprocessDataset(ROOT / args.data_dir, transform)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                             shuffle=False, num_workers=4, pin_memory=True)

    # === Single-pass baseline ===
    print("\n" + "-" * 60)
    print("Evaluating single-pass inference (histeq only)...")

    single_correct = 0
    single_total = 0

    with torch.no_grad():
        for batch in tqdm(test_loader, desc='Single-pass'):
            images = batch['histeq'].to(device)
            labels = batch['label']

            logits = model(images)
            preds = logits.argmax(dim=1).cpu()

            single_correct += (preds == labels).sum().item()
            single_total += labels.size(0)

    single_accuracy = single_correct / single_total
    print(f"Single-pass accuracy: {single_accuracy:.1%}")

    # === Multi-preprocessing ensemble ===
    print("\n" + "-" * 60)
    print("Evaluating multi-preprocessing ensemble...")

    results_multi = evaluate_multi_preprocess(
        model, test_loader, device, args.uncertainty_threshold
    )

    print_results(results_multi, "MULTI-PREPROCESSING ENSEMBLE RESULTS")

    # === Comparison ===
    print("\n" + "=" * 60)
    print("COMPARISON: Single-pass vs Multi-preprocessing")
    print("=" * 60)

    improvement = results_multi['weighted_accuracy'] - single_accuracy
    print(f"\nSingle-pass accuracy:  {single_accuracy:.1%}")
    print(f"Ensemble accuracy:     {results_multi['weighted_accuracy']:.1%}")
    print(f"Improvement:           {improvement:+.1%}")

    print(f"\nUncertainty capture:")
    print(f"  • {results_multi['uncertain_rate']:.1%} flagged as uncertain")
    print(f"  • Uncertain predictions are {results_multi['uncertain_accuracy']:.1%} accurate")
    print(f"  • Certain predictions are {results_multi['certain_accuracy']:.1%} accurate")

    if results_multi['certain_accuracy'] > results_multi['uncertain_accuracy']:
        print(f"  ✓ Uncertainty flag correctly identifies harder samples!")

    # Create visualization
    output_path = ROOT / 'docs' / 'dicom_pipeline' / 'multi_preprocess_results.png'
    create_visualization(single_accuracy, results_multi, output_path)
    print(f"\nVisualization saved: {output_path}")

    return 0


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""
Two-Stage ROI Inference Pipeline

Stage 1:
- Run full-image classification
- Compute GradCAM
- Extract ROI bounding box from top 20% CAM activation

Stage 2:
- Crop ROI with padding
- Re-run classifier on ROI
- Aggregate: final_prob = 0.6 * full + 0.4 * roi

Reliability flagging:
- If full-image != ROI prediction OR ROI confidence < 0.6
- Downgrade confidence, mark as low reliability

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
from typing import Dict, Tuple, Optional

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


class GradCAMExtractor:
    """Extract GradCAM attention maps."""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input, output):
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def get_cam(self, input_tensor, class_idx=None):
        """
        Generate GradCAM for input.

        Args:
            input_tensor: Input image tensor (1, C, H, W)
            class_idx: Target class (None = predicted class)

        Returns:
            cam: Normalized CAM (H, W)
            pred_class: Predicted class index
            confidence: Prediction confidence
        """
        self.model.eval()
        input_tensor = input_tensor.requires_grad_(True)

        # Forward pass
        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1)

        pred_class = probs.argmax(dim=1).item()
        confidence = probs[0, pred_class].item()

        if class_idx is None:
            class_idx = pred_class

        # Backward pass
        self.model.zero_grad()
        one_hot = torch.zeros_like(logits)
        one_hot[0, class_idx] = 1
        logits.backward(gradient=one_hot, retain_graph=True)

        # Generate CAM
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # Resize to input size
        cam = F.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        # Normalize
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam, pred_class, confidence


class DiverseModel(nn.Module):
    """Diverse-trained model with GradCAM support."""

    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

        # Target layer for GradCAM
        self.target_layer = self.backbone.layer4[-1].conv2

    def forward(self, x):
        return self.backbone(x) / self.temperature


def extract_roi_bbox(cam: np.ndarray, threshold_percentile: float = 80,
                     padding: float = 0.1, min_size: int = 32) -> Tuple[int, int, int, int]:
    """
    Extract ROI bounding box from CAM.

    Args:
        cam: Normalized CAM (H, W)
        threshold_percentile: Top % of activation to consider (default 20% -> 80th percentile)
        padding: Padding factor around ROI
        min_size: Minimum ROI size

    Returns:
        (x1, y1, x2, y2) bounding box coordinates
    """
    h, w = cam.shape

    # Threshold at top percentile
    threshold = np.percentile(cam, threshold_percentile)
    mask = (cam >= threshold).astype(np.uint8)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        # No significant activation - return center crop
        center_size = min(h, w) // 2
        cx, cy = w // 2, h // 2
        return cx - center_size // 2, cy - center_size // 2, cx + center_size // 2, cy + center_size // 2

    # Find bounding box of all contours
    x_min, y_min = w, h
    x_max, y_max = 0, 0

    for contour in contours:
        x, y, cw, ch = cv2.boundingRect(contour)
        x_min = min(x_min, x)
        y_min = min(y_min, y)
        x_max = max(x_max, x + cw)
        y_max = max(y_max, y + ch)

    # Add padding
    box_w = x_max - x_min
    box_h = y_max - y_min
    pad_w = int(box_w * padding)
    pad_h = int(box_h * padding)

    x1 = max(0, x_min - pad_w)
    y1 = max(0, y_min - pad_h)
    x2 = min(w, x_max + pad_w)
    y2 = min(h, y_max + pad_h)

    # Ensure minimum size
    if x2 - x1 < min_size:
        center_x = (x1 + x2) // 2
        x1 = max(0, center_x - min_size // 2)
        x2 = min(w, center_x + min_size // 2)

    if y2 - y1 < min_size:
        center_y = (y1 + y2) // 2
        y1 = max(0, center_y - min_size // 2)
        y2 = min(h, center_y + min_size // 2)

    return x1, y1, x2, y2


class TwoStageInference:
    """Two-stage inference with ROI extraction."""

    def __init__(self, model, device, full_weight=0.6, roi_weight=0.4,
                 roi_conf_threshold=0.6, cam_threshold_percentile=80):
        """
        Args:
            model: PyTorch model
            device: torch device
            full_weight: Weight for full-image prediction
            roi_weight: Weight for ROI prediction
            roi_conf_threshold: Confidence threshold for ROI
            cam_threshold_percentile: Percentile for CAM thresholding
        """
        self.model = model
        self.device = device
        self.full_weight = full_weight
        self.roi_weight = roi_weight
        self.roi_conf_threshold = roi_conf_threshold
        self.cam_threshold_percentile = cam_threshold_percentile

        self.cam_extractor = GradCAMExtractor(model, model.target_layer)

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

    def predict(self, image: np.ndarray) -> Dict:
        """
        Two-stage prediction.

        Args:
            image: Grayscale image (H, W) uint8

        Returns:
            Dictionary with prediction results
        """
        # Ensure uint8
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        # Resize for consistency
        image = cv2.resize(image, (224, 224))

        # Apply histogram equalization
        image_eq = cv2.equalizeHist(image)

        # === Stage 1: Full image classification ===
        img_rgb = np.stack([image_eq] * 3, axis=-1)
        img_tensor = self.transform(img_rgb).unsqueeze(0).to(self.device)

        cam, full_pred, full_conf = self.cam_extractor.get_cam(img_tensor)

        # Get full probabilities
        with torch.no_grad():
            full_logits = self.model(img_tensor)
            full_probs = F.softmax(full_logits, dim=1)[0].cpu().numpy()

        # === Extract ROI ===
        x1, y1, x2, y2 = extract_roi_bbox(cam, self.cam_threshold_percentile)

        # Crop ROI
        roi = image_eq[y1:y2, x1:x2]
        roi_resized = cv2.resize(roi, (224, 224))

        # === Stage 2: ROI classification ===
        roi_rgb = np.stack([roi_resized] * 3, axis=-1)
        roi_tensor = self.transform(roi_rgb).unsqueeze(0).to(self.device)

        with torch.no_grad():
            roi_logits = self.model(roi_tensor)
            roi_probs = F.softmax(roi_logits, dim=1)[0].cpu().numpy()

        roi_pred = roi_probs.argmax()
        roi_conf = roi_probs[roi_pred]

        # === Aggregate ===
        final_probs = self.full_weight * full_probs + self.roi_weight * roi_probs
        final_pred = final_probs.argmax()
        final_conf = final_probs[final_pred]

        # === Reliability assessment ===
        predictions_agree = (full_pred == roi_pred)
        roi_confident = (roi_conf >= self.roi_conf_threshold)

        is_reliable = predictions_agree and roi_confident

        # Downgrade confidence if unreliable
        if not is_reliable:
            confidence_penalty = 0.3 if not predictions_agree else 0.15
            adjusted_conf = max(0.25, final_conf - confidence_penalty)
        else:
            adjusted_conf = final_conf

        # Confidence shift
        conf_shift = final_conf - full_conf

        return {
            # Stage 1 results
            'full_prediction': CLASS_NAMES[full_pred],
            'full_confidence': full_conf,
            'full_probs': full_probs,
            'cam': cam,

            # ROI info
            'roi_bbox': (x1, y1, x2, y2),
            'roi_size': (x2 - x1, y2 - y1),

            # Stage 2 results
            'roi_prediction': CLASS_NAMES[roi_pred],
            'roi_confidence': roi_conf,
            'roi_probs': roi_probs,

            # Aggregated results
            'final_prediction': CLASS_NAMES[final_pred],
            'final_confidence': final_conf,
            'final_probs': final_probs,

            # Reliability
            'predictions_agree': predictions_agree,
            'roi_confident': roi_confident,
            'is_reliable': is_reliable,
            'adjusted_confidence': adjusted_conf,

            # Confidence shift
            'confidence_shift': conf_shift,
        }


class TestDataset(Dataset):
    """Dataset for testing."""

    def __init__(self, data_dir, use_histeq=False):
        self.data_dir = Path(data_dir)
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
        img = np.array(Image.open(img_path).convert('L'))
        img = cv2.resize(img, (224, 224))

        if self.use_histeq:
            img = cv2.equalizeHist(img)

        return {
            'image': img,
            'label': label,
            'name': img_path.name,
            'class_name': CLASS_NAMES[label],
        }


def evaluate_two_stage(inference: TwoStageInference, dataset: TestDataset,
                       device, desc: str = "Evaluating") -> Dict:
    """Evaluate two-stage inference."""

    # Metrics
    full_correct = 0
    roi_correct = 0
    final_correct = 0
    total = 0

    agree_count = 0
    agree_correct = 0

    unreliable_count = 0
    unreliable_wrong = 0  # Wrong predictions that ARE flagged as unreliable
    reliable_wrong = 0    # Wrong predictions that are NOT flagged

    confidence_shifts = []
    roi_sizes = []

    # Per-class metrics
    class_results = {cls: {'total': 0, 'correct': 0, 'unreliable': 0}
                     for cls in CLASS_NAMES}

    for sample in tqdm(dataset, desc=desc):
        image = sample['image']
        label = sample['label']
        class_name = sample['class_name']

        result = inference.predict(image)

        full_pred_idx = CLASS_NAMES.index(result['full_prediction'])
        roi_pred_idx = CLASS_NAMES.index(result['roi_prediction'])
        final_pred_idx = CLASS_NAMES.index(result['final_prediction'])

        total += 1
        class_results[class_name]['total'] += 1

        # Accuracy
        if full_pred_idx == label:
            full_correct += 1
        if roi_pred_idx == label:
            roi_correct += 1
        if final_pred_idx == label:
            final_correct += 1
            class_results[class_name]['correct'] += 1

        # Agreement
        if result['predictions_agree']:
            agree_count += 1
            if final_pred_idx == label:
                agree_correct += 1

        # Reliability flagging
        if not result['is_reliable']:
            unreliable_count += 1
            class_results[class_name]['unreliable'] += 1
            if final_pred_idx != label:
                unreliable_wrong += 1  # Correctly flagged a wrong prediction
        else:
            if final_pred_idx != label:
                reliable_wrong += 1  # Missed flagging a wrong prediction

        confidence_shifts.append(result['confidence_shift'])
        roi_sizes.append(result['roi_size'][0] * result['roi_size'][1])

    # Calculate error capture rate
    total_errors = total - final_correct
    errors_flagged = unreliable_wrong
    error_capture_rate = errors_flagged / total_errors if total_errors > 0 else 0

    return {
        'total': total,
        'full_accuracy': full_correct / total,
        'roi_accuracy': roi_correct / total,
        'final_accuracy': final_correct / total,

        'agree_count': agree_count,
        'agree_rate': agree_count / total,
        'agree_accuracy': agree_correct / agree_count if agree_count > 0 else 0,

        'unreliable_count': unreliable_count,
        'unreliable_rate': unreliable_count / total,

        'total_errors': total_errors,
        'errors_flagged': errors_flagged,
        'errors_missed': reliable_wrong,
        'error_capture_rate': error_capture_rate,

        'avg_confidence_shift': np.mean(confidence_shifts),
        'avg_roi_size': np.mean(roi_sizes),

        'class_results': class_results,
    }


def print_results(results: Dict, title: str = "Results"):
    """Print evaluation results."""
    print(f"\n{'='*60}")
    print(f"{title}")
    print(f"{'='*60}")

    print(f"\nTotal samples: {results['total']}")

    print(f"\n--- Accuracy ---")
    print(f"  Full-image only:    {results['full_accuracy']:.1%}")
    print(f"  ROI only:           {results['roi_accuracy']:.1%}")
    print(f"  Two-stage (0.6/0.4): {results['final_accuracy']:.1%}")

    print(f"\n--- Agreement ---")
    print(f"  Full & ROI agree: {results['agree_count']} ({results['agree_rate']:.1%})")
    print(f"  When agree, accuracy: {results['agree_accuracy']:.1%}")

    print(f"\n--- Reliability Flagging ---")
    print(f"  Flagged unreliable: {results['unreliable_count']} ({results['unreliable_rate']:.1%})")
    print(f"  Total errors: {results['total_errors']}")
    print(f"  Errors correctly flagged: {results['errors_flagged']} ({results['error_capture_rate']:.1%})")
    print(f"  Errors missed: {results['errors_missed']}")

    print(f"\n--- Confidence ---")
    print(f"  Avg confidence shift: {results['avg_confidence_shift']:+.4f}")
    print(f"  Avg ROI size: {results['avg_roi_size']:.0f} pixels")


def create_visualization(results_normal, results_tumor, results_edge, output_path):
    """Create comparison visualization."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # Accuracy comparison across datasets
    ax = axes[0, 0]
    datasets = ['Normal', 'Tumor', 'Edge Blur']
    full_acc = [results_normal['full_accuracy'], results_tumor['full_accuracy'],
                results_edge['full_accuracy'] if results_edge else 0]
    final_acc = [results_normal['final_accuracy'], results_tumor['final_accuracy'],
                 results_edge['final_accuracy'] if results_edge else 0]

    x = np.arange(len(datasets))
    width = 0.35

    ax.bar(x - width/2, [a*100 for a in full_acc], width, label='Full-image', color='steelblue')
    ax.bar(x + width/2, [a*100 for a in final_acc], width, label='Two-stage', color='coral')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Accuracy by Dataset', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(datasets)
    ax.legend()
    ax.set_ylim(0, 100)

    # Error capture rate
    ax = axes[0, 1]
    capture_rates = [results_normal['error_capture_rate'],
                     results_tumor['error_capture_rate'],
                     results_edge['error_capture_rate'] if results_edge else 0]
    colors = ['green' if r > 0.5 else 'orange' if r > 0.3 else 'red' for r in capture_rates]
    ax.bar(datasets, [r*100 for r in capture_rates], color=colors)
    ax.set_ylabel('Error Capture Rate (%)')
    ax.set_title('How Many Errors Are Flagged', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 100)
    ax.axhline(y=50, color='green', linestyle='--', label='Target 50%')
    ax.legend()

    # Agreement vs accuracy
    ax = axes[0, 2]
    agree_rates = [results_normal['agree_rate'], results_tumor['agree_rate'],
                   results_edge['agree_rate'] if results_edge else 0]
    agree_accs = [results_normal['agree_accuracy'], results_tumor['agree_accuracy'],
                  results_edge['agree_accuracy'] if results_edge else 0]

    ax.scatter(agree_rates, agree_accs, s=200, c=['blue', 'red', 'green'], alpha=0.7)
    for i, ds in enumerate(datasets):
        ax.annotate(ds, (agree_rates[i], agree_accs[i]), fontsize=10, ha='center', va='bottom')
    ax.set_xlabel('Agreement Rate')
    ax.set_ylabel('Accuracy When Agree')
    ax.set_title('Agreement Analysis', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3)

    # Reliability breakdown
    ax = axes[1, 0]
    categories = ['Reliable\nCorrect', 'Reliable\nWrong', 'Unreliable\nCorrect', 'Unreliable\nWrong']

    def get_breakdown(r):
        reliable_correct = r['final_accuracy'] * r['total'] - r['errors_missed']
        return [
            reliable_correct,
            r['errors_missed'],
            r['unreliable_count'] - r['errors_flagged'],
            r['errors_flagged'],
        ]

    combined = results_tumor  # Use tumor results as example
    breakdown = get_breakdown(combined)
    colors = ['green', 'red', 'orange', 'darkred']
    ax.bar(categories, breakdown, color=colors)
    ax.set_ylabel('Count')
    ax.set_title('Reliability Breakdown (Tumor Cases)', fontsize=14, fontweight='bold')

    # Confidence shift distribution
    ax = axes[1, 1]
    shifts = [results_normal['avg_confidence_shift'],
              results_tumor['avg_confidence_shift'],
              results_edge['avg_confidence_shift'] if results_edge else 0]
    colors = ['green' if s > 0 else 'red' for s in shifts]
    ax.bar(datasets, shifts, color=colors)
    ax.set_ylabel('Avg Confidence Shift')
    ax.set_title('Confidence Change (Two-stage vs Full)', fontsize=14, fontweight='bold')
    ax.axhline(y=0, color='black', linewidth=0.5)

    # Summary
    ax = axes[1, 2]
    ax.axis('off')

    summary = f"""
    TWO-STAGE ROI INFERENCE SUMMARY
    ================================

    Pipeline:
    1. Full-image classification + GradCAM
    2. Extract ROI from top 20% CAM
    3. Classify ROI
    4. Aggregate: 0.6*full + 0.4*roi

    Reliability Flagging:
    - If full ≠ ROI prediction
    - OR ROI confidence < 0.6
    → Mark as unreliable

    Results (Tumor Cases):
    • Full-image acc: {results_tumor['full_accuracy']:.1%}
    • Two-stage acc:  {results_tumor['final_accuracy']:.1%}
    • Error capture:  {results_tumor['error_capture_rate']:.1%}
    • Agreement rate: {results_tumor['agree_rate']:.1%}
    • When agree acc: {results_tumor['agree_accuracy']:.1%}
    """
    ax.text(0.05, 0.95, summary, transform=ax.transAxes,
            fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

    plt.suptitle('Two-Stage ROI Inference Results', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Two-Stage ROI Inference')
    parser.add_argument('--model', type=str, default='models/autoscanai_diverse_trained.pth')
    parser.add_argument('--data-dir', type=str, default='data/Testing')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    print("=" * 70)
    print("TWO-STAGE ROI INFERENCE PIPELINE")
    print("=" * 70)
    print("\nStage 1: Full-image classification + GradCAM")
    print("Stage 2: ROI extraction + classification")
    print("Aggregation: final = 0.6*full + 0.4*roi")

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    # Load model
    model_path = ROOT / args.model
    print(f"Loading model: {model_path.name}")

    model = DiverseModel(num_classes=4)
    checkpoint = torch.load(str(model_path), map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model = model.to(device)
    model.eval()

    # Initialize two-stage inference
    inference = TwoStageInference(
        model, device,
        full_weight=0.6,
        roi_weight=0.4,
        roi_conf_threshold=0.6,
        cam_threshold_percentile=80
    )

    # === Evaluate on different subsets ===

    # 1. Normal brains (notumor class)
    print("\n" + "-" * 60)
    print("Evaluating on NORMAL BRAINS...")
    normal_dataset = TestDataset(ROOT / args.data_dir / 'notumor')
    if len(normal_dataset) > 0:
        results_normal = evaluate_two_stage(inference, normal_dataset, device, "Normal brains")
        print_results(results_normal, "NORMAL BRAINS RESULTS")
    else:
        print("No notumor samples found")
        results_normal = None

    # 2. Tumor cases
    print("\n" + "-" * 60)
    print("Evaluating on TUMOR CASES...")

    # Combine tumor classes
    class TumorDataset(Dataset):
        def __init__(self, data_dir):
            self.samples = []
            for cls_name in ['glioma', 'meningioma', 'pituitary']:
                cls_dir = Path(data_dir) / cls_name
                if cls_dir.exists():
                    cls_idx = CLASS_NAMES.index(cls_name)
                    for img_path in cls_dir.glob('*.jpg'):
                        self.samples.append((img_path, cls_idx, cls_name))
            print(f"Loaded {len(self.samples)} tumor samples")

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            img_path, label, class_name = self.samples[idx]
            img = np.array(Image.open(img_path).convert('L'))
            img = cv2.resize(img, (224, 224))
            return {'image': img, 'label': label, 'name': img_path.name, 'class_name': class_name}

    tumor_dataset = TumorDataset(ROOT / args.data_dir)
    if len(tumor_dataset) > 0:
        results_tumor = evaluate_two_stage(inference, tumor_dataset, device, "Tumor cases")
        print_results(results_tumor, "TUMOR CASES RESULTS")
    else:
        print("No tumor samples found")
        results_tumor = None

    # 3. Full test set
    print("\n" + "-" * 60)
    print("Evaluating on FULL TEST SET...")
    full_dataset = TestDataset(ROOT / args.data_dir)
    results_full = evaluate_two_stage(inference, full_dataset, device, "Full test set")
    print_results(results_full, "FULL TEST SET RESULTS")

    # === Create visualization ===
    output_path = ROOT / 'docs' / 'dicom_pipeline' / 'two_stage_inference_results.png'

    if results_normal and results_tumor:
        create_visualization(results_normal, results_tumor, results_full, output_path)
        print(f"\nVisualization saved: {output_path}")

    # === Summary ===
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    print(f"\nTwo-stage inference improves error detection:")
    print(f"  • Captures {results_full['error_capture_rate']:.1%} of errors via reliability flag")
    print(f"  • When full & ROI agree ({results_full['agree_rate']:.1%}), accuracy is {results_full['agree_accuracy']:.1%}")

    return 0


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""
Multi-Slice DICOM Inference Pipeline with GradCAM Consistency

For each target slice i:
1. Load slices i-1, i, i+1
2. Run inference on each slice
3. Aggregate predictions using majority voting
4. Compute GradCAM for each slice
5. Measure CAM spatial overlap (IoU)
6. Mark as uncertain if: disagreement OR low CAM overlap

Rules:
- If majority agrees → boost confidence
- If disagreement → mark uncertain
- If CAM IoU < threshold → mark CAM as unstable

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
from collections import Counter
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
    """GradCAM implementation for visualization."""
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
        """Generate GradCAM heatmap."""
        self.model.zero_grad()
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1)

        # Backward pass
        one_hot = torch.zeros_like(output)
        for i, tc in enumerate(target_class):
            one_hot[i, tc] = 1
        output.backward(gradient=one_hot, retain_graph=True)

        # Generate CAM
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # Normalize
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode='bilinear', align_corners=False)
        cam_min = cam.view(cam.size(0), -1).min(dim=1)[0].view(-1, 1, 1, 1)
        cam_max = cam.view(cam.size(0), -1).max(dim=1)[0].view(-1, 1, 1, 1)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return cam.squeeze(1), output


def compute_cam_iou(cam1, cam2, threshold=0.5):
    """
    Compute IoU between two CAM masks.

    Args:
        cam1, cam2: CAM heatmaps (H, W) in [0, 1]
        threshold: Threshold for binarization

    Returns:
        IoU score in [0, 1]
    """
    # Binarize
    mask1 = (cam1 > threshold).astype(np.float32)
    mask2 = (cam2 > threshold).astype(np.float32)

    # Compute IoU
    intersection = (mask1 * mask2).sum()
    union = ((mask1 + mask2) > 0).sum()

    if union == 0:
        return 1.0  # Both empty

    return intersection / union


def compute_cam_correlation(cam1, cam2):
    """Compute Pearson correlation between two CAM heatmaps."""
    c1 = cam1.flatten()
    c2 = cam2.flatten()

    if c1.std() < 1e-8 or c2.std() < 1e-8:
        return 0.0

    return np.corrcoef(c1, c2)[0, 1]


class SimulatedDICOMSeries:
    """
    Simulate DICOM series from 2D images for testing.
    Creates synthetic adjacent slices with slight variations.
    """
    def __init__(self, data_dir, transform=None):
        self.transform = transform
        self.samples = []
        data_dir = Path(data_dir)

        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            cls_dir = data_dir / cls_name
            if cls_dir.exists():
                for img_path in sorted(cls_dir.glob('*.jpg')):
                    self.samples.append((img_path, cls_idx, cls_name))

        print(f"Loaded {len(self.samples)} samples for multi-slice simulation")

    def __len__(self):
        return len(self.samples)

    def get_triplet(self, idx):
        """
        Get a triplet of slices: (i-1, i, i+1).
        Simulates adjacent slices with slight transformations.
        """
        img_path, label, cls_name = self.samples[idx]

        # Load center slice (slice i)
        img_center = np.array(Image.open(img_path).convert('L'))
        img_center = cv2.resize(img_center, (224, 224))

        # Simulate adjacent slices with slight variations
        # In real DICOM, these would be actual adjacent slices

        # Slice i-1: slightly dimmer, slight translation
        img_prev = img_center.astype(np.float32) * 0.95
        M_prev = np.float32([[1, 0, -2], [0, 1, -1]])
        img_prev = cv2.warpAffine(img_prev.astype(np.uint8), M_prev, (224, 224))

        # Slice i+1: slightly brighter, slight translation
        img_next = np.clip(img_center.astype(np.float32) * 1.05, 0, 255)
        M_next = np.float32([[1, 0, 2], [0, 1, 1]])
        img_next = cv2.warpAffine(img_next.astype(np.uint8), M_next, (224, 224))

        # Apply histogram equalization
        img_prev = cv2.equalizeHist(img_prev.astype(np.uint8))
        img_center = cv2.equalizeHist(img_center)
        img_next = cv2.equalizeHist(img_next.astype(np.uint8))

        def to_tensor(arr):
            arr_rgb = np.stack([arr] * 3, axis=-1)
            pil = Image.fromarray(arr_rgb)
            if self.transform:
                return self.transform(pil)
            return transforms.ToTensor()(pil)

        return {
            'slices': [to_tensor(img_prev), to_tensor(img_center), to_tensor(img_next)],
            'images_np': [img_prev, img_center, img_next],
            'label': label,
            'cls_name': cls_name,
            'name': img_path.name,
            'path': img_path,
        }


class MultiSliceInference:
    """
    Multi-slice inference with GradCAM consistency checking.
    """
    def __init__(self, model, device, cam_iou_threshold=0.3, confidence_threshold=0.6):
        self.model = model
        self.device = device
        self.cam_iou_threshold = cam_iou_threshold
        self.confidence_threshold = confidence_threshold

        # Setup GradCAM
        target_layer = model.backbone.layer4[-1]
        self.gradcam = GradCAM(model, target_layer)

    def infer_triplet(self, slices):
        """
        Run inference on a triplet of slices.

        Args:
            slices: List of 3 tensors [slice_prev, slice_center, slice_next]

        Returns:
            Dictionary with inference results
        """
        # Stack slices
        batch = torch.stack(slices).to(self.device)

        # Run inference
        with torch.enable_grad():
            cams, logits = self.gradcam.generate(batch)

        probs = F.softmax(logits, dim=1).detach()
        preds = probs.argmax(dim=1).cpu().numpy()
        confs = probs.max(dim=1)[0].cpu().numpy()
        cams_np = cams.detach().cpu().numpy()

        # Get predictions for each slice
        pred_prev, pred_center, pred_next = preds
        conf_prev, conf_center, conf_next = confs
        cam_prev, cam_center, cam_next = cams_np

        # Majority voting
        vote_counts = Counter([pred_prev, pred_center, pred_next])
        majority_pred, majority_count = vote_counts.most_common(1)[0]

        # Agreement analysis
        all_agree = (majority_count == 3)
        partial_agree = (majority_count == 2)
        no_agreement = (majority_count == 1)

        # Compute CAM IoU between center and adjacent slices
        iou_prev_center = compute_cam_iou(cam_prev, cam_center)
        iou_center_next = compute_cam_iou(cam_center, cam_next)
        iou_prev_next = compute_cam_iou(cam_prev, cam_next)

        mean_iou = (iou_prev_center + iou_center_next + iou_prev_next) / 3

        # CAM correlation
        corr_prev_center = compute_cam_correlation(cam_prev, cam_center)
        corr_center_next = compute_cam_correlation(cam_center, cam_next)
        mean_corr = (corr_prev_center + corr_center_next) / 2

        # Determine final prediction and confidence
        if all_agree:
            # Boost confidence
            final_pred = majority_pred
            final_conf = min(1.0, (conf_prev + conf_center + conf_next) / 3 * 1.1)
            confidence_boost = True
        elif partial_agree:
            # Use majority prediction with average confidence
            final_pred = majority_pred
            # Weight by agreement
            agreeing_confs = [c for p, c in zip(preds, confs) if p == majority_pred]
            final_conf = np.mean(agreeing_confs)
            confidence_boost = False
        else:
            # No agreement - use center slice but mark uncertain
            final_pred = pred_center
            final_conf = conf_center * 0.7  # Reduce confidence
            confidence_boost = False

        # Determine reliability flags
        prediction_uncertain = no_agreement or (final_conf < self.confidence_threshold)
        cam_unstable = mean_iou < self.cam_iou_threshold
        suppress_3d = cam_unstable or prediction_uncertain

        return {
            # Slice-level predictions
            'pred_prev': pred_prev,
            'pred_center': pred_center,
            'pred_next': pred_next,
            'conf_prev': conf_prev,
            'conf_center': conf_center,
            'conf_next': conf_next,

            # CAMs
            'cam_prev': cam_prev,
            'cam_center': cam_center,
            'cam_next': cam_next,

            # Aggregated results
            'final_pred': final_pred,
            'final_conf': final_conf,
            'majority_count': majority_count,
            'confidence_boost': confidence_boost,

            # CAM consistency
            'iou_prev_center': iou_prev_center,
            'iou_center_next': iou_center_next,
            'mean_iou': mean_iou,
            'mean_corr': mean_corr,

            # Reliability flags
            'all_agree': all_agree,
            'partial_agree': partial_agree,
            'no_agreement': no_agreement,
            'prediction_uncertain': prediction_uncertain,
            'cam_unstable': cam_unstable,
            'suppress_3d': suppress_3d,
        }


def visualize_triplet_result(sample, result, save_path=None):
    """Create visualization panel for multi-slice inference."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))

    # Row 1: Original slices with predictions
    for i, (img_np, pred, conf, ax) in enumerate(zip(
        sample['images_np'],
        [result['pred_prev'], result['pred_center'], result['pred_next']],
        [result['conf_prev'], result['conf_center'], result['conf_next']],
        axes[0, :3]
    )):
        ax.imshow(img_np, cmap='gray')
        slice_name = ['i-1', 'i', 'i+1'][i]
        color = 'green' if pred == sample['label'] else 'red'
        ax.set_title(f"Slice {slice_name}\nPred: {CLASS_NAMES[pred]} ({conf:.2f})",
                    color=color, fontsize=10)
        ax.axis('off')

    # Row 1, Col 4: Summary
    ax_summary = axes[0, 3]
    ax_summary.axis('off')

    label_name = CLASS_NAMES[sample['label']]
    final_name = CLASS_NAMES[result['final_pred']]
    correct = result['final_pred'] == sample['label']

    summary_text = f"""MULTI-SLICE RESULT

Ground Truth: {label_name}
Final Pred: {final_name}
Final Conf: {result['final_conf']:.3f}

Agreement: {'3/3' if result['all_agree'] else '2/3' if result['partial_agree'] else '1/3'}
Conf Boost: {'Yes' if result['confidence_boost'] else 'No'}

CAM IoU: {result['mean_iou']:.3f}
CAM Corr: {result['mean_corr']:.3f}

Flags:
  Uncertain: {'Yes' if result['prediction_uncertain'] else 'No'}
  CAM Unstable: {'Yes' if result['cam_unstable'] else 'No'}
  Suppress 3D: {'Yes' if result['suppress_3d'] else 'No'}
"""
    color = 'green' if correct else 'red'
    ax_summary.text(0.05, 0.95, summary_text, transform=ax_summary.transAxes,
                   fontsize=9, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='lightyellow' if correct else 'mistyrose'))

    # Row 2: CAM heatmaps
    for i, (img_np, cam, ax) in enumerate(zip(
        sample['images_np'],
        [result['cam_prev'], result['cam_center'], result['cam_next']],
        axes[1, :3]
    )):
        ax.imshow(img_np, cmap='gray')
        ax.imshow(cam, cmap='jet', alpha=0.5)
        slice_name = ['i-1', 'i', 'i+1'][i]
        ax.set_title(f"CAM {slice_name}", fontsize=10)
        ax.axis('off')

    # Row 2, Col 4: CAM overlap visualization
    ax_overlap = axes[1, 3]

    # Create RGB overlay showing CAM agreement
    cam_prev = result['cam_prev']
    cam_center = result['cam_center']
    cam_next = result['cam_next']

    # Threshold CAMs
    thresh = 0.5
    mask_prev = (cam_prev > thresh).astype(np.float32)
    mask_center = (cam_center > thresh).astype(np.float32)
    mask_next = (cam_next > thresh).astype(np.float32)

    # Create RGB overlay: R=prev, G=center, B=next
    overlap = np.stack([mask_prev, mask_center, mask_next], axis=-1)

    ax_overlap.imshow(overlap)
    ax_overlap.set_title(f"CAM Overlap\nIoU: {result['mean_iou']:.3f}", fontsize=10)
    ax_overlap.axis('off')

    # Add color legend
    ax_overlap.text(0.02, 0.02, 'R=i-1, G=i, B=i+1\nWhite=all agree',
                   transform=ax_overlap.transAxes, fontsize=8,
                   verticalalignment='bottom', color='white',
                   bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

    plt.suptitle(f"Multi-Slice Inference: {sample['name']}", fontsize=12, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description='Multi-Slice DICOM Inference')
    parser.add_argument('--model', default='models/autoscanai_diverse_trained.pth',
                       help='Model checkpoint path')
    parser.add_argument('--data', default='data/Testing',
                       help='Test data directory')
    parser.add_argument('--cam-iou-threshold', type=float, default=0.3,
                       help='CAM IoU threshold for stability')
    parser.add_argument('--visualize', type=int, default=8,
                       help='Number of samples to visualize')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 70)
    print("MULTI-SLICE DICOM INFERENCE WITH GRADCAM CONSISTENCY")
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

    # Setup inference
    inference = MultiSliceInference(
        model, device,
        cam_iou_threshold=args.cam_iou_threshold
    )

    # Setup data
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    dataset = SimulatedDICOMSeries(ROOT / args.data, val_transform)

    # Run evaluation
    print(f"\nEvaluating on {len(dataset)} samples...")

    # Single-slice results
    single_correct = 0
    single_total = 0

    # Multi-slice results
    multi_correct = 0
    multi_total = 0

    # Detailed tracking
    all_agree_correct = 0
    all_agree_total = 0
    partial_agree_correct = 0
    partial_agree_total = 0
    no_agree_correct = 0
    no_agree_total = 0

    # CAM stability tracking
    cam_stable_correct = 0
    cam_stable_total = 0
    cam_unstable_correct = 0
    cam_unstable_total = 0

    # Flag tracking
    flagged_total = 0
    flagged_actually_wrong = 0
    unflagged_total = 0
    unflagged_actually_wrong = 0

    # IoU and correlation tracking
    all_ious = []
    all_corrs = []

    # Visualization samples
    vis_samples = []

    for idx in tqdm(range(len(dataset)), desc="Processing"):
        sample = dataset.get_triplet(idx)
        result = inference.infer_triplet(sample['slices'])

        label = sample['label']

        # Single-slice accuracy (center slice only)
        single_correct += (result['pred_center'] == label)
        single_total += 1

        # Multi-slice accuracy
        multi_correct += (result['final_pred'] == label)
        multi_total += 1

        is_correct = (result['final_pred'] == label)

        # Track by agreement level
        if result['all_agree']:
            all_agree_correct += is_correct
            all_agree_total += 1
        elif result['partial_agree']:
            partial_agree_correct += is_correct
            partial_agree_total += 1
        else:
            no_agree_correct += is_correct
            no_agree_total += 1

        # Track by CAM stability
        if not result['cam_unstable']:
            cam_stable_correct += is_correct
            cam_stable_total += 1
        else:
            cam_unstable_correct += is_correct
            cam_unstable_total += 1

        # Track flagging effectiveness
        flagged = result['prediction_uncertain'] or result['cam_unstable']
        if flagged:
            flagged_total += 1
            if not is_correct:
                flagged_actually_wrong += 1
        else:
            unflagged_total += 1
            if not is_correct:
                unflagged_actually_wrong += 1

        # Track IoU and correlation
        all_ious.append(result['mean_iou'])
        all_corrs.append(result['mean_corr'])

        # Collect visualization samples (mix of correct/incorrect, flagged/unflagged)
        if len(vis_samples) < args.visualize:
            if (idx < 2 or  # First few
                not is_correct or  # Errors
                result['cam_unstable'] or  # CAM unstable
                result['no_agreement']):  # Disagreement
                vis_samples.append((sample, result))

    # Print results
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)

    print(f"\n{'ACCURACY COMPARISON':=^50}")
    print(f"  Single-slice (center only): {single_correct/single_total:.1%}")
    print(f"  Multi-slice (majority vote): {multi_correct/multi_total:.1%}")

    improvement = (multi_correct/multi_total - single_correct/single_total) * 100
    print(f"  Improvement: {improvement:+.2f}%")

    print(f"\n{'BY AGREEMENT LEVEL':=^50}")
    if all_agree_total > 0:
        print(f"  All 3 agree (n={all_agree_total}): {all_agree_correct/all_agree_total:.1%}")
    if partial_agree_total > 0:
        print(f"  2 of 3 agree (n={partial_agree_total}): {partial_agree_correct/partial_agree_total:.1%}")
    if no_agree_total > 0:
        print(f"  No agreement (n={no_agree_total}): {no_agree_correct/no_agree_total:.1%}")

    print(f"\n{'BY CAM STABILITY':=^50}")
    if cam_stable_total > 0:
        print(f"  CAM stable (IoU >= {args.cam_iou_threshold}): {cam_stable_correct/cam_stable_total:.1%} (n={cam_stable_total})")
    if cam_unstable_total > 0:
        print(f"  CAM unstable (IoU < {args.cam_iou_threshold}): {cam_unstable_correct/cam_unstable_total:.1%} (n={cam_unstable_total})")

    print(f"\n{'CAM CONSISTENCY METRICS':=^50}")
    print(f"  Mean IoU: {np.mean(all_ious):.3f} (std: {np.std(all_ious):.3f})")
    print(f"  Mean Correlation: {np.mean(all_corrs):.3f} (std: {np.std(all_corrs):.3f})")
    print(f"  IoU < threshold: {sum(1 for x in all_ious if x < args.cam_iou_threshold)} / {len(all_ious)}")

    print(f"\n{'RELIABILITY FLAGGING':=^50}")
    print(f"  Total flagged: {flagged_total} ({flagged_total/multi_total:.1%})")
    print(f"  Total unflagged: {unflagged_total} ({unflagged_total/multi_total:.1%})")

    total_errors = (multi_total - multi_correct)
    if total_errors > 0:
        error_capture_rate = flagged_actually_wrong / total_errors
        print(f"\n  Errors captured by flags: {flagged_actually_wrong}/{total_errors} ({error_capture_rate:.1%})")

    if flagged_total > 0:
        precision = flagged_actually_wrong / flagged_total
        print(f"  Flag precision (flagged & wrong): {precision:.1%}")

    if unflagged_total > 0:
        unflagged_error_rate = unflagged_actually_wrong / unflagged_total
        print(f"  Unflagged error rate: {unflagged_error_rate:.1%}")

    # Save visualizations
    print(f"\n{'SAVING VISUALIZATIONS':=^50}")
    vis_dir = ROOT / 'docs' / 'dicom_pipeline' / 'multi_slice_vis'
    vis_dir.mkdir(parents=True, exist_ok=True)

    for i, (sample, result) in enumerate(vis_samples):
        save_path = vis_dir / f"multi_slice_{i+1}.png"
        visualize_triplet_result(sample, result, save_path)
        print(f"  Saved: {save_path.name}")

    # Create summary visualization
    create_summary_visualization(
        single_acc=single_correct/single_total,
        multi_acc=multi_correct/multi_total,
        agree_results={
            'all': (all_agree_correct, all_agree_total),
            'partial': (partial_agree_correct, partial_agree_total),
            'none': (no_agree_correct, no_agree_total),
        },
        cam_results={
            'stable': (cam_stable_correct, cam_stable_total),
            'unstable': (cam_unstable_correct, cam_unstable_total),
        },
        flag_results={
            'flagged_wrong': flagged_actually_wrong,
            'flagged_total': flagged_total,
            'unflagged_wrong': unflagged_actually_wrong,
            'unflagged_total': unflagged_total,
        },
        iou_data=all_ious,
        save_path=ROOT / 'docs' / 'dicom_pipeline' / 'multi_slice_summary.png'
    )

    return 0


def create_summary_visualization(single_acc, multi_acc, agree_results, cam_results,
                                  flag_results, iou_data, save_path):
    """Create summary visualization for multi-slice inference."""
    fig = plt.figure(figsize=(16, 10))

    # 1. Accuracy comparison
    ax1 = fig.add_subplot(2, 3, 1)
    methods = ['Single-Slice\n(Center)', 'Multi-Slice\n(Majority Vote)']
    accs = [single_acc * 100, multi_acc * 100]
    colors = ['steelblue', 'coral']
    bars = ax1.bar(methods, accs, color=colors, edgecolor='black')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_title('Single vs Multi-Slice Accuracy', fontweight='bold')
    ax1.set_ylim(0, 100)
    for bar, acc in zip(bars, accs):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{acc:.1f}%', ha='center', fontsize=11, fontweight='bold')

    # 2. Accuracy by agreement level
    ax2 = fig.add_subplot(2, 3, 2)
    agree_labels = ['All Agree\n(3/3)', 'Partial\n(2/3)', 'No Agree\n(1/3)']
    agree_accs = []
    agree_counts = []
    for key in ['all', 'partial', 'none']:
        correct, total = agree_results[key]
        if total > 0:
            agree_accs.append(correct / total * 100)
            agree_counts.append(total)
        else:
            agree_accs.append(0)
            agree_counts.append(0)

    colors = plt.cm.RdYlGn([0.8, 0.5, 0.2])
    bars = ax2.bar(agree_labels, agree_accs, color=colors, edgecolor='black')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Accuracy by Agreement Level', fontweight='bold')
    ax2.set_ylim(0, 100)
    for bar, acc, count in zip(bars, agree_accs, agree_counts):
        if count > 0:
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{acc:.1f}%\n(n={count})', ha='center', fontsize=9)

    # 3. Accuracy by CAM stability
    ax3 = fig.add_subplot(2, 3, 3)
    cam_labels = ['CAM Stable', 'CAM Unstable']
    cam_accs = []
    cam_counts = []
    for key in ['stable', 'unstable']:
        correct, total = cam_results[key]
        if total > 0:
            cam_accs.append(correct / total * 100)
            cam_counts.append(total)
        else:
            cam_accs.append(0)
            cam_counts.append(0)

    colors = ['mediumseagreen', 'tomato']
    bars = ax3.bar(cam_labels, cam_accs, color=colors, edgecolor='black')
    ax3.set_ylabel('Accuracy (%)')
    ax3.set_title('Accuracy by CAM Stability', fontweight='bold')
    ax3.set_ylim(0, 100)
    for bar, acc, count in zip(bars, cam_accs, cam_counts):
        if count > 0:
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{acc:.1f}%\n(n={count})', ha='center', fontsize=9)

    # 4. IoU distribution
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.hist(iou_data, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
    ax4.axvline(x=0.3, color='red', linestyle='--', linewidth=2, label='Threshold (0.3)')
    ax4.axvline(x=np.mean(iou_data), color='green', linestyle='-', linewidth=2,
               label=f'Mean ({np.mean(iou_data):.2f})')
    ax4.set_xlabel('CAM IoU')
    ax4.set_ylabel('Count')
    ax4.set_title('CAM IoU Distribution', fontweight='bold')
    ax4.legend()

    # 5. Reliability flagging effectiveness
    ax5 = fig.add_subplot(2, 3, 5)

    # Create stacked bar showing flagged vs unflagged, correct vs wrong
    flagged_wrong = flag_results['flagged_wrong']
    flagged_correct = flag_results['flagged_total'] - flagged_wrong
    unflagged_wrong = flag_results['unflagged_wrong']
    unflagged_correct = flag_results['unflagged_total'] - unflagged_wrong

    categories = ['Flagged', 'Unflagged']
    correct_counts = [flagged_correct, unflagged_correct]
    wrong_counts = [flagged_wrong, unflagged_wrong]

    x = np.arange(len(categories))
    width = 0.6

    bars1 = ax5.bar(x, correct_counts, width, label='Correct', color='mediumseagreen')
    bars2 = ax5.bar(x, wrong_counts, width, bottom=correct_counts, label='Wrong', color='tomato')

    ax5.set_ylabel('Count')
    ax5.set_title('Reliability Flagging', fontweight='bold')
    ax5.set_xticks(x)
    ax5.set_xticklabels(categories)
    ax5.legend()

    # Add counts
    for i, (c, w) in enumerate(zip(correct_counts, wrong_counts)):
        total = c + w
        if total > 0:
            ax5.text(i, total + 5, f'{w}/{total}\nwrong', ha='center', fontsize=9)

    # 6. Key insights
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')

    total_errors = flag_results['flagged_wrong'] + flag_results['unflagged_wrong']
    error_capture = flag_results['flagged_wrong'] / total_errors * 100 if total_errors > 0 else 0

    insights = f"""
MULTI-SLICE INFERENCE SUMMARY
=============================

Accuracy Improvement:
  Single-slice: {single_acc*100:.1f}%
  Multi-slice:  {multi_acc*100:.1f}%
  Gain: {(multi_acc-single_acc)*100:+.2f}%

Key Finding:
  When all 3 slices agree:
    → {agree_results['all'][0]/agree_results['all'][1]*100:.1f}% accuracy

Error Detection:
  {error_capture:.1f}% of errors caught by flags
  (uncertainty OR CAM instability)

Recommendations:
  • Use multi-slice for critical cases
  • Trust predictions when all agree
  • Review flagged cases manually
  • Suppress 3D viz when CAM unstable
"""
    ax6.text(0.05, 0.95, insights, transform=ax6.transAxes,
            fontsize=10, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

    plt.suptitle('Multi-Slice DICOM Inference with GradCAM Consistency',
                fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nSummary saved: {save_path}")


if __name__ == '__main__':
    sys.exit(main())

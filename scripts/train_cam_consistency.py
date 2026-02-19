#!/usr/bin/env python3
"""
Training with CAM Consistency Loss

This script trains the model with an additional loss term that penalizes
divergence between GradCAM attention maps of:
1. Original image
2. Intensity-perturbed version (brightness, contrast, gamma)

This encourages the model to focus on structural features (tumor shape, location)
rather than intensity-dependent features.

The CAM consistency loss helps ensure:
- Model attention remains stable under intensity variations
- Focus is on anatomical structures, not brightness patterns
- Better generalization to DICOM/out-of-distribution data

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
from datetime import datetime
import random

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


class GradCAMExtractor:
    """Extract GradCAM attention maps during training."""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register hooks
        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input, output):
        self.activations = output

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def get_cam(self, class_idx):
        """Generate CAM for specified class."""
        if self.gradients is None or self.activations is None:
            return None

        # Global average pooling of gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)

        # Weighted combination of activation maps
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # Normalize
        cam_min = cam.view(cam.size(0), -1).min(dim=1, keepdim=True)[0].unsqueeze(-1).unsqueeze(-1)
        cam_max = cam.view(cam.size(0), -1).max(dim=1, keepdim=True)[0].unsqueeze(-1).unsqueeze(-1)
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        return cam


class IntensityPerturbation:
    """Apply random intensity perturbations to images."""

    def __init__(self, brightness_range=0.4, contrast_range=0.4, gamma_range=0.4):
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.gamma_range = gamma_range

    def __call__(self, image):
        """
        Apply random intensity perturbation.

        Args:
            image: Tensor of shape (B, C, H, W) or (C, H, W)

        Returns:
            Perturbed image tensor
        """
        squeeze = False
        if image.dim() == 3:
            image = image.unsqueeze(0)
            squeeze = True

        perturbed = image.clone()

        for i in range(perturbed.size(0)):
            # Random brightness
            brightness = 1.0 + random.uniform(-self.brightness_range, self.brightness_range)
            perturbed[i] = perturbed[i] * brightness

            # Random contrast
            contrast = 1.0 + random.uniform(-self.contrast_range, self.contrast_range)
            mean = perturbed[i].mean()
            perturbed[i] = (perturbed[i] - mean) * contrast + mean

            # Random gamma
            gamma = 1.0 + random.uniform(-self.gamma_range, self.gamma_range)
            # Shift to [0, 1] range, apply gamma, shift back
            perturbed[i] = (perturbed[i] + 1) / 2  # [-1, 1] -> [0, 1]
            perturbed[i] = perturbed[i].clamp(0, 1).pow(gamma)
            perturbed[i] = perturbed[i] * 2 - 1  # [0, 1] -> [-1, 1]

        perturbed = perturbed.clamp(-1, 1)

        if squeeze:
            perturbed = perturbed.squeeze(0)

        return perturbed


class BrainMRIDataset(Dataset):
    """Dataset for brain MRI images."""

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

        print(f"Loaded {len(self.samples)} samples from {data_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        # Load grayscale image
        img = np.array(Image.open(img_path).convert('L'))

        if self.use_histeq:
            img = cv2.equalizeHist(img)

        # Convert to RGB for transforms
        img_rgb = np.stack([img] * 3, axis=-1)
        pil_img = Image.fromarray(img_rgb)

        if self.transform:
            img_tensor = self.transform(pil_img)
        else:
            img_tensor = transforms.ToTensor()(pil_img)

        return img_tensor, label


class CAMConsistencyModel(nn.Module):
    """ResNet with CAM consistency training support."""

    def __init__(self, num_classes=4, backbone='resnet18'):
        super().__init__()

        if backbone == 'resnet18':
            self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        else:
            self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        # Modify for grayscale input
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

        # Replace classifier
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)

        # Temperature for calibration
        self.temperature = nn.Parameter(torch.ones(1))

        # Get target layer for GradCAM (layer4 is the last conv block)
        self.target_layer = self.backbone.layer4[-1].conv2

    def forward(self, x):
        return self.backbone(x) / self.temperature


def cam_consistency_loss(cam1, cam2, loss_type='l1'):
    """
    Compute consistency loss between two CAM maps.

    Args:
        cam1: CAM from original image (B, 1, H, W)
        cam2: CAM from perturbed image (B, 1, H, W)
        loss_type: 'l1', 'mse', or 'iou'

    Returns:
        Consistency loss value
    """
    if loss_type == 'l1':
        return F.l1_loss(cam1, cam2)

    elif loss_type == 'mse':
        return F.mse_loss(cam1, cam2)

    elif loss_type == 'iou':
        # IoU-based loss
        # Threshold CAMs to binary masks
        threshold = 0.5
        mask1 = (cam1 > threshold).float()
        mask2 = (cam2 > threshold).float()

        intersection = (mask1 * mask2).sum(dim=(1, 2, 3))
        union = mask1.sum(dim=(1, 2, 3)) + mask2.sum(dim=(1, 2, 3)) - intersection

        iou = (intersection + 1e-8) / (union + 1e-8)
        return 1.0 - iou.mean()  # Convert to loss (higher = worse)

    else:
        return F.l1_loss(cam1, cam2)


def train_epoch(model, train_loader, optimizer, device, cam_extractor,
                intensity_perturb, cam_loss_weight=0.1, cam_loss_type='l1'):
    """Train one epoch with CAM consistency loss."""
    model.train()

    total_loss = 0.0
    total_ce_loss = 0.0
    total_cam_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc='Training')

    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        # Forward pass on original images
        logits_orig = model(images)
        ce_loss = F.cross_entropy(logits_orig, labels)

        # Get predicted class for CAM
        pred_classes = logits_orig.argmax(dim=1)

        # Compute CAM for original images
        model.zero_grad()
        one_hot = torch.zeros_like(logits_orig)
        for i in range(len(labels)):
            one_hot[i, pred_classes[i]] = 1
        logits_orig.backward(gradient=one_hot, retain_graph=True)
        cam_orig = cam_extractor.get_cam(pred_classes)

        # Create intensity-perturbed versions
        images_perturbed = intensity_perturb(images)

        # Forward pass on perturbed images
        optimizer.zero_grad()
        logits_perturbed = model(images_perturbed)

        # Compute CAM for perturbed images
        model.zero_grad()
        one_hot_p = torch.zeros_like(logits_perturbed)
        for i in range(len(labels)):
            one_hot_p[i, pred_classes[i]] = 1
        logits_perturbed.backward(gradient=one_hot_p, retain_graph=True)
        cam_perturbed = cam_extractor.get_cam(pred_classes)

        # Resize CAMs to same size for comparison
        cam_size = (14, 14)  # Standard feature map size
        if cam_orig is not None and cam_perturbed is not None:
            cam_orig_resized = F.interpolate(cam_orig, size=cam_size, mode='bilinear', align_corners=False)
            cam_perturbed_resized = F.interpolate(cam_perturbed, size=cam_size, mode='bilinear', align_corners=False)

            # CAM consistency loss
            cam_loss = cam_consistency_loss(cam_orig_resized, cam_perturbed_resized, cam_loss_type)
        else:
            cam_loss = torch.tensor(0.0).to(device)

        # Total loss
        loss = ce_loss + cam_loss_weight * cam_loss

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Statistics
        total_loss += loss.item()
        total_ce_loss += ce_loss.item()
        total_cam_loss += cam_loss.item()
        _, predicted = logits_orig.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'ce': f'{ce_loss.item():.4f}',
            'cam': f'{cam_loss.item():.4f}',
            'acc': f'{100.*correct/total:.1f}%'
        })

    return {
        'loss': total_loss / len(train_loader),
        'ce_loss': total_ce_loss / len(train_loader),
        'cam_loss': total_cam_loss / len(train_loader),
        'accuracy': correct / total
    }


def evaluate(model, val_loader, device):
    """Evaluate model accuracy."""
    model.eval()

    correct = 0
    total = 0
    total_loss = 0.0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = F.cross_entropy(logits, labels)

            total_loss += loss.item()
            _, predicted = logits.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

    return {
        'loss': total_loss / len(val_loader),
        'accuracy': correct / total
    }


def measure_cam_stability(model, val_loader, device, cam_extractor, intensity_perturb, num_samples=100):
    """Measure CAM stability under intensity perturbations."""
    model.eval()

    correlations = []
    l1_diffs = []
    iou_scores = []

    sample_count = 0

    for images, labels in val_loader:
        if sample_count >= num_samples:
            break

        images = images.to(device)
        labels = labels.to(device)

        # Original CAM
        logits_orig = model(images)
        pred_classes = logits_orig.argmax(dim=1)

        model.zero_grad()
        one_hot = torch.zeros_like(logits_orig)
        for i in range(len(labels)):
            one_hot[i, pred_classes[i]] = 1
        logits_orig.backward(gradient=one_hot, retain_graph=True)
        cam_orig = cam_extractor.get_cam(pred_classes)

        # Perturbed CAM
        images_perturbed = intensity_perturb(images)
        logits_perturbed = model(images_perturbed)

        model.zero_grad()
        one_hot_p = torch.zeros_like(logits_perturbed)
        for i in range(len(labels)):
            one_hot_p[i, pred_classes[i]] = 1
        logits_perturbed.backward(gradient=one_hot_p)
        cam_perturbed = cam_extractor.get_cam(pred_classes)

        if cam_orig is not None and cam_perturbed is not None:
            # Resize to same size
            cam_orig = F.interpolate(cam_orig, size=(14, 14), mode='bilinear', align_corners=False)
            cam_perturbed = F.interpolate(cam_perturbed, size=(14, 14), mode='bilinear', align_corners=False)

            for i in range(len(labels)):
                c1 = cam_orig[i].squeeze().detach().cpu().numpy().flatten()
                c2 = cam_perturbed[i].squeeze().detach().cpu().numpy().flatten()

                # Correlation
                corr = np.corrcoef(c1, c2)[0, 1]
                if not np.isnan(corr):
                    correlations.append(corr)

                # L1 difference
                l1_diffs.append(np.abs(c1 - c2).mean())

                # IoU
                t1 = (c1 > 0.5).astype(float)
                t2 = (c2 > 0.5).astype(float)
                intersection = (t1 * t2).sum()
                union = t1.sum() + t2.sum() - intersection
                if union > 0:
                    iou_scores.append(intersection / union)

                sample_count += 1
                if sample_count >= num_samples:
                    break

    return {
        'correlation_mean': np.mean(correlations) if correlations else 0,
        'correlation_std': np.std(correlations) if correlations else 0,
        'l1_diff_mean': np.mean(l1_diffs) if l1_diffs else 0,
        'iou_mean': np.mean(iou_scores) if iou_scores else 0,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Train with CAM Consistency Loss')
    parser.add_argument('--train-dir', type=str, default='data/Training',
                        help='Training data directory')
    parser.add_argument('--val-dir', type=str, default='data/Testing',
                        help='Validation data directory')
    parser.add_argument('--output-dir', type=str, default='models',
                        help='Output directory for checkpoints')
    parser.add_argument('--base-model', type=str,
                        default='models/autoscanai_resnet18_finetuned.pth',
                        help='Base model to fine-tune')
    parser.add_argument('--epochs', type=int, default=10,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--cam-loss-weight', type=float, default=0.1,
                        help='Weight for CAM consistency loss')
    parser.add_argument('--cam-loss-type', type=str, default='l1',
                        choices=['l1', 'mse', 'iou'],
                        help='Type of CAM consistency loss')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    print("=" * 70)
    print("TRAINING WITH CAM CONSISTENCY LOSS")
    print("=" * 70)
    print(f"\nGoal: Encourage model to focus on structural features")
    print(f"      by penalizing CAM divergence under intensity changes")

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    # Create output directory
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Data transforms
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # Create datasets
    train_dataset = BrainMRIDataset(ROOT / args.train_dir, train_transform, use_histeq=True)
    val_dataset = BrainMRIDataset(ROOT / args.val_dir, val_transform, use_histeq=True)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=4, pin_memory=True)

    # Create model
    model = CAMConsistencyModel(num_classes=4, backbone='resnet18')

    # Load base model weights if available
    base_model_path = ROOT / args.base_model
    if base_model_path.exists():
        print(f"\nLoading base model: {base_model_path.name}")
        checkpoint = torch.load(str(base_model_path), map_location='cpu')
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint

        # Try to load weights (may need adaptation)
        try:
            model.load_state_dict(state_dict, strict=False)
            print("  Loaded weights from base model")
        except Exception as e:
            print(f"  Warning: Could not load all weights: {e}")

    model = model.to(device)

    # Setup CAM extractor
    cam_extractor = GradCAMExtractor(model, model.target_layer)

    # Setup intensity perturbation
    intensity_perturb = IntensityPerturbation(
        brightness_range=0.3,
        contrast_range=0.3,
        gamma_range=0.3
    )

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training configuration
    print(f"\nTraining Configuration:")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  CAM loss weight: {args.cam_loss_weight}")
    print(f"  CAM loss type: {args.cam_loss_type}")
    print(f"  Training samples: {len(train_dataset)}")
    print(f"  Validation samples: {len(val_dataset)}")

    # Measure baseline CAM stability
    print("\n" + "-" * 70)
    print("Measuring baseline CAM stability...")
    baseline_stability = measure_cam_stability(
        model, val_loader, device, cam_extractor, intensity_perturb, num_samples=100
    )
    print(f"  Baseline CAM correlation: {baseline_stability['correlation_mean']:.3f} ± {baseline_stability['correlation_std']:.3f}")
    print(f"  Baseline CAM L1 diff: {baseline_stability['l1_diff_mean']:.4f}")
    print(f"  Baseline CAM IoU: {baseline_stability['iou_mean']:.3f}")

    # Training loop
    history = {
        'train_loss': [], 'train_ce': [], 'train_cam': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'cam_correlation': [], 'cam_l1': [], 'cam_iou': []
    }

    best_acc = 0.0
    best_stability = 0.0

    print("\n" + "=" * 70)
    print("TRAINING")
    print("=" * 70)

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 50)

        # Train
        train_metrics = train_epoch(
            model, train_loader, optimizer, device, cam_extractor,
            intensity_perturb, args.cam_loss_weight, args.cam_loss_type
        )

        # Validate
        val_metrics = evaluate(model, val_loader, device)

        # Measure CAM stability
        stability = measure_cam_stability(
            model, val_loader, device, cam_extractor, intensity_perturb, num_samples=100
        )

        # Update scheduler
        scheduler.step()

        # Record history
        history['train_loss'].append(train_metrics['loss'])
        history['train_ce'].append(train_metrics['ce_loss'])
        history['train_cam'].append(train_metrics['cam_loss'])
        history['train_acc'].append(train_metrics['accuracy'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['accuracy'])
        history['cam_correlation'].append(stability['correlation_mean'])
        history['cam_l1'].append(stability['l1_diff_mean'])
        history['cam_iou'].append(stability['iou_mean'])

        print(f"\n  Train: loss={train_metrics['loss']:.4f}, "
              f"CE={train_metrics['ce_loss']:.4f}, "
              f"CAM={train_metrics['cam_loss']:.4f}, "
              f"acc={train_metrics['accuracy']:.1%}")
        print(f"  Val:   loss={val_metrics['loss']:.4f}, acc={val_metrics['accuracy']:.1%}")
        print(f"  CAM:   corr={stability['correlation_mean']:.3f}, "
              f"L1={stability['l1_diff_mean']:.4f}, "
              f"IoU={stability['iou_mean']:.3f}")

        # Save best model (prioritize stability + accuracy)
        combined_score = val_metrics['accuracy'] + stability['correlation_mean']
        if combined_score > best_acc + best_stability:
            best_acc = val_metrics['accuracy']
            best_stability = stability['correlation_mean']

            save_path = output_dir / 'autoscanai_cam_consistent.pth'
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'cam_stability': stability,
                'args': vars(args),
            }, save_path)
            print(f"  Saved best model: {save_path.name}")

    # Final evaluation
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)

    final_stability = measure_cam_stability(
        model, val_loader, device, cam_extractor, intensity_perturb, num_samples=200
    )

    print(f"\nFinal Results:")
    print(f"  Validation accuracy: {history['val_acc'][-1]:.1%}")
    print(f"  CAM stability (correlation): {final_stability['correlation_mean']:.3f}")
    print(f"  CAM stability (IoU): {final_stability['iou_mean']:.3f}")

    print(f"\nImprovement from baseline:")
    print(f"  Correlation: {baseline_stability['correlation_mean']:.3f} → {final_stability['correlation_mean']:.3f} "
          f"({final_stability['correlation_mean'] - baseline_stability['correlation_mean']:+.3f})")
    print(f"  L1 diff: {baseline_stability['l1_diff_mean']:.4f} → {final_stability['l1_diff_mean']:.4f} "
          f"({final_stability['l1_diff_mean'] - baseline_stability['l1_diff_mean']:+.4f})")

    # Create visualization
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Training curves
    epochs_range = range(1, len(history['train_loss']) + 1)

    axes[0, 0].plot(epochs_range, history['train_loss'], 'b-', label='Train Total')
    axes[0, 0].plot(epochs_range, history['train_ce'], 'g--', label='Train CE')
    axes[0, 0].plot(epochs_range, history['train_cam'], 'r--', label='Train CAM')
    axes[0, 0].plot(epochs_range, history['val_loss'], 'b--', label='Val')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(epochs_range, [a*100 for a in history['train_acc']], 'b-', label='Train')
    axes[0, 1].plot(epochs_range, [a*100 for a in history['val_acc']], 'g-', label='Val')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].set_title('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[0, 2].plot(epochs_range, history['cam_correlation'], 'b-', marker='o')
    axes[0, 2].axhline(y=baseline_stability['correlation_mean'], color='r', linestyle='--',
                       label=f"Baseline: {baseline_stability['correlation_mean']:.3f}")
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Correlation')
    axes[0, 2].set_title('CAM Stability (Correlation)')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)

    axes[1, 0].plot(epochs_range, history['cam_l1'], 'r-', marker='o')
    axes[1, 0].axhline(y=baseline_stability['l1_diff_mean'], color='gray', linestyle='--',
                       label=f"Baseline: {baseline_stability['l1_diff_mean']:.4f}")
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('L1 Difference')
    axes[1, 0].set_title('CAM L1 Difference (lower = better)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(epochs_range, history['cam_iou'], 'g-', marker='o')
    axes[1, 1].axhline(y=baseline_stability['iou_mean'], color='gray', linestyle='--',
                       label=f"Baseline: {baseline_stability['iou_mean']:.3f}")
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('IoU')
    axes[1, 1].set_title('CAM IoU (higher = better)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    # Summary text
    axes[1, 2].axis('off')
    summary_text = f"""
    CAM Consistency Training Summary
    ================================

    Training epochs: {args.epochs}
    CAM loss weight: {args.cam_loss_weight}
    CAM loss type: {args.cam_loss_type}

    Final Validation Accuracy: {history['val_acc'][-1]:.1%}

    CAM Stability Metrics:
    ----------------------
    Correlation (orig vs perturbed):
      Baseline: {baseline_stability['correlation_mean']:.3f}
      Final: {final_stability['correlation_mean']:.3f}
      Change: {final_stability['correlation_mean'] - baseline_stability['correlation_mean']:+.3f}

    L1 Difference:
      Baseline: {baseline_stability['l1_diff_mean']:.4f}
      Final: {final_stability['l1_diff_mean']:.4f}
      Change: {final_stability['l1_diff_mean'] - baseline_stability['l1_diff_mean']:+.4f}

    IoU Score:
      Baseline: {baseline_stability['iou_mean']:.3f}
      Final: {final_stability['iou_mean']:.3f}
      Change: {final_stability['iou_mean'] - baseline_stability['iou_mean']:+.3f}
    """
    axes[1, 2].text(0.1, 0.9, summary_text, transform=axes[1, 2].transAxes,
                    fontsize=10, verticalalignment='top', fontfamily='monospace')

    plt.suptitle('CAM Consistency Training Results', fontsize=14, fontweight='bold')
    plt.tight_layout()

    viz_path = output_dir.parent / 'docs' / 'dicom_pipeline' / 'cam_consistency_training.png'
    viz_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(viz_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nVisualization saved: {viz_path}")

    return 0


if __name__ == '__main__':
    sys.exit(main())

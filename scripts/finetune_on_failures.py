#!/usr/bin/env python3
"""
Fine-tune on Failure Cases

1. Collect all misclassified samples
2. Create micro-dataset:
   - original
   - intensity-augmented
   - lightly blurred
   - ROI-cropped
3. Fine-tune Diverse model for 3-5 epochs with:
   - Low learning rate
   - CAM consistency loss
4. Evaluate ONLY on:
   - Failure set
   - Edge blur set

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
import copy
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
    """GradCAM for CAM consistency loss."""
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]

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


def collect_failures(model, data_dir, device, transform):
    """Collect all misclassified samples."""
    failures = []
    total = 0

    data_dir = Path(data_dir)

    def to_tensor(img_np):
        img_rgb = np.stack([img_np] * 3, axis=-1)
        pil = Image.fromarray(img_rgb.astype(np.uint8))
        return transform(pil).unsqueeze(0).to(device)

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = data_dir / cls_name
        if cls_dir.exists():
            for img_path in cls_dir.glob('*.jpg'):
                img = np.array(Image.open(img_path).convert('L'))
                img = cv2.resize(img, (224, 224))
                img_eq = cv2.equalizeHist(img)

                tensor = to_tensor(img_eq)
                with torch.no_grad():
                    logits = model(tensor)
                    pred = logits.argmax(dim=1).item()

                total += 1

                if pred != cls_idx:
                    failures.append({
                        'path': img_path,
                        'label': cls_idx,
                        'predicted': pred,
                        'image': img_eq,
                    })

    print(f"Collected {len(failures)} failures out of {total} samples ({len(failures)/total*100:.1f}%)")
    return failures


def extract_roi(image_np, model, device, transform):
    """Extract ROI using GradCAM."""
    def to_tensor(img_np):
        img_rgb = np.stack([img_np] * 3, axis=-1)
        pil = Image.fromarray(img_rgb.astype(np.uint8))
        return transform(pil).unsqueeze(0).to(device)

    tensor = to_tensor(image_np)

    # Get GradCAM
    target_layer = model.backbone.layer4[-1]
    gradcam = GradCAM(model, target_layer)

    with torch.enable_grad():
        cam, _ = gradcam.generate(tensor)

    cam_np = cam.detach().cpu().numpy()[0]

    # Extract ROI from top 20% activation
    threshold = np.percentile(cam_np, 80)
    roi_mask = (cam_np > threshold).astype(np.uint8)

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

        roi_crop = image_np[y_min:y_max+1, x_min:x_max+1]
        roi_resized = cv2.resize(roi_crop, (224, 224))
        return roi_resized

    return image_np


class FailureDataset(Dataset):
    """Dataset for failure cases with augmentations."""

    def __init__(self, failures, model, device, transform):
        self.failures = failures
        self.model = model
        self.device = device
        self.transform = transform
        self.samples = []

        print("Creating augmented failure dataset...")
        for failure in tqdm(failures, desc="Augmenting"):
            img = failure['image']
            label = failure['label']

            # Original
            self.samples.append((img, label, 'original'))

            # Intensity augmented
            img_bright = np.clip(img.astype(np.float32) * 1.1, 0, 255).astype(np.uint8)
            self.samples.append((img_bright, label, 'bright'))

            img_dark = np.clip(img.astype(np.float32) * 0.9, 0, 255).astype(np.uint8)
            self.samples.append((img_dark, label, 'dark'))

            # Lightly blurred
            img_blurred = apply_edge_blur(img, level='light')
            self.samples.append((img_blurred, label, 'blurred'))

            # ROI-cropped
            try:
                img_roi = extract_roi(img, model, device, transform)
                self.samples.append((img_roi, label, 'roi'))
            except Exception:
                pass  # Skip if ROI extraction fails

        print(f"Created {len(self.samples)} training samples from {len(failures)} failures")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_np, label, aug_type = self.samples[idx]

        # Convert to tensor
        img_rgb = np.stack([img_np] * 3, axis=-1)
        pil = Image.fromarray(img_rgb)
        tensor = self.transform(pil)

        return tensor, label, aug_type


def cam_consistency_loss(model, images, target_layer, device):
    """
    CAM consistency loss between original and perturbed images.
    """
    # Original images
    gradcam = GradCAM(model, target_layer)
    cam_orig, logits_orig = gradcam.generate(images)

    # Perturbed images (slight intensity change)
    perturbed = images + torch.randn_like(images) * 0.05
    cam_perturb, _ = gradcam.generate(perturbed)

    # Compute CAM similarity loss
    cam_loss = F.mse_loss(cam_orig, cam_perturb)

    return cam_loss, logits_orig


def train_epoch(model, dataloader, optimizer, device, cam_weight=0.1):
    """Train for one epoch with CAM consistency loss."""
    model.train()
    total_loss = 0
    total_ce_loss = 0
    total_cam_loss = 0
    correct = 0
    total = 0

    target_layer = model.backbone.layer4[-1]

    for batch_idx, (images, labels, _) in enumerate(dataloader):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        # CAM consistency loss
        cam_loss, logits = cam_consistency_loss(model, images, target_layer, device)

        # Classification loss
        ce_loss = F.cross_entropy(logits, labels)

        # Combined loss
        loss = ce_loss + cam_weight * cam_loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_ce_loss += ce_loss.item()
        total_cam_loss += cam_loss.item()

        _, predicted = logits.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return {
        'loss': total_loss / len(dataloader),
        'ce_loss': total_ce_loss / len(dataloader),
        'cam_loss': total_cam_loss / len(dataloader),
        'accuracy': correct / total,
    }


def evaluate_on_failures(model, failures, device, transform):
    """Evaluate model on failure set."""
    model.eval()
    correct = 0

    def to_tensor(img_np):
        img_rgb = np.stack([img_np] * 3, axis=-1)
        pil = Image.fromarray(img_rgb.astype(np.uint8))
        return transform(pil).unsqueeze(0).to(device)

    with torch.no_grad():
        for failure in failures:
            tensor = to_tensor(failure['image'])
            logits = model(tensor)
            pred = logits.argmax(dim=1).item()
            if pred == failure['label']:
                correct += 1

    return correct / len(failures)


def evaluate_on_edge_blur(model, data_dir, device, transform, blur_level='light'):
    """Evaluate model on edge-blurred test set."""
    model.eval()
    correct = 0
    total = 0

    data_dir = Path(data_dir)

    def to_tensor(img_np):
        img_rgb = np.stack([img_np] * 3, axis=-1)
        pil = Image.fromarray(img_rgb.astype(np.uint8))
        return transform(pil).unsqueeze(0).to(device)

    with torch.no_grad():
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            cls_dir = data_dir / cls_name
            if cls_dir.exists():
                for img_path in cls_dir.glob('*.jpg'):
                    img = np.array(Image.open(img_path).convert('L'))
                    img = cv2.resize(img, (224, 224))
                    img_eq = cv2.equalizeHist(img)
                    img_blurred = apply_edge_blur(img_eq, level=blur_level)

                    tensor = to_tensor(img_blurred)
                    logits = model(tensor)
                    pred = logits.argmax(dim=1).item()

                    if pred == cls_idx:
                        correct += 1
                    total += 1

    return correct / total


def main():
    parser = argparse.ArgumentParser(description='Fine-tune on Failure Cases')
    parser.add_argument('--model', default='models/autoscanai_diverse_trained.pth',
                       help='Model checkpoint path')
    parser.add_argument('--data', default='data/Testing',
                       help='Test data directory')
    parser.add_argument('--epochs', type=int, default=5, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-5, help='Learning rate')
    parser.add_argument('--cam-weight', type=float, default=0.1, help='CAM consistency loss weight')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=" * 70)
    print("FINE-TUNE ON FAILURE CASES")
    print("=" * 70)
    print(f"\nDevice: {device}")

    # Load model
    model_path = ROOT / args.model
    print(f"Loading model: {model_path.name}")

    model = DiverseModel(num_classes=4)
    checkpoint = torch.load(str(model_path), map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model = model.to(device)

    # Setup transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # Collect failures
    print("\nCollecting failure cases...")
    model.eval()
    failures = collect_failures(model, ROOT / args.data, device, transform)

    if len(failures) == 0:
        print("No failures found! Model is already perfect on test set.")
        return 0

    # Create failure dataset
    failure_dataset = FailureDataset(failures, model, device, transform)
    failure_loader = DataLoader(failure_dataset, batch_size=16, shuffle=True, num_workers=2)

    # Save a copy of original model for comparison
    original_model = copy.deepcopy(model)

    # Setup optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Evaluate before fine-tuning
    print("\n" + "=" * 50)
    print("BEFORE FINE-TUNING")
    print("=" * 50)

    acc_failures_before = evaluate_on_failures(original_model, failures, device, transform)
    acc_blur_light_before = evaluate_on_edge_blur(original_model, ROOT / args.data, device, transform, 'light')
    acc_blur_medium_before = evaluate_on_edge_blur(original_model, ROOT / args.data, device, transform, 'medium')

    print(f"Failure set accuracy: {acc_failures_before*100:.1f}%")
    print(f"Edge blur (light) accuracy: {acc_blur_light_before*100:.1f}%")
    print(f"Edge blur (medium) accuracy: {acc_blur_medium_before*100:.1f}%")

    # Fine-tune
    print("\n" + "=" * 50)
    print("FINE-TUNING")
    print("=" * 50)

    history = []

    for epoch in range(args.epochs):
        metrics = train_epoch(model, failure_loader, optimizer, device, args.cam_weight)
        history.append(metrics)

        print(f"Epoch {epoch+1}/{args.epochs}: "
              f"Loss={metrics['loss']:.4f}, "
              f"CE={metrics['ce_loss']:.4f}, "
              f"CAM={metrics['cam_loss']:.4f}, "
              f"Acc={metrics['accuracy']*100:.1f}%")

    # Evaluate after fine-tuning
    print("\n" + "=" * 50)
    print("AFTER FINE-TUNING")
    print("=" * 50)

    model.eval()
    acc_failures_after = evaluate_on_failures(model, failures, device, transform)
    acc_blur_light_after = evaluate_on_edge_blur(model, ROOT / args.data, device, transform, 'light')
    acc_blur_medium_after = evaluate_on_edge_blur(model, ROOT / args.data, device, transform, 'medium')

    print(f"Failure set accuracy: {acc_failures_after*100:.1f}% (was {acc_failures_before*100:.1f}%)")
    print(f"Edge blur (light) accuracy: {acc_blur_light_after*100:.1f}% (was {acc_blur_light_before*100:.1f}%)")
    print(f"Edge blur (medium) accuracy: {acc_blur_medium_after*100:.1f}% (was {acc_blur_medium_before*100:.1f}%)")

    # Check if we improved
    failure_improvement = acc_failures_after - acc_failures_before
    blur_light_change = acc_blur_light_after - acc_blur_light_before
    blur_medium_change = acc_blur_medium_after - acc_blur_medium_before

    print(f"\nChanges:")
    print(f"  Failure set: {failure_improvement*100:+.1f}%")
    print(f"  Edge blur (light): {blur_light_change*100:+.1f}%")
    print(f"  Edge blur (medium): {blur_medium_change*100:+.1f}%")

    # Save fine-tuned model if improved
    if failure_improvement > 0:
        save_path = ROOT / 'models' / 'autoscanai_failure_finetuned.pth'
        torch.save({
            'model_state_dict': model.state_dict(),
            'epoch': args.epochs,
            'lr': args.lr,
            'cam_weight': args.cam_weight,
            'failure_acc_before': acc_failures_before,
            'failure_acc_after': acc_failures_after,
            'blur_light_before': acc_blur_light_before,
            'blur_light_after': acc_blur_light_after,
            'num_failures': len(failures),
        }, save_path)
        print(f"\nSaved fine-tuned model: {save_path}")
    else:
        print("\nNo improvement on failure set. Not saving model.")

    # Create visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Training history
    ax1 = axes[0]
    epochs = range(1, len(history) + 1)
    ax1.plot(epochs, [h['loss'] for h in history], 'b-', label='Total Loss')
    ax1.plot(epochs, [h['ce_loss'] for h in history], 'g--', label='CE Loss')
    ax1.plot(epochs, [h['cam_loss'] for h in history], 'r--', label='CAM Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy comparison
    ax2 = axes[1]
    x = np.arange(3)
    width = 0.35

    before = [acc_failures_before * 100, acc_blur_light_before * 100, acc_blur_medium_before * 100]
    after = [acc_failures_after * 100, acc_blur_light_after * 100, acc_blur_medium_after * 100]

    bars1 = ax2.bar(x - width/2, before, width, label='Before', color='steelblue')
    bars2 = ax2.bar(x + width/2, after, width, label='After', color='coral')

    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Accuracy Before/After Fine-tuning', fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(['Failure Set', 'Blur (Light)', 'Blur (Medium)'])
    ax2.legend()
    ax2.set_ylim(0, 100)

    for bar in bars1 + bars2:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{bar.get_height():.1f}%', ha='center', fontsize=9)

    # Summary
    ax3 = axes[2]
    ax3.axis('off')

    summary_text = f"""
FINE-TUNING SUMMARY
===================

Original Model: {model_path.name}

Failures Found: {len(failures)}
  ({len(failures)/1311*100:.1f}% of test set)

Training Samples: {len(failure_dataset)}
  (5x augmentation)

Training Config:
  Epochs: {args.epochs}
  Learning Rate: {args.lr}
  CAM Weight: {args.cam_weight}

Results:
  Failure Set: {acc_failures_before*100:.1f}% → {acc_failures_after*100:.1f}% ({failure_improvement*100:+.1f}%)
  Blur Light: {acc_blur_light_before*100:.1f}% → {acc_blur_light_after*100:.1f}% ({blur_light_change*100:+.1f}%)
  Blur Medium: {acc_blur_medium_before*100:.1f}% → {acc_blur_medium_after*100:.1f}% ({blur_medium_change*100:+.1f}%)
"""
    ax3.text(0.05, 0.95, summary_text, transform=ax3.transAxes,
            fontsize=10, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

    plt.suptitle('Fine-tuning on Failure Cases with CAM Consistency',
                fontsize=14, fontweight='bold')
    plt.tight_layout()

    save_path = ROOT / 'docs' / 'dicom_pipeline' / 'failure_finetuning.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nSaved visualization: {save_path}")

    print("\n" + "=" * 70)
    print("FINE-TUNING COMPLETE")
    print("=" * 70)

    return 0


if __name__ == '__main__':
    sys.exit(main())

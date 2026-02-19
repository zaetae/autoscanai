#!/usr/bin/env python3
"""
Train with Diverse Data Including Skull-Randomized Samples

This training uses:
1. Original training data
2. Skull-randomized data (same brain, different skull backgrounds)
3. Diverse "notumor" samples
4. Heavy skull confidence penalty

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
import random

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']
NOTUMOR_CLASS = 2


def create_brain_mask(image):
    """Create brain mask."""
    if image.dtype != np.uint8:
        image = (image * 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        mask = np.zeros_like(mask)
        cv2.drawContours(mask, [largest], -1, 255, -1)
    return mask


class CombinedDataset(Dataset):
    """Combined dataset from multiple sources."""

    def __init__(self, data_dirs, transform=None, use_histeq=True):
        self.transform = transform
        self.use_histeq = use_histeq
        self.samples = []

        for data_dir in data_dirs:
            data_dir = Path(data_dir)
            if not data_dir.exists():
                continue

            # Check for class subdirectories
            for cls_idx, cls_name in enumerate(CLASS_NAMES):
                cls_dir = data_dir / cls_name
                if cls_dir.exists():
                    for img_path in cls_dir.glob('*.jpg'):
                        self.samples.append((img_path, cls_idx))

            # Check for skull-randomized directories
            for cls_idx, cls_name in enumerate(CLASS_NAMES):
                skulls_dir = data_dir / f'{cls_name}_skulls'
                if skulls_dir.exists():
                    for img_path in skulls_dir.glob('*.jpg'):
                        self.samples.append((img_path, cls_idx))

            # Check for diverse notumor
            diverse_dir = data_dir / 'notumor_diverse'
            if diverse_dir.exists():
                for img_path in diverse_dir.glob('*.jpg'):
                    self.samples.append((img_path, NOTUMOR_CLASS))

        print(f"Combined dataset: {len(self.samples)} samples from {len(data_dirs)} sources")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        img = np.array(Image.open(img_path).convert('L'))
        img = cv2.resize(img, (224, 224))

        # Create skull-only version
        brain_mask = create_brain_mask(img)
        skull_only = img.copy()
        skull_only[brain_mask > 127] = 0

        if self.use_histeq:
            img = cv2.equalizeHist(img)
            skull_only = cv2.equalizeHist(skull_only)

        def to_tensor(arr):
            arr_rgb = np.stack([arr] * 3, axis=-1)
            pil = Image.fromarray(arr_rgb)
            if self.transform:
                return self.transform(pil)
            return transforms.ToTensor()(pil)

        return {
            'image': to_tensor(img),
            'label': label,
            'skull_only': to_tensor(skull_only),
        }


class DiverseModel(nn.Module):
    """Model for diverse training."""

    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


def skull_entropy_loss(model, skull_images):
    """
    Maximize entropy of predictions on skull-only images.
    High entropy = model is uncertain = good!
    """
    logits = model(skull_images)
    probs = F.softmax(logits, dim=1)

    # Entropy: -sum(p * log(p))
    entropy = -(probs * probs.log()).sum(dim=1).mean()

    # We want to maximize entropy, so return negative
    # Max entropy for 4 classes is log(4) ≈ 1.386
    max_entropy = np.log(4)
    entropy_loss = max_entropy - entropy

    return entropy_loss


def train_epoch(model, train_loader, optimizer, device, skull_loss_weight=2.0):
    """Train one epoch."""
    model.train()

    total_loss = 0.0
    total_ce_loss = 0.0
    total_skull_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc='Training')

    for batch in pbar:
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        skull_only = batch['skull_only'].to(device)

        optimizer.zero_grad()

        # Classification loss
        logits = model(images)
        ce_loss = F.cross_entropy(logits, labels)

        # Skull entropy loss
        skull_loss = skull_entropy_loss(model, skull_only)

        # Total
        loss = ce_loss + skull_loss_weight * skull_loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_ce_loss += ce_loss.item()
        total_skull_loss += skull_loss.item()
        _, predicted = logits.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'skull': f'{skull_loss.item():.4f}',
            'acc': f'{100.*correct/total:.1f}%'
        })

    n = len(train_loader)
    return {
        'loss': total_loss / n,
        'ce_loss': total_ce_loss / n,
        'skull_loss': total_skull_loss / n,
        'accuracy': correct / total
    }


def evaluate(model, val_loader, device):
    """Evaluate model."""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in val_loader:
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            logits = model(images)
            _, predicted = logits.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

    return {'accuracy': correct / total}


def brain_masking_test(model, val_loader, device, threshold=0.4):
    """Test skull-only confidence."""
    model.eval()
    passed = 0
    total = 0
    skull_confs = []
    orig_confs = []

    with torch.no_grad():
        for batch in val_loader:
            images = batch['image'].to(device)
            skull_only = batch['skull_only'].to(device)

            logits_orig = model(images)
            probs_orig = F.softmax(logits_orig, dim=1)
            conf_orig = probs_orig.max(dim=1)[0]

            logits_skull = model(skull_only)
            probs_skull = F.softmax(logits_skull, dim=1)
            conf_skull = probs_skull.max(dim=1)[0]

            for i in range(len(conf_skull)):
                skull_confs.append(conf_skull[i].item())
                orig_confs.append(conf_orig[i].item())
                if conf_skull[i].item() < threshold:
                    passed += 1
                total += 1

    return {
        'pass_rate': passed / total,
        'avg_skull_conf': np.mean(skull_confs),
        'avg_orig_conf': np.mean(orig_confs),
    }


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--skull-weight', type=float, default=3.0)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    print("=" * 70)
    print("TRAINING WITH DIVERSE + SKULL-RANDOMIZED DATA")
    print("=" * 70)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Transforms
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

    # Datasets: original + diverse
    train_dirs = [
        ROOT / 'data' / 'Training',
        ROOT / 'data' / 'diverse',
    ]
    val_dirs = [ROOT / 'data' / 'Testing']

    train_dataset = CombinedDataset(train_dirs, train_transform, use_histeq=True)
    val_dataset = CombinedDataset(val_dirs, val_transform, use_histeq=True)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=4, pin_memory=True)

    print(f"\nTraining samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Skull entropy loss weight: {args.skull_weight}")

    # Model
    model = DiverseModel(num_classes=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Initial test
    print("\n" + "-" * 70)
    initial_test = brain_masking_test(model, val_loader, device)
    print(f"Initial: pass={initial_test['pass_rate']:.1%}, skull_conf={initial_test['avg_skull_conf']:.3f}")

    # Training
    history = {
        'train_acc': [], 'val_acc': [], 'skull_loss': [],
        'mask_pass_rate': [], 'skull_conf': []
    }
    best_score = 0

    print("\n" + "=" * 70)
    print("TRAINING")
    print("=" * 70)

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 50)

        train_metrics = train_epoch(model, train_loader, optimizer, device, args.skull_weight)
        val_metrics = evaluate(model, val_loader, device)
        mask_test = brain_masking_test(model, val_loader, device)

        scheduler.step()

        history['train_acc'].append(train_metrics['accuracy'])
        history['val_acc'].append(val_metrics['accuracy'])
        history['skull_loss'].append(train_metrics['skull_loss'])
        history['mask_pass_rate'].append(mask_test['pass_rate'])
        history['skull_conf'].append(mask_test['avg_skull_conf'])

        print(f"  Train acc: {train_metrics['accuracy']:.1%}")
        print(f"  Val acc: {val_metrics['accuracy']:.1%}")
        print(f"  Mask test: pass={mask_test['pass_rate']:.1%}, skull_conf={mask_test['avg_skull_conf']:.3f}")

        score = val_metrics['accuracy'] * 0.5 + mask_test['pass_rate'] * 0.5
        if score > best_score:
            best_score = score
            save_path = ROOT / 'models' / 'autoscanai_diverse_trained.pth'
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'val_acc': val_metrics['accuracy'],
                'mask_test': mask_test,
            }, save_path)
            print(f"  Saved best model (score={score:.3f})")

    # Final
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)

    final_test = brain_masking_test(model, val_loader, device)
    print(f"\nFinal Results:")
    print(f"  Validation accuracy: {history['val_acc'][-1]:.1%}")
    print(f"  Brain masking test pass rate: {final_test['pass_rate']:.1%}")
    print(f"  Skull-only confidence: {final_test['avg_skull_conf']:.3f}")
    print(f"\nImprovement:")
    print(f"  Mask test: {initial_test['pass_rate']:.1%} → {final_test['pass_rate']:.1%}")
    print(f"  Skull conf: {initial_test['avg_skull_conf']:.3f} → {final_test['avg_skull_conf']:.3f}")

    # Visualization
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    epochs = range(1, len(history['train_acc']) + 1)

    axes[0, 0].plot(epochs, [a*100 for a in history['train_acc']], 'b-', label='Train')
    axes[0, 0].plot(epochs, [a*100 for a in history['val_acc']], 'g-', label='Val')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy (%)')
    axes[0, 0].set_title('Classification Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(epochs, [r*100 for r in history['mask_pass_rate']], 'b-', marker='o')
    axes[0, 1].axhline(y=50, color='green', linestyle='--', label='Target 50%')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Pass Rate (%)')
    axes[0, 1].set_title('Brain Masking Test Pass Rate')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_ylim(0, 100)

    axes[1, 0].plot(epochs, history['skull_conf'], 'r-', marker='o')
    axes[1, 0].axhline(y=0.4, color='green', linestyle='--', label='Threshold 40%')
    axes[1, 0].axhline(y=0.25, color='blue', linestyle='--', label='Uniform 25%')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Confidence')
    axes[1, 0].set_title('Avg Skull-Only Confidence')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].axis('off')
    summary = f"""
    DIVERSE TRAINING RESULTS
    ========================

    Training Data:
    • Original: 5712 samples
    • Skull-randomized: 1200 samples
    • Diverse notumor: 500 samples
    • Total: {len(train_dataset)} samples

    Final Results:
    • Val accuracy: {history['val_acc'][-1]:.1%}
    • Mask test pass rate:
      - Initial: {initial_test['pass_rate']:.1%}
      - Final: {final_test['pass_rate']:.1%}
    • Skull-only confidence:
      - Initial: {initial_test['avg_skull_conf']:.3f}
      - Final: {final_test['avg_skull_conf']:.3f}
    """
    axes[1, 1].text(0.1, 0.9, summary, transform=axes[1, 1].transAxes,
                    fontsize=11, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.suptitle('Training with Diverse + Skull-Randomized Data', fontsize=14, fontweight='bold')
    plt.tight_layout()

    viz_path = ROOT / 'docs' / 'dicom_pipeline' / 'diverse_training_results.png'
    plt.savefig(viz_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nVisualization saved: {viz_path}")

    return 0


if __name__ == '__main__':
    sys.exit(main())

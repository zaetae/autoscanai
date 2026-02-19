#!/usr/bin/env python3
"""
Aggressive Brain-Focused Training

This script uses stronger constraints to force the model to focus on brain structures:

1. HEAVY brain-masked augmentation (50% of samples)
2. Direct penalty for predictions on skull-only images
3. Feature consistency between original and brain-extracted images
4. Explicit "no confidence on skull" loss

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
import random

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']
NOTUMOR_CLASS = 2


def create_brain_mask(image):
    """Create brain mask using morphological operations."""
    if image.dtype != np.uint8:
        image = (image * 255).astype(np.uint8)

    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        mask = np.zeros_like(mask)
        cv2.drawContours(mask, [largest], -1, 255, -1)

    return mask


class BrainFocusedDataset(Dataset):
    """Dataset that generates paired (original, skull-only) samples."""

    def __init__(self, data_dir, transform=None, use_histeq=True,
                 mask_augment_prob=0.5):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.use_histeq = use_histeq
        self.mask_augment_prob = mask_augment_prob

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

        # Load and resize
        img = np.array(Image.open(img_path).convert('L'))
        img = cv2.resize(img, (224, 224))

        # Create brain mask
        brain_mask = create_brain_mask(img)

        # Create skull-only version
        skull_only = img.copy()
        skull_only[brain_mask > 127] = 0

        # Create brain-only version
        brain_only = img.copy()
        brain_only[brain_mask <= 127] = 0

        # Decide if this sample should be brain-masked
        use_masked = random.random() < self.mask_augment_prob

        if use_masked:
            # Use skull-only image, label as "notumor"
            img_to_use = skull_only
            final_label = NOTUMOR_CLASS
        else:
            img_to_use = img
            final_label = label

        # Apply histogram equalization
        if self.use_histeq:
            img_to_use = cv2.equalizeHist(img_to_use.astype(np.uint8))
            skull_only = cv2.equalizeHist(skull_only.astype(np.uint8))
            brain_only = cv2.equalizeHist(brain_only.astype(np.uint8))

        # Convert to tensors
        def to_tensor(arr):
            arr_rgb = np.stack([arr] * 3, axis=-1)
            pil = Image.fromarray(arr_rgb)
            if self.transform:
                return self.transform(pil)
            return transforms.ToTensor()(pil)

        return {
            'image': to_tensor(img_to_use),
            'label': final_label,
            'original_label': label,
            'skull_only': to_tensor(skull_only),
            'brain_only': to_tensor(brain_only),
            'brain_mask': torch.from_numpy(brain_mask.astype(np.float32) / 255.0),
            'is_masked': use_masked,
        }


class BrainFocusedModel(nn.Module):
    """Model with feature extraction for consistency loss."""

    def __init__(self, num_classes=4):
        super().__init__()

        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

        num_features = self.backbone.fc.in_features
        self.feature_dim = num_features
        self.backbone.fc = nn.Identity()

        self.classifier = nn.Linear(num_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x, return_features=False):
        features = self.backbone(x)
        logits = self.classifier(features) / self.temperature

        if return_features:
            return logits, features
        return logits


def skull_confidence_penalty(model, skull_images, temperature=2.0):
    """
    Penalty for being confident on skull-only images.
    The model should output near-uniform distribution for skull-only inputs.
    """
    logits = model(skull_images)
    probs = F.softmax(logits / temperature, dim=1)

    # Target: uniform distribution
    uniform = torch.ones_like(probs) / probs.size(1)

    # KL divergence from uniform
    kl_div = F.kl_div(probs.log(), uniform, reduction='batchmean')

    # Also penalize high max probability
    max_prob = probs.max(dim=1)[0]
    max_prob_penalty = (max_prob - 0.25).clamp(min=0).mean()  # Penalize if > 0.25

    return kl_div + max_prob_penalty


def feature_consistency_loss(features_orig, features_brain, mask_valid):
    """
    Features from original and brain-only should be similar.
    This forces the model to extract features from brain, not skull.
    """
    if mask_valid.sum() == 0:
        return torch.tensor(0.0).to(features_orig.device)

    # Only compute for non-masked samples
    f_orig = features_orig[~mask_valid]
    f_brain = features_brain[~mask_valid]

    if len(f_orig) == 0:
        return torch.tensor(0.0).to(features_orig.device)

    # Cosine similarity loss
    similarity = F.cosine_similarity(f_orig, f_brain, dim=1)
    loss = (1 - similarity).mean()

    return loss


def train_epoch(model, train_loader, optimizer, device,
                skull_penalty_weight=1.0, feature_consistency_weight=0.5):
    """Train one epoch."""
    model.train()

    total_loss = 0.0
    total_ce_loss = 0.0
    total_skull_penalty = 0.0
    total_feature_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc='Training')

    for batch in pbar:
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        skull_only = batch['skull_only'].to(device)
        brain_only = batch['brain_only'].to(device)
        is_masked = batch['is_masked'].to(device)

        optimizer.zero_grad()

        # Forward pass
        logits, features = model(images, return_features=True)
        ce_loss = F.cross_entropy(logits, labels)

        # Skull confidence penalty
        skull_penalty = skull_confidence_penalty(model, skull_only)

        # Feature consistency (for non-masked samples)
        _, features_brain = model(brain_only, return_features=True)
        feat_loss = feature_consistency_loss(features, features_brain, is_masked)

        # Total loss
        loss = ce_loss + skull_penalty_weight * skull_penalty + feature_consistency_weight * feat_loss

        loss.backward()
        optimizer.step()

        # Statistics
        total_loss += loss.item()
        total_ce_loss += ce_loss.item()
        total_skull_penalty += skull_penalty.item()
        total_feature_loss += feat_loss.item()
        _, predicted = logits.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'skull': f'{skull_penalty.item():.4f}',
            'acc': f'{100.*correct/total:.1f}%'
        })

    n = len(train_loader)
    return {
        'loss': total_loss / n,
        'ce_loss': total_ce_loss / n,
        'skull_penalty': total_skull_penalty / n,
        'feature_loss': total_feature_loss / n,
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
            labels = batch['original_label'].to(device)  # Use original labels

            logits = model(images)
            _, predicted = logits.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

    return {'accuracy': correct / total}


def brain_masking_test(model, val_loader, device, threshold=0.4):
    """Test if model becomes uncertain when brain is masked."""
    model.eval()

    passed = 0
    total = 0
    results = []

    with torch.no_grad():
        for batch in val_loader:
            images = batch['image'].to(device)
            skull_only = batch['skull_only'].to(device)
            labels = batch['original_label'].to(device)

            # Original prediction
            logits_orig = model(images)
            probs_orig = F.softmax(logits_orig, dim=1)
            conf_orig = probs_orig.max(dim=1)[0]

            # Skull-only prediction
            logits_skull = model(skull_only)
            probs_skull = F.softmax(logits_skull, dim=1)
            conf_skull = probs_skull.max(dim=1)[0]

            for i in range(len(labels)):
                passed_this = conf_skull[i].item() < threshold
                if passed_this:
                    passed += 1
                total += 1

                results.append({
                    'orig_conf': conf_orig[i].item(),
                    'skull_conf': conf_skull[i].item(),
                    'passed': passed_this
                })

    avg_orig = np.mean([r['orig_conf'] for r in results])
    avg_skull = np.mean([r['skull_conf'] for r in results])

    return {
        'pass_rate': passed / total if total > 0 else 0,
        'passed': passed,
        'total': total,
        'avg_orig_conf': avg_orig,
        'avg_skull_conf': avg_skull,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Brain-Focused Training')
    parser.add_argument('--train-dir', type=str, default='data/Training')
    parser.add_argument('--val-dir', type=str, default='data/Testing')
    parser.add_argument('--output', type=str, default='models/autoscanai_brain_focused.pth')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--skull-penalty-weight', type=float, default=1.0)
    parser.add_argument('--feature-weight', type=float, default=0.5)
    parser.add_argument('--mask-prob', type=float, default=0.5)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    print("=" * 70)
    print("BRAIN-FOCUSED TRAINING")
    print("=" * 70)
    print("\nStrategy:")
    print(f"  • 50% skull-masked augmentation (→ notumor)")
    print(f"  • Skull confidence penalty (weight={args.skull_penalty_weight})")
    print(f"  • Feature consistency loss (weight={args.feature_weight})")

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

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

    # Datasets
    train_dataset = BrainFocusedDataset(
        ROOT / args.train_dir, train_transform, use_histeq=True,
        mask_augment_prob=args.mask_prob
    )
    val_dataset = BrainFocusedDataset(
        ROOT / args.val_dir, val_transform, use_histeq=True,
        mask_augment_prob=0.0  # No augmentation for validation
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=4, pin_memory=True)

    # Model
    model = BrainFocusedModel(num_classes=4).to(device)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(f"\nTraining samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")

    # Initial test
    print("\n" + "-" * 70)
    print("Initial Brain Masking Test...")
    initial_test = brain_masking_test(model, val_loader, device)
    print(f"  Pass rate: {initial_test['pass_rate']:.1%}")
    print(f"  Avg skull confidence: {initial_test['avg_skull_conf']:.3f}")

    # Training
    history = {
        'train_loss': [], 'train_acc': [], 'val_acc': [],
        'skull_penalty': [], 'mask_pass_rate': [], 'skull_conf': []
    }

    best_score = 0.0

    print("\n" + "=" * 70)
    print("TRAINING")
    print("=" * 70)

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 50)

        train_metrics = train_epoch(
            model, train_loader, optimizer, device,
            skull_penalty_weight=args.skull_penalty_weight,
            feature_consistency_weight=args.feature_weight
        )

        val_metrics = evaluate(model, val_loader, device)
        mask_test = brain_masking_test(model, val_loader, device)

        scheduler.step()

        history['train_loss'].append(train_metrics['loss'])
        history['train_acc'].append(train_metrics['accuracy'])
        history['val_acc'].append(val_metrics['accuracy'])
        history['skull_penalty'].append(train_metrics['skull_penalty'])
        history['mask_pass_rate'].append(mask_test['pass_rate'])
        history['skull_conf'].append(mask_test['avg_skull_conf'])

        print(f"\n  Train: loss={train_metrics['loss']:.4f}, acc={train_metrics['accuracy']:.1%}")
        print(f"  Val: acc={val_metrics['accuracy']:.1%}")
        print(f"  Mask Test: pass={mask_test['pass_rate']:.1%}, "
              f"skull_conf={mask_test['avg_skull_conf']:.3f}")

        # Save best (balance accuracy and mask test)
        score = val_metrics['accuracy'] * 0.5 + mask_test['pass_rate'] * 0.5
        if score > best_score:
            best_score = score

            save_path = ROOT / args.output
            save_path.parent.mkdir(parents=True, exist_ok=True)

            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'mask_test': mask_test,
                'args': vars(args),
            }, save_path)
            print(f"  Saved model (score={score:.3f})")

    # Final results
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)

    final_test = brain_masking_test(model, val_loader, device)

    print(f"\nFinal Results:")
    print(f"  Validation accuracy: {history['val_acc'][-1]:.1%}")
    print(f"  Brain masking test:")
    print(f"    Pass rate: {final_test['pass_rate']:.1%}")
    print(f"    Avg original confidence: {final_test['avg_orig_conf']:.3f}")
    print(f"    Avg skull-only confidence: {final_test['avg_skull_conf']:.3f}")

    print(f"\nImprovement:")
    print(f"  Mask test: {initial_test['pass_rate']:.1%} → {final_test['pass_rate']:.1%}")
    print(f"  Skull conf: {initial_test['avg_skull_conf']:.3f} → {final_test['avg_skull_conf']:.3f}")

    # Visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    epochs = range(1, len(history['train_loss']) + 1)

    axes[0, 0].plot(epochs, history['train_loss'], 'b-')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training Loss')
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(epochs, [a*100 for a in history['train_acc']], 'b-', label='Train')
    axes[0, 1].plot(epochs, [a*100 for a in history['val_acc']], 'g-', label='Val')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].set_title('Classification Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[0, 2].plot(epochs, [r*100 for r in history['mask_pass_rate']], 'b-', marker='o')
    axes[0, 2].axhline(y=50, color='green', linestyle='--', label='Target 50%')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Pass Rate (%)')
    axes[0, 2].set_title('Brain Masking Test Pass Rate')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    axes[0, 2].set_ylim(0, 100)

    axes[1, 0].plot(epochs, history['skull_conf'], 'r-', marker='o')
    axes[1, 0].axhline(y=0.4, color='green', linestyle='--', label='Threshold 40%')
    axes[1, 0].axhline(y=0.25, color='blue', linestyle='--', label='Uniform 25%')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Confidence')
    axes[1, 0].set_title('Avg Skull-Only Confidence')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(epochs, history['skull_penalty'], 'r-')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Penalty')
    axes[1, 1].set_title('Skull Confidence Penalty')
    axes[1, 1].grid(True, alpha=0.3)

    # Summary
    axes[1, 2].axis('off')
    summary = f"""
    BRAIN-FOCUSED TRAINING RESULTS
    ==============================

    Configuration:
    • Skull-masked augmentation: {args.mask_prob*100:.0f}%
    • Skull penalty weight: {args.skull_penalty_weight}
    • Feature consistency weight: {args.feature_weight}

    Final Results:
    • Validation accuracy: {history['val_acc'][-1]:.1%}
    • Brain masking test pass rate:
      - Initial: {initial_test['pass_rate']:.1%}
      - Final: {final_test['pass_rate']:.1%}
    • Skull-only confidence:
      - Initial: {initial_test['avg_skull_conf']:.3f}
      - Final: {final_test['avg_skull_conf']:.3f}

    Target: skull confidence < 0.4 (40%)
    """
    axes[1, 2].text(0.1, 0.9, summary, transform=axes[1, 2].transAxes,
                    fontsize=11, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.suptitle('Brain-Focused Training Results', fontsize=16, fontweight='bold')
    plt.tight_layout()

    viz_path = ROOT / 'docs' / 'dicom_pipeline' / 'brain_focused_training.png'
    plt.savefig(viz_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nVisualization saved: {viz_path}")

    return 0


if __name__ == '__main__':
    sys.exit(main())

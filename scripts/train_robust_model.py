#!/usr/bin/env python3
"""
Train Domain-Robust Model with Uncertainty Estimation

Features:
1. Intensity augmentation for domain robustness
2. MC Dropout for uncertainty estimation
3. Domain adaptation via histogram matching
4. Calibrated confidence with uncertainty threshold

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import argparse
import random
import numpy as np
import json
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms, models
from PIL import Image
import cv2

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


class MCDropout(nn.Module):
    """Monte Carlo Dropout - keeps dropout active during inference."""

    def __init__(self, p=0.3):
        super().__init__()
        self.p = p

    def forward(self, x):
        return F.dropout(x, p=self.p, training=True)  # Always active


class RobustResNet(nn.Module):
    """
    ResNet with MC Dropout for uncertainty estimation.

    During inference with mc_samples > 1, runs multiple forward passes
    with dropout active to estimate prediction uncertainty.
    """

    def __init__(self, num_classes=4, backbone='resnet18', dropout_p=0.3):
        super().__init__()

        # Load backbone
        if backbone == 'resnet18':
            self.backbone = models.resnet18(weights=None)
        elif backbone == 'resnet34':
            self.backbone = models.resnet34(weights=None)
        else:
            self.backbone = models.resnet18(weights=None)

        # Modify first conv for grayscale
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

        # Add MC Dropout before classifier
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.mc_dropout = MCDropout(p=dropout_p)
        self.classifier = nn.Linear(num_features, num_classes)

        # Temperature for calibration
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x, mc_samples=1):
        """
        Forward pass with optional MC sampling.

        Args:
            x: Input tensor
            mc_samples: Number of MC samples (1 = normal inference)

        Returns:
            If mc_samples == 1: logits
            If mc_samples > 1: (mean_probs, uncertainty, all_probs)
        """
        features = self.backbone(x)

        if mc_samples == 1:
            features = self.mc_dropout(features)
            logits = self.classifier(features)
            return logits / self.temperature

        # MC Dropout sampling
        all_probs = []
        for _ in range(mc_samples):
            dropped = self.mc_dropout(features)
            logits = self.classifier(dropped)
            probs = F.softmax(logits / self.temperature, dim=1)
            all_probs.append(probs)

        all_probs = torch.stack(all_probs, dim=0)
        mean_probs = all_probs.mean(dim=0)
        uncertainty = all_probs.std(dim=0).mean(dim=1)  # Average std across classes

        return mean_probs, uncertainty, all_probs


class DomainRobustAugmentation:
    """
    Comprehensive augmentation for domain robustness.

    Simulates various imaging conditions to make the model
    invariant to intensity variations.
    """

    def __init__(self, p=0.8):
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img

        img_np = np.array(img).astype(np.float32)

        # Apply 1-3 random augmentations
        augments = random.sample([
            'histeq', 'clahe', 'brightness', 'contrast',
            'gamma', 'invert', 'blur', 'noise', 'normalize'
        ], k=random.randint(1, 3))

        for aug in augments:
            if aug == 'histeq':
                img_np = cv2.equalizeHist(img_np.astype(np.uint8)).astype(np.float32)

            elif aug == 'clahe':
                clahe = cv2.createCLAHE(clipLimit=random.uniform(1.0, 4.0),
                                         tileGridSize=(8, 8))
                img_np = clahe.apply(img_np.astype(np.uint8)).astype(np.float32)

            elif aug == 'brightness':
                shift = random.uniform(-60, 60)
                img_np = np.clip(img_np + shift, 0, 255)

            elif aug == 'contrast':
                factor = random.uniform(0.5, 2.0)
                mean = img_np.mean()
                img_np = np.clip((img_np - mean) * factor + mean, 0, 255)

            elif aug == 'gamma':
                gamma = random.uniform(0.4, 2.5)
                img_np = np.clip(255 * (img_np / 255) ** gamma, 0, 255)

            elif aug == 'invert':
                if random.random() < 0.3:
                    img_np = 255 - img_np
                else:
                    mean = img_np.mean()
                    img_np = np.where(img_np > mean, 255 - img_np, img_np)

            elif aug == 'blur':
                ksize = random.choice([3, 5])
                img_np = cv2.GaussianBlur(img_np.astype(np.uint8), (ksize, ksize), 0).astype(np.float32)

            elif aug == 'noise':
                noise = np.random.normal(0, random.uniform(5, 25), img_np.shape)
                img_np = np.clip(img_np + noise, 0, 255)

            elif aug == 'normalize':
                # Normalize to 0-255 range
                img_min, img_max = img_np.min(), img_np.max()
                if img_max > img_min:
                    img_np = 255 * (img_np - img_min) / (img_max - img_min)

        return Image.fromarray(img_np.astype(np.uint8))


class RobustDataset(Dataset):
    """Dataset with domain-robust augmentation."""

    def __init__(self, root_dir, split='train', transform=None):
        self.root_dir = Path(root_dir) / split
        self.split = split
        self.transform = transform

        self.samples = []
        self.class_counts = {i: 0 for i in range(len(CLASS_NAMES))}

        for class_idx, class_name in enumerate(CLASS_NAMES):
            class_dir = self.root_dir / class_name
            if class_dir.exists():
                for img_path in list(class_dir.glob('*.png')) + list(class_dir.glob('*.jpg')):
                    self.samples.append((img_path, class_idx))
                    self.class_counts[class_idx] += 1

        print(f"  {split}: {len(self.samples)} samples")
        for cls_idx, count in self.class_counts.items():
            print(f"    {CLASS_NAMES[cls_idx]}: {count}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert('L')

        if self.transform:
            img = self.transform(img)

        return img, label

    def get_sample_weights(self):
        weights = []
        total = len(self.samples)

        for _, label in self.samples:
            class_count = self.class_counts[label]
            weight = total / (len(CLASS_NAMES) * class_count) if class_count > 0 else 0
            weights.append(weight)

        return weights


def get_transforms(split='train'):
    """Get transforms with domain-robust augmentation."""
    if split == 'train':
        return transforms.Compose([
            transforms.Resize((224, 224)),
            DomainRobustAugmentation(p=0.8),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(15),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, labels) in enumerate(train_loader):
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs, mc_samples=1)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        if (batch_idx + 1) % 20 == 0:
            print(f"    Batch {batch_idx+1}/{len(train_loader)}: "
                  f"Loss={loss.item():.4f}, Acc={100.*correct/total:.1f}%")

    return running_loss / len(train_loader), 100. * correct / total


def validate_with_uncertainty(model, val_loader, criterion, device, mc_samples=10, threshold=0.15):
    """
    Validate with uncertainty estimation.

    Returns accuracy and also computes how many predictions
    would be marked as "uncertain" based on MC dropout variance.
    """
    model.train()  # Keep dropout active for MC sampling
    running_loss = 0.0
    correct = 0
    total = 0
    uncertain_count = 0

    class_correct = {i: 0 for i in range(len(CLASS_NAMES))}
    class_total = {i: 0 for i in range(len(CLASS_NAMES))}

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            # MC sampling
            mean_probs, uncertainty, _ = model(inputs, mc_samples=mc_samples)

            # Standard loss using mean probs
            log_probs = torch.log(mean_probs + 1e-8)
            loss = F.nll_loss(log_probs, labels)

            running_loss += loss.item()
            _, predicted = mean_probs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # Count uncertain predictions
            uncertain_count += (uncertainty > threshold).sum().item()

            for i in range(len(labels)):
                label = labels[i].item()
                class_total[label] += 1
                if predicted[i] == label:
                    class_correct[label] += 1

    print("    Per-class accuracy:")
    for cls_idx in range(len(CLASS_NAMES)):
        if class_total[cls_idx] > 0:
            acc = 100. * class_correct[cls_idx] / class_total[cls_idx]
            print(f"      {CLASS_NAMES[cls_idx]}: {acc:.1f}% ({class_correct[cls_idx]}/{class_total[cls_idx]})")

    uncertain_pct = 100. * uncertain_count / total
    print(f"    Uncertain predictions (>{threshold:.0%} variance): {uncertain_count}/{total} ({uncertain_pct:.1f}%)")

    return running_loss / len(val_loader), 100. * correct / total, uncertain_pct


def calibrate_temperature(model, val_loader, device, mc_samples=10):
    """Calibrate temperature using validation set."""
    print("\n  Calibrating temperature...")

    model.train()
    logits_list = []
    labels_list = []

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(device)
            # Get raw logits (before temperature)
            features = model.backbone(inputs)
            features = model.mc_dropout(features)
            logits = model.classifier(features)
            logits_list.append(logits.cpu())
            labels_list.append(labels)

    logits = torch.cat(logits_list)
    labels = torch.cat(labels_list)

    # Optimize temperature
    temperature = nn.Parameter(torch.ones(1) * 1.5)
    optimizer = optim.LBFGS([temperature], lr=0.01, max_iter=50)
    criterion = nn.CrossEntropyLoss()

    def eval_temp():
        optimizer.zero_grad()
        loss = criterion(logits / temperature, labels)
        loss.backward()
        return loss

    optimizer.step(eval_temp)

    optimal_temp = temperature.item()
    print(f"  Optimal temperature: {optimal_temp:.4f}")

    return optimal_temp


def main():
    parser = argparse.ArgumentParser(description='Train domain-robust model')
    parser.add_argument('--data-dir', type=str, default='data/diverse_training',
                        help='Path to dataset directory')
    parser.add_argument('--output', type=str, default='models/autoscanai_robust.pth',
                        help='Output checkpoint path')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--mc-samples', type=int, default=10, help='MC dropout samples')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout probability')
    parser.add_argument('--uncertainty-threshold', type=float, default=0.15,
                        help='Uncertainty threshold for flagging predictions')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    args = parser.parse_args()

    print("\n" + "#" * 60)
    print("# Domain-Robust Model Training")
    print("#" * 60)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    data_dir = ROOT / args.data_dir
    print(f"Data directory: {data_dir}")

    if not data_dir.exists():
        print(f"\nError: Data directory not found!")
        print(f"Run first: python scripts/prepare_diverse_training_data.py")
        return 1

    # Load datasets
    print("\nLoading datasets...")
    train_dataset = RobustDataset(data_dir, 'train', get_transforms('train'))
    val_dataset = RobustDataset(data_dir, 'val', get_transforms('val'))

    if len(train_dataset) == 0:
        print("\nError: No training samples found!")
        return 1

    # Balanced sampling
    sample_weights = train_dataset.get_sample_weights()
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,
                              sampler=sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                            shuffle=False, num_workers=4, pin_memory=True)

    # Create model
    print(f"\nCreating RobustResNet with MC Dropout (p={args.dropout})...")
    model = RobustResNet(num_classes=4, backbone='resnet18', dropout_p=args.dropout)
    model = model.to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {trainable:,}")

    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    print("\n" + "=" * 60)
    print("Starting Training")
    print("=" * 60)

    best_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'uncertain_pct': []}

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 40)

        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.1f}%")

        # Validate with uncertainty
        val_loss, val_acc, uncertain_pct = validate_with_uncertainty(
            model, val_loader, criterion, device,
            mc_samples=args.mc_samples,
            threshold=args.uncertainty_threshold
        )
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.1f}%")

        scheduler.step()

        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['uncertain_pct'].append(uncertain_pct)

        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            print(f"  New best accuracy! Saving model...")

            # Calibrate temperature
            optimal_temp = calibrate_temperature(model, val_loader, device, args.mc_samples)
            model.temperature.data = torch.tensor([optimal_temp]).to(device)

            # Save checkpoint
            output_path = ROOT / args.output
            output_path.parent.mkdir(parents=True, exist_ok=True)

            torch.save({
                'model_state_dict': model.state_dict(),
                'temperature': optimal_temp,
                'dropout_p': args.dropout,
                'mc_samples': args.mc_samples,
                'uncertainty_threshold': args.uncertainty_threshold,
                'backbone': 'resnet18',
                'num_classes': 4,
                'class_names': CLASS_NAMES,
                'best_acc': best_acc,
                'epoch': epoch + 1,
                'history': history,
            }, output_path)

            print(f"  Saved to: {output_path}")

    # Final summary
    print("\n" + "#" * 60)
    print("# Training Complete")
    print("#" * 60)
    print(f"\nBest validation accuracy: {best_acc:.1f}%")
    print(f"Model saved to: {ROOT / args.output}")

    # Save training history
    history_path = ROOT / 'results' / 'robust_training_history.json'
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to: {history_path}")

    return 0


if __name__ == '__main__':
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    sys.exit(main())

#!/usr/bin/env python3
"""
Fine-Tune AutoScanAI Model

Proper fine-tuning with:
1. Intensity augmentation to fix brightness bias
2. Domain adaptation for DICOM data
3. Balanced sampling across classes
4. Temperature calibration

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
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
import cv2

# Add src to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from model_factory import get_model, load_model

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


class IntensityAugmentation:
    """
    Custom intensity augmentations to fix brightness bias.

    This ensures the model learns tumor features, not intensity patterns.
    """

    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        """Apply random intensity augmentations."""
        if random.random() > self.p:
            return img

        img_np = np.array(img).astype(np.float32)

        # Random augmentation selection
        aug_type = random.choice(['brightness', 'contrast', 'gamma', 'invert', 'histeq'])

        if aug_type == 'brightness':
            # Random brightness shift
            shift = random.uniform(-50, 50)
            img_np = np.clip(img_np + shift, 0, 255)

        elif aug_type == 'contrast':
            # Random contrast adjustment
            factor = random.uniform(0.5, 1.5)
            mean = img_np.mean()
            img_np = np.clip((img_np - mean) * factor + mean, 0, 255)

        elif aug_type == 'gamma':
            # Gamma correction
            gamma = random.uniform(0.5, 2.0)
            img_np = np.clip(255 * (img_np / 255) ** gamma, 0, 255)

        elif aug_type == 'invert':
            # Partial or full inversion
            if random.random() < 0.3:
                img_np = 255 - img_np
            else:
                # Partial inversion around mean
                mean = img_np.mean()
                img_np = np.where(img_np > mean, 255 - img_np, img_np)

        elif aug_type == 'histeq':
            # Histogram equalization with random intensity
            img_uint8 = img_np.astype(np.uint8)
            img_eq = cv2.equalizeHist(img_uint8)
            # Blend original and equalized
            alpha = random.uniform(0.3, 1.0)
            img_np = alpha * img_eq + (1 - alpha) * img_uint8

        return Image.fromarray(img_np.astype(np.uint8))


class BrainTumorDataset(Dataset):
    """
    Dataset with proper preprocessing and augmentation.
    """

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

        # Load image
        img = Image.open(img_path).convert('L')  # Grayscale

        if self.transform:
            img = self.transform(img)

        return img, label

    def get_sample_weights(self):
        """Get weights for balanced sampling."""
        weights = []
        total = len(self.samples)

        for _, label in self.samples:
            class_count = self.class_counts[label]
            weight = total / (len(CLASS_NAMES) * class_count) if class_count > 0 else 0
            weights.append(weight)

        return weights


def get_transforms(split='train'):
    """Get transforms with intensity augmentation."""

    if split == 'train':
        return transforms.Compose([
            transforms.Resize((224, 224)),
            IntensityAugmentation(p=0.7),  # Apply intensity aug 70% of time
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


def calibrate_temperature(model, val_loader, device):
    """
    Calibrate model temperature using validation set.

    Temperature scaling improves confidence calibration.
    """
    print("\n  Calibrating temperature...")

    model.eval()
    logits_list = []
    labels_list = []

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(device)
            logits = model(inputs)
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


def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, labels) in enumerate(train_loader):
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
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


def validate(model, val_loader, criterion, device, temperature=1.0):
    """Validate model."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    class_correct = {i: 0 for i in range(len(CLASS_NAMES))}
    class_total = {i: 0 for i in range(len(CLASS_NAMES))}

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs) / temperature
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            for i in range(len(labels)):
                label = labels[i].item()
                class_total[label] += 1
                if predicted[i] == label:
                    class_correct[label] += 1

    # Per-class accuracy
    print("    Per-class accuracy:")
    for cls_idx in range(len(CLASS_NAMES)):
        if class_total[cls_idx] > 0:
            acc = 100. * class_correct[cls_idx] / class_total[cls_idx]
            print(f"      {CLASS_NAMES[cls_idx]}: {acc:.1f}% ({class_correct[cls_idx]}/{class_total[cls_idx]})")

    return running_loss / len(val_loader), 100. * correct / total


def main():
    parser = argparse.ArgumentParser(description='Fine-tune AutoScanAI model')
    parser.add_argument('--data-dir', type=str, default='data/finetune_dataset',
                        help='Path to dataset directory')
    parser.add_argument('--checkpoint', type=str,
                        default='models/autoscanai_resnet18_maxwell_aug_ft_calibrated.pth',
                        help='Path to pretrained checkpoint')
    parser.add_argument('--output', type=str, default='models/autoscanai_resnet18_finetuned.pth',
                        help='Output checkpoint path')
    parser.add_argument('--epochs', type=int, default=15, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--freeze-layers', type=int, default=4,
                        help='Number of ResNet layers to freeze (0-4)')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    args = parser.parse_args()

    print("\n" + "#"*60)
    print("# AutoScanAI Model Fine-Tuning")
    print("#"*60)

    # Setup
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    data_dir = ROOT / args.data_dir
    print(f"Data directory: {data_dir}")

    # Check if data exists
    if not data_dir.exists():
        print(f"\nError: Data directory not found!")
        print(f"Run first: python scripts/prepare_finetuning_data.py")
        return 1

    # Load datasets
    print("\nLoading datasets...")
    train_dataset = BrainTumorDataset(data_dir, 'train', get_transforms('train'))
    val_dataset = BrainTumorDataset(data_dir, 'val', get_transforms('val'))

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

    # Load pretrained model
    print(f"\nLoading pretrained model: {args.checkpoint}")
    checkpoint_path = ROOT / args.checkpoint

    if checkpoint_path.exists():
        model, _, backbone = load_model(str(checkpoint_path), num_classes=4, device=str(device))
        print(f"  Loaded checkpoint with backbone: {backbone}")
    else:
        print(f"  Checkpoint not found, creating new model")
        model = get_model(backbone='resnet18', num_classes=4, in_channels=1)
        model = model.to(device)

    # Freeze early layers
    if args.freeze_layers > 0:
        print(f"\nFreezing first {args.freeze_layers} layers...")
        layers_to_freeze = ['conv1', 'bn1', 'layer1', 'layer2', 'layer3', 'layer4'][:args.freeze_layers]
        for name, param in model.named_parameters():
            if any(layer in name for layer in layers_to_freeze):
                param.requires_grad = False

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"  Trainable parameters: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                           lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    print("\n" + "="*60)
    print("Starting Training")
    print("="*60)

    best_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 40)

        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, epoch)
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.1f}%")

        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.1f}%")

        # Update scheduler
        scheduler.step()

        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            print(f"  New best accuracy! Saving model...")

            # Calibrate temperature
            temperature = calibrate_temperature(model, val_loader, device)

            # Save checkpoint
            output_path = ROOT / args.output
            output_path.parent.mkdir(parents=True, exist_ok=True)

            torch.save({
                'model_state_dict': model.state_dict(),
                'temperature': temperature,
                'backbone': 'resnet18',
                'num_classes': 4,
                'class_names': CLASS_NAMES,
                'best_acc': best_acc,
                'epoch': epoch + 1,
                'history': history,
            }, output_path)

            print(f"  Saved to: {output_path}")

    # Final summary
    print("\n" + "#"*60)
    print("# Training Complete")
    print("#"*60)
    print(f"\nBest validation accuracy: {best_acc:.1f}%")
    print(f"Model saved to: {ROOT / args.output}")

    # Save training history
    history_path = ROOT / 'results' / 'finetune_history.json'
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to: {history_path}")

    return 0


if __name__ == '__main__':
    # Set seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    sys.exit(main())

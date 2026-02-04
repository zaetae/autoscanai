#!/usr/bin/env python3
"""
Knowledge Distillation Training Script for AutoScanAI
=====================================================

Trains a smaller ResNet18 student model using knowledge distillation
from a larger ResNet50 teacher model.

Loss = alpha * CE(student, hard_labels) + (1-alpha) * KL(student_soft, teacher_soft) * T^2

Where:
- alpha: Weight for hard label loss (default: 0.5)
- T: Temperature for softmax (default: 4.0)
- student_soft = softmax(student_logits / T)
- teacher_soft = softmax(teacher_logits / T)

Usage:
    # Default distillation
    python train_distillation.py

    # Custom alpha and temperature
    python train_distillation.py --alpha 0.3 --temperature 6.0

    # More epochs
    python train_distillation.py --epochs 20 --alpha 0.5 --temperature 4.0

Author: AutoScanAI Team
Date: January 2025
"""

import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset, WeightedRandomSampler
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from tqdm import tqdm
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, balanced_accuracy_score

# Add src to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transforms_extra import RandomGaussianNoise
from model_factory import get_model, load_model, SUPPORTED_BACKBONES

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# Device setup
DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)

# Class names
CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


# ==================== Distillation Loss ====================

class DistillationLoss(nn.Module):
    """
    Knowledge Distillation Loss.

    Loss = alpha * CE(student, hard_labels) + (1-alpha) * KL(student_soft, teacher_soft) * T^2

    Args:
        alpha: Weight for hard label loss (0-1). Higher = more weight on hard labels.
        temperature: Temperature for softmax. Higher = softer distributions.
    """

    def __init__(self, alpha: float = 0.5, temperature: float = 4.0):
        super().__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.ce_loss = nn.CrossEntropyLoss()
        self.kl_loss = nn.KLDivLoss(reduction='batchmean')

        logger.info(f"DistillationLoss initialized: alpha={alpha}, T={temperature}")

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple:
        """
        Compute distillation loss.

        Args:
            student_logits: Raw logits from student model (B, C)
            teacher_logits: Raw logits from teacher model (B, C)
            labels: Ground truth labels (B,)

        Returns:
            Tuple of (total_loss, ce_loss, kl_loss)
        """
        # Hard label loss (standard cross-entropy)
        ce_loss = self.ce_loss(student_logits, labels)

        # Soft label loss (KL divergence with temperature scaling)
        # Student: log_softmax for numerical stability
        student_soft = F.log_softmax(student_logits / self.temperature, dim=1)
        # Teacher: softmax (target distribution)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=1)

        # KL divergence: KL(P || Q) where P=teacher, Q=student
        # Note: KLDivLoss expects log-probabilities for input
        kl_loss = self.kl_loss(student_soft, teacher_soft) * (self.temperature ** 2)

        # Combined loss
        total_loss = self.alpha * ce_loss + (1 - self.alpha) * kl_loss

        return total_loss, ce_loss, kl_loss


# ==================== Data Loading ====================

class RandomMotionBlur:
    """Simulate motion artifacts in MRI."""
    def __init__(self, p=0.5, kernel_size=7):
        self.p = p
        self.kernel_size = kernel_size

    def __call__(self, img):
        if torch.rand(1).item() < self.p:
            kernel = torch.ones(1, 1, self.kernel_size, 1) / self.kernel_size
            img_padded = F.pad(img, (0, 0, self.kernel_size//2, self.kernel_size//2), mode='reflect')
            img = F.conv2d(img_padded.unsqueeze(0), kernel, padding=0).squeeze(0)
        return img


class RandomBlur:
    """Random Gaussian blur."""
    def __init__(self, p=0.5, kernel_size=5, sigma=(0.1, 2.0)):
        self.p = p
        self.kernel_size = kernel_size
        self.sigma = sigma

    def __call__(self, img):
        if torch.rand(1).item() < self.p:
            sigma = torch.rand(1).item() * (self.sigma[1] - self.sigma[0]) + self.sigma[0]
            img = T.GaussianBlur(kernel_size=self.kernel_size, sigma=sigma)(img)
        return img


def load_datasets(data_dir: Path, img_size: int = 224):
    """Load all available datasets."""

    print("\n📂 Loading datasets...")

    # Training transforms with augmentation
    train_tfms = T.Compose([
        T.Grayscale(num_output_channels=1),
        T.Resize((img_size, img_size)),
        T.RandomRotation(20),
        T.RandomHorizontalFlip(0.5),
        T.RandomVerticalFlip(0.2),
        T.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        T.ToTensor(),
        RandomGaussianNoise(p=0.3, std=0.05),
        RandomBlur(p=0.2),
        T.Normalize(mean=[0.485], std=[0.229]),
    ])

    # Validation transforms (no augmentation)
    val_tfms = T.Compose([
        T.Grayscale(num_output_channels=1),
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229]),
    ])

    train_datasets = {}
    val_datasets = {}

    # Original Training data
    train_dir = data_dir / "Training"
    if train_dir.exists():
        train_datasets["original"] = ImageFolder(str(train_dir), transform=train_tfms)
        print(f"  ✅ Original Training: {len(train_datasets['original'])} samples")

    # Original Testing data (for validation)
    test_dir = data_dir / "Testing"
    if test_dir.exists():
        val_datasets["original"] = ImageFolder(str(test_dir), transform=val_tfms)
        print(f"  ✅ Original Testing: {len(val_datasets['original'])} samples")

    # Kaggle RM1000
    kaggle_rm1000 = data_dir / "kaggle_rm1000"
    if kaggle_rm1000.exists():
        train_datasets["kaggle_rm1000"] = ImageFolder(str(kaggle_rm1000), transform=train_tfms)
        print(f"  ✅ Kaggle RM1000: {len(train_datasets['kaggle_rm1000'])} samples")

    # Kaggle Sartaj
    kaggle_sartaj = data_dir / "kaggle_sartaj"
    if kaggle_sartaj.exists():
        train_datasets["kaggle_sartaj"] = ImageFolder(str(kaggle_sartaj), transform=train_tfms)
        print(f"  ✅ Kaggle Sartaj: {len(train_datasets['kaggle_sartaj'])} samples")

    return train_datasets, val_datasets


def create_dataloader(datasets: dict, batch_size: int, is_train: bool = True):
    """Create a balanced dataloader from multiple datasets."""

    if not datasets:
        raise ValueError("No datasets provided!")

    combined_dataset = ConcatDataset(list(datasets.values()))
    print(f"\n📊 Combined dataset: {len(combined_dataset)} total samples")

    # Calculate class weights for balanced sampling
    all_labels = []
    for dataset in datasets.values():
        all_labels.extend([label for _, label in dataset])

    class_counts = np.bincount(all_labels)

    if is_train:
        class_weights = 1.0 / class_counts
        sample_weights = [class_weights[label] for label in all_labels]

        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )

        dataloader = DataLoader(
            combined_dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=4,
            pin_memory=True if DEVICE.type == "cuda" else False
        )
    else:
        dataloader = DataLoader(
            combined_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True if DEVICE.type == "cuda" else False
        )

    print(f"  Class distribution: {dict(zip(CLASS_NAMES, class_counts))}")

    return dataloader


# ==================== Model Loading ====================

def load_teacher_model(checkpoint_path: Path, device: str = 'cpu') -> nn.Module:
    """
    Load the teacher model (frozen ResNet50).

    Args:
        checkpoint_path: Path to teacher checkpoint
        device: Device to load model on

    Returns:
        Frozen teacher model in eval mode
    """
    logger.info("=" * 60)
    logger.info("Loading TEACHER model (ResNet50)")
    logger.info("=" * 60)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Teacher checkpoint not found: {checkpoint_path}")

    model, temperature, backbone = load_model(
        checkpoint_path=checkpoint_path,
        num_classes=4,
        backbone='resnet50',
        device=device,
    )

    # Freeze all parameters
    for param in model.parameters():
        param.requires_grad = False

    model.eval()

    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"  Teacher loaded: {backbone}, {num_params:,} params (frozen)")
    logger.info(f"  Calibration temperature: {temperature}")

    return model


def create_student_model(pretrained: bool = False, device: str = 'cpu') -> nn.Module:
    """
    Create the student model (ResNet18).

    Args:
        pretrained: Use ImageNet pretrained weights
        device: Device to load model on

    Returns:
        Student model ready for training
    """
    logger.info("=" * 60)
    logger.info("Creating STUDENT model (ResNet18)")
    logger.info("=" * 60)

    model = get_model(
        backbone='resnet18',
        num_classes=4,
        in_channels=1,
        pretrained=pretrained,
        dropout=0.3,
    )

    model.to(device)

    num_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  Student created: resnet18, {num_params:,} params ({trainable_params:,} trainable)")
    logger.info(f"  Pretrained: {pretrained}")

    return model


# ==================== Training ====================

def train_epoch(
    student: nn.Module,
    teacher: nn.Module,
    dataloader: DataLoader,
    criterion: DistillationLoss,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    use_amp: bool = False,
) -> dict:
    """Train for one epoch with knowledge distillation."""

    student.train()
    teacher.eval()  # Teacher always in eval mode

    scaler = torch.cuda.amp.GradScaler() if use_amp and device.type == 'cuda' else None

    total_loss = 0.0
    total_ce_loss = 0.0
    total_kl_loss = 0.0
    all_preds = []
    all_labels = []

    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1} [Train]", leave=False)

    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        if use_amp and scaler is not None:
            with torch.cuda.amp.autocast():
                # Forward pass
                student_logits = student(images)
                with torch.no_grad():
                    teacher_logits = teacher(images)

                # Distillation loss
                loss, ce_loss, kl_loss = criterion(student_logits, teacher_logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            # Forward pass
            student_logits = student(images)
            with torch.no_grad():
                teacher_logits = teacher(images)

            # Distillation loss
            loss, ce_loss, kl_loss = criterion(student_logits, teacher_logits, labels)

            loss.backward()
            optimizer.step()

        # Track metrics
        total_loss += loss.item()
        total_ce_loss += ce_loss.item()
        total_kl_loss += kl_loss.item()

        preds = torch.argmax(student_logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'ce': f'{ce_loss.item():.4f}',
            'kl': f'{kl_loss.item():.4f}',
        })

    # Compute epoch metrics
    num_batches = len(dataloader)
    accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    balanced_acc = balanced_accuracy_score(all_labels, all_preds)

    return {
        'loss': total_loss / num_batches,
        'ce_loss': total_ce_loss / num_batches,
        'kl_loss': total_kl_loss / num_batches,
        'accuracy': accuracy,
        'balanced_accuracy': balanced_acc,
    }


def validate_epoch(
    student: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> dict:
    """Validate the student model."""

    student.eval()

    all_preds = []
    all_labels = []
    all_probs = []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Validating", leave=False):
            images = images.to(device)
            labels = labels.to(device)

            logits = student(images)
            loss = criterion(logits, labels)

            total_loss += loss.item()
            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # Compute metrics
    accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    balanced_acc = balanced_accuracy_score(all_labels, all_preds)

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)

    # Per-class accuracy
    per_class_acc = cm.diagonal() / cm.sum(axis=1)

    return {
        'loss': total_loss / len(dataloader),
        'accuracy': accuracy,
        'balanced_accuracy': balanced_acc,
        'confusion_matrix': cm,
        'per_class_accuracy': dict(zip(CLASS_NAMES, per_class_acc)),
        'all_preds': all_preds,
        'all_labels': all_labels,
    }


def train_distillation(args):
    """Main training function for knowledge distillation."""

    print("\n" + "=" * 70)
    print("  KNOWLEDGE DISTILLATION TRAINING")
    print("  Teacher: ResNet50 (frozen) → Student: ResNet18")
    print("=" * 70)

    # Configuration
    data_dir = ROOT / "data"
    models_dir = ROOT / "models"
    results_dir = ROOT / "results" / "distillation"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Print hyperparameters
    print(f"\n📋 Hyperparameters:")
    print(f"   Alpha (hard label weight): {args.alpha}")
    print(f"   Temperature: {args.temperature}")
    print(f"   Epochs: {args.epochs}")
    print(f"   Batch size: {args.batch_size}")
    print(f"   Learning rate: {args.lr}")
    print(f"   Device: {DEVICE}")

    # Set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Load teacher model
    teacher_path = models_dir / args.teacher_checkpoint
    if not teacher_path.exists():
        # Try alternative paths
        alt_paths = [
            models_dir / "autoscanai_resnet50_multidomain_aug_ft_calibrated.pth",
            models_dir / "autoscanai_resnet50_maxwell_aug_ft_calibrated.pth",
            models_dir / "autoscanai_resnet50_unified_ft.pth",
        ]
        for alt in alt_paths:
            if alt.exists():
                teacher_path = alt
                break

    teacher = load_teacher_model(teacher_path, device=str(DEVICE))

    # Create student model
    student = create_student_model(pretrained=args.student_pretrained, device=str(DEVICE))

    # Load datasets
    train_datasets, val_datasets = load_datasets(data_dir, img_size=224)

    if not train_datasets:
        print("❌ No training datasets found!")
        return

    train_loader = create_dataloader(train_datasets, args.batch_size, is_train=True)
    val_loader = create_dataloader(val_datasets, args.batch_size * 2, is_train=False) if val_datasets else None

    # Loss function
    criterion = DistillationLoss(alpha=args.alpha, temperature=args.temperature)

    # Optimizer
    optimizer = optim.AdamW(
        student.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.01,
    )

    # Training history
    history = {
        'train_loss': [],
        'train_ce_loss': [],
        'train_kl_loss': [],
        'train_accuracy': [],
        'val_accuracy': [],
        'val_balanced_accuracy': [],
    }

    best_val_acc = 0.0
    best_epoch = 0

    print("\n" + "=" * 70)
    print("  Starting Training")
    print("=" * 70)

    for epoch in range(args.epochs):
        print(f"\n📈 Epoch {epoch + 1}/{args.epochs}")
        print("-" * 50)

        # Train
        train_metrics = train_epoch(
            student, teacher, train_loader, criterion,
            optimizer, DEVICE, epoch, use_amp=args.use_amp,
        )

        print(f"  Train | Loss: {train_metrics['loss']:.4f} "
              f"(CE: {train_metrics['ce_loss']:.4f}, KL: {train_metrics['kl_loss']:.4f}) | "
              f"Acc: {train_metrics['accuracy']*100:.2f}%")

        # Validate
        if val_loader:
            val_metrics = validate_epoch(student, val_loader, DEVICE)
            print(f"  Valid | Loss: {val_metrics['loss']:.4f} | "
                  f"Acc: {val_metrics['accuracy']*100:.2f}% | "
                  f"Balanced: {val_metrics['balanced_accuracy']*100:.2f}%")

            # Per-class accuracy
            print(f"         Per-class: " + " | ".join(
                [f"{k}: {v*100:.1f}%" for k, v in val_metrics['per_class_accuracy'].items()]
            ))

            history['val_accuracy'].append(val_metrics['accuracy'])
            history['val_balanced_accuracy'].append(val_metrics['balanced_accuracy'])

            # Save best model
            if val_metrics['balanced_accuracy'] > best_val_acc:
                best_val_acc = val_metrics['balanced_accuracy']
                best_epoch = epoch + 1

                checkpoint = {
                    'model_state_dict': student.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'epoch': epoch,
                    'val_accuracy': val_metrics['accuracy'],
                    'val_balanced_accuracy': val_metrics['balanced_accuracy'],
                    'distillation': {
                        'alpha': args.alpha,
                        'temperature': args.temperature,
                        'teacher_checkpoint': str(teacher_path.name),
                    },
                    'confusion_matrix': val_metrics['confusion_matrix'].tolist(),
                }

                save_path = models_dir / "autoscanai_resnet18_distilled.pth"
                torch.save(checkpoint, save_path)
                print(f"  ✅ New best! Saved to {save_path.name}")

        # Update history
        history['train_loss'].append(train_metrics['loss'])
        history['train_ce_loss'].append(train_metrics['ce_loss'])
        history['train_kl_loss'].append(train_metrics['kl_loss'])
        history['train_accuracy'].append(train_metrics['accuracy'])

        # Step scheduler
        scheduler.step()

    # Training complete
    print("\n" + "=" * 70)
    print("  TRAINING COMPLETE")
    print("=" * 70)
    print(f"  Best validation balanced accuracy: {best_val_acc*100:.2f}% (epoch {best_epoch})")
    print(f"  Model saved: models/autoscanai_resnet18_distilled.pth")

    # Save training history
    history_path = results_dir / f"distillation_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(history_path, 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        history_json = {k: [float(v) for v in vals] for k, vals in history.items()}
        history_json['config'] = {
            'alpha': args.alpha,
            'temperature': args.temperature,
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'lr': args.lr,
            'teacher_checkpoint': str(teacher_path.name),
            'best_val_acc': best_val_acc,
            'best_epoch': best_epoch,
        }
        json.dump(history_json, f, indent=2)
    print(f"  History saved: {history_path.name}")

    return student, history


def compare_with_baseline(distilled_model_path: Path, baseline_model_path: Path, data_dir: Path):
    """
    Compare distilled model accuracy with baseline ResNet18.

    Args:
        distilled_model_path: Path to distilled model checkpoint
        baseline_model_path: Path to baseline ResNet18 checkpoint
        data_dir: Path to data directory
    """
    print("\n" + "=" * 70)
    print("  ACCURACY COMPARISON: Distilled vs Baseline ResNet18")
    print("=" * 70)

    # Load validation data
    val_tfms = T.Compose([
        T.Grayscale(num_output_channels=1),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229]),
    ])

    test_dir = data_dir / "Testing"
    if not test_dir.exists():
        print("❌ Testing directory not found!")
        return

    test_dataset = ImageFolder(str(test_dir), transform=val_tfms)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)

    results = {}

    # Evaluate distilled model
    if distilled_model_path.exists():
        print("\n📊 Evaluating DISTILLED model...")
        distilled_model, _, _ = load_model(distilled_model_path, num_classes=4, device=str(DEVICE))
        distilled_metrics = validate_epoch(distilled_model, test_loader, DEVICE)
        results['distilled'] = distilled_metrics
        print(f"   Accuracy: {distilled_metrics['accuracy']*100:.2f}%")
        print(f"   Balanced Accuracy: {distilled_metrics['balanced_accuracy']*100:.2f}%")
    else:
        print(f"❌ Distilled model not found: {distilled_model_path}")

    # Evaluate baseline model
    if baseline_model_path.exists():
        print("\n📊 Evaluating BASELINE ResNet18...")
        baseline_model, _, _ = load_model(baseline_model_path, num_classes=4, device=str(DEVICE))
        baseline_metrics = validate_epoch(baseline_model, test_loader, DEVICE)
        results['baseline'] = baseline_metrics
        print(f"   Accuracy: {baseline_metrics['accuracy']*100:.2f}%")
        print(f"   Balanced Accuracy: {baseline_metrics['balanced_accuracy']*100:.2f}%")
    else:
        print(f"❌ Baseline model not found: {baseline_model_path}")

    # Compare
    if 'distilled' in results and 'baseline' in results:
        print("\n" + "-" * 50)
        print("  COMPARISON SUMMARY")
        print("-" * 50)

        dist_acc = results['distilled']['accuracy']
        base_acc = results['baseline']['accuracy']
        dist_bal = results['distilled']['balanced_accuracy']
        base_bal = results['baseline']['balanced_accuracy']

        acc_diff = (dist_acc - base_acc) * 100
        bal_diff = (dist_bal - base_bal) * 100

        print(f"  {'Metric':<25} {'Baseline':>12} {'Distilled':>12} {'Diff':>10}")
        print(f"  {'-'*25} {'-'*12} {'-'*12} {'-'*10}")
        print(f"  {'Accuracy':<25} {base_acc*100:>11.2f}% {dist_acc*100:>11.2f}% {acc_diff:>+9.2f}%")
        print(f"  {'Balanced Accuracy':<25} {base_bal*100:>11.2f}% {dist_bal*100:>11.2f}% {bal_diff:>+9.2f}%")

        # Per-class comparison
        print(f"\n  Per-class Accuracy:")
        for cls in CLASS_NAMES:
            base_cls = results['baseline']['per_class_accuracy'][cls]
            dist_cls = results['distilled']['per_class_accuracy'][cls]
            diff = (dist_cls - base_cls) * 100
            print(f"    {cls:<15} {base_cls*100:>11.2f}% {dist_cls*100:>11.2f}% {diff:>+9.2f}%")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Train ResNet18 using knowledge distillation from ResNet50"
    )

    # Distillation hyperparameters
    parser.add_argument(
        "--alpha", type=float, default=0.5,
        help="Weight for hard label loss (0-1). Higher = more weight on hard labels. Default: 0.5"
    )
    parser.add_argument(
        "--temperature", "-T", type=float, default=4.0,
        help="Temperature for softmax. Higher = softer distributions. Default: 4.0"
    )

    # Training hyperparameters
    parser.add_argument(
        "--epochs", type=int, default=10,
        help="Number of training epochs. Default: 10"
    )
    parser.add_argument(
        "--batch_size", type=int, default=32,
        help="Batch size. Default: 32"
    )
    parser.add_argument(
        "--lr", type=float, default=1e-4,
        help="Learning rate. Default: 1e-4"
    )
    parser.add_argument(
        "--weight_decay", type=float, default=1e-4,
        help="Weight decay. Default: 1e-4"
    )

    # Model options
    parser.add_argument(
        "--teacher_checkpoint", type=str,
        default="autoscanai_resnet50_multidomain_aug_ft_calibrated.pth",
        help="Teacher model checkpoint filename"
    )
    parser.add_argument(
        "--student_pretrained", action="store_true",
        help="Initialize student with ImageNet pretrained weights"
    )

    # Other options
    parser.add_argument(
        "--use_amp", action="store_true",
        help="Use automatic mixed precision (CUDA only)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed. Default: 42"
    )
    parser.add_argument(
        "--compare", action="store_true",
        help="Only run comparison (skip training)"
    )

    args = parser.parse_args()

    models_dir = ROOT / "models"
    data_dir = ROOT / "data"

    if args.compare:
        # Just run comparison
        distilled_path = models_dir / "autoscanai_resnet18_distilled.pth"
        baseline_path = models_dir / "autoscanai_resnet18_maxwell_aug_ft_calibrated.pth"
        if not baseline_path.exists():
            baseline_path = models_dir / "autoscanai_resnet18_unified_ft.pth"

        compare_with_baseline(distilled_path, baseline_path, data_dir)
    else:
        # Train
        train_distillation(args)

        # Run comparison after training
        print("\n" + "=" * 70)
        print("  POST-TRAINING COMPARISON")
        print("=" * 70)

        distilled_path = models_dir / "autoscanai_resnet18_distilled.pth"
        baseline_path = models_dir / "autoscanai_resnet18_maxwell_aug_ft_calibrated.pth"
        if not baseline_path.exists():
            baseline_path = models_dir / "autoscanai_resnet18_unified_ft.pth"

        if distilled_path.exists():
            compare_with_baseline(distilled_path, baseline_path, data_dir)


if __name__ == "__main__":
    main()

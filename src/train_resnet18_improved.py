#!/usr/bin/env python3
"""
Improved ResNet18 Training Script for AutoScanAI
=================================================

Implements advanced training techniques for better generalization:

Augmentations:
- Random rotation (small, ±15°)
- Contrast/brightness jitter
- Gaussian noise
- Random crop (RandomResizedCrop)
- CutMix/MixUp

Regularization:
- Label smoothing
- Weight decay
- Dropout before FC

Training:
- Early stopping
- Cosine LR schedule with warmup

Usage:
    python train_resnet18_improved.py
    python train_resnet18_improved.py --epochs 30 --lr 1e-4 --label_smoothing 0.1
    python train_resnet18_improved.py --mixup_alpha 0.4 --cutmix_alpha 1.0

Author: AutoScanAI Team
Date: January 2025
"""

import sys
import argparse
import logging
import math
from pathlib import Path
from datetime import datetime
import json
from typing import Tuple, Optional, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset, WeightedRandomSampler
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, SequentialLR
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from tqdm import tqdm
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, balanced_accuracy_score

# Add src to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model_factory import get_model, load_model, MODELS_DIR

# Metrics logging
try:
    from metrics_logger import MetricsLogger, create_run_name
    HAS_METRICS_LOGGER = True
except ImportError:
    HAS_METRICS_LOGGER = False

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================

def get_default_config() -> Dict[str, Any]:
    """Get default training configuration."""
    return {
        # Paths
        "root": ROOT,
        "models_dir": MODELS_DIR,
        "data_dir": ROOT / "data",
        "results_dir": ROOT / "results" / "improved_training",

        # Model
        "backbone": "resnet18",
        "num_classes": 4,
        "dropout": 0.3,  # Dropout before FC layer
        "pretrained": True,  # Use ImageNet pretrained weights

        # Training
        "img_size": 224,
        "batch_size": 32,
        "val_batch_size": 64,
        "epochs": 30,
        "lr": 1e-4,
        "weight_decay": 1e-4,  # L2 regularization
        "warmup_epochs": 3,

        # Label smoothing
        "label_smoothing": 0.1,

        # MixUp / CutMix
        "mixup_alpha": 0.4,  # 0 to disable
        "cutmix_alpha": 1.0,  # 0 to disable
        "mix_prob": 0.5,  # Probability of applying MixUp or CutMix

        # Augmentation probabilities
        "rotation_degrees": 15,
        "brightness_jitter": 0.2,
        "contrast_jitter": 0.2,
        "gaussian_noise_std": 0.05,
        "noise_prob": 0.3,

        # Early stopping
        "patience": 7,
        "min_delta": 0.001,

        # Mixed precision
        "use_amp": True,

        # Random seed
        "seed": 42,
    }


# Device setup
DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


# =============================================================================
# CUSTOM AUGMENTATIONS
# =============================================================================

class RandomGaussianNoise:
    """Add random Gaussian noise to tensor."""

    def __init__(self, std: float = 0.05, p: float = 0.5):
        self.std = std
        self.p = p

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() < self.p:
            noise = torch.randn_like(x) * self.std
            x = x + noise
            x = torch.clamp(x, 0, 1)
        return x


class MixUpCutMix:
    """
    Apply MixUp or CutMix augmentation to a batch.

    MixUp: Linearly interpolates between two images and their labels.
    CutMix: Cuts a patch from one image and pastes it onto another.
    """

    def __init__(
        self,
        mixup_alpha: float = 0.4,
        cutmix_alpha: float = 1.0,
        mix_prob: float = 0.5,
        num_classes: int = 4,
    ):
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.mix_prob = mix_prob
        self.num_classes = num_classes

    def __call__(
        self,
        images: torch.Tensor,
        labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply MixUp or CutMix to a batch.

        Args:
            images: Batch of images (B, C, H, W)
            labels: Batch of labels (B,) - integer class indices

        Returns:
            mixed_images: Augmented images
            mixed_labels: Soft labels (B, num_classes)
        """
        batch_size = images.size(0)

        # Convert to one-hot
        labels_onehot = F.one_hot(labels, self.num_classes).float()

        # Skip if no augmentation
        if self.mixup_alpha <= 0 and self.cutmix_alpha <= 0:
            return images, labels_onehot

        # Random decision: apply augmentation or not
        if torch.rand(1).item() > self.mix_prob:
            return images, labels_onehot

        # Random decision: MixUp or CutMix
        use_cutmix = (self.cutmix_alpha > 0 and
                      (self.mixup_alpha <= 0 or torch.rand(1).item() > 0.5))

        # Sample mixing coefficient
        if use_cutmix:
            lam = np.random.beta(self.cutmix_alpha, self.cutmix_alpha)
        else:
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)

        # Random permutation for mixing
        rand_index = torch.randperm(batch_size).to(images.device)

        if use_cutmix:
            # CutMix: cut and paste a patch
            images, lam = self._cutmix(images, rand_index, lam)
        else:
            # MixUp: linear interpolation
            images = lam * images + (1 - lam) * images[rand_index]

        # Mix labels
        mixed_labels = lam * labels_onehot + (1 - lam) * labels_onehot[rand_index]

        return images, mixed_labels

    def _cutmix(
        self,
        images: torch.Tensor,
        rand_index: torch.Tensor,
        lam: float
    ) -> Tuple[torch.Tensor, float]:
        """Apply CutMix to images."""
        _, _, H, W = images.size()

        # Sample box size based on lambda
        cut_ratio = np.sqrt(1.0 - lam)
        cut_w = int(W * cut_ratio)
        cut_h = int(H * cut_ratio)

        # Random box position
        cx = np.random.randint(W)
        cy = np.random.randint(H)

        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)

        # Apply cut
        images_clone = images.clone()
        images_clone[:, :, bby1:bby2, bbx1:bbx2] = images[rand_index, :, bby1:bby2, bbx1:bbx2]

        # Adjust lambda based on actual box area
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))

        return images_clone, lam


# =============================================================================
# LOSS FUNCTION WITH LABEL SMOOTHING FOR SOFT LABELS
# =============================================================================

class SoftCrossEntropyLoss(nn.Module):
    """Cross entropy loss for soft (one-hot or mixed) labels."""

    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, C) raw model outputs
            targets: (B, C) soft labels (probabilities summing to 1)
        """
        # Apply label smoothing to targets
        if self.label_smoothing > 0:
            num_classes = targets.size(1)
            smooth_targets = (1 - self.label_smoothing) * targets + \
                            self.label_smoothing / num_classes
        else:
            smooth_targets = targets

        log_probs = F.log_softmax(logits, dim=1)
        loss = -(smooth_targets * log_probs).sum(dim=1).mean()
        return loss


# =============================================================================
# EARLY STOPPING
# =============================================================================

class EarlyStopping:
    """Early stopping to stop training when validation metric stops improving."""

    def __init__(self, patience: int = 7, min_delta: float = 0.0, mode: str = 'max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0

    def __call__(self, score: float, epoch: int) -> bool:
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False

        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop


# =============================================================================
# DATA LOADING
# =============================================================================

def get_transforms(config: Dict[str, Any], is_train: bool = True):
    """Get data transforms based on configuration."""
    img_size = config["img_size"]

    if is_train:
        transforms = [
            T.Grayscale(1),
            # Random crop with resize (scale variation)
            T.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
            # Small random rotation
            T.RandomRotation(config["rotation_degrees"]),
            # Horizontal flip
            T.RandomHorizontalFlip(p=0.5),
            # Color jitter (brightness/contrast)
            T.ColorJitter(
                brightness=config["brightness_jitter"],
                contrast=config["contrast_jitter"],
            ),
            T.ToTensor(),
            T.Normalize(mean=[0.485], std=[0.229]),
            # Gaussian noise (after ToTensor)
            RandomGaussianNoise(
                std=config["gaussian_noise_std"],
                p=config["noise_prob"]
            ),
        ]
    else:
        transforms = [
            T.Grayscale(1),
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485], std=[0.229]),
        ]

    return T.Compose(transforms)


def load_datasets(config: Dict[str, Any]):
    """Load training and validation datasets."""
    data_dir = config["data_dir"]
    train_tfms = get_transforms(config, is_train=True)
    val_tfms = get_transforms(config, is_train=False)

    train_datasets = {}
    val_datasets = {}

    # Original Maxwell dataset
    train_dir = data_dir / "Training"
    if train_dir.exists():
        train_datasets["original"] = ImageFolder(str(train_dir), transform=train_tfms)
        logger.info(f"Loaded Training: {len(train_datasets['original'])} samples")

    test_dir = data_dir / "Testing"
    if test_dir.exists():
        val_datasets["original"] = ImageFolder(str(test_dir), transform=val_tfms)
        logger.info(f"Loaded Testing: {len(val_datasets['original'])} samples")

    # Additional datasets
    for dataset_name in ["kaggle_rm1000", "kaggle_sartaj"]:
        dataset_dir = data_dir / dataset_name
        if dataset_dir.exists():
            train_datasets[dataset_name] = ImageFolder(str(dataset_dir), transform=train_tfms)
            logger.info(f"Loaded {dataset_name}: {len(train_datasets[dataset_name])} samples")

    return train_datasets, val_datasets


def create_balanced_dataloader(
    datasets: Dict[str, ImageFolder],
    batch_size: int,
    is_train: bool = True
) -> DataLoader:
    """Create dataloader with balanced sampling across datasets."""
    if not datasets:
        raise ValueError("No datasets provided")

    # Combine all datasets
    all_datasets = list(datasets.values())
    combined = ConcatDataset(all_datasets)

    if is_train:
        # Compute sample weights for balanced sampling
        all_labels = []
        for ds in all_datasets:
            all_labels.extend([s[1] for s in ds.samples])

        class_counts = np.bincount(all_labels)
        class_weights = 1.0 / class_counts
        sample_weights = [class_weights[label] for label in all_labels]

        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )

        return DataLoader(
            combined,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=4,
            pin_memory=True,
            drop_last=True,  # Important for MixUp/CutMix
        )
    else:
        return DataLoader(
            combined,
            batch_size=batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )


# =============================================================================
# TRAINING
# =============================================================================

def get_cosine_schedule_with_warmup(
    optimizer: optim.Optimizer,
    warmup_epochs: int,
    total_epochs: int,
    steps_per_epoch: int,
) -> SequentialLR:
    """Create cosine LR schedule with linear warmup."""
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = total_epochs * steps_per_epoch

    # Linear warmup
    def warmup_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        return 1.0

    warmup_scheduler = LambdaLR(optimizer, lr_lambda=warmup_lambda)

    # Cosine annealing after warmup
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps - warmup_steps,
        eta_min=1e-6,
    )

    return SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_steps]
    )


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scheduler,
    scaler,
    mixup_cutmix: Optional[MixUpCutMix],
    config: Dict[str, Any],
    epoch: int,
) -> Dict[str, float]:
    """Train for one epoch."""
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for images, labels in pbar:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # Apply MixUp/CutMix
        if mixup_cutmix is not None:
            images, soft_labels = mixup_cutmix(images, labels)
        else:
            soft_labels = F.one_hot(labels, config["num_classes"]).float()

        optimizer.zero_grad()

        with torch.autocast(device_type=DEVICE.type, enabled=config["use_amp"]):
            outputs = model(images)
            loss = criterion(outputs, soft_labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item() * images.size(0)

        # For accuracy, use hard predictions vs hard labels
        _, predicted = outputs.max(1)
        hard_labels = soft_labels.argmax(dim=1)
        correct += predicted.eq(hard_labels).sum().item()
        total += images.size(0)

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100.*correct/total:.2f}%',
            'lr': f'{scheduler.get_last_lr()[0]:.2e}'
        })

    return {
        'loss': total_loss / total,
        'accuracy': correct / total,
    }


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: DataLoader,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate model."""
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []
    total_loss = 0.0

    criterion = nn.CrossEntropyLoss(label_smoothing=config["label_smoothing"])

    for images, labels in tqdm(dataloader, desc="Validating"):
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        probs = F.softmax(outputs, dim=1)
        _, predicted = outputs.max(1)

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    accuracy = (all_preds == all_labels).mean()
    balanced_acc = balanced_accuracy_score(all_labels, all_preds)

    # Compute ECE
    ece = compute_ece(all_probs, all_labels, n_bins=15)

    return {
        'loss': total_loss / len(all_labels),
        'accuracy': accuracy,
        'balanced_accuracy': balanced_acc,
        'ece': ece,
        'predictions': all_preds,
        'labels': all_labels,
        'probabilities': all_probs,
    }


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        prop_in_bin = in_bin.mean()

        if prop_in_bin > 0:
            avg_confidence = confidences[in_bin].mean()
            avg_accuracy = accuracies[in_bin].mean()
            ece += np.abs(avg_accuracy - avg_confidence) * prop_in_bin

    return ece


# =============================================================================
# MAIN TRAINING FUNCTION
# =============================================================================

def train(config: Dict[str, Any]) -> Dict[str, Any]:
    """Main training function."""
    logger.info("=" * 60)
    logger.info("Improved ResNet18 Training")
    logger.info("=" * 60)
    logger.info(f"Device: {DEVICE}")
    logger.info(f"Config: {json.dumps({k: str(v) for k, v in config.items()}, indent=2)}")

    # Set seed
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])

    # Create results directory
    config["results_dir"].mkdir(parents=True, exist_ok=True)

    # Load data
    logger.info("\nLoading datasets...")
    train_datasets, val_datasets = load_datasets(config)

    train_loader = create_balanced_dataloader(
        train_datasets, config["batch_size"], is_train=True
    )
    val_loader = create_balanced_dataloader(
        val_datasets, config["val_batch_size"], is_train=False
    )

    logger.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # Create model with dropout
    logger.info(f"\nCreating model (backbone={config['backbone']}, dropout={config['dropout']})...")
    model = get_model(
        num_classes=config["num_classes"],
        backbone=config["backbone"],
        in_channels=1,
        dropout=config["dropout"],
        pretrained=config["pretrained"],
    )
    model = model.to(DEVICE)

    # Loss function with label smoothing
    criterion = SoftCrossEntropyLoss(label_smoothing=config["label_smoothing"])

    # Optimizer with weight decay
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )

    # Cosine LR schedule with warmup
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        warmup_epochs=config["warmup_epochs"],
        total_epochs=config["epochs"],
        steps_per_epoch=len(train_loader),
    )

    # Mixed precision scaler
    scaler = torch.amp.GradScaler(enabled=config["use_amp"])

    # MixUp/CutMix
    mixup_cutmix = None
    if config["mixup_alpha"] > 0 or config["cutmix_alpha"] > 0:
        mixup_cutmix = MixUpCutMix(
            mixup_alpha=config["mixup_alpha"],
            cutmix_alpha=config["cutmix_alpha"],
            mix_prob=config["mix_prob"],
            num_classes=config["num_classes"],
        )
        logger.info(f"Using MixUp (alpha={config['mixup_alpha']}) + CutMix (alpha={config['cutmix_alpha']})")

    # Early stopping
    early_stopping = EarlyStopping(
        patience=config["patience"],
        min_delta=config["min_delta"],
        mode='max'
    )

    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'val_balanced_acc': [],
        'val_ece': [],
        'lr': [],
    }

    # Initialize CSV metrics logger
    metrics_logger = None
    if HAS_METRICS_LOGGER:
        run_name = create_run_name(backbone='resnet18', prefix='improved')
        metrics_logger = MetricsLogger(
            run_name=run_name,
            extra_columns=['val_ece', 'val_balanced_acc']
        )
        metrics_logger.set_config({k: str(v) if isinstance(v, Path) else v for k, v in config.items()})
        logger.info(f"CSV metrics logging to: {metrics_logger.csv_file}")

    best_val_acc = 0.0
    best_model_state = None

    logger.info("\nStarting training...")
    logger.info(f"Label smoothing: {config['label_smoothing']}")
    logger.info(f"Weight decay: {config['weight_decay']}")
    logger.info(f"Warmup epochs: {config['warmup_epochs']}")

    for epoch in range(1, config["epochs"] + 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"Epoch {epoch}/{config['epochs']}")
        logger.info(f"{'='*60}")

        # Train
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, scheduler,
            scaler, mixup_cutmix, config, epoch
        )

        # Validate
        val_metrics = validate(model, val_loader, config)

        # Log metrics
        logger.info(f"\nEpoch {epoch} Results:")
        logger.info(f"  Train Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.4f}")
        logger.info(f"  Val Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.4f}")
        logger.info(f"  Val Balanced Acc: {val_metrics['balanced_accuracy']:.4f}, ECE: {val_metrics['ece']:.4f}")

        # Update history
        history['train_loss'].append(train_metrics['loss'])
        history['train_acc'].append(train_metrics['accuracy'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['accuracy'])
        history['val_balanced_acc'].append(val_metrics['balanced_accuracy'])
        history['val_ece'].append(val_metrics['ece'])
        history['lr'].append(scheduler.get_last_lr()[0])

        # Log to CSV
        if metrics_logger is not None:
            metrics_logger.log_epoch(
                epoch=epoch,
                train_loss=train_metrics['loss'],
                val_loss=val_metrics['loss'],
                train_acc=train_metrics['accuracy'],
                val_acc=val_metrics['accuracy'],
                lr=scheduler.get_last_lr()[0],
                val_ece=val_metrics['ece'],
                val_balanced_acc=val_metrics['balanced_accuracy'],
            )

        # Save best model
        if val_metrics['balanced_accuracy'] > best_val_acc:
            best_val_acc = val_metrics['balanced_accuracy']
            best_model_state = model.state_dict().copy()
            logger.info(f"  [NEW BEST] Balanced Acc: {best_val_acc:.4f}")

        # Early stopping check
        if early_stopping(val_metrics['balanced_accuracy'], epoch):
            logger.info(f"\nEarly stopping triggered at epoch {epoch}")
            logger.info(f"Best epoch was {early_stopping.best_epoch} with acc={early_stopping.best_score:.4f}")
            break

    # Save best model
    if best_model_state is not None:
        output_path = config["models_dir"] / "autoscanai_resnet18_improved.pth"
        torch.save({
            'model_state_dict': best_model_state,
            'config': {k: str(v) if isinstance(v, Path) else v for k, v in config.items()},
            'best_val_acc': best_val_acc,
            'history': history,
        }, output_path)
        logger.info(f"\nSaved best model to {output_path}")

    # Save training history
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    history_path = config["results_dir"] / f"training_history_{timestamp}.json"
    with open(history_path, 'w') as f:
        json.dump({
            'history': history,
            'config': {k: str(v) if isinstance(v, Path) else v for k, v in config.items()},
            'best_val_acc': best_val_acc,
        }, f, indent=2)
    logger.info(f"Saved training history to {history_path}")

    # Finalize CSV metrics logging
    if metrics_logger is not None:
        metrics_logger.finalize(best_metrics={
            'best_val_balanced_acc': best_val_acc,
            'final_ece': history['val_ece'][-1] if history['val_ece'] else None,
        })
        logger.info(f"CSV metrics saved to: {metrics_logger.csv_file}")

    return {
        'best_val_acc': best_val_acc,
        'history': history,
        'model_path': output_path if best_model_state else None,
    }


# =============================================================================
# BASELINE COMPARISON
# =============================================================================

def compare_with_baseline(
    improved_model_path: Path,
    baseline_model_path: Path,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare improved model with baseline."""
    logger.info("\n" + "=" * 60)
    logger.info("COMPARISON: Improved vs Baseline ResNet18")
    logger.info("=" * 60)

    # Load test data
    test_dir = config["data_dir"] / "Testing"
    if not test_dir.exists():
        logger.error(f"Test directory not found: {test_dir}")
        return {}

    val_tfms = get_transforms(config, is_train=False)
    test_dataset = ImageFolder(str(test_dir), transform=val_tfms)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=4)

    results = {}

    # Evaluate improved model
    if improved_model_path and improved_model_path.exists():
        logger.info(f"\nEvaluating improved model: {improved_model_path.name}")
        model, _, _ = load_model(improved_model_path, num_classes=4, device=str(DEVICE))
        metrics = validate(model, test_loader, config)
        results['improved'] = {
            'accuracy': metrics['accuracy'],
            'balanced_accuracy': metrics['balanced_accuracy'],
            'ece': metrics['ece'],
        }
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"  Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
        logger.info(f"  ECE: {metrics['ece']:.4f}")

        # Confusion matrix
        cm = confusion_matrix(metrics['labels'], metrics['predictions'])
        logger.info(f"\n  Confusion Matrix:\n{cm}")

    # Evaluate baseline model
    if baseline_model_path and baseline_model_path.exists():
        logger.info(f"\nEvaluating baseline model: {baseline_model_path.name}")
        model, _, _ = load_model(baseline_model_path, num_classes=4, device=str(DEVICE))
        metrics = validate(model, test_loader, config)
        results['baseline'] = {
            'accuracy': metrics['accuracy'],
            'balanced_accuracy': metrics['balanced_accuracy'],
            'ece': metrics['ece'],
        }
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"  Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
        logger.info(f"  ECE: {metrics['ece']:.4f}")

        cm = confusion_matrix(metrics['labels'], metrics['predictions'])
        logger.info(f"\n  Confusion Matrix:\n{cm}")

    # Print comparison
    if 'improved' in results and 'baseline' in results:
        logger.info("\n" + "=" * 60)
        logger.info("COMPARISON SUMMARY")
        logger.info("=" * 60)

        imp = results['improved']
        base = results['baseline']

        acc_diff = (imp['accuracy'] - base['accuracy']) * 100
        bal_diff = (imp['balanced_accuracy'] - base['balanced_accuracy']) * 100
        ece_diff = (imp['ece'] - base['ece']) * 100

        logger.info(f"{'Metric':<25} {'Improved':<12} {'Baseline':<12} {'Diff':<10}")
        logger.info("-" * 60)
        logger.info(f"{'Accuracy':<25} {imp['accuracy']*100:>10.2f}% {base['accuracy']*100:>10.2f}% {acc_diff:>+8.2f}%")
        logger.info(f"{'Balanced Accuracy':<25} {imp['balanced_accuracy']*100:>10.2f}% {base['balanced_accuracy']*100:>10.2f}% {bal_diff:>+8.2f}%")
        logger.info(f"{'ECE':<25} {imp['ece']*100:>10.2f}% {base['ece']*100:>10.2f}% {ece_diff:>+8.2f}%")

        if acc_diff > 0:
            logger.info(f"\n[IMPROVED] Accuracy improved by {acc_diff:.2f}%")
        elif acc_diff < 0:
            logger.info(f"\n[DEGRADED] Accuracy decreased by {abs(acc_diff):.2f}%")
        else:
            logger.info(f"\n[SAME] No change in accuracy")

    return results


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Improved ResNet18 Training")

    # Training
    parser.add_argument("--epochs", type=int, default=30, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout before FC")
    parser.add_argument("--warmup_epochs", type=int, default=3, help="Warmup epochs")

    # Regularization
    parser.add_argument("--label_smoothing", type=float, default=0.1, help="Label smoothing")

    # MixUp/CutMix
    parser.add_argument("--mixup_alpha", type=float, default=0.4, help="MixUp alpha (0 to disable)")
    parser.add_argument("--cutmix_alpha", type=float, default=1.0, help="CutMix alpha (0 to disable)")
    parser.add_argument("--mix_prob", type=float, default=0.5, help="Probability of MixUp/CutMix")

    # Augmentation
    parser.add_argument("--rotation", type=int, default=15, help="Max rotation degrees")
    parser.add_argument("--brightness", type=float, default=0.2, help="Brightness jitter")
    parser.add_argument("--contrast", type=float, default=0.2, help="Contrast jitter")
    parser.add_argument("--noise_std", type=float, default=0.05, help="Gaussian noise std")
    parser.add_argument("--noise_prob", type=float, default=0.3, help="Noise probability")

    # Early stopping
    parser.add_argument("--patience", type=int, default=7, help="Early stopping patience")

    # Other
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no_pretrained", action="store_true", help="Don't use pretrained weights")
    parser.add_argument("--compare_only", action="store_true", help="Only run comparison (no training)")

    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()

    # Get config and update from args
    config = get_default_config()
    config.update({
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "weight_decay": args.weight_decay,
        "dropout": args.dropout,
        "warmup_epochs": args.warmup_epochs,
        "label_smoothing": args.label_smoothing,
        "mixup_alpha": args.mixup_alpha,
        "cutmix_alpha": args.cutmix_alpha,
        "mix_prob": args.mix_prob,
        "rotation_degrees": args.rotation,
        "brightness_jitter": args.brightness,
        "contrast_jitter": args.contrast,
        "gaussian_noise_std": args.noise_std,
        "noise_prob": args.noise_prob,
        "patience": args.patience,
        "seed": args.seed,
        "pretrained": not args.no_pretrained,
    })

    # Paths
    improved_path = config["models_dir"] / "autoscanai_resnet18_improved.pth"
    baseline_path = config["models_dir"] / "autoscanai_resnet18_maxwell_aug_ft_calibrated.pth"

    if args.compare_only:
        # Only run comparison
        compare_with_baseline(improved_path, baseline_path, config)
    else:
        # Train
        results = train(config)

        # Compare with baseline
        if results.get('model_path'):
            compare_with_baseline(results['model_path'], baseline_path, config)


if __name__ == "__main__":
    main()

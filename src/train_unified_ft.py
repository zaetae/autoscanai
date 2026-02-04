#!/usr/bin/env python3
"""
Unified Fine-Tuning Script for AutoScanAI
==========================================

Fine-tunes ResNet18 or ResNet50 on ALL available datasets:
1. Original Training data (Maxwell dataset)
2. Kaggle RM1000 (clean, high-quality)
3. Kaggle Sartaj (mixed quality)
4. Noisy dataset (robustness training)
5. Abouali dataset (if available)

Features:
- Multi-dataset training with balanced sampling
- Robust augmentation (noise, blur, motion artifacts)
- Mixed precision training (faster)
- Learning rate scheduling
- Early stopping
- Model checkpointing
- Comprehensive logging
- Confusion matrix & calibration metrics (ECE)
- Support for ResNet18 and ResNet50 backbones

Usage:
    # Train ResNet18 (default)
    python train_unified_ft.py

    # Train ResNet50 with ImageNet pretrained weights
    python train_unified_ft.py --backbone resnet50 --pretrained

    # Train ResNet50 from scratch
    python train_unified_ft.py --backbone resnet50

Author: AutoScanAI Team
Date: December 27, 2024 (Updated: January 2025)
"""

import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime
import json

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, ConcatDataset, WeightedRandomSampler
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from tqdm import tqdm
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

# Add src to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transforms_extra import RandomGaussianNoise
from model_factory import get_model, BACKBONE, SUPPORTED_BACKBONES, load_model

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

# ==================== Configuration ====================
def get_config(backbone: str = 'resnet18', pretrained: bool = False):
    """Get configuration for training."""
    return {
        # Paths
        "root": ROOT,
        "models_dir": ROOT / "models",
        "data_dir": ROOT / "data",
        "results_dir": ROOT / "results" / "fine_tuning",

        # Model
        "backbone": backbone,
        "pretrained": pretrained,
        "base_model": f"autoscanai_{backbone}_best.pth" if not pretrained else None,
        "output_model": f"autoscanai_{backbone}_unified_ft.pth",
        "num_classes": 4,

        # Training
        "img_size": 224,
        "batch_size": 32 if backbone == 'resnet18' else 16,  # Smaller batch for ResNet50
        "val_batch_size": 64 if backbone == 'resnet18' else 32,
        "epochs": 10 if pretrained else 5,  # More epochs for pretrained
        "lr": 1e-4 if pretrained else 3e-5,  # Higher LR for pretrained
        "weight_decay": 1e-4,
        "warmup_epochs": 1,

        # Augmentation
        "use_noise": True,
        "use_blur": True,
        "use_motion": True,
        "noise_prob": 0.3,
        "blur_prob": 0.2,
        "motion_prob": 0.2,

        # Early stopping
        "patience": 5,
        "min_delta": 0.001,

        # Mixed precision
        "use_amp": True,

        # Random seed
        "seed": 42,
    }

# Default config (can be overridden by command line args)
CONFIG = get_config()

# Device setup
DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print(f"🖥️  Device: {DEVICE}")

# Set seed
torch.manual_seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])


# ==================== Custom Transforms ====================
class RandomMotionBlur:
    """Simulate motion artifacts in MRI."""
    def __init__(self, p=0.5, kernel_size=7):
        self.p = p
        self.kernel_size = kernel_size
    
    def __call__(self, img):
        if torch.rand(1).item() < self.p:
            # Simple motion blur using averaging
            kernel = torch.ones(1, 1, self.kernel_size, 1) / self.kernel_size
            img_padded = torch.nn.functional.pad(img, (0, 0, self.kernel_size//2, self.kernel_size//2), mode='reflect')
            img = torch.nn.functional.conv2d(img_padded.unsqueeze(0), kernel, padding=0).squeeze(0)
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


# ==================== Dataset Loading ====================
def load_datasets(config):
    """Load all available datasets."""
    
    print("\n📂 Loading datasets...")
    
    # Training transforms with robust augmentation
    train_tfms = T.Compose([
        T.Grayscale(num_output_channels=1),
        T.Resize((config["img_size"], config["img_size"])),
        T.RandomRotation(20),
        T.RandomHorizontalFlip(0.5),
        T.RandomVerticalFlip(0.2),
        T.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        T.ToTensor(),
    ])
    
    # Add augmentations conditionally
    augmentations = []
    if config["use_noise"]:
        augmentations.append(RandomGaussianNoise(p=config["noise_prob"], std=0.05))
    if config["use_blur"]:
        augmentations.append(RandomBlur(p=config["blur_prob"]))
    if config["use_motion"]:
        augmentations.append(RandomMotionBlur(p=config["motion_prob"]))
    
    if augmentations:
        train_tfms = T.Compose([
            *train_tfms.transforms,
            *augmentations,
            T.Normalize(mean=[0.485], std=[0.229]),
        ])
    else:
        train_tfms = T.Compose([
            *train_tfms.transforms,
            T.Normalize(mean=[0.485], std=[0.229]),
        ])
    
    # Validation transforms (no augmentation)
    val_tfms = T.Compose([
        T.Grayscale(num_output_channels=1),
        T.Resize((config["img_size"], config["img_size"])),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229]),
    ])
    
    datasets = {}
    
    # 1. Original Training data
    train_dir = config["data_dir"] / "Training"
    if train_dir.exists():
        datasets["original_train"] = ImageFolder(str(train_dir), transform=train_tfms)
        print(f"  ✅ Original Training: {len(datasets['original_train'])} samples")
    
    # 2. Original Testing data (for validation)
    test_dir = config["data_dir"] / "Testing"
    if test_dir.exists():
        datasets["original_test"] = ImageFolder(str(test_dir), transform=val_tfms)
        print(f"  ✅ Original Testing: {len(datasets['original_test'])} samples")
    
    # 3. Kaggle RM1000
    kaggle_rm1000 = config["data_dir"] / "kaggle_rm1000"
    if kaggle_rm1000.exists():
        datasets["kaggle_rm1000"] = ImageFolder(str(kaggle_rm1000), transform=train_tfms)
        print(f"  ✅ Kaggle RM1000: {len(datasets['kaggle_rm1000'])} samples")
    
    # 4. Kaggle Sartaj
    kaggle_sartaj = config["data_dir"] / "kaggle_sartaj"
    if kaggle_sartaj.exists():
        datasets["kaggle_sartaj"] = ImageFolder(str(kaggle_sartaj), transform=train_tfms)
        print(f"  ✅ Kaggle Sartaj: {len(datasets['kaggle_sartaj'])} samples")
    
    # 5. Noisy dataset
    noisy_dir = config["data_dir"] / "Testing_noisy"
    if noisy_dir.exists():
        datasets["noisy"] = ImageFolder(str(noisy_dir), transform=train_tfms)
        print(f"  ✅ Noisy Dataset: {len(datasets['noisy'])} samples")
    
    # 6. Abouali dataset
    abouali_train = config["data_dir"] / "abouali_brain_tumor" / "BT-MRI Dataset" / "BT-MRI Dataset" / "Training"
    if abouali_train.exists():
        datasets["abouali"] = ImageFolder(str(abouali_train), transform=train_tfms)
        print(f"  ✅ Abouali Dataset: {len(datasets['abouali'])} samples")
    
    return datasets


def create_balanced_dataloader(datasets, batch_size, is_train=True):
    """Create a balanced dataloader from multiple datasets."""
    
    if not datasets:
        raise ValueError("No datasets provided!")
    
    # Combine all training datasets
    combined_dataset = ConcatDataset(list(datasets.values()))
    
    print(f"\n📊 Combined dataset: {len(combined_dataset)} total samples")
    
    # Calculate class weights for balanced sampling
    all_labels = []
    for dataset in datasets.values():
        all_labels.extend([label for _, label in dataset])
    
    class_counts = np.bincount(all_labels)
    class_weights = 1.0 / class_counts
    sample_weights = [class_weights[label] for label in all_labels]
    
    if is_train:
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
    
    print(f"  Class distribution: {dict(zip(['glioma', 'meningioma', 'notumor', 'pituitary'], class_counts))}")
    
    return dataloader


# ==================== Model Setup ====================
def load_base_model(config):
    """
    Load the base trained model or create a new one with ImageNet pretrained weights.

    Supports:
    - Loading from existing checkpoint (fine-tuning)
    - Creating new model with ImageNet pretrained weights (transfer learning)
    - Creating new model from scratch
    """
    backbone = config["backbone"]
    pretrained = config.get("pretrained", False)
    num_classes = config.get("num_classes", 4)

    logger.info("=" * 60)
    logger.info(f"Model Setup: backbone={backbone}, pretrained={pretrained}")
    logger.info("=" * 60)

    if pretrained:
        # Create new model with ImageNet pretrained weights
        logger.info(f"Creating {backbone} with ImageNet pretrained weights")
        model = get_model(
            backbone=backbone,
            num_classes=num_classes,
            in_channels=1,  # Grayscale MRI
            pretrained=True,
            dropout=0.3,
        )
        logger.info(f"  Note: First conv layer modified for grayscale input (ImageNet weights for conv1 discarded)")

    elif config.get("base_model") and (config["models_dir"] / config["base_model"]).exists():
        # Load from existing checkpoint
        model_path = config["models_dir"] / config["base_model"]
        logger.info(f"Loading base model from: {model_path.name}")

        model, _, _ = load_model(
            checkpoint_path=model_path,
            num_classes=num_classes,
            backbone=backbone,
            device=str(DEVICE),
        )
    else:
        # Create new model from scratch
        logger.info(f"Creating new {backbone} model from scratch (no pretrained weights)")
        model = get_model(
            backbone=backbone,
            num_classes=num_classes,
            in_channels=1,
            pretrained=False,
            dropout=0.3,
        )

    model.to(DEVICE)

    # Log model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"  Total parameters: {total_params:,}")
    logger.info(f"  Trainable parameters: {trainable_params:,}")
    logger.info("=" * 60)

    return model


# ==================== Calibration Metrics ====================
def compute_ece(confidences, predictions, labels, n_bins=15):
    """
    Compute Expected Calibration Error (ECE).

    ECE measures how well model confidence aligns with actual accuracy.
    Lower ECE = better calibrated model.

    Args:
        confidences: Model confidence scores (max softmax probability)
        predictions: Predicted class indices
        labels: True class indices
        n_bins: Number of bins for calibration

    Returns:
        ece: Expected Calibration Error (0-1)
        bin_data: Dict with per-bin statistics for plotting
    """
    confidences = np.array(confidences)
    predictions = np.array(predictions)
    labels = np.array(labels)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    bin_data = {"accuracy": [], "confidence": [], "count": []}

    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Find samples in this bin
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.mean()

        if prop_in_bin > 0:
            # Accuracy in this bin
            accuracy_in_bin = (predictions[in_bin] == labels[in_bin]).mean()
            # Average confidence in this bin
            avg_confidence_in_bin = confidences[in_bin].mean()
            # ECE contribution
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

            bin_data["accuracy"].append(accuracy_in_bin)
            bin_data["confidence"].append(avg_confidence_in_bin)
            bin_data["count"].append(in_bin.sum())
        else:
            bin_data["accuracy"].append(0)
            bin_data["confidence"].append((bin_lower + bin_upper) / 2)
            bin_data["count"].append(0)

    return ece, bin_data


# ==================== Training Functions ====================
@torch.no_grad()
def evaluate(model, dataloader, criterion, compute_metrics=False, class_names=None):
    """
    Evaluate model on validation set.

    Args:
        model: Model to evaluate
        dataloader: Validation dataloader
        criterion: Loss function
        compute_metrics: If True, compute confusion matrix and ECE
        class_names: List of class names for logging

    Returns:
        avg_loss: Average loss
        accuracy: Accuracy percentage
        metrics: Dict with confusion matrix, ECE, etc. (if compute_metrics=True)
    """
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    all_preds = []
    all_labels = []
    all_confidences = []

    for x, y in dataloader:
        x, y = x.to(DEVICE), y.to(DEVICE)

        logits = model(x)
        loss = criterion(logits, y)

        # Softmax for confidence
        probs = torch.softmax(logits, dim=1)
        confidences, predicted = probs.max(1)

        total_loss += loss.item() * x.size(0)
        correct += predicted.eq(y).sum().item()
        total += y.size(0)

        if compute_metrics:
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_confidences.extend(confidences.cpu().numpy())

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total

    metrics = None
    if compute_metrics:
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)

        # ECE
        ece, ece_bins = compute_ece(all_confidences, all_preds, all_labels)

        # Classification report
        if class_names:
            report = classification_report(
                all_labels, all_preds,
                target_names=class_names,
                output_dict=True
            )
        else:
            report = classification_report(all_labels, all_preds, output_dict=True)

        metrics = {
            "confusion_matrix": cm.tolist(),
            "ece": ece,
            "ece_bins": ece_bins,
            "classification_report": report,
            "mean_confidence": np.mean(all_confidences),
        }

    return avg_loss, accuracy, metrics


def train_epoch(model, dataloader, criterion, optimizer, scaler, epoch, config):
    """Train for one epoch."""
    model.train()
    
    total_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{config['epochs']}")
    
    for x, y in pbar:
        x, y = x.to(DEVICE), y.to(DEVICE)
        
        optimizer.zero_grad()
        
        # Mixed precision training
        if config["use_amp"] and DEVICE.type == "cuda":
            with torch.cuda.amp.autocast():
                logits = model(x)
                loss = criterion(logits, y)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
        
        # Statistics
        total_loss += loss.item() * x.size(0)
        _, predicted = logits.max(1)
        correct += predicted.eq(y).sum().item()
        total += y.size(0)
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100.0 * correct / total:.2f}%'
        })
    
    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    
    return avg_loss, accuracy


# ==================== Main Training Loop ====================
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


def log_metrics(metrics, run_dir, epoch=None):
    """Log detailed metrics including confusion matrix and ECE."""
    prefix = f"Epoch {epoch} " if epoch else "Final "

    logger.info(f"\n{prefix}Validation Metrics:")
    logger.info("-" * 50)

    # ECE
    ece = metrics.get("ece", 0)
    logger.info(f"  Expected Calibration Error (ECE): {ece:.4f}")
    logger.info(f"  Mean Confidence: {metrics.get('mean_confidence', 0):.4f}")

    # Confusion Matrix
    cm = np.array(metrics.get("confusion_matrix", []))
    if cm.size > 0:
        logger.info(f"\n  Confusion Matrix:")
        logger.info(f"  {'':12} " + " ".join(f"{c:>10}" for c in CLASS_NAMES))
        for i, row in enumerate(cm):
            logger.info(f"  {CLASS_NAMES[i]:12} " + " ".join(f"{v:>10}" for v in row))

    # Per-class metrics
    report = metrics.get("classification_report", {})
    if report:
        logger.info(f"\n  Per-Class Metrics:")
        logger.info(f"  {'Class':12} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
        for class_name in CLASS_NAMES:
            if class_name in report:
                r = report[class_name]
                logger.info(f"  {class_name:12} {r['precision']:>10.3f} {r['recall']:>10.3f} {r['f1-score']:>10.3f} {r['support']:>10.0f}")

    logger.info("-" * 50)

    # Save metrics to JSON
    if run_dir:
        metrics_file = run_dir / f"metrics_{'epoch_' + str(epoch) if epoch else 'final'}.json"
        with open(metrics_file, "w") as f:
            json.dump(metrics, f, indent=2)


def main(config=None):
    """Main training function."""
    if config is None:
        config = CONFIG

    logger.info("=" * 70)
    logger.info("UNIFIED FINE-TUNING - AutoScanAI")
    logger.info("=" * 70)
    logger.info(f"Backbone: {config['backbone']}")
    logger.info(f"Pretrained: {config['pretrained']}")
    logger.info(f"Output: {config['output_model']}")

    # Create results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = config["results_dir"] / f"run_{config['backbone']}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Results directory: {run_dir}")

    # Save config
    config_serializable = {k: str(v) if isinstance(v, Path) else v for k, v in config.items()}
    with open(run_dir / "config.json", "w") as f:
        json.dump(config_serializable, f, indent=2)

    # Load datasets
    all_datasets = load_datasets(config)

    if not all_datasets:
        logger.error("No datasets found! Please check data directory.")
        return

    # Separate train and validation
    val_dataset = all_datasets.pop("original_test", None)
    train_datasets = all_datasets

    # Create dataloaders
    train_loader = create_balanced_dataloader(train_datasets, config["batch_size"], is_train=True)

    if val_dataset:
        val_loader = DataLoader(
            val_dataset,
            batch_size=config["val_batch_size"],
            shuffle=False,
            num_workers=4
        )
    else:
        logger.warning("No validation set found!")
        val_loader = None

    # Load model
    model = load_base_model(config)

    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"]
    )

    # Learning rate scheduler with warmup
    def lr_lambda(epoch):
        if epoch < config["warmup_epochs"]:
            return (epoch + 1) / config["warmup_epochs"]
        else:
            return 0.5 * (1 + np.cos(np.pi * (epoch - config["warmup_epochs"]) / (config["epochs"] - config["warmup_epochs"])))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler() if config["use_amp"] and DEVICE.type == "cuda" else None

    # Training history
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_ece": [],
        "lr": []
    }

    # Initialize CSV metrics logger
    metrics_logger = None
    if HAS_METRICS_LOGGER:
        run_name = create_run_name(
            backbone=config['backbone'],
            prefix='unified_ft' if not config['pretrained'] else 'unified_ft_pretrained'
        )
        metrics_logger = MetricsLogger(
            run_name=run_name,
            extra_columns=['val_ece']
        )
        metrics_logger.set_config(config_serializable)
        logger.info(f"CSV metrics logging to: {metrics_logger.csv_file}")

    # Early stopping
    best_val_acc = 0.0
    patience_counter = 0
    best_metrics = None

    logger.info("=" * 70)
    logger.info("Starting training...")
    logger.info("=" * 70)

    # Training loop
    for epoch in range(config["epochs"]):
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, scaler, epoch, config
        )

        # Validate with full metrics on last epoch or every 5 epochs
        compute_full_metrics = (epoch == config["epochs"] - 1) or ((epoch + 1) % 5 == 0)

        if val_loader:
            val_loss, val_acc, metrics = evaluate(
                model, val_loader, criterion,
                compute_metrics=compute_full_metrics,
                class_names=CLASS_NAMES
            )
            val_ece = metrics["ece"] if metrics else 0.0
        else:
            val_loss, val_acc, metrics = 0.0, 0.0, None
            val_ece = 0.0

        # Update scheduler
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        # Save history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_ece"].append(val_ece)
        history["lr"].append(current_lr)

        # Log to CSV
        if metrics_logger is not None:
            metrics_logger.log_epoch(
                epoch=epoch + 1,
                train_loss=train_loss,
                val_loss=val_loss,
                train_acc=train_acc,
                val_acc=val_acc,
                lr=current_lr,
                val_ece=val_ece,
            )

        # Print epoch summary
        logger.info(f"\nEpoch {epoch+1}/{config['epochs']} Summary:")
        logger.info(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        if val_loader:
            logger.info(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
            if compute_full_metrics:
                logger.info(f"  Val ECE:    {val_ece:.4f}")
        logger.info(f"  LR: {current_lr:.6f}")

        # Log full metrics if computed
        if metrics:
            log_metrics(metrics, run_dir, epoch + 1)

        # Save checkpoint
        if val_acc > best_val_acc + config["min_delta"]:
            best_val_acc = val_acc
            patience_counter = 0
            best_metrics = metrics

            # Save best model
            checkpoint = {
                "epoch": epoch + 1,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_ece": val_ece,
                "backbone": config["backbone"],
                "config": config_serializable,
            }

            best_model_path = config["models_dir"] / config["output_model"]
            torch.save(checkpoint, best_model_path)
            logger.info(f"  New best model saved! Val Acc: {val_acc:.2f}%")
        else:
            patience_counter += 1
            logger.info(f"  No improvement ({patience_counter}/{config['patience']})")

        # Early stopping
        if patience_counter >= config["patience"]:
            logger.info(f"\nEarly stopping triggered after {epoch+1} epochs")
            break

    # Final evaluation with full metrics
    if val_loader:
        logger.info("\n" + "=" * 70)
        logger.info("Final Evaluation")
        logger.info("=" * 70)
        _, final_acc, final_metrics = evaluate(
            model, val_loader, criterion,
            compute_metrics=True,
            class_names=CLASS_NAMES
        )
        log_metrics(final_metrics, run_dir, epoch=None)

    # Save final history
    with open(run_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    # Finalize CSV metrics logging
    if metrics_logger is not None:
        metrics_logger.finalize(best_metrics={
            'best_val_acc': best_val_acc,
            'final_ece': history['val_ece'][-1] if history['val_ece'] else None,
        })
        logger.info(f"CSV metrics saved to: {metrics_logger.csv_file}")

    logger.info("\n" + "=" * 70)
    logger.info("TRAINING COMPLETE!")
    logger.info("=" * 70)
    logger.info(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    logger.info(f"Model saved to: {config['models_dir'] / config['output_model']}")
    logger.info(f"Training history saved to: {run_dir / 'history.json'}")

    return best_val_acc, best_metrics


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Unified Fine-Tuning for AutoScanAI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Train ResNet18 (default)
    python train_unified_ft.py

    # Train ResNet50 with ImageNet pretrained weights
    python train_unified_ft.py --backbone resnet50 --pretrained

    # Train ResNet50 from scratch with custom epochs
    python train_unified_ft.py --backbone resnet50 --epochs 20

    # Train with custom learning rate
    python train_unified_ft.py --backbone resnet50 --pretrained --lr 5e-5
        """
    )

    parser.add_argument(
        "--backbone",
        type=str,
        choices=list(SUPPORTED_BACKBONES),
        default="resnet18",
        help="Model backbone: resnet18 or resnet50 (default: resnet18)"
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Use ImageNet pretrained weights (recommended for ResNet50)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs (default: 5 for scratch, 10 for pretrained)"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (default: 3e-5 for scratch, 1e-4 for pretrained)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size (default: 32 for resnet18, 16 for resnet50)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)"
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Get config for selected backbone
    config = get_config(backbone=args.backbone, pretrained=args.pretrained)

    # Override with command line args
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.lr is not None:
        config["lr"] = args.lr
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    config["seed"] = args.seed

    # Set seed
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])

    # Log configuration
    logger.info(f"Configuration:")
    logger.info(f"  Backbone: {config['backbone']}")
    logger.info(f"  Pretrained: {config['pretrained']}")
    logger.info(f"  Epochs: {config['epochs']}")
    logger.info(f"  Learning Rate: {config['lr']}")
    logger.info(f"  Batch Size: {config['batch_size']}")
    logger.info(f"  Seed: {config['seed']}")

    # Run training
    main(config)

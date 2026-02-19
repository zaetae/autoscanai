#!/usr/bin/env python3
"""
Mixed-Domain Training with Domain-Adversarial Learning
=======================================================

Implements domain-invariant feature learning for robust brain tumor classification
across different image domains (training JPGs vs clinical DICOMs).

Key Components:
1. Mixed-domain batch sampler (50% training-like, 50% DICOM-augmented)
2. Strong intensity augmentation + simulated scanner curves
3. Domain-adversarial head with Gradient Reversal Layer (GRL)
4. Domain-invariant feature extraction

Architecture:
    Input -> Backbone (ResNet) -> Features -> [Task Head -> Classification]
                                           -> [GRL -> Domain Head -> Domain Classification]

The GRL reverses gradients during backprop, forcing the backbone to learn
features that are useful for classification but uninformative about domain.

Usage:
    python src/mixed_domain_training.py --epochs 50 --batch-size 32
    python src/mixed_domain_training.py --compare-baseline  # Run and compare

Author: AutoScanAI Team
"""

import argparse
import json
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torchvision import transforms, models
from PIL import Image
import cv2
from tqdm import tqdm

# Setup paths
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


# =============================================================================
# Constants
# =============================================================================

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
NUM_CLASSES = 4

# Domain labels
DOMAIN_TRAINING = 0  # Training-like JPG images
DOMAIN_DICOM = 1     # DICOM-augmented images

# Default augmentation parameters
SCANNER_CURVE_PARAMS = {
    "gamma_range": (0.7, 1.5),
    "bias_field_strength": 0.15,
    "intensity_shift_range": (-0.1, 0.1),
    "contrast_range": (0.7, 1.3),
}


# =============================================================================
# Gradient Reversal Layer
# =============================================================================

class GradientReversalFunction(torch.autograd.Function):
    """
    Gradient Reversal Layer for domain-adversarial training.

    During forward pass: identity function
    During backward pass: negates and scales gradients

    Reference: Ganin et al., "Domain-Adversarial Training of Neural Networks"
    """

    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


class GradientReversalLayer(nn.Module):
    """
    Gradient Reversal Layer module.

    Args:
        lambda_: Scaling factor for gradient reversal (default 1.0)
    """

    def __init__(self, lambda_: float = 1.0):
        super().__init__()
        self.lambda_ = lambda_

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.lambda_)

    def set_lambda(self, lambda_: float):
        """Update lambda during training (for scheduling)."""
        self.lambda_ = lambda_


# =============================================================================
# Domain-Adversarial Model
# =============================================================================

class DomainAdversarialModel(nn.Module):
    """
    Domain-adversarial model for mixed-domain training.

    Architecture:
        backbone (ResNet) -> feature_extractor
        feature_extractor -> task_head -> class predictions
        feature_extractor -> GRL -> domain_head -> domain predictions

    The domain head tries to classify domain while GRL reverses gradients,
    forcing the backbone to learn domain-invariant features.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        backbone: str = "resnet18",
        pretrained: bool = True,
        grl_lambda: float = 1.0,
        domain_head_hidden: int = 256,
        dropout: float = 0.5,
        in_channels: int = 1,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.grl_lambda = grl_lambda

        # Backbone
        if backbone == "resnet18":
            self.backbone = models.resnet18(
                weights=models.ResNet18_Weights.DEFAULT if pretrained else None
            )
            feature_dim = 512
        elif backbone == "resnet50":
            self.backbone = models.resnet50(
                weights=models.ResNet50_Weights.DEFAULT if pretrained else None
            )
            feature_dim = 2048
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # Modify first conv for grayscale input
        if in_channels == 1:
            self.backbone.conv1 = nn.Conv2d(
                1, 64, kernel_size=7, stride=2, padding=3, bias=False
            )

        # Remove original FC layer
        self.backbone.fc = nn.Identity()
        self.feature_dim = feature_dim

        # Task head (classification)
        self.task_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, num_classes),
        )

        # Gradient Reversal Layer
        self.grl = GradientReversalLayer(grl_lambda)

        # Domain head (domain classification)
        self.domain_head = nn.Sequential(
            nn.Linear(feature_dim, domain_head_hidden),
            nn.BatchNorm1d(domain_head_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(domain_head_hidden, domain_head_hidden // 2),
            nn.BatchNorm1d(domain_head_hidden // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(domain_head_hidden // 2, 2),  # Binary: training vs DICOM
        )

        # Learnable temperature for calibration
        self.temperature = nn.Parameter(torch.ones(1))

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features from backbone."""
        return self.backbone(x)

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
        return_domain: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input tensor [B, C, H, W]
            return_features: Whether to return intermediate features
            return_domain: Whether to compute domain predictions

        Returns:
            Dict with 'class_logits', 'domain_logits', optionally 'features'
        """
        features = self.extract_features(x)

        # Task prediction (with temperature scaling)
        class_logits = self.task_head(features) / self.temperature

        result = {'class_logits': class_logits}

        # Domain prediction (through GRL)
        if return_domain:
            reversed_features = self.grl(features)
            domain_logits = self.domain_head(reversed_features)
            result['domain_logits'] = domain_logits

        if return_features:
            result['features'] = features

        return result

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get class predictions only (for inference)."""
        with torch.no_grad():
            output = self.forward(x, return_domain=False)
            return F.softmax(output['class_logits'], dim=1)

    def set_grl_lambda(self, lambda_: float):
        """Update GRL lambda (for scheduling during training)."""
        self.grl.set_lambda(lambda_)
        self.grl_lambda = lambda_


# =============================================================================
# Scanner Simulation & Augmentation
# =============================================================================

class ScannerCurveSimulator:
    """
    Simulates different MRI scanner intensity characteristics.

    Applies:
    - Gamma correction (different scanner transfer functions)
    - Bias field simulation (B1 inhomogeneity)
    - Intensity shifting and scaling
    - Scanner-specific noise patterns
    """

    def __init__(
        self,
        gamma_range: Tuple[float, float] = (0.7, 1.5),
        bias_field_strength: float = 0.15,
        intensity_shift_range: Tuple[float, float] = (-0.1, 0.1),
        contrast_range: Tuple[float, float] = (0.7, 1.3),
        noise_std_range: Tuple[float, float] = (0.0, 0.05),
    ):
        self.gamma_range = gamma_range
        self.bias_field_strength = bias_field_strength
        self.intensity_shift_range = intensity_shift_range
        self.contrast_range = contrast_range
        self.noise_std_range = noise_std_range

    def apply_gamma(self, img: np.ndarray) -> np.ndarray:
        """Apply random gamma correction."""
        gamma = np.random.uniform(*self.gamma_range)
        img_norm = img.astype(np.float32) / 255.0
        img_gamma = np.power(img_norm + 1e-8, gamma)
        return (np.clip(img_gamma, 0, 1) * 255).astype(np.uint8)

    def apply_bias_field(self, img: np.ndarray) -> np.ndarray:
        """Apply simulated B1 inhomogeneity (bias field)."""
        h, w = img.shape[:2]

        # Create smooth bias field using low-frequency sinusoids
        x = np.linspace(-1, 1, w)
        y = np.linspace(-1, 1, h)
        xx, yy = np.meshgrid(x, y)

        # Random frequency and phase
        freq_x = np.random.uniform(0.5, 2.0)
        freq_y = np.random.uniform(0.5, 2.0)
        phase_x = np.random.uniform(0, 2 * np.pi)
        phase_y = np.random.uniform(0, 2 * np.pi)

        bias = (np.sin(freq_x * np.pi * xx + phase_x) *
                np.sin(freq_y * np.pi * yy + phase_y))
        bias = bias * self.bias_field_strength + 1.0

        img_biased = img.astype(np.float32) * bias
        return np.clip(img_biased, 0, 255).astype(np.uint8)

    def apply_intensity_transform(self, img: np.ndarray) -> np.ndarray:
        """Apply intensity shift and contrast scaling."""
        shift = np.random.uniform(*self.intensity_shift_range)
        contrast = np.random.uniform(*self.contrast_range)

        img_float = img.astype(np.float32) / 255.0
        mean = img_float.mean()

        # Apply contrast around mean, then shift
        img_transformed = (img_float - mean) * contrast + mean + shift
        return (np.clip(img_transformed, 0, 1) * 255).astype(np.uint8)

    def apply_scanner_noise(self, img: np.ndarray) -> np.ndarray:
        """Apply scanner-specific noise (Rician-like for MRI)."""
        noise_std = np.random.uniform(*self.noise_std_range)
        if noise_std < 0.001:
            return img

        img_float = img.astype(np.float32) / 255.0

        # Rician noise approximation (signal-dependent)
        noise_real = np.random.randn(*img.shape) * noise_std
        noise_imag = np.random.randn(*img.shape) * noise_std

        noisy = np.sqrt((img_float + noise_real) ** 2 + noise_imag ** 2)
        return (np.clip(noisy, 0, 1) * 255).astype(np.uint8)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        """Apply full scanner simulation pipeline."""
        # Apply transforms in random order for more variation
        transforms = [
            self.apply_gamma,
            self.apply_bias_field,
            self.apply_intensity_transform,
            self.apply_scanner_noise,
        ]

        # Random subset and order
        n_transforms = np.random.randint(2, len(transforms) + 1)
        selected = np.random.choice(len(transforms), n_transforms, replace=False)

        for idx in selected:
            img = transforms[idx](img)

        return img


class StrongIntensityAugmentation:
    """
    Strong intensity augmentation for domain generalization.

    Combines multiple intensity transforms to simulate domain shift.
    """

    def __init__(self, p: float = 0.8):
        self.p = p
        self.scanner_sim = ScannerCurveSimulator()

    def histogram_matching_random(self, img: np.ndarray) -> np.ndarray:
        """Match histogram to a randomly generated target distribution."""
        # Generate random target histogram (uniform with perturbations)
        target_cdf = np.cumsum(np.random.dirichlet(np.ones(256)))
        target_cdf = (target_cdf / target_cdf[-1] * 255).astype(np.uint8)

        # Compute source CDF
        hist, _ = np.histogram(img.flatten(), bins=256, range=(0, 256))
        cdf = np.cumsum(hist).astype(np.float32)
        cdf = (cdf / cdf[-1] * 255).astype(np.uint8)

        # Map through inverse CDFs
        lut = np.interp(cdf, target_cdf, np.arange(256)).astype(np.uint8)
        return cv2.LUT(img, lut)

    def window_level_augment(self, img: np.ndarray) -> np.ndarray:
        """Apply random windowing (simulates different display settings)."""
        # Random window center and width
        p_low = np.random.uniform(0, 15)
        p_high = np.random.uniform(85, 100)

        low = np.percentile(img, p_low)
        high = np.percentile(img, p_high)

        img_clipped = np.clip(img, low, high)
        img_scaled = ((img_clipped - low) / (high - low + 1e-8) * 255).astype(np.uint8)
        return img_scaled

    def local_contrast_augment(self, img: np.ndarray) -> np.ndarray:
        """Apply local contrast enhancement with random parameters."""
        clip_limit = np.random.uniform(1.0, 4.0)
        tile_size = np.random.choice([4, 8, 16])

        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
        return clahe.apply(img)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        """Apply random strong augmentation."""
        if np.random.random() > self.p:
            return img

        # Choose augmentation strategy
        strategy = np.random.choice([
            'scanner',
            'histogram',
            'window',
            'local_contrast',
            'combined',
        ], p=[0.3, 0.15, 0.2, 0.15, 0.2])

        if strategy == 'scanner':
            return self.scanner_sim(img)
        elif strategy == 'histogram':
            return self.histogram_matching_random(img)
        elif strategy == 'window':
            return self.window_level_augment(img)
        elif strategy == 'local_contrast':
            return self.local_contrast_augment(img)
        else:  # combined
            img = self.scanner_sim(img)
            if np.random.random() < 0.5:
                img = self.window_level_augment(img)
            return img


# =============================================================================
# Dataset Classes
# =============================================================================

class MixedDomainDataset(Dataset):
    """
    Dataset that provides both training-like and DICOM-augmented samples.

    Each sample includes:
    - image: Preprocessed tensor
    - label: Class label
    - domain: Domain label (0=training, 1=DICOM-augmented)
    """

    def __init__(
        self,
        root_dir: Path,
        transform: Optional[Callable] = None,
        dicom_augment_prob: float = 0.5,
        strong_augment: bool = True,
    ):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.dicom_augment_prob = dicom_augment_prob
        self.strong_augment = strong_augment

        # Initialize augmenters
        self.scanner_sim = ScannerCurveSimulator()
        self.strong_aug = StrongIntensityAugmentation(p=0.9)

        # Collect all samples
        self.samples = []
        for class_idx, class_name in enumerate(CLASS_NAMES):
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                continue

            for img_path in class_dir.glob("*.[jJpP][pPnN][gG]"):
                self.samples.append({
                    'path': img_path,
                    'label': class_idx,
                    'class_name': class_name,
                })

        logger.info(f"MixedDomainDataset: {len(self.samples)} samples from {root_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]

        # Load image
        img = cv2.imread(str(sample['path']), cv2.IMREAD_GRAYSCALE)
        if img is None:
            # Fallback: create dummy image
            img = np.zeros((224, 224), dtype=np.uint8)

        img = cv2.resize(img, (224, 224))

        # Determine domain and apply augmentation
        is_dicom_domain = np.random.random() < self.dicom_augment_prob

        if is_dicom_domain and self.strong_augment:
            # Apply DICOM-like augmentation
            img = self.strong_aug(img)
            domain = DOMAIN_DICOM
        else:
            # Standard training-like preprocessing
            img = cv2.equalizeHist(img)
            domain = DOMAIN_TRAINING

        # Convert to tensor
        if self.transform:
            img_pil = Image.fromarray(img)
            img_tensor = self.transform(img_pil)
        else:
            img_tensor = torch.from_numpy(img).float().unsqueeze(0) / 255.0
            img_tensor = (img_tensor - 0.5) / 0.5

        return {
            'image': img_tensor,
            'label': sample['label'],
            'domain': domain,
            'path': str(sample['path']),
        }


class BalancedDomainSampler(Sampler):
    """
    Sampler that ensures each batch has ~50% training-like and ~50% DICOM-augmented.

    Note: Since domain is determined at load time probabilistically,
    this sampler just ensures proper shuffling. The MixedDomainDataset
    handles the 50/50 split via dicom_augment_prob=0.5.
    """

    def __init__(
        self,
        dataset: MixedDomainDataset,
        batch_size: int,
        drop_last: bool = True,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last

    def __iter__(self):
        indices = list(range(len(self.dataset)))
        np.random.shuffle(indices)

        if self.drop_last:
            n_batches = len(indices) // self.batch_size
            indices = indices[:n_batches * self.batch_size]

        return iter(indices)

    def __len__(self):
        if self.drop_last:
            return (len(self.dataset) // self.batch_size) * self.batch_size
        return len(self.dataset)


# =============================================================================
# Training Logic
# =============================================================================

@dataclass
class TrainingConfig:
    """Training configuration."""
    # Data
    train_dir: Path = ROOT / "data" / "Training"
    val_dir: Path = ROOT / "data" / "Testing"

    # Model
    backbone: str = "resnet18"
    pretrained: bool = True
    dropout: float = 0.5

    # Domain adversarial
    grl_lambda_start: float = 0.0
    grl_lambda_end: float = 1.0
    grl_warmup_epochs: int = 5
    domain_loss_weight: float = 0.1

    # Training
    epochs: int = 50
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4

    # Augmentation
    dicom_augment_prob: float = 0.5
    strong_augment: bool = True

    # Output
    output_dir: Path = ROOT / "models"
    experiment_name: str = "mixed_domain"

    # Misc
    num_workers: int = 4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42


@dataclass
class TrainingMetrics:
    """Metrics tracked during training."""
    epoch: int = 0
    train_loss: float = 0.0
    train_task_loss: float = 0.0
    train_domain_loss: float = 0.0
    train_acc: float = 0.0
    train_domain_acc: float = 0.0
    val_loss: float = 0.0
    val_acc: float = 0.0
    val_per_class_acc: Dict[str, float] = field(default_factory=dict)
    grl_lambda: float = 0.0
    learning_rate: float = 0.0


def compute_grl_lambda(epoch: int, config: TrainingConfig) -> float:
    """
    Compute GRL lambda with warmup schedule.

    Lambda starts at 0 and gradually increases to allow the task head
    to learn before the domain adversarial training kicks in.
    """
    if epoch < config.grl_warmup_epochs:
        # Linear warmup
        progress = epoch / config.grl_warmup_epochs
        return config.grl_lambda_start + progress * (config.grl_lambda_end - config.grl_lambda_start) * 0.5
    else:
        # Sigmoid schedule after warmup
        progress = (epoch - config.grl_warmup_epochs) / (config.epochs - config.grl_warmup_epochs)
        # Sigmoid: 2 / (1 + exp(-10*p)) - 1, scaled
        sigmoid = 2.0 / (1.0 + math.exp(-10 * progress)) - 1.0
        return config.grl_lambda_start + sigmoid * (config.grl_lambda_end - config.grl_lambda_start)


def train_epoch(
    model: DomainAdversarialModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
    epoch: int,
) -> TrainingMetrics:
    """Train for one epoch."""
    model.train()
    device = torch.device(config.device)

    # Update GRL lambda
    grl_lambda = compute_grl_lambda(epoch, config)
    model.set_grl_lambda(grl_lambda)

    total_loss = 0.0
    total_task_loss = 0.0
    total_domain_loss = 0.0
    correct = 0
    domain_correct = 0
    total = 0

    task_criterion = nn.CrossEntropyLoss()
    domain_criterion = nn.CrossEntropyLoss()

    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}")
    for batch in pbar:
        images = batch['image'].to(device)
        labels = batch['label'].to(device)
        domains = batch['domain'].to(device)

        optimizer.zero_grad()

        # Forward pass
        outputs = model(images, return_domain=True)

        # Task loss
        task_loss = task_criterion(outputs['class_logits'], labels)

        # Domain loss
        domain_loss = domain_criterion(outputs['domain_logits'], domains)

        # Combined loss
        loss = task_loss + config.domain_loss_weight * domain_loss

        # Backward pass
        loss.backward()
        optimizer.step()

        # Metrics
        total_loss += loss.item()
        total_task_loss += task_loss.item()
        total_domain_loss += domain_loss.item()

        preds = outputs['class_logits'].argmax(dim=1)
        correct += (preds == labels).sum().item()

        domain_preds = outputs['domain_logits'].argmax(dim=1)
        domain_correct += (domain_preds == domains).sum().item()

        total += labels.size(0)

        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'acc': f"{correct/total:.3f}",
            'dom_acc': f"{domain_correct/total:.3f}",
            'λ': f"{grl_lambda:.2f}",
        })

    n_batches = len(dataloader)
    return TrainingMetrics(
        epoch=epoch,
        train_loss=total_loss / n_batches,
        train_task_loss=total_task_loss / n_batches,
        train_domain_loss=total_domain_loss / n_batches,
        train_acc=correct / total,
        train_domain_acc=domain_correct / total,
        grl_lambda=grl_lambda,
        learning_rate=optimizer.param_groups[0]['lr'],
    )


@torch.no_grad()
def validate(
    model: DomainAdversarialModel,
    dataloader: DataLoader,
    config: TrainingConfig,
) -> TrainingMetrics:
    """Validate model."""
    model.eval()
    device = torch.device(config.device)

    total_loss = 0.0
    correct = 0
    total = 0

    per_class_correct = {i: 0 for i in range(NUM_CLASSES)}
    per_class_total = {i: 0 for i in range(NUM_CLASSES)}

    criterion = nn.CrossEntropyLoss()

    for batch in dataloader:
        images = batch['image'].to(device)
        labels = batch['label'].to(device)

        outputs = model(images, return_domain=False)
        loss = criterion(outputs['class_logits'], labels)

        total_loss += loss.item()
        preds = outputs['class_logits'].argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        for pred, label in zip(preds.cpu().numpy(), labels.cpu().numpy()):
            per_class_total[label] += 1
            if pred == label:
                per_class_correct[label] += 1

    per_class_acc = {}
    for i in range(NUM_CLASSES):
        if per_class_total[i] > 0:
            per_class_acc[CLASS_NAMES[i]] = per_class_correct[i] / per_class_total[i]
        else:
            per_class_acc[CLASS_NAMES[i]] = 0.0

    return TrainingMetrics(
        val_loss=total_loss / len(dataloader),
        val_acc=correct / total,
        val_per_class_acc=per_class_acc,
    )


def train(config: TrainingConfig) -> Dict[str, Any]:
    """
    Main training loop.

    Returns:
        Dict with training results and paths to saved artifacts
    """
    # Set seed
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    device = torch.device(config.device)
    logger.info(f"Training on device: {device}")

    # Setup output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_dir = config.output_dir / f"{config.experiment_name}_{timestamp}"
    experiment_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    config_path = experiment_dir / "config.json"
    with open(config_path, 'w') as f:
        json.dump(asdict(config), f, indent=2, default=str)

    # Data transforms
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    # Datasets
    train_dataset = MixedDomainDataset(
        root_dir=config.train_dir,
        transform=train_transform,
        dicom_augment_prob=config.dicom_augment_prob,
        strong_augment=config.strong_augment,
    )

    val_dataset = MixedDomainDataset(
        root_dir=config.val_dir,
        transform=val_transform,
        dicom_augment_prob=0.0,  # No augmentation for validation
        strong_augment=False,
    )

    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
    )

    # Model
    model = DomainAdversarialModel(
        num_classes=NUM_CLASSES,
        backbone=config.backbone,
        pretrained=config.pretrained,
        grl_lambda=config.grl_lambda_start,
        dropout=config.dropout,
        in_channels=1,
    ).to(device)

    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Optimizer and scheduler
    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,
        T_mult=2,
        eta_min=1e-6,
    )

    # Training loop
    history = []
    best_val_acc = 0.0
    best_epoch = 0

    for epoch in range(config.epochs):
        train_metrics = train_epoch(model, train_loader, optimizer, config, epoch)
        val_metrics = validate(model, val_loader, config)

        scheduler.step()

        # Merge metrics
        metrics = TrainingMetrics(
            epoch=epoch,
            train_loss=train_metrics.train_loss,
            train_task_loss=train_metrics.train_task_loss,
            train_domain_loss=train_metrics.train_domain_loss,
            train_acc=train_metrics.train_acc,
            train_domain_acc=train_metrics.train_domain_acc,
            val_loss=val_metrics.val_loss,
            val_acc=val_metrics.val_acc,
            val_per_class_acc=val_metrics.val_per_class_acc,
            grl_lambda=train_metrics.grl_lambda,
            learning_rate=train_metrics.learning_rate,
        )
        history.append(asdict(metrics))

        # Log
        logger.info(
            f"Epoch {epoch+1}/{config.epochs} | "
            f"Train Loss: {metrics.train_loss:.4f} | "
            f"Train Acc: {metrics.train_acc:.3f} | "
            f"Val Acc: {metrics.val_acc:.3f} | "
            f"Domain Acc: {metrics.train_domain_acc:.3f} | "
            f"λ: {metrics.grl_lambda:.2f}"
        )

        # Save best model
        if metrics.val_acc > best_val_acc:
            best_val_acc = metrics.val_acc
            best_epoch = epoch

            best_path = experiment_dir / "best_model.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': best_val_acc,
                'config': asdict(config),
            }, best_path)
            logger.info(f"  -> New best model saved (val_acc={best_val_acc:.4f})")

    # Save final model
    final_path = experiment_dir / "final_model.pth"
    torch.save({
        'epoch': config.epochs - 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_acc': val_metrics.val_acc,
        'config': asdict(config),
    }, final_path)

    # Save history
    history_path = experiment_dir / "history.json"
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)

    # Final summary
    results = {
        'experiment_dir': str(experiment_dir),
        'best_epoch': best_epoch,
        'best_val_acc': best_val_acc,
        'final_val_acc': val_metrics.val_acc,
        'best_model_path': str(best_path),
        'final_model_path': str(final_path),
        'history_path': str(history_path),
        'config_path': str(config_path),
    }

    results_path = experiment_dir / "results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    logger.info(f"\nTraining complete!")
    logger.info(f"  Best val accuracy: {best_val_acc:.4f} (epoch {best_epoch+1})")
    logger.info(f"  Results saved to: {experiment_dir}")

    return results


# =============================================================================
# Evaluation & Comparison
# =============================================================================

def evaluate_model(
    model_path: Path,
    test_dir: Path,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Evaluate a trained model on test set.

    Returns metrics compatible with compare_to_baseline.py
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")

    # Load model
    checkpoint = torch.load(model_path, map_location=device)
    config_dict = checkpoint.get('config', {})

    model = DomainAdversarialModel(
        num_classes=NUM_CLASSES,
        backbone=config_dict.get('backbone', 'resnet18'),
        in_channels=1,
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    # Dataset
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    test_dataset = MixedDomainDataset(
        root_dir=test_dir,
        transform=transform,
        dicom_augment_prob=0.0,
        strong_augment=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4,
    )

    # Evaluate
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            images = batch['image'].to(device)
            labels = batch['label']

            outputs = model(images, return_domain=False)
            probs = F.softmax(outputs['class_logits'], dim=1)
            preds = probs.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Compute metrics
    accuracy = (all_preds == all_labels).mean()

    per_class_acc = {}
    per_class_correct = {}
    per_class_total = {}

    for i, cn in enumerate(CLASS_NAMES):
        mask = all_labels == i
        if mask.sum() > 0:
            per_class_acc[cn] = float((all_preds[mask] == i).mean())
            per_class_correct[cn] = int((all_preds[mask] == i).sum())
            per_class_total[cn] = int(mask.sum())
        else:
            per_class_acc[cn] = 0.0
            per_class_correct[cn] = 0
            per_class_total[cn] = 0

    # ECE
    confidences = all_probs.max(axis=1)
    accuracies = (all_preds == all_labels).astype(float)

    n_bins = 15
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        if mask.sum() > 0:
            bin_acc = accuracies[mask].mean()
            bin_conf = confidences[mask].mean()
            ece += (mask.sum() / len(confidences)) * abs(bin_acc - bin_conf)

    # Confusion matrix
    confusion_matrix = {}
    for true_cn in CLASS_NAMES:
        confusion_matrix[true_cn] = {}
        for pred_cn in CLASS_NAMES:
            true_idx = CLASS_NAMES.index(true_cn)
            pred_idx = CLASS_NAMES.index(pred_cn)
            confusion_matrix[true_cn][pred_cn] = int(
                ((all_labels == true_idx) & (all_preds == pred_idx)).sum()
            )

    return {
        'accuracy': float(accuracy),
        'ece': float(ece),
        'per_class_accuracy': per_class_acc,
        'per_class_correct': per_class_correct,
        'per_class_total': per_class_total,
        'confusion_matrix': confusion_matrix,
        'total_samples': len(all_labels),
    }


def compare_to_baseline(
    model_path: Path,
    baseline_path: Optional[Path] = None,
    test_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Compare trained model to baseline using compare_to_baseline.py format.
    """
    if test_dir is None:
        test_dir = ROOT / "data" / "Testing"

    if baseline_path is None:
        baseline_path = ROOT / "baselines" / "v1" / "baseline.json"

    # Evaluate model
    logger.info(f"Evaluating model: {model_path}")
    current_metrics = evaluate_model(model_path, test_dir)

    # Load baseline
    if baseline_path.exists():
        with open(baseline_path) as f:
            baseline_metrics = json.load(f)
    else:
        logger.warning(f"Baseline not found: {baseline_path}")
        baseline_metrics = None

    # Compare
    comparison = {
        'current': current_metrics,
        'baseline': baseline_metrics,
        'differences': {},
    }

    if baseline_metrics:
        comparison['differences']['accuracy'] = (
            current_metrics['accuracy'] - baseline_metrics.get('accuracy', 0)
        )
        comparison['differences']['ece'] = (
            current_metrics['ece'] - baseline_metrics.get('ece', 0)
        )

        # Per-class differences
        comparison['differences']['per_class'] = {}
        for cn in CLASS_NAMES:
            curr = current_metrics['per_class_accuracy'].get(cn, 0)
            base = baseline_metrics.get('per_class_accuracy', {}).get(cn, 0)
            comparison['differences']['per_class'][cn] = curr - base

    # Print comparison
    print("\n" + "=" * 70)
    print("MIXED-DOMAIN MODEL vs BASELINE COMPARISON")
    print("=" * 70)

    print(f"\nCurrent Model: {model_path.name}")
    print(f"  Accuracy: {current_metrics['accuracy']:.4f}")
    print(f"  ECE:      {current_metrics['ece']:.4f}")

    if baseline_metrics:
        print(f"\nBaseline:")
        print(f"  Accuracy: {baseline_metrics.get('accuracy', 'N/A'):.4f}")
        print(f"  ECE:      {baseline_metrics.get('ece', 'N/A'):.4f}")

        print(f"\nDifferences (positive = improvement):")
        diff_acc = comparison['differences']['accuracy']
        diff_ece = comparison['differences']['ece']

        acc_symbol = "↑" if diff_acc > 0 else "↓" if diff_acc < 0 else "="
        ece_symbol = "↓" if diff_ece < 0 else "↑" if diff_ece > 0 else "="  # Lower ECE is better

        print(f"  Accuracy: {diff_acc:+.4f} {acc_symbol}")
        print(f"  ECE:      {diff_ece:+.4f} {ece_symbol}")

        print(f"\nPer-Class Accuracy:")
        for cn in CLASS_NAMES:
            curr = current_metrics['per_class_accuracy'].get(cn, 0)
            base = baseline_metrics.get('per_class_accuracy', {}).get(cn, 0)
            diff = curr - base
            symbol = "↑" if diff > 0 else "↓" if diff < 0 else "="
            print(f"  {cn:12s}: {curr:.4f} (baseline: {base:.4f}, diff: {diff:+.4f} {symbol})")

    print("=" * 70)

    return comparison


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Mixed-domain training with domain-adversarial learning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Training arguments
    parser.add_argument("--train-dir", type=Path, default=ROOT / "data" / "Training",
                       help="Training data directory")
    parser.add_argument("--val-dir", type=Path, default=ROOT / "data" / "Testing",
                       help="Validation data directory")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models",
                       help="Output directory for models")

    # Model arguments
    parser.add_argument("--backbone", type=str, default="resnet18",
                       choices=["resnet18", "resnet50"])
    parser.add_argument("--pretrained", action="store_true", default=True)
    parser.add_argument("--dropout", type=float, default=0.5)

    # Domain adversarial arguments
    parser.add_argument("--grl-lambda", type=float, default=1.0,
                       help="Final GRL lambda value")
    parser.add_argument("--grl-warmup", type=int, default=5,
                       help="GRL warmup epochs")
    parser.add_argument("--domain-weight", type=float, default=0.1,
                       help="Domain loss weight")

    # Training arguments
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)

    # Augmentation arguments
    parser.add_argument("--dicom-prob", type=float, default=0.5,
                       help="Probability of DICOM-like augmentation")
    parser.add_argument("--no-strong-aug", action="store_true",
                       help="Disable strong augmentation")

    # Evaluation arguments
    parser.add_argument("--evaluate", type=Path, default=None,
                       help="Evaluate a trained model instead of training")
    parser.add_argument("--compare-baseline", action="store_true",
                       help="Compare to baseline after training/evaluation")

    # Misc
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)

    args = parser.parse_args()

    if args.evaluate:
        # Evaluation mode
        if not args.evaluate.exists():
            print(f"Model not found: {args.evaluate}")
            return 1

        metrics = evaluate_model(args.evaluate, args.val_dir)

        print(f"\nEvaluation Results:")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  ECE:      {metrics['ece']:.4f}")
        print(f"  Per-class:")
        for cn in CLASS_NAMES:
            print(f"    {cn}: {metrics['per_class_accuracy'][cn]:.4f}")

        if args.compare_baseline:
            compare_to_baseline(args.evaluate, test_dir=args.val_dir)

        return 0

    # Training mode
    config = TrainingConfig(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        output_dir=args.output_dir,
        backbone=args.backbone,
        pretrained=args.pretrained,
        dropout=args.dropout,
        grl_lambda_end=args.grl_lambda,
        grl_warmup_epochs=args.grl_warmup,
        domain_loss_weight=args.domain_weight,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        dicom_augment_prob=args.dicom_prob,
        strong_augment=not args.no_strong_aug,
        seed=args.seed,
        num_workers=args.workers,
    )

    # Train
    results = train(config)

    # Compare to baseline if requested
    if args.compare_baseline:
        best_model_path = Path(results['best_model_path'])
        compare_to_baseline(best_model_path, test_dir=args.val_dir)

    return 0


if __name__ == "__main__":
    sys.exit(main())

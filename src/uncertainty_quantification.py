#!/usr/bin/env python3
"""
Production-Grade Uncertainty Quantification for AutoScanAI

Provides multiple uncertainty estimation methods:
1. Temperature-scaled ensemble (existing)
2. MC Dropout at inference (new)
3. Test-Time Augmentation (TTA) (new)

Outputs:
- Predictive mean probabilities
- Predictive entropy (total uncertainty)
- Mutual information (epistemic/model uncertainty)
- Confidence score
- Reliability badge (High/Medium/Low)
- Inconclusive flag with guidance

Author: AutoScanAI Team
"""

import os
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image


# =============================================================================
# CONFIGURATION (can be overridden by env vars or config file)
# =============================================================================

@dataclass
class UncertaintyConfig:
    """Configuration for uncertainty estimation."""

    # Thresholds for reliability badges
    HIGH_CONFIDENCE_THRESHOLD: float = 0.85
    MEDIUM_CONFIDENCE_THRESHOLD: float = 0.60

    # Thresholds for inconclusive detection
    CONFIDENCE_INCONCLUSIVE_THRESHOLD: float = 0.50
    ENTROPY_INCONCLUSIVE_THRESHOLD: float = 1.0  # ~0.72 bits for uniform over 4 classes

    # MC Dropout settings
    MC_DROPOUT_PASSES: int = 10
    MC_DROPOUT_RATE: float = 0.3  # Must match training dropout rate

    # TTA settings
    TTA_AUGMENTATIONS: int = 5
    TTA_ROTATION_RANGE: float = 15.0  # degrees
    TTA_SCALE_RANGE: Tuple[float, float] = (0.9, 1.1)
    TTA_TRANSLATE_RANGE: float = 0.1  # fraction of image size

    @classmethod
    def from_env(cls) -> 'UncertaintyConfig':
        """Load config from environment variables."""
        config = cls()

        # Override from env vars if present
        if os.environ.get('UNCERTAINTY_HIGH_CONF_THRESHOLD'):
            config.HIGH_CONFIDENCE_THRESHOLD = float(os.environ['UNCERTAINTY_HIGH_CONF_THRESHOLD'])
        if os.environ.get('UNCERTAINTY_MEDIUM_CONF_THRESHOLD'):
            config.MEDIUM_CONFIDENCE_THRESHOLD = float(os.environ['UNCERTAINTY_MEDIUM_CONF_THRESHOLD'])
        if os.environ.get('UNCERTAINTY_INCONCLUSIVE_CONF'):
            config.CONFIDENCE_INCONCLUSIVE_THRESHOLD = float(os.environ['UNCERTAINTY_INCONCLUSIVE_CONF'])
        if os.environ.get('UNCERTAINTY_INCONCLUSIVE_ENTROPY'):
            config.ENTROPY_INCONCLUSIVE_THRESHOLD = float(os.environ['UNCERTAINTY_INCONCLUSIVE_ENTROPY'])
        if os.environ.get('MC_DROPOUT_PASSES'):
            config.MC_DROPOUT_PASSES = int(os.environ['MC_DROPOUT_PASSES'])
        if os.environ.get('TTA_AUGMENTATIONS'):
            config.TTA_AUGMENTATIONS = int(os.environ['TTA_AUGMENTATIONS'])

        return config


# Global config instance
_config = None

def get_config() -> UncertaintyConfig:
    """Get or create config instance."""
    global _config
    if _config is None:
        _config = UncertaintyConfig.from_env()
    return _config


# =============================================================================
# UNCERTAINTY METRICS
# =============================================================================

def predictive_entropy(probs: np.ndarray) -> float:
    """
    Compute predictive entropy (total uncertainty).

    H[y|x] = -sum_c p(y=c|x) * log(p(y=c|x))

    Args:
        probs: Probability distribution [C] or [N, C]

    Returns:
        Entropy in nats. Higher = more uncertain.
    """
    probs = np.asarray(probs)
    if probs.ndim == 1:
        probs = probs.reshape(1, -1)

    # Average if multiple samples
    mean_probs = probs.mean(axis=0)

    eps = 1e-12
    mean_probs = np.clip(mean_probs, eps, 1.0)
    entropy = -np.sum(mean_probs * np.log(mean_probs))

    return float(entropy)


def expected_entropy(probs_samples: np.ndarray) -> float:
    """
    Compute expected entropy over samples (aleatoric uncertainty proxy).

    E[H[y|x,w]] = -1/N * sum_n sum_c p_n(y=c) * log(p_n(y=c))

    Args:
        probs_samples: [N, C] probability samples from N forward passes

    Returns:
        Expected entropy in nats.
    """
    probs_samples = np.asarray(probs_samples)
    if probs_samples.ndim == 1:
        return predictive_entropy(probs_samples)

    eps = 1e-12
    probs_samples = np.clip(probs_samples, eps, 1.0)

    # Entropy of each sample
    sample_entropies = -np.sum(probs_samples * np.log(probs_samples), axis=1)

    return float(sample_entropies.mean())


def mutual_information(probs_samples: np.ndarray) -> float:
    """
    Compute mutual information (epistemic/model uncertainty).

    I[y; w|x] = H[y|x] - E[H[y|x,w]]

    This measures how much the model's predictions vary across samples.
    High MI = model is uncertain about the right prediction.

    Args:
        probs_samples: [N, C] probability samples from N forward passes

    Returns:
        Mutual information in nats. Higher = more model uncertainty.
    """
    total_entropy = predictive_entropy(probs_samples)
    expected_ent = expected_entropy(probs_samples)

    mi = total_entropy - expected_ent
    return float(max(0.0, mi))  # Clamp to non-negative


def compute_uncertainty_metrics(probs_samples: np.ndarray) -> Dict[str, float]:
    """
    Compute all uncertainty metrics from probability samples.

    Args:
        probs_samples: [N, C] probability samples or [C] single prediction

    Returns:
        Dictionary with:
        - mean_probs: [C] averaged probabilities
        - confidence: max probability
        - predictive_entropy: total uncertainty
        - expected_entropy: aleatoric uncertainty proxy
        - mutual_information: epistemic uncertainty
        - prediction_variance: variance in predicted class probabilities
    """
    probs_samples = np.asarray(probs_samples)
    if probs_samples.ndim == 1:
        probs_samples = probs_samples.reshape(1, -1)

    mean_probs = probs_samples.mean(axis=0)
    confidence = float(mean_probs.max())
    pred_class = int(mean_probs.argmax())

    # Variance of predicted class probability across samples
    pred_variance = float(probs_samples[:, pred_class].var())

    return {
        'mean_probs': mean_probs,
        'confidence': confidence,
        'predicted_class': pred_class,
        'predictive_entropy': predictive_entropy(probs_samples),
        'expected_entropy': expected_entropy(probs_samples),
        'mutual_information': mutual_information(probs_samples),
        'prediction_variance': pred_variance,
        'num_samples': probs_samples.shape[0]
    }


# =============================================================================
# MC DROPOUT
# =============================================================================

def enable_dropout(model: nn.Module) -> None:
    """Enable dropout layers for MC Dropout inference."""
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()


def disable_dropout(model: nn.Module) -> None:
    """Disable dropout layers (return to eval mode)."""
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.eval()


@torch.no_grad()
def mc_dropout_inference(
    model: nn.Module,
    x: torch.Tensor,
    temperature: float = 1.0,
    n_passes: int = 10,
    return_logits: bool = False
) -> np.ndarray:
    """
    Perform MC Dropout inference with N stochastic forward passes.

    Args:
        model: Neural network with dropout layers
        x: Input tensor [B, C, H, W]
        temperature: Temperature scaling factor
        n_passes: Number of forward passes
        return_logits: If True, return logits instead of probabilities

    Returns:
        probs_samples: [N, B, num_classes] probability samples
    """
    # Store original training state
    was_training = model.training

    # Enable dropout for stochastic inference
    model.eval()
    enable_dropout(model)

    samples = []
    for _ in range(n_passes):
        logits = model(x)
        if return_logits:
            samples.append(logits.cpu().numpy())
        else:
            probs = F.softmax(logits / temperature, dim=1)
            samples.append(probs.cpu().numpy())

    # Restore model state
    disable_dropout(model)
    if was_training:
        model.train()

    # Stack: [N, B, C]
    return np.stack(samples, axis=0)


# =============================================================================
# TEST-TIME AUGMENTATION (TTA)
# =============================================================================

def get_tta_transforms(config: UncertaintyConfig) -> List[T.Compose]:
    """
    Get list of TTA transforms.

    Returns deterministic set of augmentations for reproducibility.
    """
    transforms = []

    # Original (no augmentation)
    base_transform = T.Compose([
        T.Grayscale(1),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229]),
    ])
    transforms.append(base_transform)

    # Horizontal flip
    transforms.append(T.Compose([
        T.Grayscale(1),
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(p=1.0),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229]),
    ]))

    # Small rotations
    for angle in [-10, 10]:
        transforms.append(T.Compose([
            T.Grayscale(1),
            T.Resize((224, 224)),
            T.RandomRotation(degrees=(angle, angle)),
            T.ToTensor(),
            T.Normalize(mean=[0.485], std=[0.229]),
        ]))

    # Scale variations
    for scale in [0.95, 1.05]:
        size = int(224 * scale)
        transforms.append(T.Compose([
            T.Grayscale(1),
            T.Resize((size, size)),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485], std=[0.229]),
        ]))

    return transforms[:config.TTA_AUGMENTATIONS]


@torch.no_grad()
def tta_inference(
    model: nn.Module,
    img: Image.Image,
    device: torch.device,
    temperature: float = 1.0,
    config: Optional[UncertaintyConfig] = None
) -> np.ndarray:
    """
    Perform Test-Time Augmentation inference.

    Args:
        model: Neural network
        img: PIL Image (will be converted to grayscale)
        device: torch device
        temperature: Temperature scaling factor
        config: Uncertainty config

    Returns:
        probs_samples: [N, num_classes] probability samples
    """
    if config is None:
        config = get_config()

    model.eval()
    transforms = get_tta_transforms(config)

    samples = []
    for transform in transforms:
        x = transform(img).unsqueeze(0).to(device)
        logits = model(x)
        probs = F.softmax(logits / temperature, dim=1)
        samples.append(probs[0].cpu().numpy())

    return np.stack(samples, axis=0)


# =============================================================================
# RELIABILITY BADGES AND INCONCLUSIVE LOGIC
# =============================================================================

def get_reliability_badge(
    confidence: float,
    entropy: float,
    config: Optional[UncertaintyConfig] = None
) -> Dict[str, Any]:
    """
    Determine reliability badge based on confidence and entropy.

    Args:
        confidence: Max probability
        entropy: Predictive entropy
        config: Uncertainty config

    Returns:
        Dictionary with:
        - badge: "high", "medium", or "low"
        - color: CSS color for display
        - label: Human-readable label
        - guidance: Guidance text if needed
    """
    if config is None:
        config = get_config()

    # Check for inconclusive
    is_inconclusive = (
        confidence < config.CONFIDENCE_INCONCLUSIVE_THRESHOLD or
        entropy > config.ENTROPY_INCONCLUSIVE_THRESHOLD
    )

    if is_inconclusive:
        return {
            'badge': 'inconclusive',
            'color': '#ff6b6b',  # Red
            'label': 'Needs Review',
            'is_inconclusive': True,
            'guidance': (
                "This prediction has high uncertainty. "
                "The model is not confident in its classification. "
                "Please have a specialist review the image manually."
            )
        }

    if confidence >= config.HIGH_CONFIDENCE_THRESHOLD:
        return {
            'badge': 'high',
            'color': '#51cf66',  # Green
            'label': 'High Reliability',
            'is_inconclusive': False,
            'guidance': None
        }

    if confidence >= config.MEDIUM_CONFIDENCE_THRESHOLD:
        return {
            'badge': 'medium',
            'color': '#fcc419',  # Yellow
            'label': 'Medium Reliability',
            'is_inconclusive': False,
            'guidance': (
                "Moderate confidence. Consider additional review "
                "if clinical presentation is atypical."
            )
        }

    return {
        'badge': 'low',
        'color': '#ff922b',  # Orange
        'label': 'Low Reliability',
        'is_inconclusive': False,
        'guidance': (
            "Low confidence prediction. "
            "Recommend specialist review before clinical decisions."
        )
    }


# =============================================================================
# MAIN UNCERTAINTY ESTIMATION FUNCTION
# =============================================================================

@dataclass
class UncertaintyResult:
    """Complete uncertainty estimation result."""

    # Prediction
    predicted_class: int
    class_name: str
    mean_probs: np.ndarray

    # Uncertainty metrics
    confidence: float
    predictive_entropy: float
    expected_entropy: float
    mutual_information: float
    prediction_variance: float

    # Reliability
    reliability_badge: str
    reliability_color: str
    reliability_label: str
    is_inconclusive: bool
    guidance: Optional[str]

    # Method info
    method: str
    num_samples: int

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'predicted_class': self.predicted_class,
            'class_name': self.class_name,
            'probabilities': {
                f'class_{i}': float(p) for i, p in enumerate(self.mean_probs)
            },
            'confidence': self.confidence,
            'predictive_entropy': self.predictive_entropy,
            'expected_entropy': self.expected_entropy,
            'mutual_information': self.mutual_information,
            'prediction_variance': self.prediction_variance,
            'reliability': {
                'badge': self.reliability_badge,
                'color': self.reliability_color,
                'label': self.reliability_label,
                'is_inconclusive': self.is_inconclusive,
                'guidance': self.guidance
            },
            'method': self.method,
            'num_samples': self.num_samples
        }


def estimate_uncertainty(
    model: nn.Module,
    img: Image.Image,
    device: torch.device,
    temperature: float = 1.0,
    class_names: List[str] = None,
    method: str = 'mc_dropout',
    config: Optional[UncertaintyConfig] = None
) -> UncertaintyResult:
    """
    Estimate uncertainty for a single image.

    Args:
        model: Neural network with dropout layers
        img: PIL Image
        device: torch device
        temperature: Temperature scaling factor
        class_names: List of class names
        method: 'mc_dropout', 'tta', or 'ensemble' (single pass)
        config: Uncertainty config

    Returns:
        UncertaintyResult with all metrics
    """
    if config is None:
        config = get_config()

    if class_names is None:
        class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']

    # Get probability samples based on method
    if method == 'mc_dropout':
        # Preprocess
        preprocess = T.Compose([
            T.Grayscale(1),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485], std=[0.229]),
        ])
        x = preprocess(img).unsqueeze(0).to(device)

        probs_samples = mc_dropout_inference(
            model, x, temperature,
            n_passes=config.MC_DROPOUT_PASSES
        )
        probs_samples = probs_samples[:, 0, :]  # Remove batch dim: [N, C]

    elif method == 'tta':
        probs_samples = tta_inference(model, img, device, temperature, config)

    else:  # single pass
        preprocess = T.Compose([
            T.Grayscale(1),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485], std=[0.229]),
        ])
        x = preprocess(img).unsqueeze(0).to(device)

        model.eval()
        with torch.no_grad():
            logits = model(x)
            probs = F.softmax(logits / temperature, dim=1)

        probs_samples = probs[0].cpu().numpy().reshape(1, -1)

    # Compute metrics
    metrics = compute_uncertainty_metrics(probs_samples)

    # Get reliability badge
    reliability = get_reliability_badge(
        metrics['confidence'],
        metrics['predictive_entropy'],
        config
    )

    return UncertaintyResult(
        predicted_class=metrics['predicted_class'],
        class_name=class_names[metrics['predicted_class']],
        mean_probs=metrics['mean_probs'],
        confidence=metrics['confidence'],
        predictive_entropy=metrics['predictive_entropy'],
        expected_entropy=metrics['expected_entropy'],
        mutual_information=metrics['mutual_information'],
        prediction_variance=metrics['prediction_variance'],
        reliability_badge=reliability['badge'],
        reliability_color=reliability['color'],
        reliability_label=reliability['label'],
        is_inconclusive=reliability['is_inconclusive'],
        guidance=reliability['guidance'],
        method=method,
        num_samples=metrics['num_samples']
    )


# =============================================================================
# ENSEMBLE UNCERTAINTY (for multiple models)
# =============================================================================

def ensemble_uncertainty(
    models: List[Tuple[nn.Module, float]],
    img: Image.Image,
    device: torch.device,
    weights: Optional[List[float]] = None,
    class_names: List[str] = None,
    use_mc_dropout: bool = True,
    config: Optional[UncertaintyConfig] = None
) -> UncertaintyResult:
    """
    Estimate uncertainty from ensemble of models with optional MC Dropout.

    Args:
        models: List of (model, temperature) tuples
        img: PIL Image
        device: torch device
        weights: Model weights (normalized internally)
        class_names: List of class names
        use_mc_dropout: Whether to use MC Dropout on each model
        config: Uncertainty config

    Returns:
        UncertaintyResult with all metrics
    """
    if config is None:
        config = get_config()

    if class_names is None:
        class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']

    if weights is None:
        weights = [1.0] * len(models)

    # Normalize weights
    weights = np.array(weights) / np.sum(weights)

    # Preprocess once
    preprocess = T.Compose([
        T.Grayscale(1),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229]),
    ])
    x = preprocess(img).unsqueeze(0).to(device)

    all_probs = []

    for (model, temp), weight in zip(models, weights):
        if use_mc_dropout:
            # MC Dropout samples for this model
            samples = mc_dropout_inference(
                model, x, temp,
                n_passes=config.MC_DROPOUT_PASSES
            )
            samples = samples[:, 0, :]  # [N, C]
            # Weight the samples
            all_probs.append(samples * weight)
        else:
            # Single forward pass
            model.eval()
            with torch.no_grad():
                logits = model(x)
                probs = F.softmax(logits / temp, dim=1)
            all_probs.append(probs[0].cpu().numpy().reshape(1, -1) * weight)

    # Combine all samples
    if use_mc_dropout:
        # Stack all model samples
        combined = np.concatenate(all_probs, axis=0)
    else:
        # Sum weighted probabilities
        combined = np.sum(all_probs, axis=0)

    # Compute metrics
    metrics = compute_uncertainty_metrics(combined)

    # Get reliability badge
    reliability = get_reliability_badge(
        metrics['confidence'],
        metrics['predictive_entropy'],
        config
    )

    method = 'ensemble_mc_dropout' if use_mc_dropout else 'ensemble'

    return UncertaintyResult(
        predicted_class=metrics['predicted_class'],
        class_name=class_names[metrics['predicted_class']],
        mean_probs=metrics['mean_probs'],
        confidence=metrics['confidence'],
        predictive_entropy=metrics['predictive_entropy'],
        expected_entropy=metrics['expected_entropy'],
        mutual_information=metrics['mutual_information'],
        prediction_variance=metrics['prediction_variance'],
        reliability_badge=reliability['badge'],
        reliability_color=reliability['color'],
        reliability_label=reliability['label'],
        is_inconclusive=reliability['is_inconclusive'],
        guidance=reliability['guidance'],
        method=method,
        num_samples=metrics['num_samples']
    )


# =============================================================================
# CLI TEST
# =============================================================================

if __name__ == "__main__":
    import sys

    print("Uncertainty Quantification Module")
    print("=" * 50)
    print(f"Config: {get_config()}")

    # Test reliability badges
    print("\nReliability badge tests:")
    test_cases = [
        (0.95, 0.1),   # High confidence, low entropy
        (0.70, 0.5),   # Medium confidence
        (0.55, 0.8),   # Low confidence
        (0.40, 1.2),   # Inconclusive
    ]

    for conf, ent in test_cases:
        badge = get_reliability_badge(conf, ent)
        print(f"  conf={conf:.2f}, entropy={ent:.2f} -> {badge['label']}")

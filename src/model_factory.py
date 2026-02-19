#!/usr/bin/env python3
"""
Centralized Model Factory for AutoScanAI

Single source of truth for:
- BACKBONE configuration (resnet18/resnet50)
- Model creation via get_model()
- Checkpoint path resolution

All model creation in the codebase should use this module.

Usage:
    from src.model_factory import get_model, BACKBONE, get_checkpoint_path

    model = get_model(num_classes=4)  # Uses default BACKBONE
    model = get_model(backbone='resnet50', num_classes=4)  # Override

Environment Variables:
    AUTOSCANAI_BACKBONE: Override default backbone (resnet18/resnet50)

Author: AutoScanAI
"""

import os
import json
import hashlib
import logging
import random
from pathlib import Path
from typing import Optional, Tuple, Literal, List, Dict, Any

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

logger = logging.getLogger(__name__)


# =============================================================================
# REPRODUCIBILITY CONTROLS
# =============================================================================

def set_seed(seed: Optional[int] = None) -> int:
    """
    Set random seeds for reproducibility.

    Args:
        seed: Random seed. If None, uses AUTOSCANAI_SEED env var or default 42.

    Returns:
        The seed that was set.
    """
    if seed is None:
        seed = int(os.environ.get('AUTOSCANAI_SEED', '42'))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Enable deterministic mode if requested
    if os.environ.get('AUTOSCANAI_DETERMINISTIC', '').lower() in ('1', 'true', 'yes'):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        logger.info(f"Deterministic mode enabled (seed={seed})")
    else:
        logger.debug(f"Random seed set to {seed}")

    return seed


# =============================================================================
# MANIFEST LOADING
# =============================================================================

_manifest_cache: Optional[Dict[str, Any]] = None


def load_manifest(force_reload: bool = False) -> Dict[str, Any]:
    """
    Load the model manifest from models/manifest.json.

    Args:
        force_reload: Force reload even if cached.

    Returns:
        Manifest dictionary.

    Raises:
        FileNotFoundError: If manifest.json doesn't exist.
        json.JSONDecodeError: If manifest is invalid JSON.
    """
    global _manifest_cache

    if _manifest_cache is not None and not force_reload:
        return _manifest_cache

    manifest_path = Path(__file__).parent.parent / "models" / "manifest.json"

    if not manifest_path.exists():
        logger.warning(f"Manifest not found at {manifest_path}, using legacy registry")
        return {}

    with open(manifest_path, 'r') as f:
        _manifest_cache = json.load(f)

    logger.debug(f"Loaded manifest v{_manifest_cache.get('version', 'unknown')}")
    return _manifest_cache


def get_production_model_info(model_key: Optional[str] = None) -> Dict[str, Any]:
    """
    Get production model info from manifest.

    Args:
        model_key: Model key (e.g., 'classifier_resnet18'). If None, uses default.

    Returns:
        Model info dictionary with filename, backbone, etc.
    """
    manifest = load_manifest()

    if not manifest:
        # Fallback to legacy behavior
        return {}

    if model_key is None:
        model_key = manifest.get('defaults', {}).get('classifier', 'classifier_resnet18')

    production = manifest.get('production', {})
    if model_key not in production:
        raise KeyError(f"Model '{model_key}' not found in manifest.production")

    return production[model_key]


def get_production_checkpoint_path(model_key: Optional[str] = None) -> Path:
    """
    Get the path to a production model checkpoint.

    Args:
        model_key: Model key from manifest (e.g., 'classifier_resnet18').
                   If None, uses the default classifier.

    Returns:
        Path to checkpoint file.
    """
    manifest = load_manifest()
    models_dir = Path(__file__).parent.parent / "models"

    if not manifest:
        # Fallback to legacy checkpoint registry
        logger.warning("Using legacy checkpoint registry (no manifest)")
        return get_checkpoint_path(purpose='tumor_4class', backbone='resnet18')

    if model_key is None:
        model_key = manifest.get('defaults', {}).get('classifier', 'classifier_resnet18')

    model_info = manifest.get('production', {}).get(model_key)
    if model_info is None:
        raise KeyError(f"Model '{model_key}' not found in manifest")

    return models_dir / model_info['filename']


def verify_checkpoint_integrity(checkpoint_path: Path, expected_sha256: Optional[str] = None) -> bool:
    """
    Verify checkpoint file integrity using SHA256.

    Args:
        checkpoint_path: Path to checkpoint file.
        expected_sha256: Expected SHA256 hash. If None, looks up in manifest.

    Returns:
        True if hash matches, False otherwise.
    """
    if not checkpoint_path.exists():
        logger.error(f"Checkpoint not found: {checkpoint_path}")
        return False

    # Look up expected hash from manifest if not provided
    if expected_sha256 is None:
        manifest = load_manifest()
        filename = checkpoint_path.name

        # Search production models for matching filename
        for model_info in manifest.get('production', {}).values():
            if model_info.get('filename') == filename:
                expected_sha256 = model_info.get('sha256')
                break

    if expected_sha256 is None:
        logger.debug(f"No SHA256 in manifest for {checkpoint_path.name}, skipping verification")
        return True  # No hash to verify against

    # Compute actual hash
    sha256_hash = hashlib.sha256()
    with open(checkpoint_path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            sha256_hash.update(chunk)

    actual_hash = sha256_hash.hexdigest()

    if actual_hash != expected_sha256:
        logger.error(f"Checkpoint integrity check FAILED for {checkpoint_path.name}")
        logger.error(f"  Expected: {expected_sha256}")
        logger.error(f"  Actual:   {actual_hash}")
        return False

    logger.debug(f"Checkpoint integrity verified: {checkpoint_path.name}")
    return True

# =============================================================================
# BACKBONE CONFIGURATION
# =============================================================================

# Supported backbones
SUPPORTED_BACKBONES = ('resnet18', 'resnet50')

# Default backbones - can be overridden by environment variables
_DEFAULT_BACKBONE = 'resnet18'
_DEFAULT_PREDICT_BACKBONE = 'resnet18'
_DEFAULT_EXPLAIN_BACKBONE = 'resnet18'


def get_backbone() -> str:
    """
    Get the configured backbone from environment or default.

    Returns:
        str: 'resnet18' or 'resnet50'
    """
    backbone = os.environ.get('AUTOSCANAI_BACKBONE', _DEFAULT_BACKBONE).lower()
    if backbone not in SUPPORTED_BACKBONES:
        logger.warning(f"Invalid backbone '{backbone}', falling back to '{_DEFAULT_BACKBONE}'")
        backbone = _DEFAULT_BACKBONE
    return backbone


def get_predict_backbone() -> str:
    """
    Get the backbone for PREDICTION (classification).

    Environment variable: AUTOSCANAI_PREDICT_BACKBONE
    Falls back to AUTOSCANAI_BACKBONE if not set.

    Returns:
        str: 'resnet18' or 'resnet50'
    """
    backbone = os.environ.get(
        'AUTOSCANAI_PREDICT_BACKBONE',
        os.environ.get('AUTOSCANAI_BACKBONE', _DEFAULT_PREDICT_BACKBONE)
    ).lower()
    if backbone not in SUPPORTED_BACKBONES:
        logger.warning(f"Invalid PREDICT_BACKBONE '{backbone}', falling back to '{_DEFAULT_PREDICT_BACKBONE}'")
        backbone = _DEFAULT_PREDICT_BACKBONE
    return backbone


def get_explain_backbone() -> str:
    """
    Get the backbone for EXPLANATION (GradCAM).

    Environment variable: AUTOSCANAI_EXPLAIN_BACKBONE
    Falls back to AUTOSCANAI_BACKBONE if not set.

    Returns:
        str: 'resnet18' or 'resnet50'
    """
    backbone = os.environ.get(
        'AUTOSCANAI_EXPLAIN_BACKBONE',
        os.environ.get('AUTOSCANAI_BACKBONE', _DEFAULT_EXPLAIN_BACKBONE)
    ).lower()
    if backbone not in SUPPORTED_BACKBONES:
        logger.warning(f"Invalid EXPLAIN_BACKBONE '{backbone}', falling back to '{_DEFAULT_EXPLAIN_BACKBONE}'")
        backbone = _DEFAULT_EXPLAIN_BACKBONE
    return backbone


# Export as module-level constants (evaluated at import time)
BACKBONE = get_backbone()
PREDICT_BACKBONE = get_predict_backbone()
EXPLAIN_BACKBONE = get_explain_backbone()


# =============================================================================
# CAM TARGET LAYER CONFIGURATION
# =============================================================================

# Default target layers for GradCAM (per backbone)
# These are the last 3x3 conv layers which provide best spatial resolution
CAM_TARGET_LAYERS = {
    'resnet18': 'layer4.1.conv2',  # Last 3x3 conv, 512 channels
    'resnet50': 'layer4.2.conv2',  # Last 3x3 conv, 512 channels
    'resnet34': 'layer4.2.conv2',
    'resnet101': 'layer4.2.conv2',
}


def get_cam_target_layer_name(backbone: Optional[str] = None) -> str:
    """
    Get the CAM target layer name for a backbone.

    Priority:
    1. Environment variable AUTOSCANAI_CAM_TARGET_LAYER
    2. Default for the specified backbone
    3. 'layer4[-1]' as fallback

    Args:
        backbone: Backbone name (default: EXPLAIN_BACKBONE)

    Returns:
        Layer name string (e.g., 'layer4.1.conv2')
    """
    # Check environment variable first
    env_layer = os.environ.get('AUTOSCANAI_CAM_TARGET_LAYER')
    if env_layer:
        return env_layer

    # Use backbone default
    backbone = backbone or EXPLAIN_BACKBONE
    return CAM_TARGET_LAYERS.get(backbone.lower(), 'layer4[-1]')


# Module-level constant
CAM_TARGET_LAYER = get_cam_target_layer_name()


# =============================================================================
# CHECKPOINT PATHS
# =============================================================================

MODELS_DIR = Path(__file__).parent.parent / "models"

# Checkpoint mappings for each backbone and purpose
CHECKPOINT_REGISTRY = {
    'resnet18': {
        'tumor_4class': MODELS_DIR / "autoscanai_resnet18_maxwell_aug_ft_calibrated.pth",
        'tumor_4class_alt': MODELS_DIR / "autoscanai_resnet18_unified_ft.pth",
        'idh_2class': MODELS_DIR / "idh_tcga_resnet18.pth",
    },
    'resnet50': {
        'tumor_4class': MODELS_DIR / "autoscanai_resnet50_multidomain_aug_ft_calibrated.pth",
        'tumor_4class_alt': MODELS_DIR / "autoscanai_resnet50_maxwell_aug_ft_calibrated.pth",
    },
}


def get_checkpoint_path(
    purpose: str = 'tumor_4class',
    backbone: Optional[str] = None
) -> Path:
    """
    Get checkpoint path for a given purpose and backbone.

    Args:
        purpose: 'tumor_4class', 'tumor_4class_alt', 'idh_2class'
        backbone: Override backbone (default: use BACKBONE)

    Returns:
        Path to checkpoint file
    """
    backbone = backbone or BACKBONE
    registry = CHECKPOINT_REGISTRY.get(backbone, {})

    if purpose not in registry:
        raise ValueError(f"No checkpoint for backbone='{backbone}', purpose='{purpose}'")

    return registry[purpose]


# =============================================================================
# MODEL FACTORY
# =============================================================================

def get_model(
    num_classes: int = 4,
    backbone: Optional[str] = None,
    pretrained: bool = False,
    in_channels: int = 1,
    dropout: Optional[float] = None,
) -> nn.Module:
    """
    Create a model with the specified backbone.

    This is the single entry point for model creation across the codebase.

    Args:
        num_classes: Number of output classes (default: 4 for tumor classification)
        backbone: 'resnet18' or 'resnet50' (default: use BACKBONE config)
        pretrained: Load ImageNet pretrained weights (default: False)
        in_channels: Input channels (default: 1 for grayscale MRI)
        dropout: Optional dropout before FC layer (default: None)

    Returns:
        nn.Module: Configured model ready for training or loading weights

    Example:
        # Use default backbone from config
        model = get_model(num_classes=4)

        # Explicitly specify backbone
        model = get_model(backbone='resnet50', num_classes=4)

        # For IDH prediction (binary)
        model = get_model(num_classes=2, backbone='resnet18')
    """
    backbone = backbone or BACKBONE

    if backbone not in SUPPORTED_BACKBONES:
        raise ValueError(f"Unsupported backbone: {backbone}. Must be one of {SUPPORTED_BACKBONES}")

    logger.info(f"Creating model: backbone={backbone}, num_classes={num_classes}, "
                f"in_channels={in_channels}, pretrained={pretrained}, dropout={dropout}")

    # Create base model
    if backbone == 'resnet18':
        if pretrained:
            model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        else:
            model = models.resnet18(weights=None)
    elif backbone == 'resnet50':
        if pretrained:
            model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        else:
            model = models.resnet50(weights=None)

    # Modify input layer for grayscale (or other channel counts)
    if in_channels != 3:
        model.conv1 = nn.Conv2d(
            in_channels, 64,
            kernel_size=7, stride=2, padding=3, bias=False
        )

    # Modify output layer
    fc_in_features = model.fc.in_features
    if dropout is not None and dropout > 0:
        model.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fc_in_features, num_classes)
        )
    else:
        model.fc = nn.Linear(fc_in_features, num_classes)

    return model


def load_model(
    checkpoint_path: Path,
    num_classes: int = 4,
    backbone: Optional[str] = None,
    device: str = 'cpu',
    strict: bool = True,
    verify_integrity: bool = False,
) -> Tuple[nn.Module, Optional[float], str]:
    """
    Load a model from checkpoint.

    Automatically detects:
    - Grayscale vs RGB input (from conv1.weight shape)
    - Dropout in FC layer (from state_dict keys)
    - Temperature scaling (from checkpoint)
    - Backbone type (from state_dict structure)

    Args:
        checkpoint_path: Path to .pth checkpoint
        num_classes: Number of output classes
        backbone: Override backbone detection
        device: Device to load model on
        strict: Strict state_dict loading

    Returns:
        Tuple of (model, temperature, backbone) where temperature may be None
    """
    checkpoint_path = Path(checkpoint_path)
    logger.info(f"Loading checkpoint: {checkpoint_path}")

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Verify integrity if requested
    if verify_integrity:
        if not verify_checkpoint_integrity(checkpoint_path):
            raise ValueError(f"Checkpoint integrity verification failed: {checkpoint_path}")

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Extract state dict
    if isinstance(checkpoint, dict):
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        temperature = checkpoint.get('temperature', None)
    else:
        state_dict = checkpoint
        temperature = None

    # Auto-detect model configuration from state_dict
    conv1_weight = state_dict.get('conv1.weight')
    in_channels = conv1_weight.shape[1] if conv1_weight is not None else 1

    # Detect dropout in FC layer
    has_dropout = 'fc.1.weight' in state_dict
    dropout = 0.5 if has_dropout else None

    # Auto-detect backbone if not specified
    if backbone is None:
        # ResNet18 has BasicBlock (2 convs), ResNet50 has Bottleneck (3 convs with conv3)
        # Check for presence of conv3 in layer1 (only Bottleneck/ResNet50 has this)
        has_bottleneck = 'layer1.0.conv3.weight' in state_dict

        if has_bottleneck:
            backbone = 'resnet50'
        else:
            # Double-check with FC layer size
            fc_weight = state_dict.get('fc.1.weight')
            if fc_weight is None:
                fc_weight = state_dict.get('fc.weight')

            if fc_weight is not None:
                # ResNet18 fc has 512 input features, ResNet50 has 2048
                if fc_weight.shape[1] == 2048:
                    backbone = 'resnet50'
                elif fc_weight.shape[1] == 512:
                    backbone = 'resnet18'
                else:
                    backbone = BACKBONE
                    logger.warning(f"Could not detect backbone from fc.weight shape {fc_weight.shape}, using default: {backbone}")
            else:
                backbone = BACKBONE
                logger.warning(f"Could not detect backbone, using default: {backbone}")

    logger.info(f"Detected: backbone={backbone}, in_channels={in_channels}, dropout={dropout}")

    # Create model
    model = get_model(
        num_classes=num_classes,
        backbone=backbone,
        in_channels=in_channels,
        dropout=dropout,
    )

    # Load weights
    model.load_state_dict(state_dict, strict=strict)
    model = model.to(device)
    model.eval()

    logger.info(f"Model loaded successfully on {device}")

    return model, temperature, backbone


# =============================================================================
# STARTUP LOGGING
# =============================================================================

def log_startup_config():
    """Log the backbone configuration at startup."""
    logger.info("=" * 60)
    logger.info("AutoScanAI Model Configuration")
    logger.info("=" * 60)
    logger.info(f"  Default backbone:  {BACKBONE}")
    logger.info(f"  PREDICT backbone:  {PREDICT_BACKBONE} (for classification)")
    logger.info(f"  EXPLAIN backbone:  {EXPLAIN_BACKBONE} (for GradCAM)")
    logger.info(f"  CAM target layer:  {CAM_TARGET_LAYER}")
    logger.info(f"  Supported backbones: {SUPPORTED_BACKBONES}")
    logger.info(f"  Models directory: {MODELS_DIR}")
    logger.info("-" * 60)
    logger.info("  Environment variables:")
    logger.info(f"    AUTOSCANAI_BACKBONE={os.environ.get('AUTOSCANAI_BACKBONE', '(not set)')}")
    logger.info(f"    AUTOSCANAI_PREDICT_BACKBONE={os.environ.get('AUTOSCANAI_PREDICT_BACKBONE', '(not set)')}")
    logger.info(f"    AUTOSCANAI_EXPLAIN_BACKBONE={os.environ.get('AUTOSCANAI_EXPLAIN_BACKBONE', '(not set)')}")
    logger.info("=" * 60)


# Log configuration when module is imported (can be disabled by setting env var)
if os.environ.get('AUTOSCANAI_QUIET_STARTUP', '').lower() not in ('1', 'true', 'yes'):
    # Only log if logging is configured
    if logging.root.handlers or logger.handlers:
        log_startup_config()


# =============================================================================
# ENSEMBLE CLASSIFIER
# =============================================================================

# Default ensemble weights: [ResNet18, ResNet50]
# Can be overridden via environment variable AUTOSCANAI_ENSEMBLE_WEIGHTS="0.5,0.5"
ENSEMBLE_WEIGHTS_DEFAULT = [0.6, 0.4]


def get_ensemble_weights() -> List[float]:
    """Get ensemble weights from environment or default."""
    env_weights = os.environ.get('AUTOSCANAI_ENSEMBLE_WEIGHTS', '')
    if env_weights:
        try:
            weights = [float(w.strip()) for w in env_weights.split(',')]
            if len(weights) == 2 and sum(weights) > 0:
                # Normalize to sum to 1
                total = sum(weights)
                return [w / total for w in weights]
        except ValueError:
            pass
    return ENSEMBLE_WEIGHTS_DEFAULT.copy()


ENSEMBLE_WEIGHTS = get_ensemble_weights()


class EnsembleClassifier:
    """
    Ensemble classifier combining ResNet18 and ResNet50 models.

    Features:
    - Loads both models from checkpoints
    - Applies per-model temperature scaling
    - Weighted probability averaging
    - Returns prediction, confidence, full probs, and entropy

    Usage:
        ensemble = EnsembleClassifier([
            "models/autoscanai_resnet18_maxwell_aug_ft_calibrated.pth",
            "models/autoscanai_resnet50_multidomain_aug_ft_calibrated.pth",
        ])

        # Single prediction
        result = ensemble.predict(image_tensor)
        print(result['prediction'], result['confidence'])

        # With custom weights
        ensemble = EnsembleClassifier(checkpoints, weights=[0.7, 0.3])
    """

    def __init__(
        self,
        checkpoints: List[Path],
        weights: Optional[List[float]] = None,
        device: str = 'cpu',
        num_classes: int = 4,
    ):
        """
        Initialize ensemble classifier.

        Args:
            checkpoints: List of checkpoint paths [resnet18_ckpt, resnet50_ckpt]
            weights: Optional weights for each model (default: ENSEMBLE_WEIGHTS)
            device: Device to load models on
            num_classes: Number of output classes
        """
        self.device = device
        self.num_classes = num_classes
        self.models = []
        self.temperatures = []
        self.backbones = []

        # Set weights
        if weights is None:
            self.weights = ENSEMBLE_WEIGHTS.copy()
        else:
            # Normalize weights to sum to 1
            total = sum(weights)
            self.weights = [w / total for w in weights]

        # Validate inputs
        if len(checkpoints) != len(self.weights):
            raise ValueError(f"Number of checkpoints ({len(checkpoints)}) must match weights ({len(self.weights)})")

        logger.info("=" * 60)
        logger.info("Initializing EnsembleClassifier")
        logger.info("=" * 60)

        # Load each model
        for i, ckpt_path in enumerate(checkpoints):
            ckpt_path = Path(ckpt_path)

            if not ckpt_path.exists():
                logger.warning(f"Checkpoint not found: {ckpt_path}, skipping")
                continue

            model, temperature, detected_backbone = load_model(
                checkpoint_path=ckpt_path,
                num_classes=num_classes,
                device=device,
            )

            self.models.append(model)
            self.temperatures.append(temperature if temperature is not None else 1.0)
            self.backbones.append(detected_backbone)

            logger.info(f"  [{i+1}] {detected_backbone}: T={self.temperatures[-1]:.4f}, weight={self.weights[i]:.2f}")

        if not self.models:
            raise ValueError("No models loaded successfully!")

        # Adjust weights if some models failed to load
        if len(self.models) < len(self.weights):
            self.weights = self.weights[:len(self.models)]
            total = sum(self.weights)
            self.weights = [w / total for w in self.weights]
            logger.warning(f"Adjusted weights to: {self.weights}")

        logger.info(f"Ensemble ready: {len(self.models)} models")
        logger.info("=" * 60)

    def predict(
        self,
        x: torch.Tensor,
        return_individual: bool = False,
    ) -> dict:
        """
        Run ensemble prediction.

        Args:
            x: Input tensor of shape (B, C, H, W)
            return_individual: If True, include individual model outputs

        Returns:
            dict with:
                - prediction: Predicted class indices (B,)
                - confidence: Max probability (B,)
                - probs: Full probability distribution (B, num_classes)
                - entropy: Predictive entropy (B,)
                - individual_probs: List of per-model probs (if return_individual)
                - individual_logits: List of per-model logits (if return_individual)
        """
        x = x.to(self.device)

        all_probs = []
        all_logits = []

        # Run each model
        for model, temperature in zip(self.models, self.temperatures):
            model.eval()

            with torch.no_grad():
                logits = model(x)  # (B, num_classes)

                # Temperature scaling
                scaled_logits = logits / temperature

                # Softmax to get probabilities
                probs = torch.softmax(scaled_logits, dim=1)

                all_logits.append(logits)
                all_probs.append(probs)

        # Weighted average of probabilities
        weights_tensor = torch.tensor(self.weights, device=self.device, dtype=torch.float32)
        stacked_probs = torch.stack(all_probs, dim=0)  # (num_models, B, num_classes)

        # Weighted sum: (num_models,) @ (num_models, B, num_classes) -> (B, num_classes)
        ensemble_probs = torch.einsum('m,mbc->bc', weights_tensor, stacked_probs)

        # Get predictions
        confidence, prediction = torch.max(ensemble_probs, dim=1)

        # Compute entropy: -sum(p * log(p))
        # Add small epsilon to avoid log(0)
        eps = 1e-8
        entropy = -torch.sum(ensemble_probs * torch.log(ensemble_probs + eps), dim=1)

        result = {
            'prediction': prediction,
            'confidence': confidence,
            'probs': ensemble_probs,
            'entropy': entropy,
        }

        if return_individual:
            result['individual_probs'] = all_probs
            result['individual_logits'] = all_logits

        return result

    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
    ) -> dict:
        """
        Predict with uncertainty metrics.

        Returns additional metrics useful for understanding model agreement.

        Args:
            x: Input tensor

        Returns:
            dict with prediction results plus:
                - disagreement: Measure of model disagreement (0 = agree, 1 = max disagree)
                - model_predictions: List of individual model predictions
                - model_confidences: List of individual model confidences
        """
        result = self.predict(x, return_individual=True)

        # Get individual predictions
        model_predictions = []
        model_confidences = []

        for probs in result['individual_probs']:
            conf, pred = torch.max(probs, dim=1)
            model_predictions.append(pred)
            model_confidences.append(conf)

        # Compute disagreement: fraction of models that disagree with ensemble
        ensemble_pred = result['prediction']
        disagreements = []
        for mp in model_predictions:
            disagreements.append((mp != ensemble_pred).float())

        if len(disagreements) > 0:
            disagreement = torch.stack(disagreements, dim=0).mean(dim=0)
        else:
            disagreement = torch.zeros_like(ensemble_pred, dtype=torch.float32)

        result['disagreement'] = disagreement
        result['model_predictions'] = model_predictions
        result['model_confidences'] = model_confidences

        return result

    def __call__(self, x: torch.Tensor) -> dict:
        """Shortcut for predict()."""
        return self.predict(x)

    @property
    def info(self) -> dict:
        """Get ensemble configuration info."""
        return {
            'num_models': len(self.models),
            'backbones': self.backbones,
            'weights': self.weights,
            'temperatures': self.temperatures,
            'device': str(self.device),
            'num_classes': self.num_classes,
        }


def create_default_ensemble(device: str = 'cpu') -> EnsembleClassifier:
    """
    Create ensemble with default checkpoints.

    Uses the calibrated ResNet18 and ResNet50 models.

    Args:
        device: Device to load models on

    Returns:
        EnsembleClassifier instance
    """
    checkpoints = [
        get_checkpoint_path(purpose='tumor_4class', backbone='resnet18'),
        get_checkpoint_path(purpose='tumor_4class', backbone='resnet50'),
    ]

    # Filter to only existing checkpoints
    existing = [p for p in checkpoints if p.exists()]

    if not existing:
        raise FileNotFoundError("No ensemble checkpoints found!")

    return EnsembleClassifier(
        checkpoints=existing,
        device=device,
    )


# =============================================================================
# CONVENIENCE EXPORTS
# =============================================================================

__all__ = [
    # Reproducibility
    'set_seed',
    # Manifest
    'load_manifest',
    'get_production_model_info',
    'get_production_checkpoint_path',
    'verify_checkpoint_integrity',
    # Backbone configuration
    'BACKBONE',
    'PREDICT_BACKBONE',
    'EXPLAIN_BACKBONE',
    'SUPPORTED_BACKBONES',
    # CAM configuration
    'CAM_TARGET_LAYER',
    'CAM_TARGET_LAYERS',
    'get_cam_target_layer_name',
    'get_backbone',
    'get_predict_backbone',
    'get_explain_backbone',
    # Model creation and loading
    'get_model',
    'load_model',
    'get_checkpoint_path',
    'CHECKPOINT_REGISTRY',
    'MODELS_DIR',
    'log_startup_config',
    # Ensemble
    'EnsembleClassifier',
    'create_default_ensemble',
    'ENSEMBLE_WEIGHTS',
    'ENSEMBLE_WEIGHTS_DEFAULT',
]


if __name__ == "__main__":
    # Test the module
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')

    log_startup_config()

    print("\n--- Testing get_model() ---")

    # Test ResNet18
    model18 = get_model(backbone='resnet18', num_classes=4)
    print(f"ResNet18: {sum(p.numel() for p in model18.parameters()):,} parameters")

    # Test ResNet50
    model50 = get_model(backbone='resnet50', num_classes=4)
    print(f"ResNet50: {sum(p.numel() for p in model50.parameters()):,} parameters")

    # Test with dropout
    model_dropout = get_model(backbone='resnet18', num_classes=4, dropout=0.5)
    print(f"ResNet18 + Dropout: FC layer = {model_dropout.fc}")

    print("\n--- Testing checkpoint paths ---")
    for bb in SUPPORTED_BACKBONES:
        for purpose in ['tumor_4class']:
            try:
                path = get_checkpoint_path(purpose=purpose, backbone=bb)
                exists = "EXISTS" if path.exists() else "MISSING"
                print(f"  {bb}/{purpose}: {path.name} [{exists}]")
            except ValueError as e:
                print(f"  {bb}/{purpose}: {e}")

    print("\n--- Testing EnsembleClassifier ---")
    try:
        ensemble = create_default_ensemble(device='cpu')
        print(f"Ensemble info: {ensemble.info}")

        # Test with dummy input
        dummy_input = torch.randn(2, 1, 224, 224)
        result = ensemble.predict(dummy_input)
        print(f"Prediction shape: {result['prediction'].shape}")
        print(f"Confidence: {result['confidence']}")
        print(f"Probs shape: {result['probs'].shape}")
        print(f"Entropy: {result['entropy']}")

        # Test with uncertainty
        result_unc = ensemble.predict_with_uncertainty(dummy_input)
        print(f"Disagreement: {result_unc['disagreement']}")
        print("EnsembleClassifier test PASSED")
    except Exception as e:
        print(f"EnsembleClassifier test FAILED: {e}")

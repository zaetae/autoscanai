"""
Centralized Stage 1 ResNet-50 model loader with validation.
Ensures models are loaded correctly and preprocessing matches training.
"""

import hashlib
import subprocess
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, Optional

import torch
import torch.nn as nn
import torchvision.transforms as T

from model_factory import get_model, BACKBONE, SUPPORTED_BACKBONES

logger = logging.getLogger(__name__)

# Stage 1 always uses resnet50 for consistency
STAGE1_BACKBONE = 'resnet50'


def compute_sha256(filepath: Path) -> str:
    """Compute SHA256 hash of a file."""
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def build_resnet50_gray4() -> nn.Module:
    """
    Build ResNet-50 via centralized model factory.
    Stage 1 always uses ResNet-50 for ensemble consistency.
    """
    logger.info(f"Building Stage 1 model: backbone={STAGE1_BACKBONE}")
    return get_model(backbone=STAGE1_BACKBONE, num_classes=4, in_channels=1, dropout=0.3)


def load_resnet50_checkpoint(
    ckpt_path: Path,
    device: torch.device,
    label: str = "model",
    verbose: bool = True
) -> Tuple[nn.Module, float, str]:
    """
    Load a ResNet-50 checkpoint with validation.
    
    Args:
        ckpt_path: Path to checkpoint file
        device: Device to load model on
        label: Label for logging
        verbose: Print debug info
    
    Returns:
        (model, temperature, sha256)
    
    Raises:
        FileNotFoundError: If checkpoint doesn't exist
        ValueError: If checkpoint structure is invalid
        RuntimeError: If model architecture doesn't match
    """
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    
    # Compute hash for verification
    sha256 = compute_sha256(ckpt_path)
    
    # Load checkpoint
    ckpt = torch.load(ckpt_path, map_location="cpu")
    
    # Extract state_dict
    if "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    else:
        state = ckpt
    
    # Strip 'model.' prefix if present
    if any(k.startswith("model.") for k in state.keys()):
        stripped = {}
        for k, v in state.items():
            new_k = k[len("model."):] if k.startswith("model.") else k
            stripped[new_k] = v
        state = stripped
    
    # Validate conv1 (must be 1-channel input)
    if "conv1.weight" in state:
        conv1_shape = state["conv1.weight"].shape
        if conv1_shape[1] != 1:
            raise ValueError(
                f"{label}: conv1 has {conv1_shape[1]} input channels, expected 1. "
                f"This checkpoint is not compatible with grayscale input."
            )
    else:
        raise ValueError(f"{label}: Missing conv1.weight in checkpoint")
    
    # Validate fc layer (must be 4-class output)
    fc_weight_key = None
    if "fc.1.weight" in state:
        fc_weight_key = "fc.1.weight"
    elif "fc.weight" in state:
        fc_weight_key = "fc.weight"
    
    if fc_weight_key:
        fc_shape = state[fc_weight_key].shape
        if fc_shape[0] != 4:
            raise ValueError(
                f"{label}: fc layer has {fc_shape[0]} output classes, expected 4. "
                f"This checkpoint is not compatible with 4-class classification."
            )
    else:
        raise ValueError(f"{label}: Missing fc layer weights in checkpoint")
    
    # Build model
    model = build_resnet50_gray4()
    
    # Load state dict with strict=True and track missing/unexpected keys
    load_result = model.load_state_dict(state, strict=False)
    missing_keys = load_result.missing_keys
    unexpected_keys = load_result.unexpected_keys
    
    if missing_keys or unexpected_keys:
        error_msg = f"{label}: State dict mismatch detected!\n"
        if missing_keys:
            error_msg += f"  Missing keys: {missing_keys}\n"
        if unexpected_keys:
            error_msg += f"  Unexpected keys: {unexpected_keys}\n"
        raise RuntimeError(error_msg)
    
    model.to(device).eval()
    
    # Test with dummy input
    dummy_input = torch.randn(1, 1, 224, 224, device=device)
    with torch.inference_mode():
        output = model(dummy_input)
    
    if output.shape != (1, 4):
        raise RuntimeError(
            f"{label}: Model output shape is {output.shape}, expected [1, 4]. "
            f"Architecture mismatch detected."
        )
    
    # Get temperature (default to 1.0 if not present)
    has_temperature = "temperature" in ckpt
    temperature = float(ckpt.get("temperature", 1.0))
    
    if verbose:
        print(f"✅ Loaded {label}: T={temperature:.4f}, SHA256={sha256[:16]}...")
    
    return model, temperature, sha256, has_temperature, missing_keys, unexpected_keys


def load_stage1_models(
    models_dir: Path,
    device: torch.device = torch.device("cpu"),
    verbose: bool = True
) -> Dict[str, Dict[str, any]]:
    """
    Load all Stage 1 ResNet-50 models with validation.

    Args:
        models_dir: Directory containing model checkpoints
        device: Device to load models on
        verbose: Print debug info

    Returns:
        Dictionary with model info:
        {
            "Maxwell": {"model": nn.Module, "T": float, "sha256": str},
            "Multidomain": {"model": nn.Module, "T": float, "sha256": str},
            "Motion": {"model": nn.Module, "T": float, "sha256": str},
        }

    Raises:
        FileNotFoundError: If any checkpoint is missing
        ValueError/RuntimeError: If any checkpoint is invalid
    """
    # Use provided models_dir (should be relative to project root)
    # If models_dir doesn't exist, try to resolve it relative to this file
    models_dir = Path(models_dir)
    if not models_dir.exists():
        # Fallback: try relative to this file's location (src/)
        fallback_dir = Path(__file__).parent.parent / "models"
        if fallback_dir.exists():
            models_dir = fallback_dir
            print(f"[stage1_loader] Using fallback models_dir: {models_dir}")
        else:
            raise FileNotFoundError(f"Models directory not found: {models_dir} or {fallback_dir}")
    print(f"[stage1_loader] Using models_dir: {models_dir}")

    checkpoints = {
        "Maxwell": models_dir / "autoscanai_resnet50_maxwell_aug_ft_calibrated.pth",
        "Multidomain": models_dir / "autoscanai_resnet50_multidomain_aug_ft_calibrated.pth",
        "Motion": models_dir / "autoscanai_resnet50_maxwell_motion_ft.pth",
        "Kaggle": models_dir / "autoscanai_resnet50_kaggle_best.pth",
    }
    
    models = {}
    
    for name, ckpt_path in checkpoints.items():
        model, T, sha256, has_temp, missing, unexpected = load_resnet50_checkpoint(
            ckpt_path, device, label=name, verbose=verbose
        )
        models[name] = {
            "model": model,
            "T": T,
            "sha256": sha256,
            "path": str(ckpt_path),
            "has_temperature": has_temp,
            "missing_keys": missing,
            "unexpected_keys": unexpected,
            "strict_load": True if not (missing or unexpected) else False,
        }
    
    if verbose:
        print(f"\n✅ All {len(models)} Stage 1 models loaded successfully")
    
    return models


def get_stage1_preprocessing():
    """
    Get the preprocessing pipeline for Stage 1.
    MUST match training preprocessing exactly.
    
    Returns:
        torchvision.transforms.Compose
    """
    return T.Compose([
        T.Grayscale(1),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229]),
    ])


def get_class_names():
    """
    Get class names in the correct order.
    MUST match training dataset order.
    
    Returns:
        List of class names
    """
    return ["glioma", "meningioma", "notumor", "pituitary"]


def get_git_commit() -> str:
    """Get current git commit hash."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "unknown"


def get_runtime_debug_info(
    models: Dict[str, Dict[str, any]],
    app_file_path: Optional[Path] = None
) -> Dict[str, any]:
    """Generate comprehensive runtime debug information."""
    
    # Get git commit
    git_commit = get_git_commit()
    
    # Architecture validation
    arch_info = {}
    for name, info in models.items():
        model = info["model"]
        arch_info[name] = {
            "conv1_in_channels": model.conv1.in_channels,
            "fc_out_features": model.fc[1].out_features if hasattr(model.fc[1], 'out_features') else None,
            "strict_load": info.get("strict_load", True),
            "missing_keys": info.get("missing_keys", []),
            "unexpected_keys": info.get("unexpected_keys", []),
        }
    
    # Preprocessing info
    preprocess = get_stage1_preprocessing()
    preprocess_info = {
        "grayscale": "PIL convert('L') + transforms.Grayscale(1)",
        "resize": "(224, 224)",
        "interpolation": "bilinear",
        "normalize_mean": [0.485],
        "normalize_std": [0.229],
        "pipeline": str(preprocess),
    }
    
    # Class mapping
    class_names = get_class_names()
    class_mapping = {i: name for i, name in enumerate(class_names)}
    
    # Ensemble info
    ensemble_info = {
        "weights": [2.0, 2.0, 1.0],
        "normalized_weights": [0.4, 0.4, 0.2],
        "method": "weighted_average_of_calibrated_probs",
    }
    
    return {
        "timestamp": datetime.now().isoformat(),
        "app_file": str(app_file_path.absolute()) if app_file_path else "unknown",
        "git_commit": git_commit,
        "models": models,
        "architecture": arch_info,
        "preprocessing": preprocess_info,
        "class_names": class_names,
        "class_mapping": class_mapping,
        "ensemble": ensemble_info,
    }


def print_stage1_debug_report(
    models: Dict[str, Dict[str, any]],
    app_file_path: Optional[Path] = None
):
    """Print comprehensive debug report for Stage 1 models."""
    print("\n" + "="*80)
    print("=== STAGE 1 RUNTIME DEBUG REPORT ===")
    print("="*80)
    
    git_commit = get_git_commit()
    
    print("\n1. APP FILE IDENTITY:")
    if app_file_path:
        print(f"  Path: {app_file_path.absolute()}")
    print(f"  Git commit: {git_commit}")
    print(f"  Timestamp: {datetime.now().isoformat()}")
    
    print("\n2. CHECKPOINT IDENTITY:")
    for name, info in models.items():
        print(f"\n  {name}:")
        print(f"    Path: {info['path']}")
        print(f"    SHA256: {info['sha256']}")
        has_temp = info.get('has_temperature', True)
        print(f"    Has temperature in ckpt: {has_temp}")
        print(f"    Temperature value: {info['T']:.6f}")
    
    print("\n3. ARCHITECTURE IDENTITY:")
    for name, info in models.items():
        model = info["model"]
        print(f"\n  {name}:")
        print(f"    Model type: resnet50")
        print(f"    conv1.in_channels: {model.conv1.in_channels} (must be 1)")
        fc_out = model.fc[1].out_features if hasattr(model.fc[1], 'out_features') else 'unknown'
        print(f"    fc output dims: {fc_out} (must be 4)")
        print(f"    strict load: {info.get('strict_load', True)}")
        
        missing = info.get('missing_keys', [])
        unexpected = info.get('unexpected_keys', [])
        if missing:
            print(f"    ⚠️  MISSING KEYS: {missing}")
        if unexpected:
            print(f"    ⚠️  UNEXPECTED KEYS: {unexpected}")
        if not missing and not unexpected:
            print(f"    ✅ No missing/unexpected keys")
    
    print("\n4. PREPROCESSING IDENTITY:")
    print("  Grayscale: PIL convert('L') + transforms.Grayscale(1)")
    print("  Resize: (224, 224) with bilinear interpolation")
    print("  Normalize mean: [0.485]")
    print("  Normalize std: [0.229]")
    print("  Pipeline:")
    preprocess = get_stage1_preprocessing()
    for i, transform in enumerate(preprocess.transforms):
        print(f"    {i+1}. {transform}")
    
    print("\n5. LABEL MAPPING IDENTITY:")
    class_names = get_class_names()
    print(f"  CLASS_NAMES: {class_names}")
    print("  Mapping:")
    for i, name in enumerate(class_names):
        print(f"    {i}: {name}")
    
    print("\n6. ENSEMBLE IDENTITY:")
    print("  Weights: [2.0, 2.0, 1.0]")
    print("  Normalized: [0.4, 0.4, 0.2]")
    print("  Method: weighted average of temperature-calibrated probabilities")
    print("  Formula: ensemble_prob = sum(weight_i * softmax(logits_i / T_i))")
    
    print("\n" + "="*80)

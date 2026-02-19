#!/usr/bin/env python3
"""
Debug script for Stage 1 ResNet-50 classification.
Loads models, runs inference on a test image, and prints detailed debug report.
"""

import sys
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.models import resnet50

# Add src to path
ROOT = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(ROOT / "src"))

# ========= Settings =========
MODELS_DIR = ROOT / "models"
CKPT_MAXWELL_CAL = MODELS_DIR / "autoscanai_resnet50_maxwell_aug_ft_calibrated.pth"
CKPT_MULTIDOMAIN_CAL = MODELS_DIR / "autoscanai_resnet50_multidomain_aug_ft_calibrated.pth"
CKPT_MAXWELL_MOTION = MODELS_DIR / "autoscanai_resnet50_maxwell_motion_ft.pth"

IMG_SIZE = 224
DEVICE = torch.device("cpu")

# Class names (MUST match training order)
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


def compute_sha256(filepath):
    """Compute SHA256 hash of a file."""
    sha256_hash = hashlib.sha256()
    with open(filepath, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


def build_resnet50_gray4():
    """ResNet-50 modified for 1-channel input and 4-class output."""
    m = resnet50(weights=None)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return m


def load_checkpoint_debug(ckpt_path, label):
    """Load checkpoint and return detailed debug info."""
    print(f"\n{'='*80}")
    print(f"LOADING: {label}")
    print(f"Path: {ckpt_path}")
    print(f"{'='*80}")
    
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    
    # Compute SHA256
    sha256 = compute_sha256(ckpt_path)
    print(f"SHA256: {sha256}")
    
    # Load checkpoint
    ckpt = torch.load(ckpt_path, map_location="cpu")
    
    # Print top-level keys
    print(f"\nTop-level keys: {list(ckpt.keys())}")
    
    # Get state dict
    if "state_dict" in ckpt:
        state = ckpt["state_dict"]
        print(f"Using 'state_dict' key")
    elif "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
        print(f"Using 'model_state_dict' key")
    else:
        state = ckpt
        print(f"Using checkpoint directly as state_dict")
    
    # Print first 20 keys
    state_keys = list(state.keys())
    print(f"\nTotal state_dict keys: {len(state_keys)}")
    print(f"First 20 keys:")
    for i, k in enumerate(state_keys[:20]):
        print(f"  {i+1}. {k}: {state[k].shape if hasattr(state[k], 'shape') else type(state[k])}")
    
    # Check for 'model.' prefix
    has_model_prefix = any(k.startswith("model.") for k in state_keys)
    print(f"\nHas 'model.' prefix: {has_model_prefix}")
    
    if has_model_prefix:
        print("Stripping 'model.' prefix...")
        stripped = {}
        for k, v in state.items():
            new_k = k[len("model."):] if k.startswith("model.") else k
            stripped[new_k] = v
        state = stripped
        state_keys = list(state.keys())
    
    # Check conv1 and fc
    if "conv1.weight" in state:
        conv1_shape = state["conv1.weight"].shape
        print(f"\nconv1.weight shape: {conv1_shape}")
        if conv1_shape[1] != 1:
            print(f"  ⚠️  WARNING: Expected 1 input channel, got {conv1_shape[1]}")
    
    # Check fc layer
    fc_keys = [k for k in state_keys if k.startswith("fc.")]
    print(f"\nFC layer keys: {fc_keys}")
    
    if "fc.1.weight" in state:
        fc_shape = state["fc.1.weight"].shape
        print(f"fc.1.weight shape: {fc_shape}")
        if fc_shape[0] != 4:
            print(f"  ⚠️  WARNING: Expected 4 output classes, got {fc_shape[0]}")
    elif "fc.weight" in state:
        fc_shape = state["fc.weight"].shape
        print(f"fc.weight shape: {fc_shape}")
        if fc_shape[0] != 4:
            print(f"  ⚠️  WARNING: Expected 4 output classes, got {fc_shape[0]}")
    
    # Get temperature
    T_value = float(ckpt.get("temperature", 1.0))
    print(f"\nTemperature: {T_value}")
    
    # Load into model
    print(f"\nLoading state_dict into model...")
    model = build_resnet50_gray4()
    
    try:
        model.load_state_dict(state, strict=True)
        print("✅ Loaded successfully (strict=True)")
    except Exception as e:
        print(f"❌ Failed to load with strict=True: {e}")
        print("Trying strict=False...")
        model.load_state_dict(state, strict=False)
        print("⚠️  Loaded with strict=False (some keys may be missing/unexpected)")
    
    model.to(DEVICE).eval()
    
    # Test with dummy input
    print(f"\nTesting with dummy input [1, 1, 224, 224]...")
    dummy_input = torch.randn(1, 1, 224, 224, device=DEVICE)
    with torch.inference_mode():
        output = model(dummy_input)
    
    print(f"Output shape: {output.shape}")
    if output.shape != (1, 4):
        print(f"  ❌ ERROR: Expected shape [1, 4], got {output.shape}")
    else:
        print(f"  ✅ Correct output shape")
    
    return model, T_value, sha256


def print_model_debug_report(models_info, preprocess_info):
    """Print comprehensive debug report."""
    print("\n" + "="*80)
    print("MODEL DEBUG REPORT - Stage 1 ResNet-50")
    print("="*80)
    
    print("\n1. CHECKPOINT FILES:")
    for name, info in models_info.items():
        print(f"\n  {name}:")
        print(f"    Path: {info['path']}")
        print(f"    SHA256: {info['sha256']}")
        print(f"    Temperature: {info['temperature']}")
    
    print("\n2. MODEL ARCHITECTURE:")
    print(f"  Input: 1-channel grayscale (224x224)")
    print(f"  Backbone: ResNet-50")
    print(f"  Head: Dropout(0.3) + Linear(2048 -> 4)")
    print(f"  Output: 4 classes")
    
    print("\n3. CLASS NAMES ORDER:")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {i}: {name}")
    
    print("\n4. PREPROCESSING PIPELINE:")
    print(f"  Grayscale: {preprocess_info['grayscale']}")
    print(f"  Resize: {preprocess_info['resize']}")
    print(f"  Normalization mean: {preprocess_info['mean']}")
    print(f"  Normalization std: {preprocess_info['std']}")
    print(f"  ToTensor: Yes")
    
    print("\n5. ENSEMBLE CONFIGURATION:")
    print(f"  Models: 3 (Maxwell, Multidomain, Motion)")
    print(f"  Weights: [2.0, 2.0, 1.0] (normalized)")
    print(f"  Temperature scaling: Applied per-model")
    
    print("\n6. INFERENCE FLOW:")
    print(f"  1. Load image -> PIL grayscale")
    print(f"  2. Preprocess -> [1, 1, 224, 224] tensor")
    print(f"  3. Forward pass each model -> logits [1, 4]")
    print(f"  4. Apply temperature: softmax(logits / T)")
    print(f"  5. Weighted ensemble average")
    print(f"  6. Argmax for prediction")
    
    print("\n" + "="*80)


def main():
    print("="*80)
    print("Stage 1 ResNet-50 Debug Script")
    print("="*80)
    
    # Load all models
    models_info = {}
    models = {}
    
    checkpoints = [
        ("Maxwell-Calibrated", CKPT_MAXWELL_CAL),
        ("Multidomain-Calibrated", CKPT_MULTIDOMAIN_CAL),
        ("Maxwell-Motion", CKPT_MAXWELL_MOTION),
    ]
    
    for name, ckpt_path in checkpoints:
        model, T, sha256 = load_checkpoint_debug(ckpt_path, name)
        models[name] = {"model": model, "T": T}
        models_info[name] = {
            "path": str(ckpt_path),
            "sha256": sha256,
            "temperature": T,
        }
    
    # Preprocessing info
    preprocess = transforms.Compose([
        transforms.Grayscale(1),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229]),
    ])
    
    preprocess_info = {
        "grayscale": "1-channel",
        "resize": f"({IMG_SIZE}, {IMG_SIZE})",
        "mean": "[0.485]",
        "std": "[0.229]",
    }
    
    # Print debug report
    print_model_debug_report(models_info, preprocess_info)
    
    # Test on an image if provided
    test_image = ROOT / "uploads" / "BT-MRI_Test_GL_2.jpg"
    if not test_image.exists():
        # Try another image
        test_image = ROOT / "uploads" / "BT-MRI_Test_GL_8.jpg"
    
    if test_image.exists():
        print("\n" + "="*80)
        print(f"TESTING ON IMAGE: {test_image.name}")
        print("="*80)
        
        # Load and preprocess
        img = Image.open(test_image).convert("L")
        x = preprocess(img).unsqueeze(0).to(DEVICE)
        
        print(f"\nInput tensor shape: {x.shape}")
        print(f"Input tensor range: [{x.min():.3f}, {x.max():.3f}]")
        
        # Ensemble prediction
        weights = torch.tensor([2.0, 2.0, 1.0], dtype=torch.float32, device=DEVICE)
        weights = weights / weights.sum()
        
        print(f"\nEnsemble weights: {weights.tolist()}")
        
        with torch.inference_mode():
            logits_list = []
            for name, info in models.items():
                m = info["model"]
                T_val = info["T"]
                
                logits = m(x)
                probs_model = torch.softmax(logits / T_val, dim=1)
                logits_list.append(probs_model)
                
                print(f"\n{name}:")
                print(f"  Raw logits: {logits[0].tolist()}")
                print(f"  Temperature: {T_val}")
                print(f"  Calibrated probs: {probs_model[0].tolist()}")
            
            all_probs = torch.stack(logits_list, dim=0)
            w = weights.view(-1, 1, 1)
            ensemble_probs = (all_probs * w).sum(dim=0)[0]
        
        probs = ensemble_probs.cpu().numpy()
        pred_idx = int(probs.argmax())
        pred_name = CLASS_NAMES[pred_idx]
        conf = float(probs[pred_idx])
        
        print(f"\n{'='*80}")
        print("FINAL ENSEMBLE PREDICTION")
        print(f"{'='*80}")
        print(f"\nProbabilities:")
        for i, cname in enumerate(CLASS_NAMES):
            marker = " ← PREDICTED" if i == pred_idx else ""
            print(f"  {cname:12s}: {probs[i]:.4f}{marker}")
        
        print(f"\nPredicted class: {pred_name.upper()}")
        print(f"Confidence: {conf:.2%}")
        
        # Sanity checks
        print(f"\n{'='*80}")
        print("SANITY CHECKS")
        print(f"{'='*80}")
        
        prob_sum = probs.sum()
        print(f"Probability sum: {prob_sum:.6f} (should be ~1.0)")
        if abs(prob_sum - 1.0) > 0.01:
            print("  ⚠️  WARNING: Probabilities don't sum to 1.0")
        else:
            print("  ✅ OK")
        
        has_nan = np.isnan(probs).any()
        print(f"Contains NaN: {has_nan}")
        if has_nan:
            print("  ❌ ERROR: Output contains NaN values")
        else:
            print("  ✅ OK")
        
        # Check if prediction is uniform (random)
        entropy = -np.sum(probs * np.log(probs + 1e-10))
        max_entropy = -np.log(1.0 / len(CLASS_NAMES))
        print(f"Entropy: {entropy:.4f} (max: {max_entropy:.4f})")
        if entropy > 0.9 * max_entropy:
            print("  ⚠️  WARNING: Prediction is nearly uniform (random)")
        else:
            print("  ✅ OK")
        
    else:
        print(f"\n⚠️  No test image found at {test_image}")
        print("Skipping inference test.")
    
    print("\n" + "="*80)
    print("DEBUG SCRIPT COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()

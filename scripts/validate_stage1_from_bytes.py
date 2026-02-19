#!/usr/bin/env python3
"""
CLI validator for Stage 1 that reads image bytes and compares with Streamlit.
This proves whether Streamlit and CLI produce identical results on identical bytes.
"""

import argparse
import hashlib
import io
import os
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
from PIL import Image
import torch

# Add src to path
ROOT = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(ROOT / "src"))

from stage1_loader import (
    load_stage1_models,
    get_stage1_preprocessing,
    get_class_names,
    get_git_commit,
)
from motion_utils import detect_and_correct_motion


def compute_sha256_bytes(data: bytes) -> str:
    """Compute SHA256 of bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256_pil(img: Image.Image) -> str:
    """Compute SHA256 of PIL image by saving to bytes."""
    img_bytes = io.BytesIO()
    img.save(img_bytes, format='PNG')
    return hashlib.sha256(img_bytes.getvalue()).hexdigest()


def print_truth_panel(
    image_path: Path,
    uploaded_bytes: bytes,
    img_L_raw: Image.Image,
    img_for_model: Image.Image,
    is_motion: bool,
    motion_score: float,
    x: torch.Tensor,
    models: dict,
    per_model_results: list,
    ensemble_probs: np.ndarray,
    pred_name: str,
    pred_idx: int,
    conf: float,
    entropy: float,
    weights: np.ndarray,
):
    """Print comprehensive truth panel matching Streamlit."""
    
    print("\n" + "="*80)
    print("=== STAGE-1 TRUTH PANEL === (CLI)")
    print("="*80)
    
    # 1. Which code file is running
    print("\n1. WHICH CODE FILE IS RUNNING")
    print(f"  __file__: {Path(__file__).resolve()}")
    print(f"  Working directory: {os.getcwd()}")
    print(f"  Git commit: {get_git_commit()}")
    print(f"  sys.path (first 10):")
    for i, p in enumerate(sys.path[:10]):
        print(f"    {i}: {p}")
    
    # 2. Which loader is used
    print("\n2. WHICH STAGE-1 LOADER IS USED")
    import stage1_loader
    print(f"  stage1_loader.__file__: {stage1_loader.__file__}")
    print(f"  load_stage1_models.__module__: {load_stage1_models.__module__}")
    print(f"  get_stage1_preprocessing.__module__: {get_stage1_preprocessing.__module__}")
    
    # 3. Exact uploaded file identity
    print("\n3. EXACT UPLOADED FILE IDENTITY")
    uploaded_sha256 = compute_sha256_bytes(uploaded_bytes)
    uploaded_size = len(uploaded_bytes)
    uploaded_first_16_hex = uploaded_bytes[:16].hex()
    print(f"  Filename: {image_path.name}")
    print(f"  File size: {uploaded_size} bytes")
    print(f"  SHA256 (raw uploaded bytes): {uploaded_sha256}")
    print(f"  First 16 bytes (hex): {uploaded_first_16_hex}")
    
    # 4. Exact tensor identity
    print("\n4. EXACT TENSOR IDENTITY (After Preprocessing)")
    print(f"  Tensor shape: {x.shape}")
    print(f"  Tensor dtype: {x.dtype}")
    print(f"  Tensor device: {x.device}")
    print(f"  Min: {x.min():.6f}, Max: {x.max():.6f}")
    print(f"  Mean: {x.mean():.6f}, Std: {x.std():.6f}")
    
    # 5. Motion correction status
    print("\n5. MOTION CORRECTION STATUS")
    print(f"  Motion detected: {is_motion}")
    print(f"  Motion score (sharpness): {motion_score:.6f}")
    print(f"  Motion correction applied: {is_motion}")
    img_for_model_sha256 = compute_sha256_pil(img_for_model)
    if is_motion:
        print(f"  SHA256 (after motion correction): {img_for_model_sha256}")
    else:
        print(f"  SHA256 (original = used): {img_for_model_sha256}")
    
    # 6. Exact checkpoint identity
    print("\n6. EXACT CHECKPOINT IDENTITY")
    for name in ["Maxwell", "Multidomain", "Motion"]:
        info = models[name]
        print(f"\n  {name}:")
        print(f"    Path: {info['path']}")
        print(f"    SHA256: {info['sha256']}")
        print(f"    Temperature: {info['T']:.6f}")
        print(f"    Strict load: {info['strict_load']}")
        print(f"    Missing keys: {len(info['missing_keys'])}")
        print(f"    Unexpected keys: {len(info['unexpected_keys'])}")
        model_obj = info['model']
        print(f"    conv1.in_channels: {model_obj.conv1.in_channels}")
        print(f"    fc.out_features: {model_obj.fc[1].out_features}")
    
    # 7. Exact prediction (per-model)
    print("\n7. EXACT PREDICTION (Per-Model)")
    for result in per_model_results:
        print(f"\n  {result['name']}:")
        print(f"    Temperature: {result['temperature']:.6f}")
        print(f"    Raw logits: {result['logits']}")
        print(f"    Calibrated probs: {result['calibrated_probs']}")
        print(f"    Top1: {result['top1_class']} ({result['top1_prob']:.6f})")
    
    # 8. Exact ensemble prediction
    print("\n8. EXACT ENSEMBLE PREDICTION")
    print(f"  Ensemble weights: {weights}")
    print(f"  Ensemble probs: {ensemble_probs}")
    print(f"  Ensemble top1: {pred_name} (index {pred_idx})")
    print(f"  Ensemble confidence: {conf:.6f}")
    print(f"  Entropy: {entropy:.6f}")
    
    # 9. Sanity checks
    print("\n9. SANITY CHECKS")
    prob_sum = ensemble_probs.sum()
    print(f"  Probability sum: {prob_sum:.6f} (should be ~1.0)")
    if abs(prob_sum - 1.0) > 0.01:
        print("    ⚠️  Probabilities don't sum to 1.0!")
    else:
        print("    ✅ Probability sum OK")
    
    has_nan = np.isnan(ensemble_probs).any()
    print(f"  Contains NaN: {has_nan}")
    if has_nan:
        print("    ❌ Output contains NaN!")
    else:
        print("    ✅ No NaN values")
    
    max_entropy = -np.log(1.0 / 4)
    print(f"  Max entropy: {max_entropy:.6f}")
    if entropy > 0.9 * max_entropy:
        print("    ⚠️  Prediction is nearly uniform (random)")
    else:
        print("    ✅ Prediction is not uniform")
    
    print("\n" + "="*80)


def main():
    parser = argparse.ArgumentParser(
        description="Validate Stage 1 from raw image bytes (matches Streamlit Truth Panel)"
    )
    parser.add_argument(
        "image",
        type=str,
        help="Path to image file",
    )
    parser.add_argument(
        "--no-motion-correction",
        action="store_true",
        help="Disable motion correction",
    )
    
    args = parser.parse_args()
    
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"❌ ERROR: Image not found: {image_path}")
        sys.exit(1)
    
    print("="*80)
    print("STAGE 1 SAME-BYTES VALIDATOR (CLI)")
    print("="*80)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Image: {image_path}")
    print("="*80)
    
    # Read raw bytes (same as Streamlit upload)
    with open(image_path, 'rb') as f:
        uploaded_bytes = f.read()
    
    print(f"\n✅ Read {len(uploaded_bytes)} bytes from {image_path.name}")
    
    # Load models
    models_dir = ROOT / "models"
    device = torch.device("cpu")
    
    print("\n📦 Loading Stage 1 models...")
    models = load_stage1_models(models_dir, device, verbose=False)
    print("✅ Models loaded")
    
    # Get preprocessing
    preprocess = get_stage1_preprocessing()
    class_names = get_class_names()
    
    # Process image (same as Streamlit)
    img_L_raw = Image.open(io.BytesIO(uploaded_bytes)).convert("L")
    
    # Motion detection + correction
    if args.no_motion_correction:
        is_motion = False
        motion_score = 0.0
        img_for_model = img_L_raw
        print("\n⚠️  Motion correction disabled by flag")
    else:
        is_motion, motion_score, img_L_corr = detect_and_correct_motion(img_L_raw)
        if is_motion:
            print(f"\n⚠️  Motion detected (score={motion_score:.3f}), using corrected image")
            img_for_model = img_L_corr
        else:
            print(f"\n✅ No motion detected (score={motion_score:.3f})")
            img_for_model = img_L_raw
    
    # Preprocess
    x = preprocess(img_for_model).unsqueeze(0).to(device)
    
    # Run ensemble prediction
    weights = torch.tensor([2.0, 2.0, 1.0], dtype=torch.float32, device=device)
    weights = weights / weights.sum()
    
    with torch.inference_mode():
        logits_list = []
        per_model_results = []
        
        for model_name in ["Maxwell", "Multidomain", "Motion"]:
            model = models[model_name]["model"]
            T_val = models[model_name]["T"]
            
            logits = model(x)
            probs_model = torch.softmax(logits / T_val, dim=1)
            logits_list.append(probs_model)
            
            pred_idx = int(probs_model[0].argmax())
            per_model_results.append({
                "name": model_name,
                "logits": logits[0].cpu().numpy(),
                "calibrated_probs": probs_model[0].cpu().numpy(),
                "top1_class": class_names[pred_idx],
                "top1_prob": float(probs_model[0, pred_idx]),
                "temperature": T_val,
            })
        
        all_probs = torch.stack(logits_list, dim=0)
        w = weights.view(-1, 1, 1)
        ensemble_probs_tensor = (all_probs * w).sum(dim=0)[0]
    
    ensemble_probs = ensemble_probs_tensor.cpu().numpy()
    pred_idx = int(ensemble_probs.argmax())
    pred_name = class_names[pred_idx]
    conf = float(ensemble_probs[pred_idx])
    entropy = -np.sum(ensemble_probs * np.log(ensemble_probs + 1e-10))
    
    # Print truth panel
    print_truth_panel(
        image_path=image_path,
        uploaded_bytes=uploaded_bytes,
        img_L_raw=img_L_raw,
        img_for_model=img_for_model,
        is_motion=is_motion,
        motion_score=motion_score,
        x=x,
        models=models,
        per_model_results=per_model_results,
        ensemble_probs=ensemble_probs,
        pred_name=pred_name,
        pred_idx=pred_idx,
        conf=conf,
        entropy=entropy,
        weights=weights.cpu().numpy(),
    )
    
    print("\n" + "="*80)
    print("VALIDATION COMPLETE")
    print("="*80)
    print(f"\n🎯 FINAL PREDICTION: {pred_name.upper()} ({conf:.2%})")
    print("\n💡 To compare with Streamlit:")
    print("   1. Upload the same image in Streamlit")
    print("   2. Expand '🔬 === STAGE-1 TRUTH PANEL ==='")
    print("   3. Compare SHA256 hashes and predictions")
    print("\n")


if __name__ == "__main__":
    main()

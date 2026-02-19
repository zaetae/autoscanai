#!/usr/bin/env python3
"""
CLI validator for Stage 1 ResNet-50 classification.
Uses the exact same loader as Streamlit for single source of truth.
"""

import argparse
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
    print_stage1_debug_report,
    get_git_commit,
)


def run_inference(models, image_path: Path, preprocess):
    """Run inference on a single image."""
    device = torch.device("cpu")
    
    # Load image
    img = Image.open(image_path).convert("L")
    
    # Preprocess
    x = preprocess(img).unsqueeze(0).to(device)
    
    print(f"\n{'='*80}")
    print(f"INFERENCE ON: {image_path.name}")
    print(f"{'='*80}")
    
    print(f"\nInput tensor stats:")
    print(f"  Shape: {x.shape}")
    print(f"  Range: [{x.min():.3f}, {x.max():.3f}]")
    print(f"  Mean: {x.mean():.3f}, Std: {x.std():.3f}")
    
    # Ensemble prediction
    weights = torch.tensor([2.0, 2.0, 1.0], dtype=torch.float32, device=device)
    weights = weights / weights.sum()
    
    class_names = get_class_names()
    
    with torch.inference_mode():
        logits_list = []
        
        print(f"\nPer-model predictions:")
        for name in ["Maxwell", "Multidomain", "Motion"]:
            model = models[name]["model"]
            T_val = models[name]["T"]
            
            logits = model(x)
            probs_model = torch.softmax(logits / T_val, dim=1)
            logits_list.append(probs_model)
            
            pred_idx = int(probs_model[0].argmax())
            pred_name = class_names[pred_idx]
            conf = float(probs_model[0, pred_idx])
            
            print(f"\n  {name}:")
            print(f"    Raw logits: {logits[0].tolist()}")
            print(f"    Temperature: {T_val:.6f}")
            print(f"    Calibrated probs: {probs_model[0].tolist()}")
            print(f"    Prediction: {pred_name} ({conf:.4f})")
        
        all_probs = torch.stack(logits_list, dim=0)
        w = weights.view(-1, 1, 1)
        ensemble_probs = (all_probs * w).sum(dim=0)[0]
    
    probs = ensemble_probs.cpu().numpy()
    pred_idx = int(probs.argmax())
    pred_name = class_names[pred_idx]
    conf = float(probs[pred_idx])
    
    print(f"\n{'='*80}")
    print("ENSEMBLE PREDICTION")
    print(f"{'='*80}")
    
    print(f"\nWeights: {weights.tolist()}")
    print(f"\nProbabilities:")
    for i, cname in enumerate(class_names):
        marker = " ← PREDICTED" if i == pred_idx else ""
        print(f"  {i}: {cname:12s} = {probs[i]:.6f}{marker}")
    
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
    
    entropy = -np.sum(probs * np.log(probs + 1e-10))
    max_entropy = -np.log(1.0 / len(class_names))
    print(f"Entropy: {entropy:.4f} (max: {max_entropy:.4f})")
    if entropy > 0.9 * max_entropy:
        print("  ⚠️  WARNING: Prediction is nearly uniform (random)")
    else:
        print("  ✅ OK")
    
    if conf > 0.35:
        print(f"Top confidence: {conf:.2%}")
        print("  ✅ OK (>35%)")
    else:
        print(f"Top confidence: {conf:.2%}")
        print("  ⚠️  WARNING: Low confidence (<35%)")
    
    print(f"\n{'='*80}")
    
    return {
        "predicted_class": pred_name,
        "predicted_index": pred_idx,
        "confidence": conf,
        "probabilities": probs.tolist(),
        "entropy": entropy,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Validate Stage 1 ResNet-50 runtime using same loader as Streamlit"
    )
    parser.add_argument(
        "--image",
        type=str,
        help="Path to image file to run inference on",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Force reload (no effect in CLI, for compatibility with Streamlit)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="Print detailed debug info",
    )
    
    args = parser.parse_args()
    
    print("="*80)
    print("STAGE 1 RUNTIME VALIDATOR (CLI)")
    print("="*80)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Git commit: {get_git_commit()}")
    print(f"Script: {Path(__file__).absolute()}")
    print("="*80)
    
    # Load models using same loader as Streamlit
    models_dir = ROOT / "models"
    device = torch.device("cpu")
    
    print("\nLoading Stage 1 models...")
    models = load_stage1_models(models_dir, device, verbose=args.verbose)
    
    # Print debug report
    print_stage1_debug_report(models, app_file_path=Path(__file__))
    
    # Get preprocessing
    preprocess = get_stage1_preprocessing()
    
    # Run inference on specified image
    if args.image:
        image_path = Path(args.image)
        if not image_path.exists():
            print(f"\n❌ ERROR: Image not found: {image_path}")
            sys.exit(1)
        
        result = run_inference(models, image_path, preprocess)
    else:
        # Try default test images
        test_images = [
            ROOT / "uploads" / "BT-MRI_Test_GL_2.jpg",
            ROOT / "uploads" / "BT-MRI_Test_GL_8.jpg",
        ]
        
        found = False
        for test_img in test_images:
            if test_img.exists():
                print(f"\n📸 Running inference on default test image: {test_img.name}")
                result = run_inference(models, test_img, preprocess)
                found = True
                break
        
        if not found:
            print("\n⚠️  No test image specified and no default images found.")
            print("Usage: python scripts/validate_stage1_runtime.py --image <path>")
    
    print("\n" + "="*80)
    print("VALIDATION COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()

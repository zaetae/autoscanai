#!/usr/bin/env python3
"""
CLI script to run photorealistic 3D brain simulation from a single MRI image.

Usage:
    python src/run_photorealistic_sim.py <image_path> --model <model.pth> --out <output_dir>

This script:
1. Runs inference to predict tumor type and confidence
2. Scales tumor size based on confidence
3. Generates photorealistic 3D brain simulation
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from torchvision.models import resnet18

# Add src to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from photorealistic_brain_3d import create_photorealistic_brain


# ========= Model Setup =========
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
IMG_SIZE = 224


def build_resnet18_gray4() -> nn.Module:
    """ResNet-18 modified for 1-channel input and 4-class output."""
    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return m


def load_model(ckpt_path: Path, device: str):
    """Load trained model."""
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["state_dict"]
    
    # Handle "model." prefix
    if any(k.startswith("model.") for k in state.keys()):
        stripped = {}
        for k, v in state.items():
            new_k = k[len("model."):] if k.startswith("model.") else k
            stripped[new_k] = v
        state = stripped
    
    model = build_resnet18_gray4()
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    
    # Get temperature if available
    temperature = float(ckpt.get("temperature", 1.0))
    
    print(f"✓ Loaded model from {ckpt_path}")
    print(f"  Temperature: {temperature:.4f}")
    
    return model, temperature


def predict_tumor(image_path: Path, model: nn.Module, temperature: float, device: str):
    """Run inference on image."""
    # Load and preprocess
    img = Image.open(image_path).convert("L")
    
    preprocess = T.Compose([
        T.Grayscale(1),
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229]),
    ])
    
    x = preprocess(img).unsqueeze(0).to(device)
    
    # Inference
    with torch.inference_mode():
        logits = model(x)
        probs = torch.softmax(logits / temperature, dim=1)[0]
    
    probs_np = probs.cpu().numpy()
    pred_idx = int(probs_np.argmax())
    pred_name = CLASS_NAMES[pred_idx]
    confidence = float(probs_np[pred_idx])
    
    return pred_name, confidence, probs_np


def confidence_to_tumor_size(confidence: float, tumor_type: str) -> int:
    """
    Map confidence to tumor size in mm.
    
    Rules:
    - confidence < 0.6: small tumor
    - 0.6 <= confidence < 0.8: medium tumor
    - confidence >= 0.8: large tumor
    
    Base sizes vary by tumor type.
    """
    if tumor_type == "notumor":
        return 0
    
    # Base sizes for each type
    base_sizes = {
        "glioma": {"small": 25, "medium": 35, "large": 45},
        "meningioma": {"small": 20, "medium": 30, "large": 40},
        "pituitary": {"small": 15, "medium": 22, "large": 28},
    }
    
    sizes = base_sizes.get(tumor_type, base_sizes["glioma"])
    
    if confidence < 0.6:
        return sizes["small"]
    elif confidence < 0.8:
        return sizes["medium"]
    else:
        return sizes["large"]


def main():
    parser = argparse.ArgumentParser(
        description="Generate photorealistic 3D brain simulation from MRI image"
    )
    parser.add_argument("image_path", type=str, help="Path to input MRI image")
    parser.add_argument(
        "--model",
        type=str,
        default="models/autoscanai_resnet18_best.pth",
        help="Path to model checkpoint (default: models/autoscanai_resnet18_best.pth)"
    )
    parser.add_argument(
        "--out",
        type=str,
        default="results/3d/photorealistic_sim",
        help="Output directory (default: results/3d/photorealistic_sim)"
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=160,
        help="Volume resolution (default: 160)"
    )
    parser.add_argument(
        "--no-animation",
        action="store_true",
        help="Skip creating rotating GIF animation"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device (cpu/cuda/mps/auto, default: auto)"
    )
    
    args = parser.parse_args()
    
    # Resolve paths
    image_path = Path(args.image_path)
    model_path = Path(args.model)
    output_base = Path(args.out)
    
    if not image_path.exists():
        print(f"Error: Image not found: {image_path}")
        sys.exit(1)
    
    if not model_path.exists():
        print(f"Error: Model not found: {model_path}")
        sys.exit(1)
    
    # Device selection
    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device
    
    print("="*70)
    print("PHOTOREALISTIC 3D BRAIN SIMULATION")
    print("="*70)
    print(f"Image: {image_path}")
    print(f"Model: {model_path}")
    print(f"Device: {device}")
    print(f"Output: {output_base}")
    print("="*70)
    
    # Step 1: Load model and run inference
    print("\n[Step 1/3] Running inference...")
    model, temperature = load_model(model_path, device)
    tumor_type, confidence, probs = predict_tumor(image_path, model, temperature, device)
    
    print(f"\n✓ Prediction complete:")
    print(f"  Tumor type: {tumor_type}")
    print(f"  Confidence: {confidence:.3f}")
    print(f"\n  Class probabilities:")
    for i, name in enumerate(CLASS_NAMES):
        print(f"    {name}: {probs[i]:.3f}")
    
    # Step 2: Determine tumor size
    tumor_size = confidence_to_tumor_size(confidence, tumor_type)
    
    if tumor_type == "notumor":
        print(f"\n  No tumor detected - generating healthy brain")
    else:
        print(f"\n  Confidence-based tumor size: {tumor_size}mm")
        if confidence < 0.6:
            print(f"    (Low confidence → small tumor)")
        elif confidence < 0.8:
            print(f"    (Medium confidence → medium tumor)")
        else:
            print(f"    (High confidence → large tumor)")
    
    # Step 3: Generate 3D simulation
    print(f"\n[Step 2/3] Generating photorealistic 3D simulation...")
    
    # Create case-specific output directory
    case_name = image_path.stem
    output_dir = output_base / case_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    resolution = (args.resolution, args.resolution, args.resolution)
    create_animation = not args.no_animation
    
    results = create_photorealistic_brain(
        tumor_type=tumor_type,
        tumor_size_mm=tumor_size,
        output_dir=str(output_dir),
        resolution=resolution,
        create_animation=create_animation
    )
    
    # Step 4: Save metadata
    print(f"\n[Step 3/3] Saving metadata...")
    
    metadata_file = output_dir / "simulation_metadata.txt"
    with open(metadata_file, "w") as f:
        f.write("PHOTOREALISTIC 3D BRAIN SIMULATION - METADATA\n")
        f.write("="*70 + "\n\n")
        f.write("IMPORTANT: This is a synthetic educational simulation.\n")
        f.write("NOT patient-specific volumetric reconstruction.\n")
        f.write("="*70 + "\n\n")
        f.write(f"Input Image: {image_path}\n")
        f.write(f"Model: {model_path}\n")
        f.write(f"Generated: {Path.cwd()}\n\n")
        f.write("PREDICTION:\n")
        f.write(f"  Tumor Type: {tumor_type}\n")
        f.write(f"  Confidence: {confidence:.3f}\n")
        f.write(f"  Tumor Size: {tumor_size}mm\n\n")
        f.write("CLASS PROBABILITIES:\n")
        for i, name in enumerate(CLASS_NAMES):
            f.write(f"  {name}: {probs[i]:.3f}\n")
        f.write(f"\nSIMULATION PARAMETERS:\n")
        f.write(f"  Resolution: {resolution}\n")
        f.write(f"  Animation: {create_animation}\n\n")
        f.write("OUTPUT FILES:\n")
        f.write(f"  Static render: brain_tumor_photorealistic.png\n")
        if create_animation:
            f.write(f"  Rotating GIF: brain_tumor_rotating.gif\n")
        f.write(f"  Metadata: simulation_metadata.txt\n")
    
    print(f"✓ Metadata saved: {metadata_file}")
    
    # Final summary
    print("\n" + "="*70)
    print("✓ SIMULATION COMPLETE")
    print("="*70)
    print(f"Output directory: {output_dir}")
    print(f"\nGenerated files:")
    print(f"  - {results['static_path']}")
    if results.get('gif_path'):
        print(f"  - {results['gif_path']}")
    print(f"  - {metadata_file}")
    print("\n" + "="*70)
    print("DISCLAIMER: This is a synthetic educational simulation.")
    print("NOT patient-specific reconstruction. For educational use only.")
    print("="*70)


if __name__ == "__main__":
    main()

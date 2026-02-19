#!/usr/bin/env python3
"""
Verify that Streamlit code path produces identical results to CLI.
This simulates the Streamlit execution path without the UI.
"""

import sys
import hashlib
import io
from pathlib import Path
from datetime import datetime

import numpy as np
from PIL import Image
import torch

# Add src to path (same as Streamlit)
ROOT = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(ROOT / "src"))

# Import same modules as Streamlit
from stage1_loader import (
    load_stage1_models,
    get_stage1_preprocessing,
    get_class_names,
    get_git_commit,
)
from motion_utils import detect_and_correct_motion

print("="*80)
print("STREAMLIT CODE PATH VERIFICATION")
print("="*80)
print(f"Simulating Streamlit execution on: BT-MRI_Test_GL_2.jpg")
print(f"Timestamp: {datetime.now().isoformat()}")
print(f"Git commit: {get_git_commit()}")
print("="*80)

# Load image exactly as Streamlit does
image_path = ROOT / "uploads" / "BT-MRI_Test_GL_2.jpg"

# Step 1: Read uploaded file bytes (Streamlit file.read())
with open(image_path, 'rb') as f:
    uploaded_bytes = f.read()

uploaded_sha256 = hashlib.sha256(uploaded_bytes).hexdigest()
uploaded_size = len(uploaded_bytes)
uploaded_first_16_hex = uploaded_bytes[:16].hex()

print(f"\n1. UPLOADED FILE IDENTITY")
print(f"   Filename: {image_path.name}")
print(f"   File size: {uploaded_size} bytes")
print(f"   SHA256 (raw uploaded bytes): {uploaded_sha256}")
print(f"   First 16 bytes: {uploaded_first_16_hex}")

# Step 2: Open with PIL and convert to grayscale (Streamlit Image.open(file).convert("L"))
# Reset file pointer simulation
img_L_raw = Image.open(io.BytesIO(uploaded_bytes)).convert("L")

# Step 3: Motion detection + correction (Streamlit detect_and_correct_motion)
is_motion, motion_score, img_L_corr = detect_and_correct_motion(img_L_raw)

print(f"\n2. MOTION CORRECTION")
print(f"   Motion detected: {is_motion}")
print(f"   Motion score: {motion_score:.6f}")

if is_motion:
    img_for_model = img_L_corr
    print(f"   Using motion-corrected image")
else:
    img_for_model = img_L_raw
    print(f"   Using original image")

# Compute SHA256 of image used for model
img_for_model_bytes = io.BytesIO()
img_for_model.save(img_for_model_bytes, format='PNG')
img_for_model_sha256 = hashlib.sha256(img_for_model_bytes.getvalue()).hexdigest()
print(f"   SHA256 (image used): {img_for_model_sha256}")

# Step 4: Load models (Streamlit load_all_models with @st.cache_resource)
models_dir = ROOT / "models"
device = torch.device("cpu")

print(f"\n3. LOADING MODELS")
models = load_stage1_models(models_dir, device, verbose=False)
print(f"   ✅ Models loaded")

# Extract models
model_maxwell = models["Maxwell"]["model"]
T_max = models["Maxwell"]["T"]

model_multi = models["Multidomain"]["model"]
T_multi = models["Multidomain"]["T"]

model_motion = models["Motion"]["model"]
T_motion = models["Motion"]["T"]

# Step 5: Preprocessing (Streamlit preprocess)
preprocess = get_stage1_preprocessing()
x = preprocess(img_for_model).unsqueeze(0).to(device)

print(f"\n4. TENSOR AFTER PREPROCESSING")
print(f"   Shape: {x.shape}")
print(f"   Dtype: {x.dtype}")
print(f"   Device: {x.device}")
print(f"   Min: {x.min():.6f}")
print(f"   Max: {x.max():.6f}")
print(f"   Mean: {x.mean():.6f}")
print(f"   Std: {x.std():.6f}")

# Step 6: Ensemble prediction (Streamlit inference code)
class_names = get_class_names()
weights = torch.tensor([2.0, 2.0, 1.0], dtype=torch.float32, device=device)
weights = weights / weights.sum()

with torch.inference_mode():
    logits_list = []
    per_model_results = []
    
    for model_name, m, T_model in [
        ("Maxwell", model_maxwell, T_max),
        ("Multidomain", model_multi, T_multi),
        ("Motion", model_motion, T_motion),
    ]:
        logits = m(x)
        probs_model = torch.softmax(logits / T_model, dim=1)
        logits_list.append(probs_model)
        
        pred_idx = int(probs_model[0].argmax())
        per_model_results.append({
            "name": model_name,
            "logits": logits[0].cpu().numpy(),
            "calibrated_probs": probs_model[0].cpu().numpy(),
            "top1_class": class_names[pred_idx],
            "top1_prob": float(probs_model[0, pred_idx]),
            "temperature": T_model,
        })
    
    all_probs = torch.stack(logits_list, dim=0)
    w = weights.view(-1, 1, 1)
    ensemble_probs = (all_probs * w).sum(dim=0)[0]

probs = ensemble_probs.cpu().numpy()
pred_idx = int(probs.argmax())
pred_name = class_names[pred_idx]
conf = float(probs[pred_idx])
entropy = -np.sum(probs * np.log(probs + 1e-10))

print(f"\n5. CHECKPOINT IDENTITY")
for name in ["Maxwell", "Multidomain", "Motion"]:
    info = models[name]
    print(f"\n   {name}:")
    print(f"     SHA256: {info['sha256']}")
    print(f"     Temperature: {info['T']:.6f}")
    print(f"     Strict load: {info['strict_load']}")

print(f"\n6. PER-MODEL PREDICTIONS")
for result in per_model_results:
    print(f"\n   {result['name']}:")
    print(f"     Temperature: {result['temperature']:.6f}")
    print(f"     Top1: {result['top1_class']} ({result['top1_prob']:.6f})")

print(f"\n7. ENSEMBLE PREDICTION")
print(f"   Weights: {weights.cpu().numpy()}")
print(f"   Probs: {probs}")
print(f"   Top1: {pred_name} (index {pred_idx})")
print(f"   Confidence: {conf:.6f}")
print(f"   Entropy: {entropy:.6f}")

print("\n" + "="*80)
print("COMPARISON TO CLI BASELINE")
print("="*80)

# CLI baseline values
cli_baseline = {
    "file_sha256": "3c71603afc31b9b0bfb48811322be4e76dfb270423a51530676b9be90a44a4d2",
    "file_size": 6207,
    "motion_detected": False,
    "motion_score": 639.764349,
    "tensor_min": -2.117904,
    "tensor_max": 2.009162,
    "tensor_mean": -1.634926,
    "tensor_std": 0.695379,
    "maxwell_sha256": "2a248cfd9b7080ee129bd8fde0af1f18174d6932b9d50b513091b01f966db7c5",
    "maxwell_temp": 0.577722,
    "maxwell_top1": "glioma",
    "maxwell_conf": 0.803824,
    "multidomain_sha256": "0622825750fc0c2618885e82ca5d803bca5248cb83b891046cbd9a94fc024640",
    "multidomain_temp": 1.199770,
    "multidomain_top1": "glioma",
    "multidomain_conf": 0.998502,
    "motion_sha256": "5cc8722d0107501ed5a693a55fb26d2b60ef43b8c5b528afdbb8ecbd53c8a3e6",
    "motion_temp": 1.000000,
    "motion_top1": "notumor",
    "motion_conf": 0.524045,
    "ensemble_top1": "glioma",
    "ensemble_conf": 0.721027,
    "entropy": 0.838511,
}

# Compare
def compare_float(name, streamlit_val, cli_val, tolerance=1e-6):
    match = abs(streamlit_val - cli_val) < tolerance
    status = "✅" if match else "❌"
    print(f"{status} {name:25s} | Streamlit: {streamlit_val:12.6f} | CLI: {cli_val:12.6f}")
    return match

def compare_str(name, streamlit_val, cli_val):
    match = streamlit_val == cli_val
    status = "✅" if match else "❌"
    print(f"{status} {name:25s} | Streamlit: {streamlit_val:12s} | CLI: {cli_val:12s}")
    return match

def compare_sha256(name, streamlit_val, cli_val):
    match = streamlit_val == cli_val
    status = "✅" if match else "❌"
    short_st = streamlit_val[:16] + "..."
    short_cli = cli_val[:16] + "..."
    print(f"{status} {name:25s} | Streamlit: {short_st} | CLI: {short_cli}")
    return match

all_match = True

print("\nFILE IDENTITY:")
all_match &= compare_sha256("File SHA256", uploaded_sha256, cli_baseline["file_sha256"])
all_match &= compare_float("File size", float(uploaded_size), float(cli_baseline["file_size"]), tolerance=0.1)

print("\nMOTION CORRECTION:")
all_match &= compare_str("Motion detected", str(is_motion), str(cli_baseline["motion_detected"]))
all_match &= compare_float("Motion score", motion_score, cli_baseline["motion_score"])

print("\nTENSOR STATS:")
all_match &= compare_float("Tensor min", x.min().item(), cli_baseline["tensor_min"])
all_match &= compare_float("Tensor max", x.max().item(), cli_baseline["tensor_max"])
all_match &= compare_float("Tensor mean", x.mean().item(), cli_baseline["tensor_mean"])
all_match &= compare_float("Tensor std", x.std().item(), cli_baseline["tensor_std"])

print("\nCHECKPOINTS:")
all_match &= compare_sha256("Maxwell SHA256", models["Maxwell"]["sha256"], cli_baseline["maxwell_sha256"])
all_match &= compare_float("Maxwell temp", T_max, cli_baseline["maxwell_temp"])
all_match &= compare_sha256("Multidomain SHA256", models["Multidomain"]["sha256"], cli_baseline["multidomain_sha256"])
all_match &= compare_float("Multidomain temp", T_multi, cli_baseline["multidomain_temp"])
all_match &= compare_sha256("Motion SHA256", models["Motion"]["sha256"], cli_baseline["motion_sha256"])
all_match &= compare_float("Motion temp", T_motion, cli_baseline["motion_temp"])

print("\nPER-MODEL PREDICTIONS:")
all_match &= compare_str("Maxwell top1", per_model_results[0]["top1_class"], cli_baseline["maxwell_top1"])
all_match &= compare_float("Maxwell conf", per_model_results[0]["top1_prob"], cli_baseline["maxwell_conf"])
all_match &= compare_str("Multidomain top1", per_model_results[1]["top1_class"], cli_baseline["multidomain_top1"])
all_match &= compare_float("Multidomain conf", per_model_results[1]["top1_prob"], cli_baseline["multidomain_conf"])
all_match &= compare_str("Motion top1", per_model_results[2]["top1_class"], cli_baseline["motion_top1"])
all_match &= compare_float("Motion conf", per_model_results[2]["top1_prob"], cli_baseline["motion_conf"])

print("\nENSEMBLE:")
all_match &= compare_str("Ensemble top1", pred_name, cli_baseline["ensemble_top1"])
all_match &= compare_float("Ensemble conf", conf, cli_baseline["ensemble_conf"])
all_match &= compare_float("Entropy", entropy, cli_baseline["entropy"])

print("\n" + "="*80)
if all_match:
    print("✅ CASE A: ALL VALUES MATCH")
    print("="*80)
    print("\nCONCLUSION: Code is correct. Models behave as trained.")
    print("This is NOT a code bug. Any 'wrong' predictions are model behavior.")
    print("\nThe Streamlit code path produces IDENTICAL results to CLI.")
    sys.exit(0)
else:
    print("❌ CASE B: DIVERGENCE DETECTED")
    print("="*80)
    print("\nCONCLUSION: Code divergence between Streamlit and CLI.")
    print("See mismatches above. Fix required.")
    sys.exit(1)

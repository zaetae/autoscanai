# 🚀 AutoScanAI - Demo Guide

**Quick Start Guide for Live Demonstrations**

---

## 📖 What AutoScanAI Does

**AutoScanAI** is a two-stage brain tumor MRI analysis system:

### Stage 1: Classification & Explainability (Always Runs)
1. Upload a single axial MRI slice (JPG/PNG)
2. Motion detection + automatic correction
3. Ensemble classification using 3 ResNet-50 models (Maxwell-Calibrated/Multidomain-Calibrated/Maxwell-Motion)
4. Temperature-scaled calibrated confidence scores
5. Predictive entropy for uncertainty quantification
6. Automated triage level assignment (Low/Medium/High/Critical)
7. GradCAM attention overlay for visual explainability
8. Optional LLM-generated clinical explanation

**Time:** 5-10 seconds  
**Always runs automatically on upload**

### Stage 2: 3D Reconstruction (Optional Button)
1. Click "Run 3D Reconstruction" button
2. Primary segmentation using **ResNet-50** (production model)
3. Optional **MedSAM** refinement (falls back to ResNet-50 if unavailable)
4. 3D volume generation:
   - **Heuristic** (default): Fast, deterministic, non-synthetic
   - **Diffusion** (demo): Slow, synthetic, includes warning metadata
5. Exports NIfTI volumes + OBJ meshes + visualizations
6. Full explainability: bbox source, segmentation source, volume source

**Time:** 30 seconds - 2 minutes  
**User must click button to activate**

---

## 🚀 A) Streamlit Commands (Copy-Paste)

### Install & Run
```bash
cd /Users/zeinebturki/AutoScanAI

# Install base dependencies
pip install -r requirements.txt
pip install streamlit

# Start Streamlit app
streamlit run app_streamlit.py
```

**Opens:** http://localhost:8501  
**Output Path:** `results/streamlit_runs/<timestamp>_<filename>/`

**Example Output:**
```
results/streamlit_runs/1735732800_BT-MRI_Test_GL_2/
├── volumes/
│   ├── 1735732800_BT-MRI_Test_GL_2_brain_3d.nii.gz
│   └── 1735732800_BT-MRI_Test_GL_2_tumor_mask_3d.nii.gz
├── meshes/
│   ├── 1735732800_BT-MRI_Test_GL_2_brain.obj
│   └── 1735732800_BT-MRI_Test_GL_2_tumor.obj
└── visualizations/
```

---

## 🌐 B) Flask Commands (Copy-Paste)

### Start Flask App
```bash
cd /Users/zeinebturki/AutoScanAI

# Start Flask server
python app.py
```

**Opens:** http://localhost:5000  
**Output Path:** `static/results/<filename>_<timestamp>/`

### Test with curl
```bash
curl -X POST http://localhost:5000/api/analyze \
  -F "file=@uploads/BT-MRI_Test_GL_2.jpg" \
  -F "use_medsam=false" \
  -F "volume_backend=heuristic" \
  -F "num_slices=8" \
  -F "export_meshes=true"
```

**Expected JSON Response:**
```json
{
  "status": "success",
  "scan_id": "BT-MRI_Test_GL_2_1735732800",
  "segmentation_source": "resnet50",
  "volume_source": "heuristic",
  "outputs": {
    "brain_volume_3d": "/static/results/.../volumes/...",
    "brain_mesh": "/static/results/.../meshes/..."
  }
}
```

---

## 🎬 C) Three Demo Flows

### Demo 1: Fast & Safe (Recommended for Live Demos)
**Configuration:**
```yaml
Use MedSAM: OFF
Volume Backend: heuristic
Slices: 8
Export Meshes: ON
Bbox Threshold: 0.30
Bbox Padding: 15
```

**Expected Results:**
- ✅ Primary Model: ResNet-50
- ✅ Segmentation Source: resnet50
- ✅ Volume Source: heuristic
- ⏱️ Time: 30-60 seconds
- 📦 Outputs: 2 NIfTI + 2 OBJ + visualizations

**Use Case:** Quick demonstration, reliable results, no external dependencies

---

### Demo 2: High-Quality Segmentation
**Prerequisites:**
```bash
pip install transformers accelerate safetensors
```

**Configuration:**
```yaml
Use MedSAM: ON
MedSAM Model: wanglab/medsam-vit-base
Volume Backend: heuristic
Slices: 16
Export Meshes: ON
```

**Expected Results:**
- ✅ Primary Model: ResNet-50
- ✅ Segmentation Source: medsam (or resnet50 if fallback)
- ✅ Volume Source: heuristic
- ⏱️ Time: 1-2 minutes
- 📦 Outputs: 2 NIfTI + 2 OBJ + visualizations
- ⚠️ If MedSAM fails: Shows warning, falls back to ResNet-50

**Use Case:** Demonstrate optional refinement, show graceful fallback

---

### Demo 3: Diffusion Backend (Synthetic Demo)
**Prerequisites:**
```bash
pip install diffusers transformers accelerate safetensors
```

**Configuration:**
```yaml
Use MedSAM: OFF
Volume Backend: diffusion
Diffusion Model: hf-internal-testing/tiny-stable-diffusion-pipe
Slices: 4  # Keep low!
Export Meshes: ON
```

**Expected Results:**
- ✅ Primary Model: ResNet-50
- ✅ Segmentation Source: resnet50
- ✅ Volume Source: diffusion
- 🔴 **SYNTHETIC DATA WARNING** displayed prominently
- ⏱️ Time: 2-3 min (GPU), 20+ min (CPU)
- 📦 Outputs: 2 NIfTI + 2 OBJ + visualizations + metadata JSON

**⚠️ IMPORTANT WARNINGS:**
- Diffusion backend produces **SYNTHETIC** data
- NOT for clinical use
- Demo purposes only
- Very slow on CPU (use GPU or reduce slices to 2-4)

**Use Case:** Demonstrate research capabilities, show synthetic data warnings

---

## 🐛 D) Troubleshooting Checklist

### MedSAM Fails to Load
**Symptom:** Segmentation source shows "resnet50" even with MedSAM enabled

**Expected Behavior:**
```
[WARNING] MedSAM initialization failed: ...
[WARNING] Falling back to default segmentation
✅ Segmentation Source: resnet50
```

**Solution:** This is correct! App gracefully falls back to ResNet-50.

**To Fix (Optional):**
```bash
pip install transformers accelerate safetensors
```

---

### Diffusion is Too Slow
**Symptom:** Processing takes 20+ minutes

**Solutions:**
1. **Use GPU:** Much faster (2-3 minutes vs 20+ minutes)
2. **Reduce slices:** Use 2-4 slices instead of 8-16
3. **Use heuristic instead:** Fast, deterministic, non-synthetic

**Recommended:** Use heuristic backend for demos unless you have GPU

---

### Models Not Found
**Symptom:** Error loading ResNet models

**Check:**
```bash
ls models/
# Should see:
# - resnet18_mri_best.pth
# - resnet18_mixed_best.pth
# - resnet18_maxwell_cal_best.pth
```

**Solution:** Ensure model files are in `models/` directory

---

### Port Already in Use
**Streamlit:**
```bash
# Kill existing process
pkill -f streamlit

# Or use different port
streamlit run app_streamlit.py --server.port 8502
```

**Flask:**
```bash
# Kill existing process
pkill -f "python app.py"

# Or edit app.py to change port
```

---

## ✅ E) Model Architecture Confirmation

### Stage 1: Classification
- **Models:** 3x ResNet-50 ensemble (Maxwell-Calibrated/Multidomain-Calibrated/Maxwell-Motion)
- **Purpose:** Tumor classification with calibrated confidence
- **Temperature Scaling:** Applied for calibration
- **Explainability:** GradCAM attention maps

### Stage 2: 3D Reconstruction
- **Primary Segmentation:** ResNet-50 (production backbone)
- **Optional Refinement:** MedSAM (falls back to ResNet-50)
- **Volume Generation:** Heuristic (default) or Diffusion (demo)
- **Explainability:** Full provenance tracking

### Key Points:
✅ **ResNet-50 ensemble** is used for Stage 1 classification  
✅ **ResNet-50** is the primary segmentation model for Stage 2  
✅ **MedSAM** is an optional refinement, not the primary model  
✅ **Diffusion** is demo-only and shows synthetic warnings  
✅ All fallbacks work gracefully with clear warnings  

---

## 📊 Quick Reference Table

| Feature | Stage 1 | Stage 2 |
|---------|---------|---------|
| **Trigger** | Automatic on upload | Button click |
| **Time** | 5-10 seconds | 30s - 2 min |
| **Models** | ResNet-50 ensemble | ResNet-50 + optional MedSAM |
| **Outputs** | Prediction, GradCAM, report | NIfTI, OBJ, visualizations |
| **Explainability** | GradCAM, uncertainty | Bbox/seg/volume sources |
| **Fallbacks** | N/A | MedSAM → ResNet-50, Diffusion → Heuristic |

---

## 🎯 Live Demo Script

**1. Start App (30 seconds before demo):**
```bash
streamlit run app_streamlit.py
```

**2. Stage 1 Demo (1 minute):**
- Upload: `uploads/BT-MRI_Test_GL_2.jpg`
- Show: Prediction, confidence, GradCAM, triage, explanation
- Highlight: Uncertainty quantification, explainability

**3. Stage 2 Demo (2 minutes):**
- Configure: Demo 1 (Fast & Safe)
- Click: "Run 3D Reconstruction"
- Show: Model sources, outputs, download buttons
- Highlight: ResNet-50 primary, heuristic backend, explainability

**4. Optional Advanced (2 minutes):**
- Show: MedSAM refinement option
- Show: Diffusion synthetic warning
- Highlight: Graceful fallbacks

**Total Time:** 5 minutes

---

## 📁 Output Locations Summary

### Streamlit
```
results/streamlit_runs/<timestamp>_<filename>/
```

### Flask
```
static/results/<filename>_<timestamp>/
```

### CLI (Smoke Tests)
```
results/app_outputs/<scan_id>/
```

### All Outputs Include:
- `volumes/` - NIfTI files (`.nii.gz`)
- `meshes/` - OBJ files (`.obj`)
- `visualizations/` - PNG images
- Metadata JSON (if diffusion backend)

---

**Version:** 1.0  
**Last Updated:** 2026-01-01  
**Status:** Production Ready

**Ready for live demonstration!** 🎉

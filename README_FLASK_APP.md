# 🧠 AutoScanAI Flask App - Step-by-Step Integration

## ✅ What This Is

A **Flask web app** that integrates:
1. **Your existing prediction models** (UNCHANGED)
2. **GradCAM visualization** (UNCHANGED)
3. **3D reconstruction** (NEW - added step-by-step)

## 🎯 Key Features

### Keeps Your Existing Work:
- ✅ All 3 trained models (MRI, Mixed, Maxwell)
- ✅ Ensemble prediction logic
- ✅ GradCAM heatmaps
- ✅ Motion detection
- ✅ Uncertainty estimation
- ✅ Triage & reporting
- ✅ AI explanations

### Adds New Feature:
- ✅ 3D brain reconstruction (optional, doesn't break if unavailable)

---

## 🚀 Quick Start

```bash
# Run the Flask app
python app_flask.py

# Open browser
http://localhost:5001
```

---

## 📋 How It Works

### Step-by-Step Pipeline:

```
1. Upload MRI Image
   ↓
2. Run Predictions (YOUR EXISTING MODELS)
   - Ensemble of 3 models
   - Calibrated confidence
   - All your existing logic
   ↓
3. Generate GradCAM (YOUR EXISTING CODE)
   - Visual explanation
   - Heatmap overlay
   ↓
4. Generate Explanation (YOUR EXISTING CODE)
   - Medical description
   - Confidence interpretation
   ↓
5. Run 3D Reconstruction (NEW - OPTIONAL)
   - Only if atlas_brain_3d.py available
   - Doesn't break if missing
   ↓
6. Display All Results
   - Predictions first
   - Then GradCAM
   - Then explanation
   - Then 3D (if available)
```

---

## 🔧 What Changed

### Files Created:
1. **`app_flask.py`** - Flask app with step-by-step integration
2. **`templates/index_flask.html`** - Web interface

### What's Different:
- **Converted from Streamlit to Flask** (for web deployment)
- **Added 3D reconstruction as optional step** (doesn't affect predictions)
- **All your existing code preserved** (models, GradCAM, explanations)

### What's the Same:
- ✅ Same models
- ✅ Same prediction logic
- ✅ Same ensemble weights (1, 1, 3)
- ✅ Same calibration (temperature scaling)
- ✅ Same GradCAM implementation
- ✅ Same explanation generation

---

## 📁 File Structure

```
AutoScanAI/
├── app_flask.py                    # NEW: Flask app
├── templates/
│   └── index_flask.html           # NEW: Web interface
├── models/                         # UNCHANGED
│   ├── autoscanai_resnet18_best.pth
│   ├── autoscanai_mixed_resnet18_best.pth
│   └── autoscanai_resnet18_maxwell_aug_ft_calibrated.pth
├── src/                            # UNCHANGED
│   ├── motion_utils.py
│   ├── med_explainer.py
│   ├── uncertainty_utils.py
│   ├── reporting.py
│   └── atlas_brain_3d.py          # NEW: 3D reconstruction
├── uploads/                        # Generated
└── static/outputs/                 # Generated
```

---

## 🎯 Step-by-Step Integration Explained

### Step 1: Import Your Existing Modules
```python
# All your existing utilities (UNCHANGED)
from motion_utils import detect_and_correct_motion
from med_explainer import generate_explanation
from uncertainty_utils import predictive_entropy
from reporting import TriageInput, compute_triage_level, build_structured_report
```

### Step 2: Load Your Models (UNCHANGED)
```python
# Your 3 existing models
model_mri, T_mri = load_model_with_temperature(CKPT_MRI, "MRI")
model_mix, T_mix = load_model_with_temperature(CKPT_MIXED, "Mixed")
model_maxwell, T_max = load_model_with_temperature(CKPT_MAXWELL_CAL, "Maxwell")
```

### Step 3: Run Predictions (YOUR EXISTING LOGIC)
```python
# Ensemble prediction with weights (1, 1, 3)
weights = torch.tensor([1.0, 1.0, 3.0])
# ... your existing ensemble code ...
```

### Step 4: Add 3D Reconstruction (NEW - OPTIONAL)
```python
# Only runs if atlas_brain_3d.py is available
if HAS_3D:
    reconstruction_3d = run_3d_reconstruction(img_path, output_dir)
else:
    reconstruction_3d = None  # Doesn't break!
```

---

## 🎨 What You'll See

### 1. Prediction Results (YOUR EXISTING WORK)
```
MENINGIOMA
Confidence: 87.3%

Badges:
[Motion Detected] [Uncertainty: 0.234] [Triage: HIGH]

Class Probabilities:
├─ glioma: 5.2%
├─ meningioma: 87.3%
├─ notumor: 2.1%
└─ pituitary: 5.4%
```

### 2. GradCAM Heatmap (YOUR EXISTING WORK)
- Original MRI on left
- Heatmap overlay on right

### 3. AI Explanation (YOUR EXISTING WORK)
- Medical description
- Confidence interpretation

### 4. 3D Brain (NEW - OPTIONAL)
- Interactive 3D viewer
- Only shows if 3D module available

---

## 🔍 Graceful Degradation

The app works even if modules are missing:

| Module | If Missing | Result |
|--------|-----------|--------|
| `motion_utils` | Warning printed | Motion detection skipped |
| `med_explainer` | Warning printed | Basic explanation used |
| `uncertainty_utils` | Warning printed | Entropy = 0 |
| `reporting` | Warning printed | Triage skipped |
| `pytorch_grad_cam` | Warning printed | No heatmap |
| `atlas_brain_3d` | Warning printed | No 3D reconstruction |

**Your predictions still work even if everything else fails!**

---

## ⚙️ Configuration

### Adjust 3D Processing Speed:
Edit `app_flask.py`, line ~380:
```python
atlas_size=128  # Lower = faster (64, 128, 256)
```

### Change Ensemble Weights:
Edit `app_flask.py`, line ~220:
```python
weights = torch.tensor([1.0, 1.0, 3.0])  # MRI, Mixed, Maxwell
```

### Change Port:
Edit `app_flask.py`, last line:
```python
app.run(debug=True, host='127.0.0.1', port=5001)
```

---

## 🐛 Troubleshooting

### "Model not found"
```bash
# Check models directory
ls models/

# Should see:
# autoscanai_resnet18_best.pth
# autoscanai_mixed_resnet18_best.pth
# autoscanai_resnet18_maxwell_aug_ft_calibrated.pth
```

### "Module not found"
```bash
# Install missing dependencies
pip install Flask grad-cam

# Optional (for full features):
pip install nibabel scikit-image scipy
```

### "3D reconstruction not available"
```
This is OK! The app still works without 3D.
Predictions and GradCAM will still show.
```

---

## ✅ Success Checklist

App is working if:

- [x] Server starts: `python app_flask.py`
- [x] Shows "Loading models..." with checkmarks
- [x] Can access http://localhost:5001
- [x] Upload interface appears
- [x] Can upload MRI image
- [x] Shows prediction results
- [x] Shows GradCAM heatmap (if grad-cam installed)
- [x] Shows explanation
- [x] Shows 3D brain (if atlas_brain_3d available)

---

## 🎉 Summary

**What You Have:**
1. ✅ Flask web app (deployable)
2. ✅ All your existing models (unchanged)
3. ✅ All your existing features (predictions, GradCAM, etc.)
4. ✅ New 3D reconstruction (optional, doesn't break)
5. ✅ Graceful degradation (works even if modules missing)

**What's Different:**
- Converted Streamlit → Flask (for web deployment)
- Added 3D as optional final step
- Better error handling

**What's the Same:**
- Your trained models
- Your prediction logic
- Your ensemble approach
- Your calibration
- Your GradCAM
- Your explanations

---

## 🚀 Run It Now

```bash
python app_flask.py
```

Then open: http://localhost:5001

Upload an MRI and see:
1. Predictions (your models)
2. GradCAM (your visualization)
3. Explanation (your logic)
4. 3D brain (new feature)

**Everything works together!** 🧠✨

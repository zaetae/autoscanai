# 🚀 AutoScanAI - Quick Start Guide

## ⚡ Start the App (1 Command)

```bash
streamlit run notebooks/app.py
```

Then open: **http://localhost:8501**

---

## 📋 What You Get

Upload any brain MRI image and get:

### 1. 🔍 Tumor Detection
- Prediction: glioma, meningioma, pituitary, or no tumor
- Confidence score
- All class probabilities

### 2. 🔥 GradCAM Heatmap
- Visual explanation of AI decision
- Shows which regions influenced prediction

### 3. 📊 Clinical Analysis
- Triage level (low/medium/high)
- Uncertainty estimation
- Motion detection

### 4. 💬 AI Explanation
- Medical description of findings
- LLM-generated insights

### 5. 🎮 3D Brain Visualization (NEW!)
- Multiple viewing angles (front, side, top, angled)
- 360° rotating animation
- Download NIfTI for 3D Slicer
- Professional quality renders

---

## 🎯 Quick Test

1. **Start app:** `streamlit run notebooks/app.py`
2. **Open browser:** http://localhost:8501
3. **Upload:** `data/Testing/meningioma/Te-me_0304.jpg`
4. **Wait:** ~50 seconds
5. **Scroll down** to see everything!

---

## 📥 3D Slicer Workflow

### Download NIfTI from app
Click "📥 Download 3D Brain (NIfTI)" button

### Open in 3D Slicer
1. Launch 3D Slicer (`/Applications/Slicer.app`)
2. File → Add Data
3. Select `brain_3d.nii.gz`
4. Modules → Volume Rendering
5. Click eye icon 👁️
6. Rotate and explore!

---

## 📁 Key Files

- **`notebooks/app.py`** - Main Streamlit app
- **`src/atlas_brain_3d.py`** - 3D reconstruction
- **`src/simple_3d_viewer.py`** - 3D visualization
- **`models/`** - Your trained models (3 files)

---

## ⚙️ Adjust Speed

Edit `notebooks/app.py`, line ~352:

```python
atlas_size=128  # Change to 64 for faster (less detail)
                # Change to 256 for slower (more detail)
```

---

## 🎉 That's It!

**Your complete system is ready to use!**

**URL:** http://localhost:8501  
**Test image:** `data/Testing/meningioma/Te-me_0304.jpg`  
**Processing time:** ~50 seconds  
**Features:** Predictions + GradCAM + 3D visualization + More!

---

**Enjoy your complete AutoScanAI system!** 🧠✨

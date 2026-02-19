# 🚀 AutoScanAI Streamlit App - User Guide

## ✅ App is LIVE!

**URL:** http://localhost:8501  
**Status:** Running and ready for testing  
**Started:** December 20, 2024, 10:00 PM

---

## 🎯 What This App Does

This is the **complete AutoScanAI diagnostic system** with:

1. ✅ **AI Tumor Classification** - ResNet18 model with 4 classes
2. ✅ **GradCAM Visualization** - See where the AI is looking
3. ✅ **Motion Artifact Detection** - Automatic quality check
4. ✅ **Uncertainty Estimation** - Confidence scores
5. ✅ **Triage Level Assignment** - Urgent/Routine/Monitoring
6. ✅ **Medical Report Generation** - Professional structured reports
7. ✅ **Enhanced Medical Visualization** - Annotated brain scans
8. ✅ **3D Brain + Tumor Visualization** - Reference 3D rendering

---

## 🎨 App Interface

### Main Sections

#### 1️⃣ **Sidebar - Model Selection**
Choose from 3 trained models:
- **MRI-only** (autoscanai_resnet18_best.pth)
- **Mixed dataset** (autoscanai_resnet18_mixed_best.pth)
- **Maxwell calibrated** (autoscanai_resnet18_maxwell_aug_ft_calibrated.pth) ⭐ Recommended

#### 2️⃣ **Upload Section**
- Drag & drop MRI image
- Or click "Browse files"
- Supported: JPG, PNG, JPEG

#### 3️⃣ **Results Dashboard**
After upload, you'll see:
- **Prediction** with confidence scores
- **GradCAM heatmap** showing AI attention
- **Motion artifact analysis**
- **Uncertainty metrics**
- **Triage level** (color-coded)
- **Structured medical report**

#### 4️⃣ **Enhanced Medical Visualization**
Click button to generate:
- Professional annotated brain scan
- Edge detection overlay
- Brain region segmentation
- Complete analysis summary
- Downloadable PNG

#### 5️⃣ **3D Brain + Tumor Visualization** 🎮
Click button to generate:
- GradCAM tumor localization
- Reference 3D brain from MNI152 atlas
- 3D tumor projection
- High-quality PyVista rendering
- 360° rotating GIF
- Downloadable files

---

## 🧪 How to Test

### Test 1: Basic Classification

**Steps:**
1. Open http://localhost:8501
2. Select model (Maxwell calibrated recommended)
3. Upload: `data/Testing_noisy/meningioma/Te-me_0094.jpg`
4. Wait 2-3 seconds
5. View results

**Expected:**
- ✅ Prediction: Meningioma or Pituitary (high confidence)
- ✅ GradCAM heatmap showing tumor location
- ✅ Motion artifact: Low/None
- ✅ Triage level assigned
- ✅ Report generated

---

### Test 2: Enhanced Medical Visualization

**Steps:**
1. After classification results appear
2. Scroll down to "Enhanced Medical Visualization"
3. Click "🎨 Generate Enhanced Medical Visualization"
4. Wait 5-10 seconds
5. View annotated brain scan

**Expected:**
- ✅ Professional medical image with annotations
- ✅ Edge detection overlay
- ✅ Brain region segmentation
- ✅ Complete analysis text
- ✅ Download button available

---

### Test 3: 3D Brain + Tumor Visualization 🎮

**Steps:**
1. After classification results appear
2. Scroll down to "Reference 3D Brain + Tumor Visualization"
3. Click "🚀 Generate Reference 3D Brain + Tumor"
4. Wait 60-90 seconds (this is intensive!)
5. View 3D results

**Expected:**
- ✅ Step 1/3: GradCAM tumor localization
- ✅ Step 2/3: 3D atlas brain creation
- ✅ Step 3/3: PyVista rendering
- ✅ GradCAM visualization image
- ✅ 3D brain + tumor render
- ✅ 360° rotating GIF
- ✅ Download buttons for all files

**What You'll See:**
- **GradCAM Tumor Localization:** Heatmap showing tumor location
- **Reference 3D Brain + Tumor:** High-quality 3D render
  - Semi-transparent gray brain (MNI152 atlas)
  - Solid red tumor blob (projected from 2D)
  - Professional medical lighting
- **360° Rotation:** Animated GIF showing all angles

---

## 📊 Understanding the Results

### Prediction Classes
- **Glioma:** Malignant brain tumor
- **Meningioma:** Usually benign tumor
- **No Tumor:** Healthy brain
- **Pituitary:** Pituitary gland tumor

### Confidence Scores
- **> 90%:** Very confident
- **70-90%:** Confident
- **50-70%:** Moderate confidence
- **< 50%:** Low confidence (uncertain)

### Triage Levels
- 🔴 **URGENT:** Immediate attention needed
- 🟡 **ROUTINE:** Standard follow-up
- 🟢 **MONITORING:** Observation only

### Motion Artifact Score
- **< 0.1:** Excellent quality
- **0.1-0.3:** Good quality
- **0.3-0.5:** Moderate artifacts
- **> 0.5:** Poor quality (may affect diagnosis)

---

## 🎨 Features Breakdown

### 1. AI Classification
- **Model:** ResNet18 (grayscale, 4-class)
- **Input:** 224×224 grayscale MRI
- **Output:** Class probabilities + prediction
- **Speed:** 1-3 seconds

### 2. GradCAM Visualization
- **Purpose:** Show where AI is looking
- **Method:** Gradient-weighted Class Activation Mapping
- **Output:** Heatmap overlay on original image
- **Interpretation:** Red = high attention, Blue = low attention

### 3. Motion Artifact Detection
- **Method:** Edge-based blur detection
- **Output:** Score 0-1 (0 = no motion, 1 = severe motion)
- **Use:** Quality control flag

### 4. Uncertainty Estimation
- **Method:** Predictive entropy
- **Output:** Score 0-2 (0 = certain, 2 = very uncertain)
- **Use:** Confidence assessment

### 5. Triage System
- **Input:** Prediction + confidence + motion
- **Logic:** Rule-based clinical guidelines
- **Output:** URGENT / ROUTINE / MONITORING

### 6. Medical Report
- **Format:** Structured clinical report
- **Sections:** Patient info, findings, impression, recommendations
- **Use:** Documentation and communication

### 7. Enhanced Visualization
- **Processing:** Contrast enhancement, edge detection, segmentation
- **Annotations:** Text overlays with analysis results
- **Output:** Professional medical image (PNG)
- **Speed:** 5-10 seconds

### 8. 3D Brain + Tumor
- **Step 1:** GradCAM tumor localization (10s)
- **Step 2:** 3D atlas brain + tumor projection (20s)
- **Step 3:** PyVista rendering + GIF (30s)
- **Total:** 60-90 seconds
- **Output:** Static render + rotating GIF + NIfTI volumes

---

## 🔧 Technical Details

### 3D Visualization Pipeline

**Step 1: Tumor Localization**
```python
GradCAMTumorMask → generate_tumor_mask()
- Input: 2D MRI image
- Output: Binary tumor mask (2D)
- Method: GradCAM heatmap → threshold → binary mask
- Threshold: 85th percentile
```

**Step 2: 3D Volume Generation**
```python
Reference3DBrainTumor → generate_reference_3d()
- Load MNI152 brain atlas (real brain template)
- Resample to 128×128×128
- Project 2D tumor mask into 3D volume
- Apply 3D Gaussian smoothing
- Auto-adjust tumor size (max 5% of brain)
- Generate scenarios: baseline, growth, treatment
```

**Step 3: 3D Rendering**
```python
BrainTumorRenderer → render_brain_tumor()
- Extract brain surface (marching cubes, threshold=0.5)
- Extract tumor surface (marching cubes, threshold=0.8)
- Decimate meshes for performance
- Render with PyVista:
  - Brain: Semi-transparent gray
  - Tumor: Solid red
  - Lighting: Professional medical
- Create 360° rotating GIF (36 frames)
```

---

## 📁 Output Files

### Classification Results
- Displayed in app (no files saved)

### Enhanced Visualization
- `medical_brain_analysis.png` (downloadable)

### 3D Brain + Tumor
```
results/reference_3d/streamlit_session/
├── tumor_mask/
│   ├── tumor_mask.npy
│   ├── gradcam_heatmap.npy
│   └── tumor_mask_visualization.png
├── volumes/
│   ├── atlas_brain_reference.nii.gz
│   ├── brain_mask_clean.nii.gz
│   ├── tumor_prob_volume.nii.gz
│   ├── tumor_mask_baseline.nii.gz
│   ├── tumor_mask_no_treatment.nii.gz
│   ├── tumor_mask_treatment.nii.gz
│   └── combined_brain_tumor_baseline.nii.gz
└── renders/
    ├── brain_tumor_3d.png
    └── brain_tumor_3d.gif
```

All files are downloadable via buttons in the app.

---

## ⚡ Performance

### Processing Times
| Operation | Time |
|-----------|------|
| Classification | 1-3 seconds |
| GradCAM | 1-2 seconds |
| Motion detection | < 1 second |
| Report generation | < 1 second |
| Enhanced visualization | 5-10 seconds |
| 3D brain + tumor | 60-90 seconds |

### System Requirements
- **CPU:** Any modern processor (M1/M2 recommended)
- **RAM:** 4 GB minimum, 8 GB recommended
- **GPU:** Optional (CPU mode works fine)
- **Browser:** Chrome, Firefox, Safari (latest)

---

## 🐛 Troubleshooting

### Issue: App won't load
**Solution:**
```bash
# Check if server is running
curl http://localhost:8501

# Restart if needed
# Press Ctrl+C, then:
streamlit run notebooks/app.py --server.port 8501
```

### Issue: "Module not found" error
**Solution:**
```bash
# Install missing dependencies
pip install pytorch-grad-cam
pip install pyvista
pip install nibabel
```

### Issue: 3D generation fails
**Solution:**
- Check model file exists: `models/autoscanai_resnet18_best.pth`
- Check atlas exists: `assets/atlases/MNI152_T1_1mm_brain.nii.gz`
- Ensure enough disk space (100 MB free)
- Wait full 90 seconds (don't interrupt)

### Issue: Slow performance
**Solution:**
- Close other applications
- Use smaller images (224×224 recommended)
- Skip 3D generation if not needed
- Use CPU mode (GPU not required)

### Issue: GIF not showing
**Solution:**
- Wait for full processing (90 seconds)
- Check browser supports animated GIFs
- Download GIF file and view locally

---

## 🎯 Test Scenarios

### Scenario 1: Meningioma Detection
```
Image: data/Testing_noisy/meningioma/Te-me_0094.jpg
Expected: Meningioma or Pituitary (high confidence)
Triage: ROUTINE or URGENT (depends on confidence)
3D: Tumor in center/top region
```

### Scenario 2: Glioma Detection
```
Image: data/maxwell_brain_tumor/multi_class_dataset/glioma/Orvile_glioma_882.jpg
Expected: Glioma (very high confidence ~99%)
Triage: URGENT (malignant tumor)
3D: Large tumor blob
```

### Scenario 3: No Tumor
```
Image: data/Testing_noisy/notumor/Te-no_0001.jpg (if exists)
Expected: No Tumor (high confidence)
Triage: MONITORING
3D: No tumor blob (only brain)
```

---

## 🎨 UI Features

### Color Coding
- 🔴 **Red:** Urgent, high attention areas
- 🟡 **Yellow:** Routine, moderate attention
- 🟢 **Green:** Monitoring, low attention
- 🔵 **Blue:** Information, low activation

### Interactive Elements
- **Model selector:** Dropdown in sidebar
- **File uploader:** Drag & drop or browse
- **Buttons:** Generate visualizations
- **Download buttons:** Save results
- **Expandable sections:** Click to show/hide

### Responsive Design
- Works on desktop and tablet
- Adjusts to window size
- Scrollable content
- Mobile-friendly (limited)

---

## 📚 Documentation

### Related Files
- `3D_VISUALIZATION_STATUS.md` - 3D system overview
- `COMPREHENSIVE_TEST_REPORT.md` - Test results
- `WEB_APP_TEST_GUIDE.md` - Flask app guide
- `APP_QUICK_START.md` - Flask quick start

### Code Structure
```
notebooks/app.py
├── Imports & setup
├── Model loading functions
├── Prediction functions
├── GradCAM functions
├── Motion detection
├── Uncertainty estimation
├── Triage system
├── Report generation
├── Enhanced visualization
└── 3D brain + tumor
```

---

## 🚀 Advanced Usage

### Custom Model
To use your own model:
1. Place model file in `models/` folder
2. Update model path in sidebar
3. Ensure model architecture matches (ResNet18, 1-channel, 4-class)

### Batch Processing
To process multiple images:
1. Upload first image
2. View results
3. Upload next image (results will update)
4. Repeat

### Export Results
All results can be exported:
- **Reports:** Copy text from app
- **Images:** Download button
- **3D files:** Download NIfTI volumes
- **GIF:** Download rotating animation

---

## 🎉 Success Indicators

### You'll know it's working when:
1. ✅ App loads at http://localhost:8501
2. ✅ Sidebar shows model selector
3. ✅ File uploader accepts images
4. ✅ Prediction appears within 3 seconds
5. ✅ GradCAM heatmap overlays correctly
6. ✅ Triage level assigned with color
7. ✅ Report generates automatically
8. ✅ Enhanced viz button works
9. ✅ 3D generation completes (90s)
10. ✅ All downloads work

---

## 🛑 Stop the App

When you're done:
```bash
# Press Ctrl+C in the terminal
# Or kill the process:
lsof -ti:8501 | xargs kill -9
```

---

## 🎯 Summary

**Your AutoScanAI Streamlit app is fully operational!**

✅ **URL:** http://localhost:8501  
✅ **Features:** 8 complete diagnostic tools  
✅ **Models:** 3 trained ResNet18 models  
✅ **Visualization:** 2D + 3D with GradCAM  
✅ **Reports:** Professional medical documentation  
✅ **3D Rendering:** Reference brain + tumor with PyVista  

**This is the complete AutoScanAI diagnostic system!** 🧠✨

Upload an MRI image and explore all the features!

---

**Last Updated:** December 20, 2024, 10:05 PM  
**Status:** Ready for testing  
**Enjoy!** 🎉

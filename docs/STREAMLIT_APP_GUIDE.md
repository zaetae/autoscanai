# 🎨 AutoScanAI Streamlit App - Complete Guide

**Unified two-stage pipeline: Classification + Optional 3D Reconstruction**

---

## 📋 Overview

The Streamlit app combines the original classification pipeline with the new AutoScanOrchestrator for 3D reconstruction, providing a comprehensive brain tumor analysis workflow.

### What This App Does

**Stage 1: Classification & Explainability (Original Features)**
- Upload brain MRI slice (JPG/PNG)
- Motion artifact detection and correction
- Ensemble classification with 3 ResNet-18 models (MRI, Mixed, Maxwell)
- Temperature-scaled calibrated confidence scores
- Grad-CAM attention visualization
- Predictive entropy uncertainty quantification
- Automated triage level computation
- Structured medical report generation
- LLM-generated technical explanation

**Stage 2: 3D Reconstruction (New AutoScanOrchestrator)**
- ResNet-50 primary segmentation model
- Optional MedSAM refinement for better boundaries
- Dual volume backends:
  - **Heuristic (default)** - Fast, deterministic, depth-based
  - **Diffusion (demo)** - Synthetic AI-generated slices
- 3D volume generation (brain + tumor)
- Mesh export (OBJ format)
- NIfTI medical format export
- Full explainability and provenance tracking

---

## 🚀 Quick Start

### Installation

```bash
# Navigate to project directory
cd /Users/zeinebturki/AutoScanAI

# Install core dependencies
pip install -r requirements.txt

# Install Streamlit
pip install streamlit

# Optional: Install diffusion backend (for demo mode)
pip install diffusers transformers accelerate safetensors
```

### Run the App

```bash
streamlit run app_streamlit.py
```

The app will automatically open in your browser at `http://localhost:8501`

---

## 📖 User Guide

### Stage 1: Classification

#### Step 1: Upload Image

1. Click "Browse files" or drag-and-drop an MRI image
2. Supported formats: JPG, JPEG, PNG
3. Image should be an axial brain MRI slice

#### Step 2: Motion Detection

- System automatically detects motion artifacts
- If detected, motion correction is applied
- Corrected image is used for prediction
- Motion flag is included in triage report

#### Step 3: View Classification Results

**Prediction Display:**
- Tumor type: glioma, meningioma, notumor, or pituitary
- Calibrated confidence score
- Class probabilities for all 4 classes

**Explainability:**
- Grad-CAM attention map shows where AI is looking
- Side-by-side comparison with original image
- Download button for Grad-CAM overlay

**Triage & Report:**
- Triage level: Low, Medium, High, or Critical
- Predictive entropy (uncertainty measure)
- Detailed auto-generated report:
  - Findings
  - Impression
  - Recommendation

**AI Explanation:**
- LLM-generated technical explanation
- Considers tumor type, confidence, and motion

### Stage 2: 3D Reconstruction (Optional)

#### Step 1: Configure Options

**Left Column:**
- **Use MedSAM Refinement** - Checkbox
  - Enables better tumor boundary detection
  - Requires `transformers` library
  - Falls back to ResNet-50 if fails
  - Slower but more accurate
- **MedSAM Model ID** - Text input (if MedSAM enabled)
  - Default: `wanglab/medsam-vit-base`
  - HuggingFace model identifier
- **Number of 3D Slices** - Slider (4-32)
  - More slices = better 3D model
  - More slices = longer processing time
  - Recommended: 16 for balance

**Right Column:**
- **Volume Generation Backend** - Dropdown
  - **heuristic** (default) - Fast, deterministic, depth-based
  - **diffusion** (demo) - Synthetic AI-generated slices
- **Diffusion Model ID** - Text input (if diffusion selected)
  - Default: `hf-internal-testing/tiny-stable-diffusion-pipe`
  - Use tiny model for faster demo
  - Full models are VERY slow on CPU
- **Export 3D Meshes** - Checkbox
  - Generates OBJ files for 3D visualization
  - Can be opened in Blender, MeshLab, etc.

#### Step 2: Run Reconstruction

1. Click "🚀 Run 3D Reconstruction" button
2. Wait 1-3 minutes for processing
3. Progress messages show current step

#### Step 3: View Results

**Status & Warnings:**
- Success, Partial, or Failed status
- List of any warnings (e.g., MedSAM fallback, diffusion fallback)
- Synthetic volume warning if diffusion used

**Model Information:**
- Primary Model: Always ResNet-50
- Segmentation Source: resnet50 or medsam
- Volume Backend: heuristic or diffusion
- Processing time and device used (CPU/GPU)

**2D Visualizations:**
- Tumor mask from ResNet-50 segmentation
- GradCAM attention map from ResNet-50
- Depth map for 3D reconstruction

**3D Downloads:**
- Brain Volume (NIfTI) - For 3D Slicer, ITK-SNAP
- Tumor Volume (NIfTI) - For medical imaging software
- Brain Mesh (OBJ) - For 3D visualization tools
- Tumor Mesh (OBJ) - For 3D visualization tools
- Diffusion Metadata (JSON) - If diffusion mode used

**Explainability:**
- Bounding box source (gradcam)
- Segmentation source (resnet50 or medsam)
- Volume source (heuristic or diffusion)
- Full metadata JSON

---

## ⚙️ Configuration Options Explained

### MedSAM Refinement

**What it does:**
- Uses Vision Transformer model for better tumor boundaries
- Refines ResNet-50 segmentation
- Particularly useful for unclear boundaries

**When to use:**
- Tumor boundaries are unclear
- Want highest quality segmentation
- Have time for slower processing

**When to skip:**
- Quick demo needed
- ResNet-50 segmentation is sufficient
- `transformers` library not installed

**Fallback behavior:**
- If MedSAM fails, automatically uses ResNet-50
- Warning displayed but processing continues
- No data loss

### Volume Backend: Heuristic vs Diffusion

#### Heuristic (Recommended)

**Characteristics:**
- Fast (30-60 seconds)
- Deterministic (same input = same output)
- Depth-based reconstruction
- Uses real MRI data patterns
- No external dependencies

**How it works:**
- Estimates depth from 2D image
- Generates slices using depth map
- Interpolates between slices
- Creates smooth 3D volume

**Best for:**
- Production use
- Reproducible results
- Fast processing
- Real analysis

#### Diffusion (Demo Only)

**Characteristics:**
- Slow (2-3 min GPU, 20+ min CPU)
- Generates synthetic slices
- AI "imagines" adjacent slices
- Clearly labeled as synthetic
- Requires diffusers library

**How it works:**
- Uses Stable Diffusion model
- Generates slices based on input
- Creates synthetic 3D volume
- Saves metadata with warnings

**Best for:**
- Educational demos
- Visualization purposes
- Understanding AI capabilities
- NOT for real analysis

**⚠️ CRITICAL WARNING:**
- Diffusion generates SYNTHETIC data
- NOT real MRI slices
- NOT suitable for medical decisions
- Clearly labeled in all outputs

### Number of Slices

**Impact:**
- More slices = smoother 3D model
- More slices = longer processing time
- More slices = larger file sizes

**Recommendations:**
- **4-8 slices** - Quick demo, basic visualization
- **16 slices** - Balanced quality/speed (recommended)
- **24-32 slices** - High quality, slower processing

**Processing time (heuristic, CPU):**
- 8 slices: ~30-45 seconds
- 16 slices: ~45-75 seconds
- 32 slices: ~90-120 seconds

### Mesh Export

**What it does:**
- Generates 3D mesh files (OBJ format)
- Separate meshes for brain and tumor
- Can be opened in 3D software

**File formats:**
- OBJ - Wavefront object file
- Contains vertices and faces
- Standard 3D format

**Use cases:**
- 3D visualization in Blender
- Import into Unity/Unreal
- 3D printing (educational models)
- Presentations and demos

---

## 🎯 Usage Scenarios

### Scenario 1: Quick Classification Only

**Goal:** Fast tumor type prediction

**Steps:**
1. Upload MRI image
2. Wait 5-10 seconds
3. View prediction and Grad-CAM
4. Done - skip 3D reconstruction

**Time:** ~10 seconds

### Scenario 2: Full Analysis with Fast 3D

**Goal:** Complete analysis with 3D visualization

**Steps:**
1. Upload MRI image
2. View classification results
3. Configure 3D options:
   - MedSAM: OFF
   - Backend: heuristic
   - Slices: 8
   - Meshes: ON
4. Run 3D reconstruction
5. Download NIfTI and OBJ files

**Time:** ~1 minute total

### Scenario 3: High-Quality Segmentation

**Goal:** Best possible tumor boundaries

**Steps:**
1. Upload MRI image
2. View classification results
3. Configure 3D options:
   - MedSAM: ON
   - Backend: heuristic
   - Slices: 16
   - Meshes: ON
4. Run 3D reconstruction
5. Download all outputs

**Time:** ~2 minutes total

### Scenario 4: Educational Demo (Diffusion)

**Goal:** Show AI capabilities (synthetic)

**Steps:**
1. Upload MRI image
2. View classification results
3. Configure 3D options:
   - MedSAM: OFF
   - Backend: diffusion
   - Model: tiny-stable-diffusion-pipe
   - Slices: 4 (keep low!)
   - Meshes: ON
4. Run 3D reconstruction
5. Show synthetic volume warnings
6. Explain limitations

**Time:** ~3-5 minutes (GPU required)

---

## 🔍 Understanding the Results

### Classification Confidence

**Calibrated Scores:**
- Adjusted using temperature scaling
- More reliable than raw probabilities
- Accounts for model overconfidence

**Interpretation:**
- **>0.8** - High confidence
- **0.6-0.8** - Medium confidence
- **<0.6** - Low confidence, uncertain

### Predictive Entropy

**What it measures:**
- Uncertainty in prediction
- Higher entropy = more uncertain
- Lower entropy = more confident

**Interpretation:**
- **<0.5** - Low uncertainty
- **0.5-1.0** - Medium uncertainty
- **>1.0** - High uncertainty

### Triage Levels

**Low:**
- High confidence (>0.8)
- Low uncertainty
- No motion artifacts
- Routine follow-up

**Medium:**
- Medium confidence (0.6-0.8)
- Medium uncertainty
- Possible motion artifacts
- Additional imaging recommended

**High:**
- Low confidence (<0.6)
- High uncertainty
- Motion artifacts present
- Urgent additional imaging

**Critical:**
- Very low confidence
- Very high uncertainty
- Severe motion artifacts
- Immediate expert review

### 3D Reconstruction Status

**Success:**
- All components completed
- All outputs available
- No degraded features

**Partial:**
- Core processing completed
- Some features degraded
- Check warnings for details
- Outputs still usable

**Failed:**
- Processing could not complete
- Check error message
- Classification still available

---

## 📥 Working with Outputs

### NIfTI Files (.nii.gz)

**What they are:**
- Medical imaging standard format
- 3D volumetric data
- Compressed with gzip

**How to open:**
- **3D Slicer** (free, cross-platform)
- **ITK-SNAP** (free, medical imaging)
- **FSLeyes** (free, neuroimaging)
- **MATLAB** (with NIfTI toolbox)
- **Python** (with nibabel)

**Use cases:**
- Medical image analysis
- Volumetric measurements
- Integration with clinical software
- Research and education

### OBJ Files (.obj)

**What they are:**
- 3D mesh format
- Vertices and faces
- Standard 3D format

**How to open:**
- **Blender** (free, 3D modeling)
- **MeshLab** (free, mesh processing)
- **3D Viewer** (Windows built-in)
- **Preview** (macOS built-in)
- **Online viewers** (3dviewer.net)

**Use cases:**
- 3D visualization
- Educational presentations
- 3D printing (educational models)
- Animation and rendering

### Metadata JSON

**What it contains:**
- Processing parameters
- Model information
- Warnings and disclaimers
- Synthetic volume flags
- Provenance information

**Use cases:**
- Reproducibility
- Audit trail
- Research documentation
- Understanding processing

---

## ⚠️ Important Disclaimers

### Medical Disclaimer

**This app is NOT:**
- ❌ FDA-approved
- ❌ CE-marked
- ❌ Validated for clinical use
- ❌ A medical device
- ❌ A substitute for professional diagnosis

**This app IS:**
- ✅ A research tool
- ✅ An educational platform
- ✅ A visualization system
- ✅ A demonstration of AI capabilities

**Always:**
- Consult qualified healthcare professionals
- Use proper clinical imaging protocols
- Follow established medical guidelines
- Treat outputs as research/educational only

### 3D Reconstruction Disclaimer

**Important Limitations:**
- Reconstructs 3D from single 2D slice
- NOT patient-specific volumetric data
- NOT based on full 3D MRI scan
- Reference visualization only

**For true 3D reconstruction:**
- Full 3D MRI scan required
- Multiple slices at different depths
- Proper medical imaging protocol
- Clinical-grade reconstruction software

### Diffusion Mode Disclaimer

**🔴 CRITICAL: SYNTHETIC DATA**

When diffusion mode is used:
- AI generates synthetic slices
- NOT real MRI data
- Based on learned patterns
- For demonstration only

**DO NOT:**
- Use for medical decisions
- Share as real medical data
- Make measurements from synthetic volumes
- Rely on synthetic data for analysis

**DO:**
- Clearly label as synthetic
- Use for educational purposes
- Understand AI limitations
- Prefer heuristic mode for real use

---

## 🐛 Troubleshooting

### Issue: Models not loading

**Error:** "Failed to load model" or "Connection timeout"

**Solution:**
1. Check internet connection (first-time download)
2. Models download from HuggingFace (~500MB)
3. Wait 2-3 minutes for download
4. Check firewall settings
5. Verify disk space available

### Issue: MedSAM fails

**Error:** "MedSAM refinement failed"

**Solution:**
1. Install transformers: `pip install transformers`
2. Check internet connection (model download)
3. System automatically falls back to ResNet-50
4. Processing continues successfully
5. Warning displayed but no data loss

### Issue: Diffusion extremely slow

**Symptom:** Processing takes 20+ minutes

**Solution:**
1. Use GPU if available (10-20x faster)
2. Use tiny model: `hf-internal-testing/tiny-stable-diffusion-pipe`
3. Reduce slices to 2-4
4. Or use heuristic mode instead (much faster)
5. Diffusion on CPU not recommended

### Issue: Out of memory

**Error:** "CUDA out of memory" or "MemoryError"

**Solution:**
1. Reduce number of slices
2. Close other applications
3. Use CPU instead of GPU
4. Disable mesh export
5. Use heuristic instead of diffusion

### Issue: Streamlit connection error

**Error:** "Connection refused" or "Cannot connect"

**Solution:**
1. Check if app is running: `streamlit run app_streamlit.py`
2. Verify port 8501 is not in use
3. Try different port: `streamlit run app_streamlit.py --server.port 8502`
4. Check firewall settings
5. Try localhost: `http://localhost:8501`

### Issue: Upload fails

**Error:** "Failed to process image"

**Solution:**
1. Verify file format (JPG, PNG only)
2. Check file size (<16MB)
3. Ensure image is grayscale or RGB
4. Try different image
5. Check file permissions

---

## 🎓 Educational Use

### For Students

**Learning Objectives:**
- Understand ensemble classification
- Learn about calibrated confidence
- Explore Grad-CAM explainability
- See 3D reconstruction from 2D
- Compare different AI models

**Activities:**
1. Test multiple MRI images
2. Compare ResNet-50 vs MedSAM
3. Analyze Grad-CAM attention patterns
4. Explore heuristic vs diffusion
5. Measure processing times

### For Researchers

**Research Applications:**
- Rapid prototyping
- Model comparison
- Visualization for papers
- Educational demonstrations
- Baseline comparisons

**Data Collection:**
- Export all outputs
- Save metadata
- Track parameters
- Document results

### For Educators

**Teaching Points:**
- AI in healthcare
- Ensemble methods
- Calibration importance
- Explainable AI
- 3D reconstruction
- Synthetic data ethics

**Demo Scenarios:**
1. Show classification pipeline
2. Explain Grad-CAM attention
3. Demonstrate 3D reconstruction
4. Compare backends
5. Discuss limitations

---

## 🚀 Performance Tips

### For Faster Processing

**Classification:**
- Already optimized (~5-10 seconds)
- Uses CPU by default
- GPU not significantly faster for this stage

**3D Reconstruction:**
- Use heuristic backend (not diffusion)
- Reduce number of slices (8 instead of 16)
- Disable mesh export if not needed
- Use GPU if available
- Close other applications

### For Better Quality

**Classification:**
- Use high-quality input images
- Ensure proper MRI slice orientation
- Check for motion artifacts
- Use appropriate contrast

**3D Reconstruction:**
- Enable MedSAM refinement
- Use more slices (16-32)
- Enable mesh export
- Use heuristic backend (deterministic)
- Verify input image quality

---

## 📚 Additional Resources

### Documentation

- **Technical Architecture**: `docs/RESNET50_VALIDATION_AND_APP_ARCHITECTURE.md`
- **User Guide**: `docs/USER_GUIDE_NON_TECHNICAL.md`
- **Flask App Guide**: `docs/FLASK_APP_GUIDE.md`
- **3D Reconstruction**: `docs/3D_RECONSTRUCTION_GUIDE.md`
- **Demo Runbook**: `DEMO_RUNBOOK.md`

### Code Examples

- **AutoScanOrchestrator**: `src/app_orchestrator.py`
- **Streamlit App**: `app_streamlit.py`
- **Flask App**: `app.py`

### External Tools

- **3D Slicer**: https://www.slicer.org/
- **ITK-SNAP**: http://www.itksnap.org/
- **Blender**: https://www.blender.org/
- **MeshLab**: https://www.meshlab.net/

---

## ✅ Quick Reference

### Start App
```bash
streamlit run app_streamlit.py
```

### Fast Demo (Classification Only)
1. Upload image
2. View results
3. Done (~10 seconds)

### Full Demo (Classification + 3D)
1. Upload image
2. View classification
3. Configure: Heuristic, 8 slices
4. Run 3D reconstruction
5. Download outputs (~1 minute)

### High-Quality Demo
1. Upload image
2. View classification
3. Configure: MedSAM ON, Heuristic, 16 slices
4. Run 3D reconstruction
5. Download all outputs (~2 minutes)

### Educational Demo (Synthetic)
1. Upload image
2. View classification
3. Configure: Diffusion, 4 slices
4. Run 3D reconstruction
5. Show warnings
6. Explain limitations (~3-5 minutes, GPU required)

---

**Version:** 1.0  
**Last Updated:** 2025-12-31  
**App Type:** Streamlit Interactive Web App  
**Default Port:** 8501  

**Remember: AutoScanAI is a research and educational tool. Always consult healthcare professionals for medical decisions.**

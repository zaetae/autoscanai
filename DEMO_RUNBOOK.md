# 🚀 AutoScanAI Flask App - Demo Runbook

**Complete step-by-step guide for running and demonstrating the AutoScanAI web application**

---

## 📋 What This App Does

**Original Purpose:**
Upload a brain MRI slice → Get tumor detection/segmentation + explainability outputs + 3D reconstruction visualization and downloads.

**Core Pipeline:**
1. **Tumor Detection & Segmentation** - ResNet-50 CNN identifies and segments brain tumors
2. **Explainability** - GradCAM attention maps show where the AI is looking
3. **3D Reconstruction** - Generates 3D brain and tumor volumes from single 2D slice
4. **Mesh Export** - Creates downloadable 3D models (OBJ format)
5. **Medical Format Export** - NIfTI volumes for clinical software (3D Slicer, ITK-SNAP)

**New Architecture:**
- **AutoScanOrchestrator** - Single entry point that coordinates all processing
- **ResNet-50** - PRIMARY model (always used, never removed)
- **MedSAM** - Optional refinement for better tumor boundaries (falls back to ResNet-50)
- **Dual Volume Backends**:
  - **Heuristic (Default)** - Fast, deterministic, depth-based reconstruction
  - **Diffusion (Demo)** - AI-generated synthetic slices (clearly labeled as synthetic)

---

## 1️⃣ Prerequisites

### System Requirements

- **Python**: 3.8 or higher
- **OS**: macOS, Linux, or Windows
- **RAM**: 4GB minimum (8GB recommended)
- **Storage**: 2GB free space for models
- **GPU**: Optional (10x faster processing, but CPU works fine)

### Python Environment

```bash
# Check Python version
python --version  # Should be 3.8+

# Recommended: Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

---

## 2️⃣ Installation & Setup

### Install Dependencies

```bash
# Core dependencies (required)
pip install -r requirements.txt

# Optional: Diffusion backend (for demo mode only)
pip install diffusers transformers accelerate safetensors
```

### Verify Installation

```bash
# Check if Flask is installed
python -c "import flask; print(f'Flask {flask.__version__} installed')"

# Check if PyTorch is installed
python -c "import torch; print(f'PyTorch {torch.__version__} installed')"

# Check if test images exist
ls -lh uploads/*.jpg
```

**Expected output:**
```
Flask 2.x.x installed
PyTorch 2.x.x installed
uploads/BT-MRI_Test_GL_2.jpg
uploads/BT-MRI_Test_GL_6.jpg
...
```

---

## 3️⃣ Start the Server

### Command

```bash
python app.py
```

### Expected Output

```
================================================================================
🧠 3D BRAIN RECONSTRUCTION WEB APP
================================================================================

Starting server...
Open your browser and go to: http://localhost:5001

Press Ctrl+C to stop the server
================================================================================

[App] Initializing AutoScanOrchestrator...
[App] Orchestrator ready on device: cpu
 * Serving Flask app 'app'
 * Debug mode: on
 * Running on http://127.0.0.1:5001
```

**Note:** First-time startup may take 1-2 minutes to download models from HuggingFace.

### Verify Server is Running

```bash
# In a new terminal
curl http://localhost:5001/
```

Should return HTML content (the analyze.html page).

---

## 4️⃣ Open the UI

### URL

**Main Interface:** http://localhost:5001/

This loads the `analyze.html` template with the upload form.

### What You'll See

- **Header**: "🧠 AutoScanAI - Brain MRI Analysis & 3D Reconstruction"
- **Disclaimer Banner**: ⚠️ IMPORTANT DISCLAIMER (yellow box)
- **Upload Section**: Drag-and-drop or click to upload
- **Options Section**: Checkboxes and dropdowns for processing options
- **Analyze Button**: Starts processing (disabled until file selected)

---

## 5️⃣ UI Demo Steps

### Demo 1: Fast Safe Demo (Recommended First Demo)

**Configuration:**
- ✅ Upload: `uploads/BT-MRI_Test_GL_2.jpg`
- ❌ Use MedSAM: **Unchecked** (faster)
- 📊 3D Mode: **Fast (Heuristic)** - Recommended
- 🔢 Number of Slices: **8** (faster for demo)
- ✅ Export Meshes: **Checked**

**Steps:**
1. Click the upload box or drag an MRI image
2. Select `uploads/BT-MRI_Test_GL_2.jpg`
3. Keep default options (MedSAM off, Heuristic mode)
4. Change slices to 8 for faster processing
5. Click "Analyze MRI Scan"
6. Wait 30-60 seconds (CPU) or 5-10 seconds (GPU)

**Expected Results:**
- ✓ Status: Success
- Model: ResNet-50
- Segmentation: resnet50
- Volume Backend: heuristic
- Processing Time: ~30-60s (CPU)
- Outputs:
  - Tumor mask overlay (PNG)
  - GradCAM attention map (PNG)
  - Depth map (PNG)
  - Brain 3D volume (NIfTI)
  - Tumor 3D volume (NIfTI)
  - Brain mesh (OBJ)
  - Tumor mesh (OBJ)

### Demo 2: Advanced Demo (Better Segmentation)

**Configuration:**
- ✅ Upload: `uploads/BT-MRI_Test_GL_2.jpg`
- ✅ Use MedSAM: **Checked** (better boundaries)
- 📊 3D Mode: **Fast (Heuristic)**
- 🔢 Number of Slices: **16**
- ✅ Export Meshes: **Checked**

**Steps:**
1. Upload the same image
2. **Check** "Use MedSAM (Better tumor boundary detection)"
3. Keep Heuristic mode
4. Set slices to 16
5. Click "Analyze MRI Scan"
6. Wait 1-2 minutes (CPU) or 15-30 seconds (GPU)

**Expected Results:**
- ✓ Status: Success
- Model: ResNet-50 (primary)
- Segmentation: **medsam** (if successful) or **resnet50** (fallback)
- Volume Backend: heuristic
- Processing Time: ~1-2min (CPU)
- ⚠️ Warning: May show "MedSAM refinement applied" or "MedSAM failed, using ResNet-50"

### Demo 3: Diffusion Demo (SYNTHETIC - GPU Recommended)

**⚠️ WARNING:** This mode generates SYNTHETIC data for visualization only!

**Configuration:**
- ✅ Upload: `uploads/BT-MRI_Test_GL_2.jpg`
- ❌ Use MedSAM: **Unchecked**
- 📊 3D Mode: **Demo (Diffusion) - Synthetic, for visualization only**
- 🔢 Number of Slices: **4** (keep low!)
- ✅ Export Meshes: **Checked**

**Steps:**
1. Upload the image
2. Keep MedSAM off
3. **Select** "Demo (Diffusion)" from dropdown
4. **Set slices to 4** (diffusion is VERY slow on CPU)
5. Click "Analyze MRI Scan"
6. Wait 2-3 minutes (GPU) or 20+ minutes (CPU)

**Expected Results:**
- ✓ Status: Success or Partial
- Model: ResNet-50 (primary)
- Volume Backend: **diffusion** or **heuristic** (fallback)
- 🔴 **SYNTHETIC VOLUME WARNING**: Prominently displayed
- Additional file: `*_diffusion_metadata.json` with warnings
- ⚠️ Multiple warnings about synthetic data

**CPU Warning:** Diffusion on CPU is EXTREMELY slow (20+ minutes for 4 slices). Only demo on GPU or use tiny model.

---

## 6️⃣ API Demo Steps

### Demo Command 1: Basic Analysis (ResNet-50 + Heuristic)

**Fast, deterministic, safe for demos**

```bash
curl -X POST http://localhost:5001/api/analyze \
  -F "file=@uploads/BT-MRI_Test_GL_2.jpg" \
  -F "use_medsam=false" \
  -F "volume_backend=heuristic" \
  -F "num_slices=8" \
  -F "export_meshes=true" \
  | python3 -m json.tool
```

**Expected Response:**
```json
{
  "status": "success",
  "warnings": [],
  "disclaimer": "⚠️ RESEARCH/VISUALIZATION ONLY - NOT FOR CLINICAL DIAGNOSIS",
  "model_info": {
    "primary_model": "ResNet-50",
    "primary_checkpoint": "ResNet-50",
    "medsam_used": false,
    "diffusion_used": false,
    "volume_backend": "heuristic"
  },
  "explainability": {
    "bbox_source": "gradcam",
    "segmentation_source": "resnet50",
    "volume_source": "heuristic"
  },
  "performance": {
    "inference_time_ms": 45230.5,
    "device_used": "cpu"
  },
  "outputs": {
    "uploaded_image": "/static/uploads/BT-MRI_Test_GL_2_1735639200.jpg",
    "tumor_mask_2d": "/static/results/BT-MRI_Test_GL_2_1735639200/tumor_mask_2d.png",
    "gradcam_heatmap": "/static/results/BT-MRI_Test_GL_2_1735639200/gradcam_heatmap.png",
    "brain_nii": "/static/results/BT-MRI_Test_GL_2_1735639200/BT-MRI_Test_GL_2_brain_3d.nii.gz",
    "tumor_nii": "/static/results/BT-MRI_Test_GL_2_1735639200/BT-MRI_Test_GL_2_tumor_3d.nii.gz",
    "brain_mesh": "/static/results/BT-MRI_Test_GL_2_1735639200/BT-MRI_Test_GL_2_brain.obj",
    "tumor_mesh": "/static/results/BT-MRI_Test_GL_2_1735639200/BT-MRI_Test_GL_2_tumor.obj"
  },
  "scan_id": "BT-MRI_Test_GL_2_1735639200"
}
```

### Demo Command 2: Advanced Analysis (ResNet-50 + MedSAM + Heuristic)

**Better segmentation, slightly slower**

```bash
curl -X POST http://localhost:5001/api/analyze \
  -F "file=@uploads/BT-MRI_Test_GL_2.jpg" \
  -F "use_medsam=true" \
  -F "medsam_model_id=wanglab/medsam-vit-base" \
  -F "volume_backend=heuristic" \
  -F "num_slices=16" \
  -F "export_meshes=true" \
  | python3 -m json.tool
```

**Expected Response:**
```json
{
  "status": "success",
  "warnings": [
    "MedSAM refinement applied for better boundary detection"
  ],
  "model_info": {
    "primary_model": "ResNet-50",
    "medsam_used": true,
    "segmentation_source": "medsam"
  }
}
```

**Or if MedSAM fails (graceful fallback):**
```json
{
  "status": "partial",
  "warnings": [
    "MedSAM refinement failed, using ResNet-50 segmentation"
  ],
  "model_info": {
    "primary_model": "ResNet-50",
    "medsam_used": false,
    "segmentation_source": "resnet50"
  }
}
```

### Demo Command 3: Diffusion Demo (SYNTHETIC - Use Tiny Model)

**⚠️ SYNTHETIC VOLUME - Demo purposes only**

```bash
curl -X POST http://localhost:5001/api/analyze \
  -F "file=@uploads/BT-MRI_Test_GL_2.jpg" \
  -F "use_medsam=false" \
  -F "volume_backend=diffusion" \
  -F "diffusion_model_id=hf-internal-testing/tiny-stable-diffusion-pipe" \
  -F "num_slices=4" \
  -F "export_meshes=true" \
  | python3 -m json.tool
```

**Expected Response:**
```json
{
  "status": "success",
  "warnings": [
    "🔴 SYNTHETIC VOLUME: Generated by AI for demo purposes. NOT real MRI data. DO NOT use for medical decisions."
  ],
  "synthetic_volume": true,
  "model_info": {
    "primary_model": "ResNet-50",
    "diffusion_used": true,
    "volume_backend": "diffusion"
  },
  "explainability": {
    "volume_source": "diffusion"
  },
  "outputs": {
    "diffusion_metadata": "/static/results/.../diffusion_metadata.json"
  }
}
```

**Or if diffusion fails (graceful fallback):**
```json
{
  "status": "partial",
  "warnings": [
    "Diffusion backend unavailable, falling back to heuristic"
  ],
  "model_info": {
    "diffusion_used": false,
    "volume_backend": "heuristic"
  },
  "explainability": {
    "volume_source": "heuristic"
  }
}
```

### Demo Command 4: Using Test Script

**Run all tests automatically:**

```bash
./scripts/test_api.sh
```

This runs 3 tests:
1. Basic (ResNet-50 + Heuristic)
2. Advanced (ResNet-50 + MedSAM + Heuristic)
3. Diffusion Demo (Synthetic)

---

## 7️⃣ Output Verification

### Where Files Are Saved

**Upload Location:**
```
static/uploads/
├── BT-MRI_Test_GL_2_1735639200.jpg  (timestamped)
├── BT-MRI_Test_GL_6_1735639201.jpg
└── ...
```

**Results Location:**
```
static/results/
└── BT-MRI_Test_GL_2_1735639200/     (scan_id folder)
    ├── tumor_mask_2d.png            (2D segmentation)
    ├── gradcam_heatmap.png          (AI attention map)
    ├── depth_map.png                (depth estimation)
    ├── BT-MRI_Test_GL_2_brain_3d.nii.gz    (3D brain volume)
    ├── BT-MRI_Test_GL_2_tumor_3d.nii.gz    (3D tumor volume)
    ├── BT-MRI_Test_GL_2_brain.obj          (3D brain mesh)
    ├── BT-MRI_Test_GL_2_tumor.obj          (3D tumor mesh)
    └── BT-MRI_Test_GL_2_diffusion_metadata.json  (if diffusion used)
```

### Access Files in Browser

**View Images:**
```
http://localhost:5001/static/results/BT-MRI_Test_GL_2_1735639200/tumor_mask_2d.png
http://localhost:5001/static/results/BT-MRI_Test_GL_2_1735639200/gradcam_heatmap.png
```

**Download Files:**
```
http://localhost:5001/static/results/BT-MRI_Test_GL_2_1735639200/BT-MRI_Test_GL_2_brain_3d.nii.gz
http://localhost:5001/static/results/BT-MRI_Test_GL_2_1735639200/BT-MRI_Test_GL_2_brain.obj
```

### Verify Files Were Created

```bash
# List all results
ls -lh static/results/*/

# Check specific scan
ls -lh static/results/BT-MRI_Test_GL_2_1735639200/

# View image in terminal (if imgcat installed)
imgcat static/results/BT-MRI_Test_GL_2_1735639200/tumor_mask_2d.png
```

### Open 3D Models

**OBJ files can be opened in:**
- Blender (free, cross-platform)
- MeshLab (free, cross-platform)
- 3D Viewer (Windows built-in)
- Preview (macOS built-in)
- Online: https://3dviewer.net/

**NIfTI files can be opened in:**
- 3D Slicer (free, medical imaging software)
- ITK-SNAP (free, medical imaging software)
- FSLeyes (free, neuroimaging viewer)

---

## 8️⃣ Confirm ResNet-50 is Being Used

### Method 1: Check API Response

Look for `model_info` in the JSON response:

```json
{
  "model_info": {
    "primary_model": "ResNet-50",
    "primary_checkpoint": "ResNet-50"
  }
}
```

**✅ MUST ALWAYS SAY "ResNet-50"**

### Method 2: Check Server Logs

When processing starts, you'll see:

```
[Orchestrator] Loading ResNet-50 model...
[Orchestrator] ResNet-50 loaded successfully
[Orchestrator] Running ResNet-50 inference...
```

### Method 3: Check Explainability

```json
{
  "explainability": {
    "bbox_source": "gradcam",
    "segmentation_source": "resnet50"
  }
}
```

- `bbox_source: "gradcam"` - Bounding box from ResNet-50 GradCAM
- `segmentation_source: "resnet50"` - Segmentation from ResNet-50
- `segmentation_source: "medsam"` - MedSAM refinement (still uses ResNet-50 bbox)

### Method 4: Check UI Results

In the web interface, under "Model Information":
- **Primary Model:** ResNet-50 ✓
- **Segmentation:** resnet50 or medsam
- **Volume Backend:** heuristic or diffusion

---

## 9️⃣ Safety Disclaimers

### UI Banner (Yellow Box)

```
⚠️ IMPORTANT DISCLAIMER: This is a research and visualization tool ONLY. 
It is NOT approved for clinical diagnosis or treatment decisions. 
Always consult qualified healthcare professionals for medical advice.
```

### API Response Disclaimer Field

```json
{
  "disclaimer": "⚠️ RESEARCH/VISUALIZATION ONLY - NOT FOR CLINICAL DIAGNOSIS"
}
```

### Synthetic Volume Warning (Diffusion Mode)

**UI Display:**
```
🔴 SYNTHETIC VOLUME: Generated by AI for demo purposes. 
NOT real MRI data. DO NOT use for medical decisions.
```

**API Response:**
```json
{
  "synthetic_volume": true,
  "warnings": [
    "🔴 SYNTHETIC VOLUME: Generated by AI for demo purposes. NOT real MRI data. DO NOT use for medical decisions."
  ]
}
```

### Presentation Talking Points

**When Demoing:**
1. "This is a research and educational tool, not for clinical use"
2. "ResNet-50 is our primary, proven model for tumor segmentation"
3. "MedSAM is optional refinement that can improve boundary detection"
4. "Heuristic mode is fast and deterministic - recommended for real use"
5. "Diffusion mode generates synthetic slices - DEMO ONLY, clearly labeled"
6. "All outputs include disclaimers and provenance information"
7. "Graceful fallbacks ensure the system never fails silently"

---

## 🔟 Troubleshooting

### Issue 1: "Module not found" errors

**Error:**
```
ModuleNotFoundError: No module named 'flask'
```

**Solution:**
```bash
pip install -r requirements.txt
```

### Issue 2: "Model failed to load" or "Connection error"

**Error:**
```
[Orchestrator] Failed to load ResNet-50: Connection timeout
```

**Solution:**
- Check internet connection (first-time model download)
- Models are downloaded from HuggingFace (~500MB)
- Wait 2-3 minutes for download to complete
- Check firewall settings

### Issue 3: Diffusion is EXTREMELY slow on CPU

**Symptom:**
- Processing takes 20+ minutes
- CPU at 100%
- No progress updates

**Solution:**
- **Recommended:** Use GPU if available (10-20x faster)
- **Or:** Use tiny model: `hf-internal-testing/tiny-stable-diffusion-pipe`
- **Or:** Reduce slices to 2-4
- **Or:** Use heuristic mode instead (much faster)

### Issue 4: MedSAM fails with "transformers not found"

**Error:**
```
[Orchestrator] MedSAM failed: No module named 'transformers'
```

**Solution:**
```bash
pip install transformers
```

**Or graceful fallback:**
- System automatically falls back to ResNet-50 segmentation
- Warning displayed: "MedSAM refinement failed, using ResNet-50"
- Processing continues successfully

### Issue 5: "Port 5001 already in use"

**Error:**
```
OSError: [Errno 48] Address already in use
```

**Solution:**
```bash
# Kill existing process
lsof -ti:5001 | xargs kill -9

# Or change port in app.py
app.run(debug=True, host='127.0.0.1', port=5002)
```

### Issue 6: Uploaded file not found

**Error:**
```
{"error": "No file uploaded"}
```

**Solution:**
- Ensure file path is correct in curl command
- Use `@` prefix: `-F "file=@uploads/image.jpg"`
- Check file exists: `ls -lh uploads/image.jpg`
- Verify file extension is .jpg or .png

### Issue 7: Results look incorrect or empty

**Symptom:**
- Tumor mask is all black
- No tumor detected
- Mesh files are empty

**Solution:**
- Check input image quality
- Verify MRI is brain scan (not other body part)
- Try different test image
- Check if tumor is visible in original image
- Some images may not have detectable tumors

### Issue 8: GPU not being used

**Symptom:**
```
device_used: "cpu"
```

**Solution:**
```bash
# Check if CUDA is available
python -c "import torch; print(torch.cuda.is_available())"

# If False, install CUDA-enabled PyTorch
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

---

## 1️⃣1️⃣ Quick Reference Commands

### Start App
```bash
python app.py
```

### Basic Demo (Fast)
```bash
curl -X POST http://localhost:5001/api/analyze \
  -F "file=@uploads/BT-MRI_Test_GL_2.jpg" \
  -F "use_medsam=false" \
  -F "volume_backend=heuristic" \
  -F "num_slices=8" \
  -F "export_meshes=true" \
  | python3 -m json.tool
```

### Advanced Demo (MedSAM)
```bash
curl -X POST http://localhost:5001/api/analyze \
  -F "file=@uploads/BT-MRI_Test_GL_2.jpg" \
  -F "use_medsam=true" \
  -F "volume_backend=heuristic" \
  -F "num_slices=16" \
  -F "export_meshes=true" \
  | python3 -m json.tool
```

### Diffusion Demo (Synthetic - GPU Only)
```bash
curl -X POST http://localhost:5001/api/analyze \
  -F "file=@uploads/BT-MRI_Test_GL_2.jpg" \
  -F "use_medsam=false" \
  -F "volume_backend=diffusion" \
  -F "diffusion_model_id=hf-internal-testing/tiny-stable-diffusion-pipe" \
  -F "num_slices=4" \
  -F "export_meshes=true" \
  | python3 -m json.tool
```

### Run All Tests
```bash
./scripts/test_api.sh
```

### Check Results
```bash
ls -lh static/results/*/
```

### Stop Server
```
Ctrl+C
```

---

## 1️⃣2️⃣ Demo Checklist

Before your demo, verify:

- [ ] Server starts without errors: `python app.py`
- [ ] Can access UI: http://localhost:5001
- [ ] Test image exists: `ls uploads/BT-MRI_Test_GL_2.jpg`
- [ ] Basic demo works (heuristic, 8 slices, ~30-60s)
- [ ] API returns JSON with `"primary_model": "ResNet-50"`
- [ ] Output files created in `static/results/`
- [ ] Images viewable in browser
- [ ] Disclaimers displayed prominently
- [ ] Graceful fallbacks working (test MedSAM failure)
- [ ] Test script runs: `./scripts/test_api.sh`

**Optional (if GPU available):**
- [ ] Diffusion demo works (4 slices, ~2-3min)
- [ ] Synthetic volume warning displayed
- [ ] Diffusion metadata JSON created

---

## 1️⃣3️⃣ Performance Expectations

### Processing Times

| Configuration | CPU | GPU |
|---------------|-----|-----|
| Basic (8 slices, heuristic) | 30-60s | 5-10s |
| Advanced (16 slices, MedSAM) | 1-2min | 15-30s |
| Diffusion (4 slices, tiny model) | 20min+ | 2-3min |

### File Sizes

| File Type | Typical Size |
|-----------|--------------|
| Uploaded JPG | 50-500 KB |
| Tumor mask PNG | 10-50 KB |
| GradCAM PNG | 10-50 KB |
| Brain NIfTI | 500 KB - 2 MB |
| Tumor NIfTI | 100 KB - 500 KB |
| Brain OBJ | 1-5 MB |
| Tumor OBJ | 100 KB - 1 MB |

---

## 🎯 Summary

**What You've Learned:**
1. How to start the AutoScanAI Flask app
2. How to use the web interface for tumor analysis
3. How to call the API with curl for automation
4. How to verify ResNet-50 is being used
5. How to access and download generated outputs
6. How to demo fast mode (heuristic) vs demo mode (diffusion)
7. What disclaimers to show and why they matter

**Key Takeaways:**
- ResNet-50 is ALWAYS the primary model
- Heuristic mode is recommended for real use (fast, deterministic)
- Diffusion mode is DEMO ONLY (synthetic, clearly labeled)
- MedSAM is optional refinement with graceful fallback
- All outputs include disclaimers and provenance
- System never fails silently - graceful fallbacks everywhere

**Next Steps:**
- Run the basic demo to verify everything works
- Try different MRI images from `uploads/`
- Explore the generated 3D models in Blender or 3D Slicer
- Read the full documentation in `docs/FLASK_APP_GUIDE.md`

---

**Version:** 1.0  
**Last Updated:** 2025-12-31  
**App Port:** 5001  
**Main Route:** http://localhost:5001/  
**API Endpoint:** http://localhost:5001/api/analyze  

**Remember: AutoScanAI is a research and educational tool. Always consult healthcare professionals for medical decisions.**

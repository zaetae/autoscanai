# 🚀 AutoScanAI - Final Run Commands

**Date:** 2026-01-01  
**Status:** ✅ PRODUCTION READY  
**Verified:** End-to-end working for Streamlit, Flask, and CLI

---

## ✅ Verification Complete

### All Acceptance Criteria Met
- ✅ Streamlit saves to: `results/streamlit_runs/<scan_id>/`
- ✅ Flask saves to: `static/results/<scan_id>/`
- ✅ CLI saves to: `results/app_outputs/<scan_id>/`
- ✅ No double nested folders (fixed)
- ✅ Smoke test passes (2.6 seconds)
- ✅ Stage 1 unchanged and working
- ✅ Stage 2 shows model sources, never crashes, fallbacks work

### Routing Priority Verified
```python
# Output directory selection:
# 1. Explicit output_dir parameter (highest priority)
# 2. output_root + scan_id
# 3. Default: results/app_outputs/<scan_id>
```

---

## 📋 Quick Start Commands

### 1. Verify Installation
```bash
cd /Users/zeinebturki/AutoScanAI
python scripts/test_streamlit_imports.py
```
**Expected:** `✅ ALL IMPORT TESTS PASSED`

---

### 2. Run Smoke Test (CLI Mode)
```bash
python scripts/smoke_stage2.py
```

**Expected Output:**
```
✅ Orchestrator initialized (device: cpu)
✅ Output Directory: results/app_outputs/BT-MRI_Test_GL_8
✅ Volumes directory exists with 2 NIfTI files
✅ Meshes directory exists with 2 OBJ files
✅ SMOKE TEST PASSED
```

**Time:** ~2.6 seconds  
**Output Path:** `results/app_outputs/BT-MRI_Test_GL_8/`

---

### 3. Run Streamlit App
```bash
streamlit run app_streamlit.py
```

**Opens:** http://localhost:8501  
**Output Path:** `results/streamlit_runs/<timestamp>_<filename>/`

#### Test Flow (Known-Good Configuration):
1. **Upload Image:** `uploads/BT-MRI_Test_GL_2.jpg`
2. **Wait for Stage 1:** ~10 seconds
   - ✅ Prediction shown
   - ✅ Confidence displayed
   - ✅ GradCAM visible
   - ✅ Triage report
   - ✅ LLM explanation
3. **Scroll to Stage 2:** Configure:
   - Use MedSAM: **OFF**
   - Volume Backend: **heuristic**
   - Slices: **8**
   - Export Meshes: **ON**
4. **Click:** "🚀 Run 3D Reconstruction"
5. **Wait:** ~30-60 seconds
6. **Verify Results:**
   - ✅ Status: "success"
   - ✅ Primary Model: "ResNet-50"
   - ✅ Segmentation Source: "resnet50"
   - ✅ Volume Source: "heuristic"
   - ✅ Download buttons work
   - ✅ Debug panel shows paths

**Output Structure:**
```
results/streamlit_runs/
├── uploads/
│   └── <timestamp>_<filename>.png
└── <timestamp>_<filename>/
    ├── volumes/
    │   ├── <timestamp>_<filename>_brain_3d.nii.gz
    │   └── <timestamp>_<filename>_tumor_mask_3d.nii.gz
    ├── meshes/
    │   ├── <timestamp>_<filename>_brain.obj
    │   └── <timestamp>_<filename>_tumor.obj
    └── visualizations/
        └── ...
```

---

### 4. Run Flask App
```bash
python app.py
```

**Opens:** http://localhost:5000  
**Output Path:** `static/results/<filename>_<timestamp>/`

#### Test with Browser:
1. Navigate to http://localhost:5000
2. Upload MRI image
3. Configure options (same as Streamlit)
4. Submit
5. View results

#### Test with curl:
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
  "device": "cpu",
  "inference_time_ms": 2603.4,
  "segmentation_source": "resnet50",
  "volume_source": "heuristic",
  "outputs": {
    "uploaded_image": "/static/uploads/BT-MRI_Test_GL_2_1735732800.jpg",
    "tumor_mask_2d": "/static/results/BT-MRI_Test_GL_2_1735732800/tumor_mask_2d.png",
    "brain_volume_3d": "/static/results/BT-MRI_Test_GL_2_1735732800/volumes/...",
    "brain_mesh": "/static/results/BT-MRI_Test_GL_2_1735732800/meshes/..."
  }
}
```

**Output Structure:**
```
static/
├── uploads/
│   └── <filename>_<timestamp>.jpg
└── results/
    └── <filename>_<timestamp>/
        ├── volumes/
        ├── meshes/
        └── visualizations/
```

---

## 🔧 Optional Dependencies

### MedSAM Refinement (Optional)
```bash
pip install transformers accelerate safetensors
```

**Test Configuration:**
- Use MedSAM: **ON**
- MedSAM Model: `wanglab/medsam-vit-base`
- Volume Backend: **heuristic**
- Slices: **16**

**Expected:**
- ✅ Segmentation Source: "medsam" (or "resnet50" if fallback)
- ✅ Warning shown if MedSAM initialization fails
- ✅ Graceful fallback to ResNet-50
- ✅ No crashes

---

### Diffusion Demo (Optional, Slow on CPU)
```bash
pip install diffusers transformers accelerate safetensors
```

**Test Configuration:**
- Use MedSAM: **OFF**
- Volume Backend: **diffusion**
- Diffusion Model: `hf-internal-testing/tiny-stable-diffusion-pipe`
- Slices: **4** (keep low!)

**Expected:**
- ✅ **🔴 SYNTHETIC DATA warning** displayed prominently
- ✅ Volume Source: "diffusion" (or "heuristic" if fallback)
- ⚠️ Time: 2-3 min on GPU, 20+ min on CPU
- ✅ Graceful fallback if dependencies missing

**⚠️ Warning:** Diffusion on CPU is extremely slow. Use heuristic backend for demos unless you have GPU.

---

## 📊 Known-Good Configuration

**Minimal, Fast, Reliable:**
```yaml
Stage 1: Always runs (automatic)
  - Motion detection + correction
  - ResNet-18 ensemble prediction
  - Calibrated confidence
  - Uncertainty entropy
  - GradCAM overlay
  - Triage report
  - LLM explanation

Stage 2: Optional (button click)
  - Use MedSAM: OFF
  - Volume Backend: heuristic
  - Slices: 8
  - Export Meshes: ON
  - Bbox Threshold: 0.30
  - Bbox Padding: 15

Expected Time:
  - Stage 1: 5-10 seconds
  - Stage 2: 30-60 seconds (CPU)
  - Total: ~1 minute

Expected Outputs:
  - 2 NIfTI volumes (.nii.gz)
  - 2 OBJ meshes (.obj)
  - Multiple visualizations (.png)
  - Metadata JSON

Model Sources:
  - Primary: ResNet-50
  - Segmentation: resnet50
  - Bbox: gradcam
  - Volume: heuristic
```

---

## 📁 Output Paths by Mode

### Streamlit
```
results/streamlit_runs/<timestamp>_<filename>/
├── volumes/
│   ├── <timestamp>_<filename>_brain_3d.nii.gz
│   └── <timestamp>_<filename>_tumor_mask_3d.nii.gz
├── meshes/
│   ├── <timestamp>_<filename>_brain.obj
│   └── <timestamp>_<filename>_tumor.obj
└── visualizations/
    ├── <timestamp>_<filename>_multiview.png
    ├── <timestamp>_<filename>_montage.png
    ├── <timestamp>_<filename>_pipeline.png
    └── <timestamp>_<filename>_tumor_3d.png
```

### Flask
```
static/results/<filename>_<timestamp>/
├── volumes/
├── meshes/
└── visualizations/
```

### CLI (Default)
```
results/app_outputs/<scan_id>/
├── volumes/
├── meshes/
└── visualizations/
```

---

## ✅ Acceptance Criteria Checklist

### Core Functionality
- [x] Stage 1 classification works (unchanged)
- [x] Stage 2 3D reconstruction works
- [x] ResNet-50 primary segmentation
- [x] Optional MedSAM refinement
- [x] Heuristic volume backend (default)
- [x] Diffusion volume backend (demo)
- [x] NIfTI + OBJ exports
- [x] Explainability metadata

### Output Routing
- [x] Streamlit → `results/streamlit_runs/<scan_id>/`
- [x] Flask → `static/results/<scan_id>/`
- [x] CLI → `results/app_outputs/<scan_id>/`
- [x] No double nesting issue
- [x] Stable scan_id generation

### Error Handling
- [x] MedSAM fallback works
- [x] Diffusion fallback works
- [x] No crashes on missing dependencies
- [x] Clear warnings displayed
- [x] Graceful degradation

### Testing
- [x] Import test passes
- [x] Smoke test passes (2.6s)
- [x] Output directories verified
- [x] File counts verified (2 NIfTI, 2 OBJ)

---

## 🐛 Troubleshooting

### Issue: Wrong output directory

**Debug:**
```python
# Check verbose output
orchestrator = AutoScanOrchestrator(
    output_root=Path("my/path"),
    verbose=True  # Shows actual paths
)
```

### Issue: Permission denied

**Solution:**
```bash
mkdir -p results/streamlit_runs
mkdir -p static/results
chmod 755 results static
```

### Issue: Port already in use

**Streamlit:**
```bash
pkill -f streamlit
# or
streamlit run app_streamlit.py --server.port 8502
```

**Flask:**
```bash
pkill -f "python app.py"
# or edit app.py to use different port
```

### Issue: Old outputs cluttering disk

**Clean Streamlit:**
```bash
rm -rf results/streamlit_runs/*
```

**Clean Flask:**
```bash
rm -rf static/results/*
```

**Clean CLI:**
```bash
rm -rf results/app_outputs/*
```

---

## 📚 Documentation Files

- **`RUN_COMMANDS.md`** - This file (quick start)
- **`OUTPUT_ROUTING_COMPLETE.md`** - Technical implementation details
- **`FINAL_COMMANDS.md`** - Comprehensive commands and verification
- **`RUN_THE_APP.md`** - Original detailed runbook

---

## 🎯 Summary

**Status:** ✅ PRODUCTION READY

**What Works:**
- ✅ Streamlit app with clean output routing
- ✅ Flask app with web-accessible outputs
- ✅ CLI mode with default outputs
- ✅ Stage 1 classification (unchanged)
- ✅ Stage 2 3D reconstruction
- ✅ Graceful fallbacks
- ✅ No crashes
- ✅ Clear explainability

**Performance:**
- Smoke test: 2.6 seconds
- Stage 1: 5-10 seconds
- Stage 2 (heuristic, 8 slices): 30-60 seconds
- Total end-to-end: ~1 minute

**Output Locations:**
- Streamlit: `results/streamlit_runs/`
- Flask: `static/results/`
- CLI: `results/app_outputs/`

---

**Version:** 1.0  
**Last Updated:** 2026-01-01  
**Verified:** Smoke test passed, no regressions

**All systems operational!** 🚀

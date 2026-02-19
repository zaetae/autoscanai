# 🚀 Run the AutoScanAI Streamlit App - Complete Runbook

**Last Updated:** 2025-12-31  
**App:** Unified Streamlit App (Classification + 3D Reconstruction)  
**Entry Point:** `app_streamlit.py`

---

## 📋 Quick Start (Copy-Paste)

```bash
cd /Users/zeinebturki/AutoScanAI
pip install -r requirements.txt
pip install streamlit
streamlit run app_streamlit.py
```

Browser opens automatically at: **http://localhost:8501**

---

## 🎯 What This App Does

### Stage 1: Classification (Always Runs)
1. Upload brain MRI slice (JPG/PNG)
2. Motion artifact detection + correction
3. ResNet-18 ensemble classification (MRI, Mixed, Maxwell models)
4. Temperature-scaled calibrated confidence scores
5. Predictive entropy (uncertainty quantification)
6. Automated triage level + structured medical report
7. GradCAM attention visualization + download
8. LLM-generated technical explanation

**Time:** ~10 seconds

### Stage 2: 3D Reconstruction (Optional Button)
1. Calls `AutoScanOrchestrator.process_mri_scan()`
2. ResNet-50 segmentation (PRIMARY model for 3D)
3. Optional MedSAM refinement (better boundaries)
4. Volume backend selection:
   - **Heuristic (default)** - Fast, deterministic, depth-based
   - **Diffusion (demo)** - Synthetic AI-generated slices (clearly labeled)
5. Exports:
   - 3D NIfTI volumes (brain + tumor)
   - OBJ mesh files (brain + tumor)
   - 2D visualizations (tumor mask, GradCAM, depth map)
   - Diffusion metadata JSON (if diffusion used)

**Time:** 1-3 minutes (depending on options)

---

## 📦 Installation

### Base Installation (Required)

```bash
cd /Users/zeinebturki/AutoScanAI

# Install core dependencies
pip install -r requirements.txt

# Install Streamlit
pip install streamlit
```

### Optional: MedSAM Refinement (HuggingFace Mode)

For better tumor boundary detection in Stage 2:

```bash
pip install transformers accelerate safetensors
```

**Note:** If not installed, app gracefully falls back to ResNet-50 segmentation.

### Optional: Diffusion Backend (Demo Mode - Synthetic)

For educational demos showing AI-generated synthetic slices:

```bash
pip install diffusers transformers accelerate safetensors
```

**Recommended Model for Testing (no auth required):**
- `hf-internal-testing/tiny-stable-diffusion-pipe`

**Note:** If not installed or auth fails, app gracefully falls back to heuristic backend.

---

## 🚀 Running the App

### Quick Start (Copy-Paste)

**Base installation (Stage 1 + Stage 2 with heuristic):**
```bash
cd /Users/zeinebturki/AutoScanAI
pip install -r requirements.txt
pip install streamlit
streamlit run app_streamlit.py
```

**With MedSAM refinement (optional):**
```bash
pip install transformers accelerate safetensors
```

**With diffusion demo (optional, CPU slow):**
```bash
pip install diffusers transformers accelerate safetensors
```

### Start Command

```bash
streamlit run app_streamlit.py
```

**Expected Output:**
```
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

Browser opens automatically. If not, navigate to: **http://localhost:8501**

### Stop Command

Press `Ctrl+C` in terminal

### Run Smoke Test

Before running the full app, verify Stage 2 works:
```bash
python scripts/smoke_stage2.py
```

**Expected:** "✅ SMOKE TEST PASSED" in ~30 seconds

---

## 📖 Usage Guide

### Stage 1: Classification Only (Fast Test)

1. **Upload Image**
   - Click "Browse files" or drag-and-drop
   - Select a brain MRI slice (JPG/PNG)
   - Example: `uploads/BT-MRI_Test_GL_2.jpg`

2. **View Results**
   - Prediction: glioma, meningioma, notumor, or pituitary
   - Calibrated confidence score
   - Class probabilities
   - GradCAM attention map
   - Triage level + report
   - AI explanation

3. **Download**
   - Click "Download Grad-CAM PNG" button

**Time:** ~10 seconds  
**No additional dependencies needed**

### Stage 2: 3D Reconstruction (Full Pipeline)

After Stage 1 completes, scroll down to "Stage 2: 3D Reconstruction"

#### Configuration Options

**Left Column:**
- ☐ **Use MedSAM Refinement** - Better boundaries (requires transformers)
- **MedSAM Model ID** - Default: `wanglab/medsam-vit-base`
- **MedSAM Checkpoint Path** - Optional local path (leave blank for HF)
- **Number of 3D Slices** - 4-32 (default: 16)
- **Bbox Threshold** - 0.1-0.9 (default: 0.30)
- **Bbox Padding** - 0-50 pixels (default: 15)

**Right Column:**
- **Volume Generation Backend** - heuristic or diffusion
- **Diffusion Model ID** - Default: `hf-internal-testing/tiny-stable-diffusion-pipe`
- ☑ **Export 3D Meshes** - Generate OBJ files

#### Run 3D Reconstruction

1. Configure options (or use defaults)
2. Click "🚀 Run 3D Reconstruction"
3. Wait 1-3 minutes
4. View results:
   - Status and warnings
   - Model info (ResNet-50 primary)
   - Performance metrics
   - 2D visualizations
   - Download buttons for NIfTI + OBJ files

**Time:** 1-3 minutes  
**Outputs saved to:** `results/streamlit_runs/<scan_id>/`

---

## ✅ Sanity Check - Verification Steps

### Test 1: Stage 1 Only (Classification)

**Steps:**
1. Start app: `streamlit run app_streamlit.py`
2. Upload test image: `uploads/BT-MRI_Test_GL_2.jpg`
3. Wait ~10 seconds

**Expected Results:**
- ✅ Prediction shown (e.g., "glioma")
- ✅ Confidence score displayed (e.g., 0.85)
- ✅ GradCAM overlay visible
- ✅ Triage level shown (e.g., "Medium")
- ✅ AI explanation displayed
- ✅ Download button works

**If Failed:** Check console for errors, verify models exist in `models/` directory

### Test 2: Stage 2 with ResNet-50 Only (No MedSAM)

**Steps:**
1. Complete Stage 1
2. Scroll to Stage 2
3. Configure:
   - Use MedSAM: **OFF**
   - Volume Backend: **heuristic**
   - Slices: **8** (faster)
4. Click "Run 3D Reconstruction"
5. Wait ~30-60 seconds

**Expected Results:**
- ✅ Status: "success"
- ✅ Primary Model: **ResNet-50** (clearly shown)
- ✅ Segmentation Source: **resnet50**
- ✅ Volume Source: **heuristic**
- ✅ Device Used: cpu or cuda
- ✅ 2D visualizations displayed
- ✅ Download buttons for NIfTI files
- ✅ Download buttons for OBJ meshes (if enabled)
- ✅ No errors in console

**If Failed:** Check `results/streamlit_runs/` for output files

### Test 3: Stage 2 with MedSAM (Optional)

**Prerequisites:** `pip install transformers accelerate safetensors`

**Steps:**
1. Complete Stage 1
2. Scroll to Stage 2
3. Configure:
   - Use MedSAM: **ON**
   - MedSAM Model ID: `wanglab/medsam-vit-base`
   - Volume Backend: **heuristic**
   - Slices: **16**
4. Click "Run 3D Reconstruction"
5. Wait ~1-2 minutes

**Expected Results:**
- ✅ Status: "success" or "partial"
- ✅ Primary Model: **ResNet-50**
- ✅ Segmentation Source: **medsam** (or **resnet50** if fallback)
- ✅ If MedSAM fails: Warning displayed but processing continues
- ✅ All outputs generated

**If MedSAM Fails:**
- Check warning message
- Verify transformers installed: `pip list | grep transformers`
- System automatically falls back to ResNet-50
- Processing completes successfully

### Test 4: Stage 2 with Diffusion (Demo - Synthetic)

**Prerequisites:** `pip install diffusers transformers accelerate safetensors`

**Steps:**
1. Complete Stage 1
2. Scroll to Stage 2
3. Configure:
   - Use MedSAM: **OFF**
   - Volume Backend: **diffusion**
   - Diffusion Model: `hf-internal-testing/tiny-stable-diffusion-pipe`
   - Slices: **4** (keep low!)
4. Click "Run 3D Reconstruction"
5. Wait ~2-3 minutes (GPU) or 20+ minutes (CPU)

**Expected Results:**
- ✅ Status: "success" or "partial"
- ✅ **🔴 SYNTHETIC VOLUME warning** prominently displayed
- ✅ Volume Source: **diffusion** (or **heuristic** if fallback)
- ✅ Diffusion metadata JSON available for download
- ✅ Metadata contains synthetic volume warnings

**If Diffusion Fails:**
- Check warning message
- System automatically falls back to heuristic
- Processing completes successfully
- Volume Source shows "heuristic"

---

## 🐛 Troubleshooting

### Issue 1: "Module not found" errors

**Error:**
```
ModuleNotFoundError: No module named 'streamlit'
```

**Solution:**
```bash
pip install streamlit
# Or for other missing modules:
pip install -r requirements.txt
```

### Issue 2: MedSAM fails to load

**Error:**
```
[WARNING] MedSAM initialization failed: No module named 'transformers'
[WARNING] Falling back to default segmentation
```

**Solution:**
```bash
pip install transformers accelerate safetensors
```

**Or:** Accept the fallback - app continues with ResNet-50 segmentation

### Issue 3: Diffusion extremely slow on CPU

**Symptom:** Processing takes 20+ minutes

**Solutions:**
1. **Use GPU if available** (10-20x faster)
2. **Use tiny model:** `hf-internal-testing/tiny-stable-diffusion-pipe`
3. **Reduce slices to 2-4**
4. **Or use heuristic mode** (much faster, deterministic)

**Recommendation:** Diffusion on CPU is not practical. Use heuristic mode or GPU.

### Issue 4: Out of memory

**Error:**
```
CUDA out of memory
```
or
```
MemoryError
```

**Solutions:**
1. Reduce number of slices (try 8 instead of 16)
2. Close other applications
3. Use CPU instead of GPU
4. Disable mesh export
5. Use heuristic instead of diffusion

### Issue 5: Models not found

**Error:**
```
FileNotFoundError: models/autoscanai_resnet18_best.pth not found
```

**Solution:**
Ensure model checkpoints exist in `models/` directory:
- `autoscanai_resnet18_best.pth`
- `autoscanai_mixed_resnet18_best.pth`
- `autoscanai_resnet18_maxwell_aug_ft_calibrated.pth`

### Issue 6: Port already in use

**Error:**
```
OSError: [Errno 48] Address already in use
```

**Solution:**
```bash
# Kill existing Streamlit process
pkill -f streamlit

# Or use different port
streamlit run app_streamlit.py --server.port 8502
```

### Issue 7: Outputs not saved

**Symptom:** No files in `results/streamlit_runs/`

**Solutions:**
1. Check console for errors
2. Verify write permissions: `ls -ld results/`
3. Check disk space: `df -h`
4. Look for error messages in Streamlit UI

---

## 📁 Output Structure

All outputs saved to: `results/streamlit_runs/`

```
results/streamlit_runs/
├── uploads/
│   └── streamlit_<timestamp>.png          # Uploaded image
└── <scan_id>/
    ├── volumes/
    │   ├── <name>_brain_3d.nii.gz         # 3D brain volume
    │   ├── <name>_tumor_mask_3d.nii.gz    # 3D tumor mask
    │   ├── <name>_tumor_mask_2d.png       # 2D tumor mask
    │   └── <name>_depth_map.png           # Depth map
    ├── meshes/
    │   ├── <name>_brain.obj               # Brain mesh
    │   └── <name>_tumor.obj               # Tumor mesh
    ├── visualizations/
    │   └── ...                            # Various visualizations
    └── <name>_diffusion_metadata.json     # If diffusion used
```

**Note:** All these directories are gitignored and won't be committed.

---

## ⚙️ Configuration Examples

### Example 1: Fast Test (ResNet-50 Only)

```
Stage 1: Upload image → View classification
Stage 2:
  - Use MedSAM: OFF
  - Volume Backend: heuristic
  - Slices: 8
  - Export Meshes: ON
```

**Time:** ~1 minute total  
**Best for:** Quick testing, demos

### Example 2: High Quality (MedSAM + Heuristic)

```
Stage 1: Upload image → View classification
Stage 2:
  - Use MedSAM: ON
  - MedSAM Model: wanglab/medsam-vit-base
  - Volume Backend: heuristic
  - Slices: 16
  - Bbox Threshold: 0.30
  - Bbox Padding: 15
  - Export Meshes: ON
```

**Time:** ~2 minutes total  
**Best for:** Best quality segmentation, production use

### Example 3: Educational Demo (Diffusion - Synthetic)

```
Stage 1: Upload image → View classification
Stage 2:
  - Use MedSAM: OFF
  - Volume Backend: diffusion
  - Diffusion Model: hf-internal-testing/tiny-stable-diffusion-pipe
  - Slices: 4 (keep low!)
  - Export Meshes: ON
```

**Time:** ~3-5 minutes (GPU), 20+ minutes (CPU)  
**Best for:** Educational demos, showing AI capabilities  
**Warning:** Generates SYNTHETIC slices, clearly labeled

---

## 🔍 Verification Checklist

After running the app, verify:

### Stage 1 (Classification)
- [ ] App starts without errors
- [ ] Can upload MRI image
- [ ] Prediction displayed within 10 seconds
- [ ] Confidence score shown
- [ ] GradCAM overlay visible
- [ ] Triage level displayed
- [ ] AI explanation shown
- [ ] Download button works

### Stage 2 (3D Reconstruction)
- [ ] "Run 3D Reconstruction" button visible
- [ ] Can configure all options
- [ ] Processing completes within 1-3 minutes
- [ ] Status shows "success" or "partial"
- [ ] **Primary Model shows "ResNet-50"**
- [ ] Segmentation source shown (resnet50 or medsam)
- [ ] Volume source shown (heuristic or diffusion)
- [ ] Device used displayed (cpu or cuda)
- [ ] 2D visualizations displayed
- [ ] Download buttons for NIfTI files work
- [ ] Download buttons for OBJ meshes work (if enabled)
- [ ] Explainability section shows bbox/segmentation/volume sources
- [ ] Disclaimers prominently displayed

### With MedSAM (Optional)
- [ ] MedSAM checkbox works
- [ ] If transformers installed: segmentation source = "medsam"
- [ ] If transformers missing: warning shown, falls back to resnet50
- [ ] Processing completes either way

### With Diffusion (Optional)
- [ ] Diffusion backend option works
- [ ] **🔴 SYNTHETIC VOLUME warning** displayed
- [ ] Volume source = "diffusion" (or "heuristic" if fallback)
- [ ] Diffusion metadata JSON available
- [ ] Metadata contains warnings
- [ ] If diffusion fails: falls back to heuristic with warning

---

## 🚨 Critical Rules

### Non-Negotiable
1. **Never pass `medsam_segmenter=` to `run_full_pipeline()`**
   - Use flag-style parameters only: `use_medsam`, `medsam_model_id`, `medsam_ckpt`
   - This is enforced in `src/app_orchestrator.py`

2. **ResNet-50 is PRIMARY for 3D segmentation**
   - Always displayed in UI
   - MedSAM is optional refinement only
   - Falls back to ResNet-50 if MedSAM fails

3. **Heuristic is DEFAULT volume backend**
   - Fast, deterministic, depth-based
   - Diffusion is demo/educational only
   - Diffusion generates SYNTHETIC slices

4. **Disclaimers must be prominent**
   - Research/visualization only
   - NOT for clinical diagnosis
   - Synthetic volume warnings if diffusion used

### Graceful Fallbacks
- MedSAM fails → ResNet-50 segmentation
- Diffusion fails → Heuristic backend
- GPU unavailable → CPU processing
- All fallbacks display warnings but processing continues

---

## 📚 Additional Documentation

- **Complete User Guide:** `docs/STREAMLIT_APP_GUIDE.md`
- **Flask App Guide:** `docs/FLASK_APP_GUIDE.md`
- **Demo Runbook:** `DEMO_RUNBOOK.md`
- **Bug Fix Details:** `FIX_MEDSAM_PARAMETER.md`
- **Unification Summary:** `STREAMLIT_UNIFICATION_COMPLETE.md`
- **Technical Architecture:** `docs/RESNET50_VALIDATION_AND_APP_ARCHITECTURE.md`

---

## 🎯 One-Liner Quick Start

**Minimum commands to run (copy-paste):**

```bash
cd /Users/zeinebturki/AutoScanAI && pip install -r requirements.txt && pip install streamlit && streamlit run app_streamlit.py
```

**With optional features:**

```bash
# Add MedSAM support
pip install transformers accelerate safetensors

# Add diffusion demo support
pip install diffusers transformers accelerate safetensors
```

---

## 📊 Performance Expectations

### Stage 1 (Classification)
| Configuration | Time |
|---------------|------|
| Standard (CPU) | 5-10s |
| With motion correction | 8-12s |

### Stage 2 (3D Reconstruction)
| Configuration | CPU | GPU |
|---------------|-----|-----|
| ResNet-50, 8 slices, heuristic | 30-60s | 5-10s |
| ResNet-50 + MedSAM, 16 slices, heuristic | 1-2min | 15-30s |
| ResNet-50, 4 slices, diffusion (tiny) | 20min+ | 2-3min |

**Recommendation:** Use heuristic backend for real work. Use diffusion only for educational demos on GPU.

---

## ✅ Success Criteria

App is working correctly if:

1. ✅ Stage 1 completes with prediction + GradCAM shown
2. ✅ Stage 2 completes with **ResNet-50 primary** shown
3. ✅ MedSAM ON works (or gracefully falls back)
4. ✅ Diffusion works with tiny model (or gracefully falls back)
5. ✅ All outputs saved to `results/streamlit_runs/`
6. ✅ Download buttons work for all file types
7. ✅ No `medsam_segmenter=` errors
8. ✅ Disclaimers prominently displayed

---

**Version:** 1.0  
**Status:** Production Ready  
**Last Tested:** 2025-12-31  
**Entry Point:** `app_streamlit.py`  
**Default Port:** 8501

**Remember: AutoScanAI is a research and educational tool. Always consult healthcare professionals for medical decisions.**

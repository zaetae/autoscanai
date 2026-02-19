# AutoScanAI Golden Run Test Procedure 🎯

**QA Engineer:** Comprehensive End-to-End Test  
**Date:** 2026-01-03 22:46 UTC+01:00  
**Objective:** Verify Stage-1 (classification) and Stage-2 (3D reconstruction) work without crashes

---

## 🖥️ STEP 1: RESTART STREAMLIT CLEANLY

### Terminal Commands (Copy-Paste)

```bash
# Navigate to repo
cd /Users/zeinebturki/AutoScanAI

# Kill all existing Streamlit processes
pkill -9 -f streamlit

# Wait 2 seconds for cleanup
sleep 2

# Verify no Streamlit processes running
ps aux | grep streamlit | grep -v grep
# (Should return nothing)

# Start Streamlit with debug logging
streamlit run app_streamlit.py --server.port 8501 --server.runOnSave true 2>&1 | tee streamlit_golden_run.log
```

**Expected Output:**
```
================================================================================
STREAMLIT RUNTIME FILE IDENTITY
================================================================================
__file__: /Users/zeinebturki/AutoScanAI/app_streamlit.py
os.getcwd(): /Users/zeinebturki/AutoScanAI
sys.executable: /Users/zeinebturki/miniconda3/bin/python3.13
File SHA256 (first 16): fec98a66a399e7e5
================================================================================

You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

**✅ PASS Criteria:**
- No error messages in console
- File identity shows correct path
- Browser opens to http://localhost:8501

---

## 🧪 STEP 2: STAGE-1 CLASSIFICATION TEST

### UI Steps

1. **Open Browser:**
   - Navigate to: http://localhost:8501

2. **Verify File Identity (Optional):**
   - Expand: **"🔍 Running File Identity (Debug)"** in sidebar
   - Confirm: `__file__` shows `/Users/zeinebturki/AutoScanAI/app_streamlit.py`
   - Confirm: SHA256 starts with `fec98a66a399e7e5`

3. **Clear Caches (Important):**
   - In sidebar, click: **"💣 NUKE ALL CACHES & RESTART STAGE-1"**
   - Wait for page reload

4. **Upload Test Image:**
   - Click: **"Upload MRI image (JPG/PNG)"**
   - Select: `uploads/BT-MRI_Test_GL_2.jpg`
   - Wait for upload to complete

5. **Verify Stage-1 Outputs:**

### ✅ STAGE-1 PASS Criteria

**Must See ALL of the following:**

- [ ] **Input MRI (original)** - Grayscale brain scan displayed
- [ ] **Motion-Corrected MRI** - Processed image displayed
- [ ] **Predicted Class** - Shows one of: `glioma`, `meningioma`, `notumor`, `pituitary`
- [ ] **Confidence** - Percentage displayed (e.g., "87.3%")
- [ ] **Class Probabilities** - Bar chart with 4 classes
- [ ] **GradCAM Heatmap** - Attention map overlay displayed
- [ ] **Triage Level** - Shows URGENT/HIGH/MODERATE/LOW
- [ ] **Auto-Generated Report** - Text report visible
- [ ] **AI Explanation** - Natural language explanation visible

**Optional Panels (Can Expand):**
- Truth Panel (shows checksums)
- Debug Panel (shows model info)

**❌ FAIL if:**
- Any traceback appears
- "Error" message displayed
- Images don't load
- Prediction missing
- GradCAM missing

---

## 🧊 STEP 3: STAGE-2 3D RECONSTRUCTION TEST

### UI Steps

1. **Scroll Down to Stage-2 Section:**
   - Find: **"## 🧊 Stage 2: 3D Reconstruction (Optional)"**

2. **Configure Settings (EXACT VALUES):**
   - **Use MedSAM Refinement:** ❌ OFF (unchecked)
   - **Volume Generation Backend:** `heuristic` (dropdown)
   - **Number of Slices:** `8` (slider)
   - **Export 3D Meshes (OBJ):** ✅ ON (checked)

3. **Run Stage-2:**
   - Click: **"🚀 Run 3D Reconstruction"** (primary button)
   - **IMPORTANT:** Do NOT click again - button should disable itself
   - Wait 1-3 minutes for processing

4. **Monitor Progress:**
   - Spinner should appear: "Running 3D reconstruction pipeline..."
   - Console may show processing logs

5. **Wait for Completion:**
   - Success message: "✅ Stage-2 reconstruction completed successfully!"
   - Page will auto-refresh (rerun)

6. **Verify Stage-2 Status Panel:**
   - Expand: **"📊 Stage-2 Status Panel"** (should auto-expand)

### ✅ STAGE-2 PASS Criteria

**Status Panel Must Show:**

- [ ] **Current Status:** "✅ Stage-2 completed successfully"
- [ ] **Scan ID:** Format like `1735941234_BT-MRI_Test_GL_2`
- [ ] **Output Dir:** Path like `results/streamlit_runs/<scan_id>`
- [ ] **Volume Backend:** `heuristic`
- [ ] **Segmentation Source:** `resnet50`
- [ ] **Processing Time:** e.g., "45.2s"

**Expected Output Files (in Status Panel):**

- [ ] ✅ **Brain Volume (NIfTI)** - Must exist
- [ ] ✅ **Tumor Mask (NIfTI)** - Must exist
- [ ] ✅ **Brain Mesh (OBJ)** - Must exist
- [ ] ✅ or ⚠️ **Tumor Mesh (OBJ)** - May be ❌ if no tumor detected (this is OK)
- [ ] ✅ **Multiview PNG** - Must exist
- [ ] ✅ **Montage PNG** - Must exist

**Results Section Must Show:**

- [ ] **Status:** "✓ Status: success"
- [ ] **Model Information:** ResNet-50, segmentation source, volume backend
- [ ] **Performance:** Processing time, device used
- [ ] **2D Visualizations:** Tumor mask, GradCAM, depth map (3 images)
- [ ] **3D Volumes & Meshes:** 4 download buttons displayed

**Download Buttons:**

- [ ] 📥 **Brain Volume (NIfTI)** - Button visible
- [ ] 📥 **Tumor Volume (NIfTI)** - Button visible
- [ ] 📥 **Brain Mesh (OBJ)** - Button visible
- [ ] 📥 **Tumor Mesh (OBJ)** - Button visible OR "⚠️ Tumor mesh not generated"

**Persistence Test:**

- [ ] Expand/collapse any expander → Results still visible
- [ ] Scroll up and down → Results still visible
- [ ] Click on sidebar → Results still visible
- [ ] **Results persist across UI interactions** ✅

**❌ FAIL if:**
- Any traceback appears
- "❌ Error during 3D reconstruction" message
- Status Panel shows "❌ Stage-2 encountered an error"
- Brain Volume (NIfTI) shows ❌ (must exist)
- Brain Mesh (OBJ) shows ❌ (must exist)
- Results disappear after UI interaction
- Button not disabled during processing (allows double-click)

---

## 🗂️ STEP 4: VERIFY FILES ON DISK

### Terminal Commands (Copy-Paste)

**First, get the scan_id from the Status Panel in the UI, then run:**

```bash
# Replace <scan_id> with actual value from UI (e.g., 1735941234_BT-MRI_Test_GL_2)
export SCAN_ID="<scan_id>"

# Navigate to repo
cd /Users/zeinebturki/AutoScanAI

# List all output files
echo "=== Listing all files for scan_id: $SCAN_ID ==="
find results/streamlit_runs/$SCAN_ID -type f | sort

# Detailed listing with sizes
echo ""
echo "=== Detailed file listing ==="
ls -lh results/streamlit_runs/$SCAN_ID/volumes/
ls -lh results/streamlit_runs/$SCAN_ID/meshes/
ls -lh results/streamlit_runs/$SCAN_ID/visualizations/

# Verify NIfTI files
echo ""
echo "=== NIfTI files verification ==="
file results/streamlit_runs/$SCAN_ID/volumes/*.nii.gz

# Verify OBJ files
echo ""
echo "=== OBJ files verification ==="
head -n 5 results/streamlit_runs/$SCAN_ID/meshes/*.obj
```

### ✅ EXPECTED OUTPUT

**Volumes Directory:**
```
-rw-r--r--  1 user  staff   XXK  <date>  <scan_id>_brain_3d.nii.gz
-rw-r--r--  1 user  staff   XXK  <date>  <scan_id>_tumor_mask_3d.nii.gz
```

**Meshes Directory:**
```
-rw-r--r--  1 user  staff   XXK  <date>  <scan_id>_brain.obj
-rw-r--r--  1 user  staff   XXK  <date>  <scan_id>_tumor.obj  (may be missing)
```

**Visualizations Directory:**
```
-rw-r--r--  1 user  staff   XXK  <date>  <scan_id>_montage.png
-rw-r--r--  1 user  staff   XXK  <date>  <scan_id>_multiview.png
-rw-r--r--  1 user  staff   XXK  <date>  <scan_id>_pipeline.png  (optional)
```

**NIfTI Verification:**
```
<scan_id>_brain_3d.nii.gz:      gzip compressed data
<scan_id>_tumor_mask_3d.nii.gz: gzip compressed data
```

**OBJ Verification (first 5 lines):**
```
# Wavefront OBJ file
# Created by AutoScanAI
v -0.123 0.456 0.789
v -0.234 0.567 0.890
v -0.345 0.678 0.901
```

---

## 🧪 STEP 5: TEST DOWNLOADS (OPTIONAL)

### UI Steps

1. **Click Each Download Button:**
   - 📥 Brain Volume (NIfTI) → File downloads
   - 📥 Tumor Volume (NIfTI) → File downloads
   - 📥 Brain Mesh (OBJ) → File downloads
   - 📥 Tumor Mesh (OBJ) → File downloads (or shows warning)

2. **Verify Downloaded Files:**
   ```bash
   # Check Downloads folder
   ls -lh ~/Downloads/*brain*.nii.gz
   ls -lh ~/Downloads/*tumor*.nii.gz
   ls -lh ~/Downloads/*brain*.obj
   ls -lh ~/Downloads/*tumor*.obj
   ```

### ✅ PASS Criteria

- [ ] All downloads complete without errors
- [ ] No "TypeError: argument should be a str or an os.PathLike object ... not 'BytesIO'" error
- [ ] Files have reasonable sizes (> 0 bytes)
- [ ] **NO nib.save(BytesIO) crash** ✅

---

## ❌ FAILURE REPORT TEMPLATE

**If the test fails, copy this template and fill it out:**

```
=== GOLDEN RUN FAILURE REPORT ===

Date: <date>
Time: <time>

FAILURE STAGE:
[ ] Stage-1 Classification
[ ] Stage-2 Reconstruction
[ ] File Verification
[ ] Downloads

SCAN_ID (from Status Panel):
<paste scan_id here>

STATUS PANEL FILE CHECKS:
✅/❌ Brain Volume (NIfTI):
✅/❌ Tumor Mask (NIfTI):
✅/❌ Brain Mesh (OBJ):
✅/❌ Tumor Mesh (OBJ):
✅/❌ Multiview PNG:
✅/❌ Montage PNG:

FIRST TRACEBACK (from UI or console):
```
<paste full traceback here - first 50 lines>
```

CONSOLE OUTPUT (last 50 lines):
```
<paste from streamlit_golden_run.log>
```

DISK VERIFICATION:
```
<paste output of: find results/streamlit_runs/$SCAN_ID -type f | sort>
```

ADDITIONAL NOTES:
<describe what you saw, what you expected, any other context>
```

---

## ✅ PASS/FAIL CHECKLIST

### Stage-1 Classification
- [ ] Image uploads successfully
- [ ] Prediction displayed
- [ ] Confidence percentage shown
- [ ] GradCAM heatmap visible
- [ ] Triage level displayed
- [ ] Report generated
- [ ] AI explanation visible
- [ ] No errors or tracebacks

### Stage-2 Reconstruction
- [ ] Button disables during processing
- [ ] Processing completes (1-3 min)
- [ ] Status Panel shows "✅ completed successfully"
- [ ] Scan ID displayed
- [ ] Brain Volume (NIfTI) shows ✅
- [ ] Brain Mesh (OBJ) shows ✅
- [ ] Results section displays
- [ ] 2D visualizations visible (3 images)
- [ ] Download buttons visible (4 buttons)
- [ ] Results persist across UI interactions
- [ ] No errors or tracebacks

### File Verification
- [ ] `volumes/` directory exists
- [ ] `*_brain_3d.nii.gz` exists
- [ ] `*_tumor_mask_3d.nii.gz` exists
- [ ] `meshes/` directory exists
- [ ] `*_brain.obj` exists
- [ ] `visualizations/` directory exists
- [ ] PNG files exist

### Downloads
- [ ] Brain Volume downloads
- [ ] Tumor Volume downloads
- [ ] Brain Mesh downloads
- [ ] No BytesIO crashes
- [ ] Files have content (> 0 bytes)

### Stability
- [ ] Can expand/collapse panels without losing results
- [ ] Can scroll without losing results
- [ ] Can click "Clear Stage-2 Results" and re-run
- [ ] No double-run if button clicked twice

---

## 🎯 FINAL VERDICT

**PASS:** All checkboxes above are checked ✅  
**FAIL:** Any checkbox unchecked or error occurred ❌

**If PASS:**
```
✅ GOLDEN RUN PASSED
- Stage-1: Classification working
- Stage-2: 3D reconstruction working
- Files: All outputs generated
- Downloads: No crashes
- Stability: Results persist
- Status: PRODUCTION READY
```

**If FAIL:**
```
❌ GOLDEN RUN FAILED
- Fill out failure report template above
- Paste to QA engineer (me)
- Include: scan_id, traceback, file checks, console logs
```

---

## 📋 QUICK REFERENCE

**Streamlit URL:** http://localhost:8501  
**Test Image:** `uploads/BT-MRI_Test_GL_2.jpg`  
**Output Path:** `results/streamlit_runs/<scan_id>/`  
**Log File:** `streamlit_golden_run.log`  

**Stage-2 Settings:**
- MedSAM: OFF
- Backend: heuristic
- Slices: 8
- Meshes: ON

**Critical Safety:**
- ✅ Downloads use `path.read_bytes()` (no BytesIO)
- ✅ Tumor mesh absence is OK if explained
- ✅ Button disables during processing
- ✅ Results persist across reruns

---

## 🚀 READY TO TEST

**Start with STEP 1 terminal commands, then follow UI steps in order.**

**Good luck! 🎯**

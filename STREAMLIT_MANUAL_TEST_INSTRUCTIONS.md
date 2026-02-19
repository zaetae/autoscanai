# Streamlit Manual Test Instructions

**Streamlit is running at:** http://localhost:8501

Execute these tests in order and record results.

---

## TEST 1: Stage-1 Only (Fast)

### Steps:
1. Open http://localhost:8501 in browser
2. Click **"💣 NUKE ALL CACHES & RESTART STAGE-1"** (red button in sidebar)
3. Upload: `uploads/BT-MRI_Test_GL_2.jpg`
4. Wait for Stage-1 classification to complete
5. Expand **"🔬 === STAGE-1 TRUTH PANEL ==="**

### Verify:
- [ ] File SHA256: `3c71603afc31b9b0bfb48811322be4e76dfb270423a51530676b9be90a44a4d2`
- [ ] Motion detected: `False`
- [ ] Maxwell top1: `glioma (0.803824)`
- [ ] Multidomain top1: `glioma (0.998502)`
- [ ] Motion top1: `notumor (0.524045)`
- [ ] Ensemble top1: `glioma (0.721027)`
- [ ] Entropy: `0.838511`
- [ ] GradCAM visualization renders
- [ ] Download GradCAM button works

### Expected Result:
✅ All values match CLI baseline exactly

---

## TEST 2: Stage-2 Heuristic (Stable)

### Steps:
1. Keep same image uploaded (BT-MRI_Test_GL_2.jpg)
2. In sidebar, set:
   - **Use MedSAM:** OFF
   - **Volume backend:** heuristic
   - **Number of slices:** 8
   - **Export 3D meshes:** ON
3. Click **"Run 3D Reconstruction"**
4. Wait for completion (may take 20-30 seconds)

### Verify:
- [ ] Status shows: "success"
- [ ] Primary model: "ResNet-50"
- [ ] Segmentation source: "resnet50"
- [ ] Volume backend: "heuristic"
- [ ] Download buttons appear for:
  - [ ] Brain Volume (NIfTI)
  - [ ] Tumor Mask (NIfTI)
  - [ ] Brain Mesh (OBJ)
  - [ ] Tumor Mesh (OBJ)
  - [ ] Visualizations (PNG)

### Expected Result:
✅ Reconstruction completes successfully with all outputs

---

## TEST 3: Stage-2 MedSAM Refinement (Optional)

**Only if MedSAM is installed**

### Steps:
1. Keep same image
2. In sidebar, set:
   - **Use MedSAM:** ON
   - **MedSAM model:** wanglab/medsam-vit-base
   - **Volume backend:** heuristic
   - **Number of slices:** 16
3. Click **"Run 3D Reconstruction"**

### Verify:
- [ ] Either:
  - Segmentation source: "medsam" (if successful)
  - OR: Segmentation source: "resnet50" with warning about fallback
- [ ] Reconstruction completes
- [ ] Outputs downloadable

### Expected Result:
✅ Either MedSAM works OR graceful fallback to ResNet-50

---

## TEST 4: Stage-2 Diffusion Demo (Optional)

**Only if diffusers is installed**

### Steps:
1. Keep same image
2. In sidebar, set:
   - **Use MedSAM:** OFF
   - **Volume backend:** diffusion
   - **Diffusion model:** hf-internal-testing/tiny-stable-diffusion-pipe
   - **Number of slices:** 4
3. Click **"Run 3D Reconstruction"**

### Verify:
- [ ] Warning appears about synthetic/demo nature
- [ ] Volume backend: "diffusion" OR "heuristic" (if fallback)
- [ ] Reconstruction completes
- [ ] Metadata JSON shows diffusion parameters

### Expected Result:
✅ Either diffusion works OR graceful fallback with warning

---

## After All Tests: Verify Outputs

Run this command to check output directory:

```bash
python - <<'PY'
from pathlib import Path
p = Path("results/streamlit_runs")
if p.exists():
    runs = sorted(p.glob("*"), key=lambda x: x.stat().st_mtime, reverse=True)
    print("Latest Streamlit run:", runs[0] if runs else "None")
    if runs:
        r = runs[0]
        for sub in ["volumes","meshes","visualizations"]:
            sp = r/sub
            print(f"  {sub}: exists={sp.exists()}, count={len(list(sp.glob('*'))) if sp.exists() else 0}")
else:
    print("No streamlit_runs directory found")
PY
```

### Expected:
- Latest run folder exists in `results/streamlit_runs/`
- Contains subdirectories: volumes, meshes, visualizations
- Files present in each subdirectory

---

## Record Results

After completing all tests, fill in:

**TEST 1 (Stage-1):** PASS / FAIL  
**TEST 2 (Heuristic):** PASS / FAIL  
**TEST 3 (MedSAM):** PASS / FAIL / SKIPPED  
**TEST 4 (Diffusion):** PASS / FAIL / SKIPPED  
**Output Directory:** PASS / FAIL  

**Any errors encountered:**
```
[paste error messages here]
```

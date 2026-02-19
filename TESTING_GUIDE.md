# 🧪 Testing Guide - Phase 1 Improvements

**Date:** December 23, 2024  
**Status:** Ready for testing

---

## 🚀 Quick Start

### Test in Streamlit App (Recommended)

```bash
# 1. Start the app
streamlit run notebooks/app.py --server.port 8501

# 2. Open browser
# http://localhost:8501

# 3. Upload a test image
# - Glioma: data/maxwell_brain_tumor/multi_class_dataset/glioma/Orvile_glioma_882.jpg
# - Meningioma: data/Testing_noisy/meningioma/Te-me_0094.jpg
# - Pituitary: data/Testing_noisy/pituitary/Te-pi_0105.jpg

# 4. Scroll to "Reference 3D Brain + Tumor Visualization"

# 5. Click "🚀 Generate Reference 3D Brain + Tumor"

# 6. Watch for improvements:
#    ✅ "Tumor type: glioma (using type-specific constraints)"
#    ✅ "ABC/2 volume estimate: X mm³"
#    ✅ "Dimensions (A×B×C): X × Y × Z mm"
#    ✅ Different max sizes per tumor type
```

---

## 📊 What to Look For

### 1. Tumor Type Detection ✅
```
Step 2/3: Creating 3D atlas brain + tumor...
  Tumor type: glioma (using type-specific constraints)
```

**Expected:**
- Automatically detects tumor type from AI prediction
- Shows which type is being used

---

### 2. ABC/2 Volume Estimation ✅
```
[Tumor] Creating soft 3D blob from 2D mask...
  Tumor type: glioma
  Edge sharpness: diffuse (sigma=(8, 4, 4))
  Iso threshold: 0.45
  ABC/2 volume estimate: 7021677.4 mm³
  Dimensions (A×B×C): 268.1 × 187.9 × 268.1 mm
```

**Expected:**
- Shows volume in mm³
- Shows 3D dimensions (A, B, C)
- Different volumes for different tumor types

---

### 3. Type-Specific Constraints ✅
```
[Size Control - glioma]
  Brain voxels: 358,377
  Tumor voxels (iso=0.45): 44,883
  Ratio: 12.5% (max for glioma: 15.0%)
```

**Expected:**
- Different max percentages:
  - Glioma: 15%
  - Meningioma: 10%
  - Pituitary: 3%

---

### 4. Auto-Adjustment ✅
```
⚠️  Tumor too large! Adjusting...
  New threshold: 0.80
  New tumor voxels: 17,875
  New ratio: 5.0%
```

**Expected:**
- Automatically shrinks if too large
- Stays within type-specific limits

---

### 5. Successful Completion ✅
```
✓ Reference 3D generation complete!
```

**Expected:**
- No crashes (macOS fix working)
- 3D visualization displayed
- GIF animation created
- Download buttons available

---

## 🧪 Test Cases

### Test 1: Glioma (Large Tumor)

**Image:** `data/maxwell_brain_tumor/multi_class_dataset/glioma/Orvile_glioma_882.jpg`

**Expected Results:**
```
✅ Prediction: glioma (high confidence)
✅ ABC/2 volume: ~7,000,000 mm³ (large)
✅ Max size: 15% (allows large tumors)
✅ Edge: diffuse (sigma=(8,4,4))
✅ Iso threshold: 0.45
✅ Shape: Spherical (depth ratio = 1.0)
```

**Visual Check:**
- Large tumor visible in 3D
- Blurred edges (infiltrative)
- Roughly spherical shape

---

### Test 2: Meningioma (Medium Tumor)

**Image:** `data/Testing_noisy/meningioma/Te-me_0094.jpg`

**Expected Results:**
```
✅ Prediction: meningioma
✅ ABC/2 volume: ~1,000,000 mm³ (medium)
✅ Max size: 10% (moderate limit)
✅ Edge: sharp (sigma=(4,2,2))
✅ Iso threshold: 0.50
✅ Shape: Flatter (depth ratio = 0.7)
```

**Visual Check:**
- Medium-sized tumor
- Sharp, well-defined edges
- Slightly flattened shape

---

### Test 3: Pituitary (Small Tumor)

**Image:** `data/Testing_noisy/pituitary/Te-pi_0105.jpg`

**Expected Results:**
```
✅ Prediction: pituitary
✅ ABC/2 volume: ~300,000 mm³ (small)
✅ Max size: 3% (very strict)
✅ Edge: sharp (sigma=(3,2,2))
✅ Iso threshold: 0.55
✅ Shape: Compact (depth ratio = 0.8)
```

**Visual Check:**
- Very small tumor
- Sharp edges
- Compact, round shape

---

## 🔍 Detailed Verification

### Check 1: Console Output

**Look for these messages:**
```
✅ "Using tumor type: [type]"
✅ "ABC/2 volume estimate: [number] mm³"
✅ "Dimensions (A×B×C): [X] × [Y] × [Z] mm"
✅ "Edge sharpness: [diffuse/sharp]"
✅ "Ratio: X.X% (max for [type]: Y.Y%)"
```

---

### Check 2: Terminal Output

**Run command line test:**
```bash
python src/run_reference_3d_from_2d.py \
    "data/maxwell_brain_tumor/multi_class_dataset/glioma/Orvile_glioma_882.jpg" \
    --model models/autoscanai_resnet18_best.pth \
    --atlas assets/atlases/MNI152_T1_1mm_brain.nii.gz \
    --atlas-size 128 128 128 \
    --no-gif
```

**Expected output:**
```
Using tumor type: glioma
ABC/2 volume estimate: 7021677.4 mm³
Dimensions (A×B×C): 268.1 × 187.9 × 268.1 mm
Ratio: 12.5% (max for glioma: 15.0%)
✓ Success!
```

---

### Check 3: Output Files

**Verify these files exist:**
```
results/test_phase1_improvements/
├── tumor_mask/
│   ├── tumor_mask.npy
│   ├── gradcam_heatmap.npy
│   └── tumor_mask_visualization.png
├── volumes_3d/
│   ├── atlas_brain_reference.nii.gz
│   ├── brain_mask_clean.nii.gz
│   ├── tumor_prob_volume.nii.gz
│   ├── tumor_mask_no_treatment.nii.gz
│   ├── tumor_mask_treatment.nii.gz
│   └── overview_3d_volumes.png
└── renders/
    ├── brain_tumor_3d.png
    ├── brain_tumor_3d.gif (if not --no-gif)
    ├── growth/
    │   └── brain_tumor_3d.png
    └── treatment/
        └── brain_tumor_3d.png
```

---

## 🐛 Troubleshooting

### Issue 1: "noise library not available"

**Symptom:**
```
Warning: 'noise' library not available, using simplified noise
```

**Fix:**
```bash
pip install noise
```

**Impact:** Perlin noise will use fallback (still works, just simpler)

---

### Issue 2: macOS NSWindow crash

**Symptom:**
```
NSWindow should only be instantiated on the main thread!
Exit code: 134
```

**Fix:** Already implemented! Should see:
```
⚠️  Running on macOS in non-main thread - using matplotlib fallback
✓ Using matplotlib for rendering
```

**Impact:** Uses matplotlib instead of PyVista (slightly lower quality but works)

---

### Issue 3: Tumor too large

**Symptom:**
```
⚠️  Tumor too large! Adjusting...
```

**Fix:** This is expected behavior! The system automatically adjusts.

**Impact:** Tumor will be shrunk to fit within type-specific limits

---

### Issue 4: Model not found

**Symptom:**
```
FileNotFoundError: models/autoscanai_resnet18_best.pth
```

**Fix:**
```bash
# Check model exists
ls -la models/

# Should see:
# autoscanai_resnet18_best.pth
```

---

## ✅ Success Criteria

### Phase 1 is working correctly if:

1. ✅ **ABC/2 volumes are calculated**
   - Shows volume in mm³
   - Shows dimensions (A×B×C)
   - Different for each tumor type

2. ✅ **Type-specific constraints applied**
   - Glioma: 15% max
   - Meningioma: 10% max
   - Pituitary: 3% max

3. ✅ **Edge characteristics correct**
   - Glioma: diffuse (sigma=8,4,4)
   - Meningioma: sharp (sigma=4,2,2)
   - Pituitary: sharp (sigma=3,2,2)

4. ✅ **No crashes on macOS**
   - Streamlit app completes
   - Uses matplotlib fallback if needed

5. ✅ **Output files generated**
   - All NIfTI files created
   - Visualizations rendered
   - GIFs created (if enabled)

---

## 📊 Performance Benchmarks

### Expected Processing Times

| Step | Time | Notes |
|------|------|-------|
| GradCAM | 2-3s | AI prediction + heatmap |
| ABC/2 calculation | <1s | Very fast |
| 3D volume generation | 10-15s | Atlas + tumor blob |
| Size control | 1-2s | Auto-adjustment |
| Rendering | 15-20s | Mesh extraction + render |
| **Total** | **30-40s** | For 128³ volume |

**With Perlin noise (synthetic atlas):** +2-3s  
**With GIF creation:** +10-15s

---

## 🎯 Quality Checks

### Visual Quality

**Brain:**
- ✅ Smooth surface
- ✅ Realistic shape
- ✅ Good lighting
- ✅ No artifacts

**Tumor:**
- ✅ Appropriate size for type
- ✅ Correct edge sharpness
- ✅ Good contrast with brain
- ✅ Realistic shape

**Rendering:**
- ✅ Good camera angle
- ✅ Proper transparency
- ✅ Clear visualization
- ✅ Professional appearance

---

## 📝 Test Report Template

```markdown
# Test Report - Phase 1 Improvements

**Date:** [Date]
**Tester:** [Name]
**Environment:** [macOS/Linux/Windows]

## Test Results

### Test 1: Glioma
- [ ] ABC/2 volume calculated
- [ ] Max size: 15%
- [ ] Diffuse edges
- [ ] Large tumor visible
- [ ] No crashes

### Test 2: Meningioma
- [ ] ABC/2 volume calculated
- [ ] Max size: 10%
- [ ] Sharp edges
- [ ] Medium tumor visible
- [ ] No crashes

### Test 3: Pituitary
- [ ] ABC/2 volume calculated
- [ ] Max size: 3%
- [ ] Sharp edges
- [ ] Small tumor visible
- [ ] No crashes

## Issues Found
[List any issues]

## Overall Assessment
- Quality: [1-5 stars]
- Performance: [Acceptable/Slow/Fast]
- Stability: [Stable/Crashes]
- Recommendation: [Pass/Fail]
```

---

## 🚀 Next Steps After Testing

### If tests pass ✅
1. Review `FUTURE_IMPROVEMENTS_ROADMAP.md`
2. Choose next phase (2, 3, or 4)
3. Start implementation

### If tests fail ❌
1. Check troubleshooting section
2. Verify dependencies installed
3. Check file paths
4. Review error messages
5. Report issues

---

## 📞 Quick Reference

### Start Streamlit App
```bash
streamlit run notebooks/app.py --server.port 8501
```

### Run Command Line Test
```bash
python src/run_reference_3d_from_2d.py \
    "path/to/image.jpg" \
    --model models/autoscanai_resnet18_best.pth \
    --atlas assets/atlases/MNI152_T1_1mm_brain.nii.gz
```

### Check Dependencies
```bash
pip list | grep -E "noise|pyvista|nibabel|streamlit"
```

### View Results
```bash
# Open results directory
open results/test_phase1_improvements/

# View specific render
open results/test_phase1_improvements/renders/brain_tumor_3d.png
```

---

**Document Created:** December 23, 2024  
**Status:** Ready for testing  
**Phase:** Phase 1 Complete ✅

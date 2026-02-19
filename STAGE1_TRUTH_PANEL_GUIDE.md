# Stage 1 Truth Panel - Complete Implementation Guide

**Date:** 2026-01-01  
**Git Commit:** 99ec08d  
**Status:** ✅ READY FOR USER TESTING

---

## 🎯 Objective

Prove exactly what the running Streamlit session is doing on uploaded image bytes and reconcile any discrepancies between Streamlit UI predictions and expected behavior.

---

## ✅ Implementation Complete

### 1. ✅ Stage-1 Truth Panel in Streamlit UI

**Location:** `app_streamlit.py` - Expandable section after image upload

**Access:** Upload an image, then expand "🔬 === STAGE-1 TRUTH PANEL === (Current Upload)"

**Shows 9 comprehensive sections:**

1. **Which code file is running**
   - `__file__` absolute path
   - Working directory
   - Git commit hash
   - `sys.path` entries (first 10)

2. **Which Stage-1 loader is used**
   - `stage1_loader.__file__`
   - `load_stage1_models.__module__`
   - `get_stage1_preprocessing.__module__`

3. **Exact uploaded file identity**
   - Filename
   - File size in bytes
   - SHA256 hash of raw uploaded bytes
   - First 16 bytes (hex)

4. **Exact tensor identity (after preprocessing)**
   - Tensor shape, dtype, device
   - Min, max, mean, std

5. **Motion correction status**
   - Motion detected (yes/no)
   - Motion score (sharpness)
   - SHA256 of image used for model (after motion correction if applied)

6. **Exact checkpoint identity** (for each model)
   - Absolute path
   - SHA256 hash
   - Temperature value
   - Strict load status
   - Missing/unexpected keys count
   - `conv1.in_channels` and `fc.out_features`

7. **Exact prediction (per-model)**
   - Temperature used
   - Raw logits
   - Calibrated probabilities
   - Top1 class and confidence

8. **Exact ensemble prediction**
   - Ensemble weights
   - Ensemble probabilities
   - Top1 class and confidence
   - Entropy

9. **Sanity checks**
   - Probability sum (should be ~1.0)
   - NaN detection
   - Entropy check (not uniform)

### 2. ✅ NUKE ALL CACHES Button

**Location:** Sidebar in Streamlit

**Features:**
- **"💣 NUKE ALL CACHES & RESTART STAGE-1"** button (primary/red)
- Clears `st.cache_resource` AND `st.cache_data`
- Forces complete reload
- Shows "Models loaded at: [timestamp]"

### 3. ✅ CLI Same-Bytes Validator

**Location:** `scripts/validate_stage1_from_bytes.py`

**Purpose:** Prove whether Streamlit and CLI produce identical results on identical bytes

**Usage:**
```bash
# Basic usage
python scripts/validate_stage1_from_bytes.py uploads/BT-MRI_Test_GL_2.jpg

# Disable motion correction
python scripts/validate_stage1_from_bytes.py uploads/BT-MRI_Test_GL_2.jpg --no-motion-correction
```

**Output:** Identical truth panel format as Streamlit, including:
- SHA256 of raw uploaded bytes
- SHA256 of image used for model
- Per-model predictions
- Ensemble prediction
- All sanity checks

---

## 🔍 How to Use

### Step 1: Test in Streamlit

```bash
streamlit run app_streamlit.py
```

1. Upload an image (e.g., `uploads/BT-MRI_Test_GL_2.jpg`)
2. Expand "🔬 === STAGE-1 TRUTH PANEL ===" 
3. **Record the following:**
   - SHA256 (raw uploaded bytes)
   - SHA256 (image used for model)
   - Motion correction applied (yes/no)
   - Per-model predictions
   - Ensemble prediction
   - Final class and confidence

### Step 2: Test in CLI with Same Image

```bash
python scripts/validate_stage1_from_bytes.py uploads/BT-MRI_Test_GL_2.jpg
```

**Record the same values from CLI output.**

### Step 3: Compare

**If SHA256 hashes match and predictions differ:**
- There's a runtime difference in how the code executes
- Check for:
  - Different preprocessing pipeline
  - Different model weights loaded
  - Different ensemble logic
  - Caching issues

**If SHA256 hashes differ:**
- Motion correction is being applied differently
- Try CLI with `--no-motion-correction` flag
- Check motion detection threshold

**If everything matches:**
- Stage 1 is working correctly
- The "wrong" predictions may be expected behavior
- Verify against training data expectations

---

## 📊 Example Output

### CLI Validator Output (BT-MRI_Test_GL_2.jpg)

```
3. EXACT UPLOADED FILE IDENTITY
  Filename: BT-MRI_Test_GL_2.jpg
  File size: 6207 bytes
  SHA256 (raw uploaded bytes): 3c71603afc31b9b0bfb48811322be4e76dfb270423a51530676b9be90a44a4d2
  First 16 bytes (hex): ffd8ffe000104a464946000101000001

4. EXACT TENSOR IDENTITY (After Preprocessing)
  Tensor shape: torch.Size([1, 1, 224, 224])
  Min: -2.117904, Max: 2.009162
  Mean: -1.634926, Std: 0.695379

5. MOTION CORRECTION STATUS
  Motion detected: False
  Motion score (sharpness): 639.764349
  SHA256 (original = used): f3efdff187334f3232541024a831d880ba7289d430f4941caef9107958cf82bb

7. EXACT PREDICTION (Per-Model)
  Maxwell:
    Temperature: 0.577722
    Calibrated probs: [0.8038236  0.14153022 0.0062358  0.04841045]
    Top1: glioma (0.803824)
  
  Multidomain:
    Temperature: 1.199770
    Calibrated probs: [9.9850178e-01 1.3485393e-03 7.3797120e-05 7.5870994e-05]
    Top1: glioma (0.998502)
  
  Motion:
    Temperature: 1.000000
    Calibrated probs: [4.8471169e-04 4.7523630e-01 5.2404463e-01 2.3439841e-04]
    Top1: notumor (0.524045)

8. EXACT ENSEMBLE PREDICTION
  Ensemble weights: [0.4 0.4 0.2]
  Ensemble probs: [0.7210271  0.15219876 0.10733277 0.01944141]
  Ensemble top1: glioma (index 0)
  Ensemble confidence: 0.721027
  Entropy: 0.838511

✅ All sanity checks passed
```

---

## 🔧 Troubleshooting

### Issue: Streamlit shows different prediction than CLI

**Diagnosis Steps:**

1. **Compare SHA256 hashes**
   - If raw uploaded bytes differ → Different file uploaded
   - If image-for-model differs → Motion correction difference

2. **Check motion correction**
   - Streamlit Truth Panel shows motion status
   - CLI shows motion status
   - Try CLI with `--no-motion-correction` to match Streamlit if needed

3. **Check model loading**
   - Compare checkpoint SHA256 hashes
   - Verify temperature values match
   - Check strict loading status

4. **Clear all caches**
   - Click "💣 NUKE ALL CACHES & RESTART STAGE-1" in Streamlit
   - Verify new timestamp
   - Re-upload image and check again

5. **Check preprocessing**
   - Compare tensor min/max/mean/std between Streamlit and CLI
   - Should be identical for same image bytes

### Issue: Predictions seem "wrong"

**Validation Steps:**

1. **Check if predictions are actually wrong**
   - Compare with training data expectations
   - Verify ground truth labels
   - Check if this is expected model behavior

2. **Verify model checkpoints**
   - SHA256 hashes should match known good checkpoints
   - Temperature values should match training

3. **Check ensemble logic**
   - Weights: [0.4, 0.4, 0.2] for [Maxwell, Multidomain, Motion]
   - Verify weighted average is computed correctly

4. **Check sanity constraints**
   - Probabilities sum to 1.0 ✅
   - No NaN values ✅
   - Entropy not uniform ✅
   - Top confidence > 35% ✅

### Issue: Motion correction changing results unexpectedly

**Investigation:**

1. **Check motion score**
   - Truth Panel shows exact sharpness score
   - Threshold is in `motion_utils.py`

2. **Compare with/without motion correction**
   - CLI: Run with `--no-motion-correction`
   - Streamlit: Add toggle (future enhancement)

3. **Verify motion correction SHA256**
   - Truth Panel shows SHA256 before and after motion correction
   - Compare these values between runs

---

## 🎯 Acceptance Criteria

**✅ PASS if:**
1. Streamlit Truth Panel shows all 9 sections correctly
2. CLI validator produces identical output format
3. For same image file:
   - SHA256 (raw bytes) matches between Streamlit and CLI
   - SHA256 (image for model) matches if motion correction status is same
   - Per-model predictions match (within floating point precision)
   - Ensemble prediction matches
   - Final class and confidence match

**❌ FAIL if:**
1. SHA256 hashes differ for same file
2. Predictions differ for same SHA256 bytes
3. Sanity checks fail (prob sum ≠ 1.0, NaN values, etc.)
4. Checkpoint SHA256 differs from expected
5. Architecture validation fails (conv1 ≠ 1 channel, fc ≠ 4 classes)

---

## 📁 Files Modified/Created

### Created:
- `scripts/validate_stage1_from_bytes.py` - CLI same-bytes validator
- `STAGE1_TRUTH_PANEL_GUIDE.md` - This document

### Modified:
- `app_streamlit.py` - Added:
  - Stage-1 Truth Panel (9 sections)
  - NUKE ALL CACHES button
  - Uploaded bytes SHA256 computation
  - Image-for-model SHA256 computation
  - Per-model results tracking
  - Entropy calculation

---

## 🚀 Next Steps for User

1. **Run Streamlit:**
   ```bash
   streamlit run app_streamlit.py
   ```

2. **Upload a test image** (e.g., `uploads/BT-MRI_Test_GL_2.jpg`)

3. **Expand Truth Panel** and record:
   - SHA256 (raw uploaded bytes): `3c71603afc31b9b0bfb48811322be4e76dfb270423a51530676b9be90a44a4d2`
   - Final prediction: `GLIOMA (72.10%)`

4. **Run CLI validator on same image:**
   ```bash
   python scripts/validate_stage1_from_bytes.py uploads/BT-MRI_Test_GL_2.jpg
   ```

5. **Compare outputs:**
   - SHA256 hashes should match exactly
   - Predictions should match exactly
   - If they differ, the Truth Panel will show exactly where the difference is

6. **If predictions are "wrong":**
   - Check if they match expected training behavior
   - Verify checkpoint SHA256 against known good checkpoints
   - Check if motion correction is affecting results unexpectedly
   - Try clearing all caches with NUKE button

---

## 📊 Known Good Reference Values

**For BT-MRI_Test_GL_2.jpg:**
```
File SHA256: 3c71603afc31b9b0bfb48811322be4e76dfb270423a51530676b9be90a44a4d2
File size: 6207 bytes
Motion detected: False
Tensor shape: [1, 1, 224, 224]
Tensor range: [-2.118, 2.009]
Prediction: GLIOMA (72.10%)
Entropy: 0.8385
```

**Checkpoint SHA256 hashes:**
```
Maxwell:     2a248cfd9b7080ee129bd8fde0af1f18174d6932b9d50b513091b01f966db7c5
Multidomain: 0622825750fc0c2618885e82ca5d803bca5248cb83b891046cbd9a94fc024640
Motion:      5cc8722d0107501ed5a693a55fb26d2b60ef43b8c5b528afdbb8ecbd53c8a3e6
```

---

## ✅ Summary

The Stage-1 Truth Panel is now fully implemented and provides complete transparency into:
- What code is running
- What bytes are being processed
- What models are loaded
- What predictions are produced

This allows you to definitively prove whether Streamlit and CLI produce identical results on identical bytes, and if not, exactly where the difference occurs.

**The system is ready for your testing.**

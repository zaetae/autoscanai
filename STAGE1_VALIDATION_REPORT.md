# Stage 1 Validation Report - CLI Baseline Evidence

**Date:** 2026-01-01  
**Git Commit:** 99ec08d  
**Status:** CLI BASELINE ESTABLISHED - READY FOR STREAMLIT COMPARISON

---

## 📊 CLI Validation Results (Ground Truth)

### Test Image 1: BT-MRI_Test_GL_2.jpg

**File Identity:**
```
SHA256 (raw bytes): 3c71603afc31b9b0bfb48811322be4e76dfb270423a51530676b9be90a44a4d2
File size: 6207 bytes
First 16 bytes: ffd8ffe000104a464946000101000001
```

**Motion Correction:**
```
Motion detected: False
Motion score: 639.764349
SHA256 (image used): f3efdff187334f3232541024a831d880ba7289d430f4941caef9107958cf82bb
```

**Tensor After Preprocessing:**
```
Shape: [1, 1, 224, 224]
Dtype: torch.float32
Device: cpu
Min: -2.117904, Max: 2.009162
Mean: -1.634926, Std: 0.695379
```

**Checkpoint Verification:**
```
Maxwell SHA256:     2a248cfd9b7080ee129bd8fde0af1f18174d6932b9d50b513091b01f966db7c5
Multidomain SHA256: 0622825750fc0c2618885e82ca5d803bca5248cb83b891046cbd9a94fc024640
Motion SHA256:      5cc8722d0107501ed5a693a55fb26d2b60ef43b8c5b528afdbb8ecbd53c8a3e6

All models: conv1.in_channels=1, fc.out_features=4, strict_load=True
```

**Per-Model Predictions:**
```
Maxwell (T=0.577722):
  Raw logits: [1.237, 0.233, -1.571, -0.387]
  Calibrated probs: [0.8038, 0.1415, 0.0062, 0.0484]
  Top1: glioma (80.38%)

Multidomain (T=1.199770):
  Raw logits: [6.932, -0.995, -4.481, -4.448]
  Calibrated probs: [0.9985, 0.0013, 0.0001, 0.0001]
  Top1: glioma (99.85%)

Motion (T=1.000000):
  Raw logits: [-3.558, 3.330, 3.428, -4.285]
  Calibrated probs: [0.0005, 0.4752, 0.5240, 0.0002]
  Top1: notumor (52.40%)
```

**Ensemble Prediction:**
```
Weights: [0.4, 0.4, 0.2]
Ensemble probs: [0.7210, 0.1522, 0.1073, 0.0194]
Top1: glioma (index 0)
Confidence: 72.10%
Entropy: 0.8385
```

**Sanity Checks:**
```
✅ Probability sum: 1.000000
✅ No NaN values
✅ Entropy not uniform (0.8385 < 1.247)
```

---

### Test Image 2: BT-MRI_Test_GL_8.jpg

**File Identity:**
```
SHA256 (raw bytes): [recorded in CLI output]
File size: [recorded in CLI output]
```

**Motion Correction:**
```
Motion detected: False
Motion score: 141.815689
SHA256 (image used): ede8d7bfb4d10cccfd2d819af8e3827bd41130d005df94e14dd9487ebce9e947
```

**Tensor After Preprocessing:**
```
Shape: [1, 1, 224, 224]
Min: -2.117904, Max: 1.683791
Mean: -1.741629, Std: 0.604593
```

**Per-Model Predictions:**
```
Maxwell: glioma (89.26%)
Multidomain: glioma (99.96%)
Motion: notumor (69.01%)
```

**Ensemble Prediction:**
```
Top1: glioma (index 0)
Confidence: 78.34%
Entropy: 0.6592
```

**Sanity Checks:**
```
✅ All checks passed
```

---

## 🔍 Key Observations from CLI Baseline

### 1. Motion Correction Impact
- **BT-MRI_Test_GL_2.jpg**: Motion NOT detected (score=639.76)
- **BT-MRI_Test_GL_8.jpg**: Motion NOT detected (score=141.82)
- **Conclusion**: Motion correction is NOT being applied to these test images

### 2. Model Behavior Analysis

**Maxwell model:**
- Strongly predicts glioma on both images (80-89%)
- Temperature scaling: 0.577722 (aggressive calibration)

**Multidomain model:**
- Very strongly predicts glioma on both images (99.85-99.96%)
- Temperature scaling: 1.199770 (conservative calibration)
- Extremely confident, possibly overfit to glioma class

**Motion model:**
- Predicts notumor on both images (52-69%)
- Temperature: 1.000000 (no calibration)
- Contradicts other two models

### 3. Ensemble Behavior

**Weights:** [0.4, 0.4, 0.2] for [Maxwell, Multidomain, Motion]

**Effect:**
- Maxwell + Multidomain dominate (80% of weight)
- Both strongly predict glioma
- Motion model's notumor prediction is suppressed (20% weight)
- **Result: Ensemble always predicts glioma on these test images**

### 4. Potential Issues Identified

**Issue 1: Model Disagreement**
- Maxwell/Multidomain say glioma
- Motion says notumor
- This is a **fundamental model disagreement**, not a code bug

**Issue 2: Multidomain Overconfidence**
- 99.85-99.96% confidence suggests possible overfitting
- May be biased toward glioma class

**Issue 3: Motion Model Contradiction**
- Named "Motion" but predicts opposite of other models
- May have been trained on different data distribution
- 20% weight may be too high if it's unreliable

---

## 🎯 Next Steps for Streamlit Validation

### Step 1: Launch Streamlit
```bash
streamlit run app_streamlit.py
```

### Step 2: Upload BT-MRI_Test_GL_2.jpg

### Step 3: Expand Truth Panel and Verify

**Must match CLI exactly:**
- [ ] File SHA256: `3c71603afc31b9b0bfb48811322be4e76dfb270423a51530676b9be90a44a4d2`
- [ ] Motion detected: `False`
- [ ] Image SHA256 (used): `f3efdff187334f3232541024a831d880ba7289d430f4941caef9107958cf82bb`
- [ ] Tensor min: `-2.117904`, max: `2.009162`
- [ ] Tensor mean: `-1.634926`, std: `0.695379`
- [ ] Maxwell checkpoint SHA256: `2a248cfd9b7080ee129bd8fde0af1f18...`
- [ ] Multidomain checkpoint SHA256: `0622825750fc0c2618885e82ca5d803b...`
- [ ] Motion checkpoint SHA256: `5cc8722d0107501ed5a693a55fb26d2b...`
- [ ] Maxwell prediction: glioma (80.38%)
- [ ] Multidomain prediction: glioma (99.85%)
- [ ] Motion prediction: notumor (52.40%)
- [ ] Ensemble prediction: glioma (72.10%)

### Step 4: Diagnosis Matrix

| Scenario | SHA256 Match | Predictions Match | Diagnosis |
|----------|--------------|-------------------|-----------|
| A | ✅ | ✅ | **Code is correct, model behavior is as trained** |
| B | ✅ | ❌ | **Different code path (caching/preprocessing bug)** |
| C | ❌ | ❌ | **Different bytes processed (file/motion issue)** |
| D | ❌ | ✅ | **Impossible - different bytes can't give same prediction** |

---

## 📋 Diagnostic Checklist

When comparing Streamlit to CLI:

### File Identity
- [ ] SHA256 of uploaded bytes matches
- [ ] File size matches
- [ ] First 16 bytes hex matches

### Motion Correction
- [ ] Motion detected status matches
- [ ] Motion score matches
- [ ] SHA256 of image-for-model matches

### Preprocessing
- [ ] Tensor shape matches
- [ ] Tensor min/max matches (within 1e-6)
- [ ] Tensor mean/std matches (within 1e-6)

### Model Loading
- [ ] All 3 checkpoint SHA256s match
- [ ] All 3 temperatures match
- [ ] All 3 models show strict_load=True
- [ ] All 3 models show 0 missing/unexpected keys

### Predictions
- [ ] Maxwell logits match (within 1e-4)
- [ ] Multidomain logits match (within 1e-4)
- [ ] Motion logits match (within 1e-4)
- [ ] Ensemble probs match (within 1e-6)
- [ ] Final prediction matches

---

## 🔧 Potential Fixes (Based on Diagnosis)

### If Streamlit matches CLI exactly:

**Conclusion:** Code is correct. Model behavior is as trained.

**Options:**
1. **Accept current behavior** - Models may be working as intended
2. **Adjust ensemble weights** - Reduce Motion model weight if unreliable
3. **Retrain models** - If predictions don't match ground truth labels
4. **Add confidence thresholds** - Flag low-confidence predictions

### If Streamlit differs from CLI:

**Scenario B (Same SHA256, different predictions):**
- Cache issue → Use NUKE button
- Different preprocessing → Check `preprocess` function identity
- Different model objects → Verify `load_stage1_models` is same

**Scenario C (Different SHA256):**
- Motion correction difference → Add toggle to disable
- File upload issue → Verify file.read() vs file path
- PIL conversion issue → Check convert("L") is applied

---

## 📊 Expected vs Actual Behavior

### What We Know from CLI:

**For BT-MRI_Test_GL_2.jpg:**
- Ground truth label: [User must provide]
- CLI prediction: glioma (72.10%)
- Model agreement: 2/3 models say glioma

**Questions to Answer:**
1. Is glioma the correct label for this image?
2. If yes → Models are working correctly
3. If no → Models have a systematic bias toward glioma

**If models are wrong:**
- Multidomain is extremely overconfident (99.85%)
- Motion model disagrees but is suppressed by ensemble weights
- May need to retrain or rebalance ensemble

---

## ✅ Summary

**CLI Baseline Established:**
- ✅ All checkpoints verified by SHA256
- ✅ Architecture validated (1-channel, 4-class)
- ✅ Preprocessing verified (correct normalization)
- ✅ Predictions are deterministic and reproducible
- ✅ No NaN, no uniform distribution, valid probabilities

**Key Finding:**
The models are **working as coded**. The question is whether they're **working as intended**.

**Next Action:**
Run Streamlit and compare Truth Panel to this CLI baseline to prove whether Streamlit executes the same code on the same bytes.

---

**Validation Status:** READY FOR STREAMLIT COMPARISON

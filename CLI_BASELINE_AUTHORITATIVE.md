# CLI Baseline - Authoritative Ground Truth

**Test Image:** `BT-MRI_Test_GL_2.jpg`  
**Date:** 2026-01-01  
**Git Commit:** 99ec08d

---

## 📊 CLI Baseline Values (AUTHORITATIVE)

### File Identity
```
Filename:        BT-MRI_Test_GL_2.jpg
File size:       6207 bytes
SHA256:          3c71603afc31b9b0bfb48811322be4e76dfb270423a51530676b9be90a44a4d2
First 16 bytes:  ffd8ffe000104a464946000101000001
```

### Motion Correction
```
Motion detected: False
Motion score:    639.764349
SHA256 (used):   f3efdff187334f3232541024a831d880ba7289d430f4941caef9107958cf82bb
```

### Tensor After Preprocessing
```
Shape:  torch.Size([1, 1, 224, 224])
Dtype:  torch.float32
Device: cpu
Min:    -2.117904
Max:    2.009162
Mean:   -1.634926
Std:    0.695379
```

### Checkpoint Identity

**Maxwell:**
```
Path:        models/autoscanai_resnet50_maxwell_aug_ft_calibrated.pth
SHA256:      2a248cfd9b7080ee129bd8fde0af1f18174d6932b9d50b513091b01f966db7c5
Temperature: 0.577722
Strict load: True
Missing:     0
Unexpected:  0
```

**Multidomain:**
```
Path:        models/autoscanai_resnet50_multidomain_aug_ft_calibrated.pth
SHA256:      0622825750fc0c2618885e82ca5d803bca5248cb83b891046cbd9a94fc024640
Temperature: 1.199770
Strict load: True
Missing:     0
Unexpected:  0
```

**Motion:**
```
Path:        models/autoscanai_resnet50_maxwell_motion_ft.pth
SHA256:      5cc8722d0107501ed5a693a55fb26d2b60ef43b8c5b528afdbb8ecbd53c8a3e6
Temperature: 1.000000
Strict load: True
Missing:     0
Unexpected:  0
```

### Per-Model Predictions

**Maxwell (T=0.577722):**
```
Raw logits:       [1.2365108, 0.23308499, -1.5706822, -0.3866937]
Calibrated probs: [0.8038236, 0.14153022, 0.0062358, 0.04841045]
Top1:             glioma
Confidence:       0.803824 (80.38%)
```

**Multidomain (T=1.199770):**
```
Raw logits:       [6.9322553, -0.99490833, -4.4807906, -4.4475384]
Calibrated probs: [0.99850178, 0.0013485393, 0.000073797120, 0.000075870994]
Top1:             glioma
Confidence:       0.998502 (99.85%)
```

**Motion (T=1.000000):**
```
Raw logits:       [-3.5581055, 3.3299074, 3.4276721, -4.2846375]
Calibrated probs: [0.00048471169, 0.47523630, 0.52404463, 0.00023439841]
Top1:             notumor
Confidence:       0.524045 (52.40%)
```

### Ensemble Prediction
```
Weights:     [0.4, 0.4, 0.2]
Probs:       [0.7210271, 0.15219876, 0.10733277, 0.01944141]
Top1:        glioma (index 0)
Confidence:  0.721027 (72.10%)
Entropy:     0.838511
```

### Sanity Checks
```
✅ Probability sum: 1.000000
✅ No NaN values
✅ Entropy not uniform (0.838511 < 1.247)
```

---

## 🔍 Key Observations

1. **Motion correction has NO effect** on this image (verified with --no-motion-correction flag)
2. **Maxwell and Multidomain agree**: Both predict glioma (80% and 99%)
3. **Motion model disagrees**: Predicts notumor (52%)
4. **Ensemble dominated by Maxwell+Multidomain**: Their 80% weight overrides Motion's 20%
5. **Result**: Ensemble predicts glioma at 72.10%

---

## 📋 Streamlit Comparison Checklist

When testing Streamlit, these values MUST match exactly:

- [ ] File SHA256: `3c71603afc31b9b0bfb48811322be4e76dfb270423a51530676b9be90a44a4d2`
- [ ] Motion detected: `False`
- [ ] Tensor min: `-2.117904` (±0.000001)
- [ ] Tensor max: `2.009162` (±0.000001)
- [ ] Tensor mean: `-1.634926` (±0.000001)
- [ ] Tensor std: `0.695379` (±0.000001)
- [ ] Maxwell SHA256: `2a248cfd9b7080ee129bd8fde0af1f18...`
- [ ] Multidomain SHA256: `0622825750fc0c2618885e82ca5d803b...`
- [ ] Motion SHA256: `5cc8722d0107501ed5a693a55fb26d2b...`
- [ ] Maxwell top1: `glioma` (0.803824)
- [ ] Multidomain top1: `glioma` (0.998502)
- [ ] Motion top1: `notumor` (0.524045)
- [ ] Ensemble top1: `glioma` (0.721027)
- [ ] Entropy: `0.838511` (±0.000001)

---

## 🎯 Binary Decision

### If Streamlit matches ALL values above:
**Conclusion:** Code is correct. This is NOT a bug.

**Interpretation:**
- Models are behaving exactly as trained
- Maxwell and Multidomain are biased toward glioma
- Motion model contradicts but is suppressed by ensemble weights
- Any "wrong" predictions are model-level issues, not code bugs

### If Streamlit differs in ANY value:
**Conclusion:** Code divergence detected.

**Action:** Identify which specific value differs and fix the code bug.

---

**This CLI baseline is AUTHORITATIVE. Streamlit must match it exactly.**

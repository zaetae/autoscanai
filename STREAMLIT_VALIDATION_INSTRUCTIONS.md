# Streamlit Validation Instructions - Follow These Steps

**Goal:** Prove whether Streamlit produces identical results to CLI on identical bytes.

---

## 🚀 Quick Start

### Step 1: Launch Streamlit
```bash
cd /Users/zeinebturki/AutoScanAI
streamlit run app_streamlit.py
```

### Step 2: Clear All Caches
1. Look at the **sidebar** (left side of screen)
2. Click the **red button**: "💣 NUKE ALL CACHES & RESTART STAGE-1"
3. Wait for app to restart
4. Note the **"Models loaded at:"** timestamp

### Step 3: Upload Test Image
1. Click **"Browse files"** under "Upload MRI image (JPG/PNG)"
2. Navigate to: `/Users/zeinebturki/AutoScanAI/uploads/`
3. Select: **`BT-MRI_Test_GL_2.jpg`**
4. Wait for image to load

### Step 4: Expand Truth Panel
1. Scroll down to find: **"🔬 === STAGE-1 TRUTH PANEL === (Current Upload)"**
2. Click to expand it
3. You'll see 9 sections of detailed information

---

## 📋 Validation Checklist

Copy this checklist and fill in the values from Streamlit:

### Section 3: EXACT UPLOADED FILE IDENTITY
```
Filename: ___________________
File size: ___________________
SHA256 (raw uploaded bytes): ___________________
First 16 bytes (hex): ___________________
```

**Expected from CLI:**
```
Filename: BT-MRI_Test_GL_2.jpg
File size: 6207 bytes
SHA256: 3c71603afc31b9b0bfb48811322be4e76dfb270423a51530676b9be90a44a4d2
First 16 bytes: ffd8ffe000104a464946000101000001
```

**✅ PASS if:** All values match exactly  
**❌ FAIL if:** Any value differs

---

### Section 4: EXACT TENSOR IDENTITY
```
Tensor shape: ___________________
Min: ___________, Max: ___________
Mean: ___________, Std: ___________
```

**Expected from CLI:**
```
Tensor shape: torch.Size([1, 1, 224, 224])
Min: -2.117904, Max: 2.009162
Mean: -1.634926, Std: 0.695379
```

**✅ PASS if:** Values match within 0.000001  
**❌ FAIL if:** Values differ by more than 0.000001

---

### Section 5: MOTION CORRECTION STATUS
```
Motion detected: ___________________
Motion score: ___________________
SHA256 (image used): ___________________
```

**Expected from CLI:**
```
Motion detected: False
Motion score: 639.764349
SHA256: f3efdff187334f3232541024a831d880ba7289d430f4941caef9107958cf82bb
```

**✅ PASS if:** All values match  
**❌ FAIL if:** Motion detected differs OR SHA256 differs

---

### Section 6: EXACT CHECKPOINT IDENTITY

For **Maxwell** model:
```
SHA256: ___________________
Temperature: ___________________
```

**Expected:**
```
SHA256: 2a248cfd9b7080ee129bd8fde0af1f18174d6932b9d50b513091b01f966db7c5
Temperature: 0.577722
```

For **Multidomain** model:
```
SHA256: ___________________
Temperature: ___________________
```

**Expected:**
```
SHA256: 0622825750fc0c2618885e82ca5d803bca5248cb83b891046cbd9a94fc024640
Temperature: 1.199770
```

For **Motion** model:
```
SHA256: ___________________
Temperature: ___________________
```

**Expected:**
```
SHA256: 5cc8722d0107501ed5a693a55fb26d2b60ef43b8c5b528afdbb8ecbd53c8a3e6
Temperature: 1.000000
```

**✅ PASS if:** All SHA256s and temperatures match  
**❌ FAIL if:** Any checkpoint SHA256 differs

---

### Section 7: EXACT PREDICTION (Per-Model)

**Maxwell:**
```
Top1: ___________________
Confidence: ___________________
```

**Expected:** `Top1: glioma (0.803824)`

**Multidomain:**
```
Top1: ___________________
Confidence: ___________________
```

**Expected:** `Top1: glioma (0.998502)`

**Motion:**
```
Top1: ___________________
Confidence: ___________________
```

**Expected:** `Top1: notumor (0.524045)`

---

### Section 8: EXACT ENSEMBLE PREDICTION
```
Ensemble top1: ___________________
Ensemble confidence: ___________________
Entropy: ___________________
```

**Expected from CLI:**
```
Ensemble top1: glioma (index 0)
Ensemble confidence: 0.721027
Entropy: 0.838511
```

**✅ PASS if:** All values match within 0.000001  
**❌ FAIL if:** Top1 class differs OR confidence differs by >0.000001

---

## 🎯 Diagnosis

### If ALL checks PASS (✅):
**Conclusion:** Streamlit and CLI are executing identical code on identical bytes.

**This means:**
- The models are working correctly
- The predictions are deterministic and reproducible
- If predictions seem "wrong", it's a model training issue, not a code bug

**Next steps:**
1. Verify ground truth labels for test images
2. If labels are correct and predictions are wrong → models need retraining
3. If labels match predictions → models are working as intended

---

### If ANY check FAILS (❌):

#### Scenario A: SHA256 (raw bytes) differs
**Problem:** Different file was uploaded  
**Fix:** Ensure you uploaded the exact same file from `uploads/BT-MRI_Test_GL_2.jpg`

#### Scenario B: SHA256 matches, but tensor stats differ
**Problem:** Different preprocessing pipeline  
**Fix:** 
1. Click NUKE ALL CACHES button again
2. Check `stage1_loader.__file__` in Truth Panel section 2
3. Verify it points to `/Users/zeinebturki/AutoScanAI/src/stage1_loader.py`

#### Scenario C: SHA256 matches, tensor matches, but predictions differ
**Problem:** Different model weights or caching issue  
**Fix:**
1. Click NUKE ALL CACHES button
2. Verify checkpoint SHA256s in section 6
3. If SHA256s match but predictions differ → serious caching bug

#### Scenario D: Motion correction differs
**Problem:** Motion detection threshold or implementation differs  
**Fix:**
1. Note the motion score in Streamlit
2. Compare to CLI (should be 639.764349)
3. If scores differ → motion detection is non-deterministic (bug)

---

## 📸 Screenshot Recommendations

Take screenshots of:
1. **Section 3** (file identity with SHA256)
2. **Section 5** (motion correction status)
3. **Section 7** (per-model predictions)
4. **Section 8** (ensemble prediction)

This provides visual proof of what Streamlit is actually doing.

---

## 🔄 If You Need to Test Again

1. Click "💣 NUKE ALL CACHES & RESTART STAGE-1"
2. Wait for restart
3. Re-upload the same image
4. Expand Truth Panel again
5. Verify results are **identical** to previous run (determinism check)

---

## 📊 Summary Table

| Check | Expected | Your Result | Pass/Fail |
|-------|----------|-------------|-----------|
| File SHA256 | 3c71603afc... | __________ | ☐ |
| Motion detected | False | __________ | ☐ |
| Tensor min | -2.117904 | __________ | ☐ |
| Tensor max | 2.009162 | __________ | ☐ |
| Maxwell SHA256 | 2a248cfd9b... | __________ | ☐ |
| Multidomain SHA256 | 0622825750... | __________ | ☐ |
| Motion SHA256 | 5cc8722d01... | __________ | ☐ |
| Maxwell top1 | glioma | __________ | ☐ |
| Multidomain top1 | glioma | __________ | ☐ |
| Motion top1 | notumor | __________ | ☐ |
| Ensemble top1 | glioma | __________ | ☐ |
| Ensemble conf | 0.721027 | __________ | ☐ |

**Overall Result:** ☐ PASS (all checks) / ☐ FAIL (any check failed)

---

## 🎯 What to Report Back

After completing validation, report:

1. **Overall result:** PASS or FAIL
2. **If PASS:** "Streamlit matches CLI exactly - models are working as coded"
3. **If FAIL:** Which specific checks failed and the actual values you saw

---

**Ready to start? Launch Streamlit now:**
```bash
streamlit run app_streamlit.py
```

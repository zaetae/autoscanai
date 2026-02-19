# Streamlit vs CLI Comparison - Binary Proof

**Test Image:** `BT-MRI_Test_GL_2.jpg`  
**Date:** 2026-01-01  
**Status:** READY FOR STREAMLIT TEST

---

## 🚀 Execute Streamlit Test Now

```bash
# 1. Launch Streamlit
streamlit run app_streamlit.py

# 2. In UI:
#    - Click "💣 NUKE ALL CACHES & RESTART STAGE-1"
#    - Upload: BT-MRI_Test_GL_2.jpg
#    - Expand: "🔬 === STAGE-1 TRUTH PANEL ==="

# 3. Fill in the comparison table below
```

---

## 📊 Comparison Table

| Field | CLI (Authoritative) | Streamlit | Match? |
|-------|---------------------|-----------|--------|
| **File SHA256** | `3c71603afc31b9b0bfb48811322be4e76dfb270423a51530676b9be90a44a4d2` | _____________ | ☐ |
| **File size** | `6207` | _____________ | ☐ |
| **Motion detected** | `False` | _____________ | ☐ |
| **Motion score** | `639.764349` | _____________ | ☐ |
| **Tensor shape** | `[1, 1, 224, 224]` | _____________ | ☐ |
| **Tensor min** | `-2.117904` | _____________ | ☐ |
| **Tensor max** | `2.009162` | _____________ | ☐ |
| **Tensor mean** | `-1.634926` | _____________ | ☐ |
| **Tensor std** | `0.695379` | _____________ | ☐ |
| **Maxwell SHA256** | `2a248cfd9b7080ee129bd8fde0af1f18...` | _____________ | ☐ |
| **Maxwell temp** | `0.577722` | _____________ | ☐ |
| **Maxwell top1** | `glioma (0.803824)` | _____________ | ☐ |
| **Multidomain SHA256** | `0622825750fc0c2618885e82ca5d803b...` | _____________ | ☐ |
| **Multidomain temp** | `1.199770` | _____________ | ☐ |
| **Multidomain top1** | `glioma (0.998502)` | _____________ | ☐ |
| **Motion SHA256** | `5cc8722d0107501ed5a693a55fb26d2b...` | _____________ | ☐ |
| **Motion temp** | `1.000000` | _____________ | ☐ |
| **Motion top1** | `notumor (0.524045)` | _____________ | ☐ |
| **Ensemble top1** | `glioma` | _____________ | ☐ |
| **Ensemble conf** | `0.721027` | _____________ | ☐ |
| **Entropy** | `0.838511` | _____________ | ☐ |

---

## 🎯 Binary Decision

### ✅ CASE A: All fields match

**Conclusion:** Code is correct. Models behave as trained.

**Interpretation:**
- Streamlit = CLI (same bytes, same preprocessing, same models, same predictions)
- This is **NOT a code bug**
- Any "wrong" predictions are **model behavior**, not integration errors

**Root cause analysis:**
1. **Maxwell model**: Predicts glioma (80.38%)
2. **Multidomain model**: Predicts glioma (99.85%) - extremely overconfident
3. **Motion model**: Predicts notumor (52.40%) - contradicts other two
4. **Ensemble weights**: [0.4, 0.4, 0.2] - Maxwell+Multidomain dominate (80%)
5. **Result**: Ensemble always predicts glioma on this image

**Why this might feel "wrong":**
- If ground truth is NOT glioma → models have systematic bias
- Multidomain's 99.85% confidence suggests possible overfitting
- Motion model's disagreement is suppressed by low weight (20%)
- Ensemble may be too aggressive in favoring Maxwell+Multidomain

**Model-level fixes (NOT code changes):**
1. Verify ground truth labels for test images
2. Adjust ensemble weights: reduce Multidomain's influence
3. Increase Motion model's weight if it's more reliable
4. Add confidence thresholds and uncertainty warnings
5. Consider retraining if systematic bias confirmed

**Safe UI improvements (optional):**
- Show per-model predictions in main results
- Add warning when models disagree significantly
- Add toggle to disable Motion model
- Add ensemble weight presets (conservative/balanced/aggressive)
- Show model disagreement score

---

### ❌ CASE B: Any field differs

**Conclusion:** Code divergence detected.

**Diagnosis by divergence type:**

#### B1: File SHA256 differs
- **Problem:** Different file uploaded or bytes corrupted
- **Fix:** Verify file path, check Streamlit upload handling

#### B2: Tensor stats differ (but SHA256 matches)
- **Problem:** Different preprocessing pipeline
- **Fix:** Check `get_stage1_preprocessing()` is same in both
- **Verify:** `stage1_loader.__file__` points to same module

#### B3: Checkpoint SHA256 differs
- **Problem:** Wrong model files loaded
- **Fix:** Verify checkpoint paths, check for fallback logic
- **Action:** Force reload with NUKE button

#### B4: Predictions differ (but checkpoints match)
- **Problem:** Caching or non-deterministic execution
- **Fix:** Clear all caches, force `eval()` mode, use `inference_mode()`
- **Check:** Device consistency (CPU vs GPU)

#### B5: Motion detection differs
- **Problem:** Non-deterministic motion scoring or threshold difference
- **Fix:** Verify motion_utils.py is same, check for randomness

---

## 🔧 If Case B: Immediate Fixes to Try

### Fix 1: Clear all caches
```python
# In Streamlit sidebar - click:
💣 NUKE ALL CACHES & RESTART STAGE-1
```

### Fix 2: Verify module paths
Check Truth Panel Section 2:
- `stage1_loader.__file__` should be `/Users/zeinebturki/AutoScanAI/src/stage1_loader.py`
- `load_stage1_models.__module__` should be `stage1_loader`

### Fix 3: Force deterministic execution
Ensure in `app_streamlit.py`:
```python
with torch.inference_mode():
    model.eval()
    # predictions
```

### Fix 4: Verify checkpoint loading
Check that `load_stage1_models()` in Streamlit uses exact same code as CLI

---

## 📝 Report Format

After testing, report:

**"CASE A: All fields match - Code is correct, models behave as trained"**

OR

**"CASE B: Field [X] differs - Streamlit shows [Y], CLI shows [Z]"**

Then I will:
- **Case A:** Explain model behavior and suggest model-level improvements
- **Case B:** Fix the specific code divergence and re-verify

---

## ✅ Verification Commands

After any fixes, re-run both:

```bash
# CLI validator
python scripts/validate_stage1_from_bytes.py uploads/BT-MRI_Test_GL_2.jpg

# Streamlit (manual)
streamlit run app_streamlit.py
# Upload same image, expand Truth Panel, compare again
```

---

**Ready for Streamlit test. Execute now and fill in the comparison table.**

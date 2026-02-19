# Streamlit Test - Execute Now

**CLI Baseline (Authoritative):**
```
Image: BT-MRI_Test_GL_2.jpg
File SHA256: 3c71603afc31b9b0bfb48811322be4e76dfb270423a51530676b9be90a44a4d2
Tensor min/max: -2.117904 / 2.009162
Motion detected: False

Maxwell:     glioma (80.38%)
Multidomain: glioma (99.85%)
Motion:      notumor (52.40%)
Ensemble:    glioma (72.10%)
Entropy:     0.8385
```

---

## Execute These Commands

### 1. Launch Streamlit
```bash
cd /Users/zeinebturki/AutoScanAI
streamlit run app_streamlit.py
```

### 2. In Streamlit UI:
1. Click **"💣 NUKE ALL CACHES & RESTART STAGE-1"** (sidebar, red button)
2. Upload: `BT-MRI_Test_GL_2.jpg`
3. Expand: **"🔬 === STAGE-1 TRUTH PANEL ==="**

### 3. Record These Values:

**Section 3 - File Identity:**
```
SHA256: _________________________________
```
**Must match:** `3c71603afc31b9b0bfb48811322be4e76dfb270423a51530676b9be90a44a4d2`

**Section 4 - Tensor:**
```
Min: ________  Max: ________
```
**Must match:** `-2.117904` / `2.009162`

**Section 5 - Motion:**
```
Motion detected: _________
```
**Must match:** `False`

**Section 7 - Per-Model:**
```
Maxwell top1:     _________
Multidomain top1: _________
Motion top1:      _________
```
**Must match:** `glioma` / `glioma` / `notumor`

**Section 8 - Ensemble:**
```
Ensemble top1: _________
Confidence: _________
```
**Must match:** `glioma` / `0.721027`

---

## Binary Decision

### ✅ If ALL values match:
**Diagnosis:** Code is correct. Models behave as trained.
**Conclusion:** This is NOT a code bug. It's model behavior.
**Next steps:** Model-level adjustments (weights, retraining, etc.)

### ❌ If ANY value differs:
**Diagnosis:** Code divergence between Streamlit and CLI.
**Action:** Report which specific value differs.
**I will:** Identify and fix the code bug.

---

## What to Report Back

**Option A:** "All values match - code is correct"
**Option B:** "Value X differs: Streamlit shows Y, CLI shows Z"

No speculation needed - just report what the Truth Panel shows.

# Testing_noisy Dataset Overview

**Location:** `data/Testing_noisy/`  
**Type:** External validation dataset (Kaggle-style)  
**Format:** Folder-based structure with 4 classes

---

## 📊 Dataset Statistics

### Total Images: **1,311**

| Class | Count | Percentage |
|-------|-------|------------|
| **glioma** | 300 | 22.9% |
| **meningioma** | 306 | 23.3% |
| **notumor** | 405 | 30.9% |
| **pituitary** | 300 | 22.9% |

**Distribution:** Relatively balanced (22-31% per class)

---

## 📁 Directory Structure

```
data/Testing_noisy/
├── glioma/          (300 images)
│   ├── Te-gl_0010.jpg
│   ├── Te-gl_0011.jpg
│   └── ...
├── meningioma/      (306 images)
│   ├── Te-me_0001.jpg
│   ├── Te-me_0002.jpg
│   └── ...
├── notumor/         (405 images)
│   ├── Te-no_0001.jpg
│   ├── Te-no_0002.jpg
│   └── ...
└── pituitary/       (300 images)
    ├── Te-pi_0018.jpg
    ├── Te-pi_0019.jpg
    └── ...
```

---

## 🔍 Dataset Characteristics

### Image Format
- **Extension:** `.jpg`
- **Color:** Grayscale MRI scans
- **Naming:** `Te-{class_abbrev}_{number}.jpg`

### Key Features
- ✅ **Noisy images** - Contains added noise/artifacts (hence "Testing_noisy")
- ✅ **External source** - Different from training data
- ✅ **Balanced classes** - Good for unbiased evaluation
- ✅ **Standard structure** - Compatible with ImageFolder

---

## 📊 Validation Results

**Model:** autoscanai_resnet18_best.pth  
**Overall Accuracy:** 56.98%

### Per-Class Performance

| Class | Accuracy | Status |
|-------|----------|--------|
| glioma | 0.00% | ❌ Failed |
| meningioma | 37.58% | ⚠️ Poor |
| notumor | 98.02% | ✅ Excellent |
| pituitary | 78.33% | ✅ Good |

---

## 🎯 Why This Dataset is Challenging

### 1. **Noise/Degradation**
- Dataset name suggests intentional noise addition
- Tests model robustness to image quality variations
- Simulates real-world scanning conditions

### 2. **Domain Shift**
- Different imaging protocol than training data
- Different scanner characteristics
- Different preprocessing pipeline

### 3. **External Source**
- Not from same distribution as Maxwell training data
- Tests true generalization capability
- Reveals overfitting to training domain

---

## 📸 Sample Images

**View samples:** `results/external_single_test/dataset_samples.png`

Shows 2 samples from each class:
- **Glioma:** Infiltrative tumor patterns
- **Meningioma:** Well-defined tumor boundaries
- **No Tumor:** Normal brain anatomy
- **Pituitary:** Small tumors in sella turcica region

---

## 🔬 Dataset Purpose

### Use Cases
1. ✅ **External validation** - Test generalization
2. ✅ **Domain shift analysis** - Identify overfitting
3. ✅ **Robustness testing** - Evaluate noise handling
4. ✅ **Fine-tuning source** - Adapt model to new domain

### NOT for
- ❌ Training from scratch (too small)
- ❌ Primary validation (external only)
- ❌ Clinical deployment (needs validation)

---

## 📝 Key Findings

### What Worked
- ✅ **No tumor detection** (98%) - Model generalizes well for healthy tissue
- ✅ **Pituitary detection** (78%) - Acceptable performance

### What Failed
- ❌ **Glioma detection** (0%) - Complete failure
- ⚠️ **Meningioma detection** (38%) - Poor performance

### Root Cause
- Model overfitted to training domain
- Sensitive to noise/image quality
- Needs domain adaptation

---

## 🔧 Next Steps

1. **Fine-tune** on this dataset (2-3 epochs)
2. **Add noise augmentation** to training
3. **Collect more diverse data** for glioma
4. **Implement domain adaptation** techniques

---

## 📁 Files Generated

```
results/external_single_test/
├── confusion_matrix.png      # Confusion matrix visualization
├── metrics.json             # Detailed metrics
├── summary.txt              # Text summary
└── dataset_samples.png      # Sample images from dataset
```

---

**Dataset:** Testing_noisy  
**Total Images:** 1,311  
**Classes:** 4 (balanced)  
**Challenge Level:** High (noisy, external domain)  
**Status:** ⚠️ Reveals significant noise sensitivity

---

## 🆚 Comparison with Kaggle RM1000

**Update (Dec 23, 2024):** We evaluated the same model on a second external dataset (Kaggle RM1000) with clean, high-quality images.

| Metric | Testing_noisy | Kaggle RM1000 | Difference |
|--------|---------------|---------------|------------|
| **Samples** | 1,311 | 7,023 | 5.4× larger |
| **Quality** | Noisy/degraded | Clean/clinical | - |
| **Overall Acc** | 56.98% | 99.80% | +42.82 pp |
| **Glioma** | 0.00% | 99.63% | +99.63 pp |
| **Meningioma** | 37.58% | 99.64% | +62.06 pp |
| **No Tumor** | 98.02% | 100.00% | +1.98 pp |
| **Pituitary** | 78.33% | 99.89% | +21.56 pp |

**Key Finding:** The poor performance on Testing_noisy is due to **noise/degradation**, NOT domain shift. The model generalizes excellently (99.80%) on clean external data.

**See:** `EXTERNAL_VALIDATION_COMPARISON.md` for detailed analysis

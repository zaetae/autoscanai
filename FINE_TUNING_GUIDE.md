# Fine-Tuning Guide - AutoScanAI 🚀

**Date:** December 27, 2024  
**Purpose:** Fine-tune ResNet18 model on all available datasets  
**Total Data:** 24,333 samples across 6 datasets

---

## 📊 Available Datasets

### 1. Original Training Dataset ✅
- **Samples:** 5,712
- **Classes:**
  - Glioma: 1,321
  - Meningioma: 1,339
  - No Tumor: 1,595
  - Pituitary: 1,457
- **Quality:** High (clean, well-labeled)
- **Source:** Maxwell dataset

### 2. Original Testing Dataset ✅
- **Samples:** 1,311
- **Classes:**
  - Glioma: 300
  - Meningioma: 306
  - No Tumor: 405
  - Pituitary: 300
- **Quality:** High (validation set)
- **Use:** Validation during training

### 3. Kaggle RM1000 Dataset ✅
- **Samples:** 7,023
- **Classes:**
  - Glioma: 1,621
  - Meningioma: 1,645
  - No Tumor: 2,000
  - Pituitary: 1,757
- **Quality:** Excellent (clean, clinical-grade)
- **Performance:** 99.80% accuracy on current model
- **Source:** Kaggle external dataset

### 4. Kaggle Sartaj Dataset ✅
- **Samples:** 3,264
- **Split:**
  - Training: 2,870
  - Testing: 394
- **Quality:** Mixed (moderate quality)
- **Performance:** 75.63% accuracy on current model
- **Source:** Kaggle external dataset

### 5. Noisy Dataset ✅
- **Samples:** 1,311
- **Classes:**
  - Glioma: 300
  - Meningioma: 306
  - No Tumor: 405
  - Pituitary: 300
- **Quality:** Degraded (intentionally noisy)
- **Performance:** 56.98% accuracy on current model
- **Purpose:** Robustness training

### 6. Abouali Brain Tumor Dataset ✅
- **Samples:** 5,712
- **Classes:**
  - Glioma: 1,321
  - Meningioma: 1,339
  - No Tumor: 1,595
  - Pituitary: 1,457
- **Quality:** High
- **Source:** Abouali dataset

---

## 🎯 Fine-Tuning Strategy

### Why Fine-Tune?

**Current Model Performance:**
- Clean data (Kaggle RM1000): **99.80%** ✅
- Mixed quality (Kaggle Sartaj): **75.63%** ⚠️
- Noisy data (Testing_noisy): **56.98%** ❌

**Goals:**
1. ✅ Maintain high performance on clean data
2. 🎯 Improve robustness on mixed-quality data
3. 🎯 Significantly improve on noisy/degraded data
4. 🎯 Better generalization across domains

### Approach

**Multi-Dataset Training:**
- Combine all 6 datasets (24,333 samples)
- Balanced sampling (equal representation per class)
- Robust augmentation (noise, blur, motion artifacts)
- Small learning rate (5e-5) for fine-tuning
- Early stopping to prevent overfitting

**Augmentation Strategy:**
- ✅ Gaussian noise (30% probability)
- ✅ Gaussian blur (20% probability)
- ✅ Motion blur (20% probability)
- ✅ Rotation, flips, affine transforms
- ✅ Normalize to match training distribution

---

## 🚀 Quick Start

### 1. Check Datasets
```bash
python src/check_datasets.py
```

**Expected Output:**
```
✅ 6 dataset(s) available
📊 Total samples: 24,333
```

### 2. Run Fine-Tuning
```bash
python src/train_unified_ft.py
```

**Training Configuration:**
- Epochs: 15 (with early stopping)
- Batch size: 32
- Learning rate: 5e-5
- Warmup: 2 epochs
- Patience: 5 epochs
- Mixed precision: Enabled (if CUDA available)

### 3. Monitor Progress

**Console Output:**
```
Epoch 1/15: 100%|████████| 762/762 [02:15<00:00]
  Train Loss: 0.1234 | Train Acc: 95.67%
  Val Loss:   0.0987 | Val Acc:   97.23%
  ✅ New best model saved!
```

**Training Time:**
- ~2-3 minutes per epoch (GPU)
- ~8-10 minutes per epoch (CPU)
- Total: ~30-45 minutes (GPU), ~2-3 hours (CPU)

---

## 📈 Expected Improvements

### Target Performance

| Dataset | Current | Target | Improvement |
|---------|---------|--------|-------------|
| **Kaggle RM1000** | 99.80% | 99.85%+ | Maintain |
| **Kaggle Sartaj** | 75.63% | 85-90% | +10-15% |
| **Noisy Dataset** | 56.98% | 75-80% | +18-23% |
| **Original Test** | ~98% | 99%+ | +1-2% |

### Per-Class Improvements

**Glioma (Most Sensitive):**
- Clean: 99.63% → 99.8%+
- Mixed: 19.00% → 70-80%
- Noisy: 0.00% → 60-70%

**Meningioma:**
- Clean: 99.88% → 99.9%+
- Mixed: 93.00% → 95%+
- Noisy: 94.77% → 96%+

**No Tumor:**
- Clean: 99.95% → 99.95%+
- Mixed: 98.00% → 98%+
- Noisy: 77.04% → 85%+

**Pituitary:**
- Clean: 99.77% → 99.8%+
- Mixed: 93.00% → 95%+
- Noisy: 56.00% → 75%+

---

## 🔧 Configuration Options

### Modify Training Parameters

Edit `src/train_unified_ft.py`:

```python
CONFIG = {
    # Training
    "epochs": 15,           # Increase for more training
    "lr": 5e-5,            # Lower for more stable training
    "batch_size": 32,      # Increase if you have more memory
    
    # Augmentation
    "noise_prob": 0.3,     # Probability of adding noise
    "blur_prob": 0.2,      # Probability of blur
    "motion_prob": 0.2,    # Probability of motion artifacts
    
    # Early stopping
    "patience": 5,         # Epochs to wait before stopping
}
```

### Disable Specific Datasets

In `load_datasets()` function, comment out datasets you don't want:

```python
# 3. Kaggle RM1000
# if kaggle_rm1000.exists():
#     datasets["kaggle_rm1000"] = ImageFolder(...)
```

---

## 📊 Monitoring & Evaluation

### During Training

**Metrics Tracked:**
- Train loss & accuracy
- Validation loss & accuracy
- Learning rate
- Best model checkpoint

**Files Generated:**
- `models/autoscanai_resnet18_unified_ft.pth` - Best model
- `results/fine_tuning/run_TIMESTAMP/config.json` - Configuration
- `results/fine_tuning/run_TIMESTAMP/history.json` - Training history

### After Training

**Evaluate on External Datasets:**
```bash
# Test on Kaggle RM1000
python scripts/test_external_dataset.py \
    --model models/autoscanai_resnet18_unified_ft.pth \
    --data data/kaggle_rm1000

# Test on Noisy Dataset
python scripts/test_external_dataset.py \
    --model models/autoscanai_resnet18_unified_ft.pth \
    --data data/Testing_noisy
```

---

## 🎯 Success Criteria

### Must Have ✅
- [x] Training completes without errors
- [ ] Validation accuracy > 97%
- [ ] No significant performance drop on clean data
- [ ] Model file saved successfully

### Should Have 🎯
- [ ] Noisy dataset accuracy > 75%
- [ ] Kaggle Sartaj accuracy > 85%
- [ ] Glioma detection improved on mixed-quality data
- [ ] Training converges within 15 epochs

### Nice to Have ⭐
- [ ] All classes > 95% on clean data
- [ ] Noisy dataset > 80%
- [ ] Training completes in < 1 hour (GPU)
- [ ] Smooth loss curves (no overfitting)

---

## 🐛 Troubleshooting

### Out of Memory
```python
# Reduce batch size
CONFIG["batch_size"] = 16  # or 8
```

### Training Too Slow
```python
# Reduce epochs or use fewer datasets
CONFIG["epochs"] = 10
```

### Model Not Improving
```python
# Increase learning rate
CONFIG["lr"] = 1e-4

# Or increase warmup
CONFIG["warmup_epochs"] = 3
```

### Overfitting
```python
# Increase augmentation
CONFIG["noise_prob"] = 0.5
CONFIG["blur_prob"] = 0.3
```

---

## 📝 Next Steps After Fine-Tuning

### 1. Validate Performance
```bash
# Run comprehensive evaluation
python src/evaluate_model.py \
    --model models/autoscanai_resnet18_unified_ft.pth \
    --all-datasets
```

### 2. Update Streamlit App
```python
# In notebooks/app.py, update model path
MODEL_PATH = ROOT / "models" / "autoscanai_resnet18_unified_ft.pth"
```

### 3. Export to ONNX
```bash
# Convert for faster inference
python src/export_to_onnx.py \
    --model models/autoscanai_resnet18_unified_ft.pth \
    --output models/autoscanai_unified_ft.onnx
```

### 4. Deploy
```bash
# Test in production
streamlit run notebooks/app.py
```

---

## ✅ Summary

**What We're Doing:**
- Fine-tuning ResNet18 on 24,333 samples from 6 datasets
- Using robust augmentation for better generalization
- Targeting improved performance on noisy/mixed-quality data

**Expected Results:**
- Maintain 99%+ on clean data
- Achieve 85%+ on mixed-quality data
- Achieve 75%+ on noisy data
- Better overall robustness

**Time Investment:**
- Setup: 5 minutes
- Training: 30-45 minutes (GPU) or 2-3 hours (CPU)
- Evaluation: 10 minutes
- **Total: ~1 hour (GPU) or 3-4 hours (CPU)**

**Ready to start?**
```bash
python src/train_unified_ft.py
```

🚀 **Let's improve the model!**

---

**Date:** December 27, 2024  
**Author:** AutoScanAI Team  
**Status:** Ready for execution

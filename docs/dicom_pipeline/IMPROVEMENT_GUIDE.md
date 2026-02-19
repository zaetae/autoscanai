# AutoScanAI DICOM Pipeline Improvement Guide

## Current Status

### What Works
- DICOM file loading and validation (285 files tested)
- Conversion to pipeline format (224x224 grayscale)
- Ensemble classification with MRI + Maxwell models
- GradCAM attention visualization
- 3D reconstruction pipeline

### Current Limitations
- Models trained on brain tumor datasets show false positives on normal brain MRIs
- Model disagreement between MRI and Maxwell models
- Limited to specific DICOM transfer syntaxes (JPEG-LS needs additional codecs)

---

## Approach 1: Fine-Tuning with DICOM Data

### Strategy: Domain Adaptation
Fine-tune existing models on DICOM-specific features to reduce false positives.

```bash
# Step 1: Prepare DICOM training data
python scripts/prepare_dicom_training.py \
    --input-dir sample_data/dicom_samples \
    --output-dir data/dicom_training \
    --split 0.8

# Step 2: Fine-tune with low learning rate
python src/train_finetune.py \
    --checkpoint models/autoscanai_resnet18_best.pth \
    --data-dir data/dicom_training \
    --lr 1e-5 \
    --epochs 10 \
    --freeze-layers 4
```

### Key Parameters
| Parameter | Recommended | Rationale |
|-----------|-------------|-----------|
| Learning Rate | 1e-5 to 1e-4 | Preserve learned features |
| Frozen Layers | First 4 | Keep low-level features |
| Epochs | 5-15 | Prevent overfitting |
| Batch Size | 16-32 | Balance GPU memory |

---

## Approach 2: Calibration (Quick Fix)

### Problem
Models are overconfident on out-of-distribution data.

### Solution: Temperature Scaling
```python
# Current temperature values
T_mri = 1.0      # Uncalibrated
T_maxwell = 0.693  # Calibrated

# Recalibrate on DICOM validation set
from src.calibration_utils import calibrate_temperature

T_new = calibrate_temperature(
    model,
    dicom_val_loader,
    method='temperature_scaling'
)
```

### Expected Improvement
- Reduced confidence on false positives
- Better uncertainty estimates
- More reliable "notumor" predictions

---

## Approach 3: Add "Normal Brain" Class

### Current Classes
1. glioma
2. meningioma
3. notumor (includes normal + non-tumor pathology)
4. pituitary

### Proposed Classes
1. glioma
2. meningioma
3. **normal** (healthy brain, no pathology)
4. pituitary
5. **other_pathology** (non-tumor abnormalities)

### Benefits
- Clearer distinction between healthy and abnormal
- Reduced false positives on normal DICOM scans
- Better clinical utility

### Implementation
```python
# Modify CLASS_NAMES in model_factory.py
CLASS_NAMES = ["glioma", "meningioma", "normal", "pituitary", "other"]

# Retrain with expanded dataset
python src/train_multiclass.py \
    --num-classes 5 \
    --data-dir data/expanded_dataset
```

---

## Approach 4: Ensemble Improvements

### Current Ensemble
Simple average of 2 models (MRI + Maxwell)

### Improved Ensemble Strategies

#### A. Confidence-Weighted Voting
```python
def weighted_ensemble(probs_list, confidences):
    weights = torch.softmax(torch.tensor(confidences), dim=0)
    weighted_probs = sum(w * p for w, p in zip(weights, probs_list))
    return weighted_probs
```

#### B. Uncertainty-Aware Ensemble
```python
def uncertainty_ensemble(models, input_tensor, n_samples=10):
    # Monte Carlo Dropout
    predictions = []
    for model in models:
        model.train()  # Enable dropout
        for _ in range(n_samples):
            pred = model(input_tensor)
            predictions.append(pred)

    mean_pred = torch.stack(predictions).mean(dim=0)
    uncertainty = torch.stack(predictions).std(dim=0)

    return mean_pred, uncertainty
```

#### C. Add More Specialized Models
```
Ensemble Members:
├── autoscanai_resnet18_best.pth (general)
├── autoscanai_resnet18_maxwell_aug_ft_calibrated.pth (augmented)
├── autoscanai_resnet50_kaggle_best.pth (larger capacity)
└── NEW: autoscanai_resnet18_dicom_ft.pth (DICOM-specific)
```

---

## Approach 5: Data Augmentation for DICOM

### DICOM-Specific Augmentations
```python
dicom_augmentations = transforms.Compose([
    # Intensity variations (common in DICOM)
    transforms.RandomAdjustSharpness(2, p=0.3),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),

    # Simulate different scanners
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),

    # Geometric (already in training)
    transforms.RandomRotation(15),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),

    # DICOM-specific: simulate different bit depths
    RandomBitDepthReduction(p=0.2),

    # Simulate motion artifacts
    RandomMotionBlur(p=0.1),
])
```

---

## Approach 6: Test-Time Augmentation (TTA)

### Quick Accuracy Boost Without Retraining
```python
def predict_with_tta(model, image, n_augments=5):
    augments = [
        lambda x: x,  # Original
        lambda x: torch.flip(x, dims=[2]),  # Horizontal flip
        lambda x: torch.flip(x, dims=[3]),  # Vertical flip
        lambda x: rotate_tensor(x, 5),   # Small rotation
        lambda x: rotate_tensor(x, -5),  # Small rotation other way
    ]

    predictions = []
    for aug in augments[:n_augments]:
        augmented = aug(image)
        pred = model(augmented)
        predictions.append(pred)

    return torch.stack(predictions).mean(dim=0)
```

### Expected Improvement
- 2-5% accuracy boost
- More robust predictions
- Reduces sensitivity to orientation

---

## Recommended Action Plan

### Phase 1: Quick Wins (1-2 days)
1. Implement TTA for inference
2. Recalibrate models on DICOM validation set
3. Add confidence threshold for "uncertain" predictions

### Phase 2: Model Improvements (1 week)
1. Fine-tune on mixed DICOM + original data
2. Add specialized DICOM augmentations
3. Implement weighted ensemble

### Phase 3: Architecture Changes (2+ weeks)
1. Train with expanded class set
2. Add uncertainty quantification
3. Implement domain adaptation

---

## Metrics to Track

| Metric | Current | Target | Notes |
|--------|---------|--------|-------|
| Normal Brain Accuracy | ~40% | >85% | Main improvement needed |
| Overall Accuracy | ~75% | >90% | On tumor datasets |
| False Positive Rate | ~50% | <15% | Critical for clinical use |
| Model Agreement | ~50% | >75% | Between ensemble members |
| Calibration Error (ECE) | Unknown | <0.05 | Confidence reliability |

---

## Files Created

```
docs/dicom_pipeline/
├── IMPROVEMENT_GUIDE.md          # This file
├── dicom_samples_grid.png        # Sample images with classifications
├── model_confidence_comparison.png  # Model agreement analysis
├── classification_distribution.png  # Class distribution
└── finetune_before_after_template.png  # Before/after template
```

---

## Quick Start Commands

```bash
# Run DICOM tests
python test_dicom_samples.py

# Run classification tests
python test_classify_dicom.py

# Generate visualization
python visualize_dicom_results.py

# Fine-tune model (when data is ready)
python src/train_finetune.py --config configs/dicom_finetune.yaml
```

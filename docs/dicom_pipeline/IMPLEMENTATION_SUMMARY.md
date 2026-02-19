# AutoScanAI Implementation Summary

## Overview

This document summarizes the comprehensive analysis and improvements made to the AutoScanAI brain tumor classification model.

## Problem Statement

The model initially showed only **7.7% accuracy on DICOM samples** while achieving ~99% on training data.

## Root Cause Analysis

**Finding**: The training data had intensity bias:
- `notumor` class: mean intensity = 60.6
- Tumor classes: mean intensity = 33-50

**Result**: The model learned "darker = tumor, brighter = normal" instead of structural features.

## Implemented Solutions

### 1. Histogram Equalization Preprocessing
- Normalizes image intensities across different sources
- Forces model to focus on structure rather than brightness
- **Result**: DICOM accuracy improved from 7.7% → 83%
- **Tradeoff**: In-distribution accuracy dropped 99% → 89%

### 2. Intensity Augmentation During Fine-tuning
File: `scripts/finetune_model.py`
- Random brightness (±30%)
- Random contrast (±30%)
- Random gamma correction (±30%)
- Random histogram equalization
- Random intensity inversion

### 3. Adaptive Domain Detection
File: `scripts/classify_adaptive.py`
- Auto-detects image source based on intensity distribution
- Training data: mean ~47.1, std ~19.8
- Applies histogram equalization only for out-of-distribution images
- Achieves best of both worlds: ~99% in-distribution, ~83% DICOM

### 4. Uncertainty Estimation with MC Dropout
File: `scripts/classify_with_uncertainty.py`
- Monte Carlo Dropout for uncertainty quantification
- 20 forward passes with dropout active
- Flags predictions when uncertainty > 15%

### 5. Occlusion Sensitivity Analysis
File: `scripts/occlusion_sensitivity.py`
- Slides 32x32 black patch across image
- Measures probability drop at each position
- Compares with GradCAM attention maps
- **Finding**: Low correlation (mean 0.190) between occlusion and GradCAM maps

### 6. Brain Region Masking Test
File: `scripts/brain_masking_test.py`
- Removes brain region, keeps only skull/background
- Tests if model confidence drops appropriately
- **Critical Finding**: 0% pass rate - model remains confident on background-only images
- Indicates model relies on skull/edge features, not brain structures

### 7. CAM Consistency Training
File: `scripts/train_cam_consistency.py`
- Penalizes GradCAM divergence between original and intensity-perturbed images
- L1 loss between attention maps
- **Results**:
  - Validation accuracy: 99.3%
  - CAM correlation improved: 0.942 → 0.991
  - CAM L1 difference reduced: 0.0742 → 0.0256
- **Limitation**: Still fails brain masking test (0% pass rate)

## Model Files

| Model | Location | Description |
|-------|----------|-------------|
| Fine-tuned | `models/autoscanai_resnet18_finetuned.pth` | Best accuracy (98.7%), temperature calibrated |
| CAM-consistent | `models/autoscanai_cam_consistent.pth` | Stable attention under intensity changes |

## Visualization Outputs

Located in `docs/dicom_pipeline/`:

1. `complete_summary_infographic.png` - Overall analysis summary
2. `accuracy_progression_complete.png` - Accuracy improvements over iterations
3. `domain_tradeoff_analysis.png` - In-distribution vs DICOM tradeoff
4. `confusion_matrix_comparison.png` - Per-class performance
5. `occlusion_analysis/` - 10 occlusion vs GradCAM comparisons
6. `masking_test/` - Brain masking test results
7. `cam_consistency_training.png` - CAM loss training curves

## Key Metrics

### Accuracy
| Dataset | Before | After (HistEq) | Adaptive |
|---------|--------|----------------|----------|
| Training-like | 99% | 89% | 99% |
| DICOM | 7.7% | 83% | 83% |

### CAM Stability (after consistency training)
| Metric | Baseline | Final |
|--------|----------|-------|
| Correlation | 0.942 | 0.991 |
| L1 Diff | 0.0742 | 0.0256 |
| IoU | 0.785 | 0.898 |

## Critical Limitations Identified

### Both models fail the brain masking test
When the brain is removed (only skull/background remains):
- Model confidence does NOT drop below 40%
- Often confidence INCREASES without the brain
- Indicates reliance on skull shape/edges, not tumor features

### Recommendations for Future Work

1. **Attention Supervision**: Use tumor segmentation masks to guide model attention
2. **Brain-masked Augmentation**: Train with brain-masked images labeled as "notumor"
3. **Adversarial Training**: Penalize predictions based on skull/background regions
4. **Larger Dataset**: Include more diverse brain MRI sources
5. **Multi-task Learning**: Joint tumor detection and segmentation

## Usage

### Adaptive Classification (Recommended)
```bash
python scripts/classify_adaptive.py path/to/image.png
```

### Classification with Uncertainty
```bash
python scripts/classify_with_uncertainty.py path/to/image.png --mc-samples 20
```

### Brain Masking Test
```bash
python scripts/brain_masking_test.py --threshold 0.4
```

### CAM Consistency Training
```bash
python scripts/train_cam_consistency.py --epochs 10 --cam-loss-weight 0.1
```

## Conclusion

While the implemented solutions significantly improved DICOM accuracy (7.7% → 83%) and achieved strong overall performance, the brain masking test reveals a fundamental limitation: **the model relies on skull/background features rather than actual brain structures**. This is a common problem in medical imaging AI and requires more sophisticated approaches like attention supervision or adversarial training to fully address.

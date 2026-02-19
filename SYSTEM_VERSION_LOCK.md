# AutoScanAI System Version Lock

**Version:** v1.0-who-aware-radiogenomics  
**Lock Date:** 2026-01-08  
**Status:** FROZEN FOR RESEARCH

---

## System State Snapshot

This document locks the current system state for reproducible scientific research. All experiments must reference this baseline version.

### Core Components (FROZEN - DO NOT MODIFY)

#### Stage-1: MRI Tumor Classification
- **Status:** Stable, production-ready
- **Input:** 2D MRI slices
- **Output:** Tumor type predictions (glioma, meningioma, pituitary, no tumor)
- **Architecture:** ResNet-based classifier
- **Location:** `src/stage1/`

#### Stage-2: 3D Reconstruction
- **Status:** Stable, production-ready
- **Input:** 2D slices + Stage-1 predictions
- **Output:** 3D NIfTI volumes (brain, tumor masks)
- **Features:** Diffusion-based reconstruction, mesh export
- **Location:** `src/stage2/`

#### WHO-Aware Post-Processing Layer
- **Status:** Stable, validated
- **Philosophy:** WHO-aware (NOT WHO-complete)
- **Features:**
  - Age-aware classification (pediatric vs adult)
  - Tumor family mapping (diffuse glioma, meningioma, etc.)
  - Phenotype tags (infiltrative, circumscribed, etc.)
  - Dataset-aware molecular support gating
  - Molecular marker placeholders (IDH, 1p19q, MGMT, H3K27)
- **Location:** `src/who_layer/`
- **Schema:** `src/who_layer/schema.py`
- **Mapping:** `src/who_layer/mapping.py`

#### IDH Radiogenomics Predictor
- **Status:** Interface frozen, model trainable
- **API:** `load_idh_model()`, `predict_idh()`
- **Input:** Single-channel MRI (224x224), optional tumor mask
- **Output:** {"idh": "mutant"|"wildtype"|"unknown", "idh_prob": float, "supported": bool, "reason": str}
- **Gating Rules:**
  - Dataset must be TCGA, CPTAC, or PBTA
  - Tumor family must be diffuse_glioma
  - Model checkpoint must exist and load successfully
- **Location:** `src/radiogenomics/idh_predictor.py`
- **Normalization:** mean=0.485, std=0.229 (ImageNet)

#### Training Pipeline
- **Status:** Validated, ready for research use
- **Dataset Loader:** `radiogenomics_training/dataset_idh_tcga.py`
- **Training Script:** `radiogenomics_training/train_idh_tcga.py`
- **CSV Builder:** `radiogenomics_training/tools/build_tcga_idh_csv.py`
- **Split Utility:** `radiogenomics_training/tools/split_csv.py`
- **Architecture:** ResNet18 (1-channel input, 2-class output)

#### Streamlit Interface
- **Status:** Stable, production-ready
- **Features:** Stage-1/Stage-2 execution, WHO-aware display, IDH predictor toggle
- **Location:** `app_streamlit.py`

---

## Validation Status

### Engineering Validation ✅
- ✅ Pipeline runs end-to-end without crashes
- ✅ CSV builder and split utilities functional
- ✅ Training pipeline produces valid checkpoints
- ✅ Checkpoint loads correctly in inference code
- ✅ Dataset gating enforced (TCGA + diffuse_glioma only)
- ✅ WHO-aware layer integration complete
- ✅ Streamlit UI functional

### Synthetic Data Validation ✅
- ✅ Tested with 40 synthetic TCGA patients (20 mutant, 20 wildtype)
- ✅ Training completed (30 epochs, best val AUC 0.78)
- ✅ Checkpoint compatible with inference API
- ✅ No silent failures or crashes

### Scientific Validation ⏳
- ⏳ **PENDING:** Real TCGA-LGG and TCGA-GBM data
- ⏳ **PENDING:** Baseline comparisons
- ⏳ **PENDING:** Test set evaluation
- ⏳ **PENDING:** Clinical validation
- ⏳ **PENDING:** Peer review

---

## Research Mode Constraints

### IMMUTABLE (DO NOT MODIFY)
- ❌ Stage-1 inference code
- ❌ Stage-2 reconstruction code
- ❌ WHO schema (`WHOMolecularStatus`, `WHOResult`)
- ❌ WHO mapping logic (tumor families, age domains)
- ❌ IDH predictor API (`load_idh_model`, `predict_idh`)
- ❌ Dataset gating rules (TCGA/CPTAC/PBTA + diffuse_glioma)
- ❌ Streamlit core pipeline
- ❌ Normalization parameters (mean=0.485, std=0.229)

### MODIFIABLE (RESEARCH USE)
- ✅ Training scripts and hyperparameters
- ✅ Evaluation scripts and metrics
- ✅ Baseline implementations
- ✅ Experiment runners
- ✅ Analysis notebooks
- ✅ Documentation (methods, results, discussion)
- ✅ Model checkpoints (new training runs)

---

## Reproducibility Requirements

### All Experiments Must Document:
1. **System Version:** v1.0-who-aware-radiogenomics
2. **Data Source:** TCGA-LGG, TCGA-GBM (with version/date)
3. **Random Seeds:** For splitting, training, evaluation
4. **Hyperparameters:** Learning rate, batch size, epochs, etc.
5. **Hardware:** CPU/GPU/MPS, memory, training time
6. **Software:** Python version, PyTorch version, dependencies
7. **Evaluation Protocol:** Train/val/test split ratios, metrics
8. **Limitations:** Explicitly stated

### Experiment Naming Convention:
```
exp_YYYYMMDD_<description>_seed<N>
Example: exp_20260108_idh_resnet18_flair_seed42
```

### Results Directory Structure:
```
experiments/idh_radiogenomics/
├── exp_YYYYMMDD_<description>/
│   ├── config.json              # Hyperparameters, seeds
│   ├── data_split.json          # Train/val/test patient IDs
│   ├── model_best.pth           # Best checkpoint
│   ├── training_history.json   # Epoch-wise metrics
│   ├── test_predictions.csv    # Per-patient predictions
│   ├── test_metrics.json       # Final test metrics
│   └── figures/                # Plots (ROC, calibration, etc.)
```

---

## Scientific Standards

### Claims Allowed:
- ✅ "IDH mutation status can be predicted from MRI with AUC X.XX"
- ✅ "Our model outperforms volume-based baselines"
- ✅ "Prediction accuracy varies by tumor grade/location"

### Claims NOT Allowed:
- ❌ "This system can replace molecular testing"
- ❌ "Clinical deployment ready"
- ❌ "WHO-complete classification"
- ❌ "Diagnostic tool" (without regulatory approval)

### Required Disclaimers:
1. **Research Tool:** Not approved for clinical diagnosis
2. **WHO-Aware:** Imaging-only estimates, not WHO-complete
3. **Validation Needed:** Independent cohort validation required
4. **Molecular Confirmation:** All predictions must be confirmed with molecular pathology
5. **Limitations:** Explicitly state dataset size, biases, failure modes

---

## Ethics and Clinical Context

### Data Usage:
- TCGA data is publicly available for research use
- Patient consent obtained by TCGA consortium
- No PHI (Protected Health Information) in this system
- Aggregate results only (no individual patient identification)

### Clinical Integration:
- This system is a **research prototype**
- Not FDA-approved or CE-marked
- Not intended for clinical decision-making
- Requires validation on independent datasets
- Must be used in conjunction with standard clinical workup

### Bias Considerations:
- TCGA cohort may not represent global population
- MRI protocols may vary across institutions
- Grade distribution may be skewed
- Molecular testing availability varies by institution

---

## Version History

| Version | Date | Description |
|---------|------|-------------|
| v1.0-who-aware-radiogenomics | 2026-01-08 | Initial research baseline with WHO-aware layer and IDH predictor |

---

## References

### System Documentation:
- `IDH_PREDICTOR_IMPLEMENTATION.md` - IDH predictor technical details
- `MOLECULAR_LAYER_IMPLEMENTATION.md` - WHO-aware molecular layer
- `TRAINING_PIPELINE_SUMMARY.md` - Training infrastructure
- `CSV_BUILDER_TOOLS_SUMMARY.md` - Data preparation utilities
- `RADIOGENOMICS_EXPERIMENT_REPORT.md` - Synthetic data validation

### Scientific References:
- WHO Classification of Tumours of the Central Nervous System (2021)
- TCGA-GBM and TCGA-LGG publications
- Radiogenomics literature (to be added in thesis)

---

**This version is LOCKED for reproducible research. All modifications must be tracked in experiment-specific directories.**

**Last Updated:** 2026-01-08  
**Locked By:** Research Mode Activation  
**Status:** FROZEN ❄️

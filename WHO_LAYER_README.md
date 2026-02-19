# WHO-Aware Layer (Beta)

**Version:** 0.1.0-beta  
**Status:** Optional post-processing feature  
**Safety:** Inference-only, does not modify Stage-1 or Stage-2 outputs

---

## Overview

The WHO-Aware Layer is an **optional** post-processing module that runs **after** the existing AutoScanAI pipeline (Stage-1 classification and Stage-2 3D reconstruction). It provides:

1. **Feature Extraction** - Extracts tumor volume metrics from Stage-2 NIfTI outputs
2. **WHO Mapping** - Maps Stage-1 predictions to WHO tumor family classifications
3. **Imaging-Only Estimates** - Provides preliminary classification based on imaging features alone

**IMPORTANT:** This is a **WHO-aware (not WHO-complete)** system:
- Based on imaging features only
- Molecular markers are placeholders (all "unknown")
- Must be confirmed with clinical data and pathology
- Research/visualization tool only - NOT for clinical diagnosis

---

## Architecture

```
src/who_layer/
├── __init__.py          # Package exports
├── schema.py            # WHO enums and data structures
├── features.py          # Feature extraction from Stage-2 outputs
└── mapping.py           # WHO classification mapping logic

scripts/
└── run_who_layer.py     # Standalone CLI tool
```

---

## Features Extracted

From Stage-2 NIfTI volumes (`volumes/<scan_id>_brain_3d.nii.gz`, `volumes/<scan_id>_tumor_mask_3d.nii.gz`):

- **Brain Volume** (voxel count)
- **Tumor Volume** (voxel count)
- **Tumor/Brain Ratio** (percentage)
- **Tumor Bounding Box** (min/max indices)
- **Tumor Centroid** (x, y, z in voxel coordinates)
- **File Metadata** (existence, sizes, timestamps)

**Graceful Failure:** If Stage-2 outputs are missing or invalid, returns `available: false` with reason.

---

## WHO Classification Mapping

### Age Domain
- `pediatric` - Pediatric patients (requires age metadata - not yet implemented)
- `adult` - Adult patients (requires age metadata - not yet implemented)
- `unknown` - **Default** (no age metadata available)

### Tumor Family
Maps Stage-1 predictions to WHO tumor families:

| Stage-1 Label | WHO Tumor Family |
|---------------|------------------|
| `glioma` | `diffuse_glioma` |
| `meningioma` | `meningioma` |
| `pituitary` | `pituitary_sellar` |
| `notumor` | `unknown` |

### Molecular Markers
All markers are placeholders (imaging-only pipeline):
- `idh`: "unknown"
- `codeletion_1p19q`: "unknown"
- `mgmt`: "unknown"
- `h3k27`: "unknown"

**Future Work:** Integrate molecular marker prediction models.

---

## Usage

### 1. Streamlit UI (Recommended)

**Enable in Sidebar:**
1. Check **"Enable WHO-aware classification"** in sidebar
2. Upload image and run Stage-1
3. View preliminary WHO mapping (without volume features)
4. Run Stage-2 (3D reconstruction)
5. View updated WHO mapping with volume features

**Output:**
- WHO-aware summary displayed in UI
- JSON saved to: `results/streamlit_runs/<scan_id>/who_aware.json`

### 2. CLI Tool

**Basic usage (features only):**
```bash
python scripts/run_who_layer.py \
  --output_dir results/streamlit_runs/1234_scan \
  --scan_id 1234_scan
```

**With Stage-1 prediction:**
```bash
python scripts/run_who_layer.py \
  --output_dir results/streamlit_runs/1234_scan \
  --scan_id 1234_scan \
  --stage1_label glioma \
  --stage1_confidence 0.87
```

**Save to custom output:**
```bash
python scripts/run_who_layer.py \
  --output_dir results/streamlit_runs/1234_scan \
  --scan_id 1234_scan \
  --output custom_who_result.json
```

**Quiet mode (JSON only):**
```bash
python scripts/run_who_layer.py \
  --output_dir results/streamlit_runs/1234_scan \
  --scan_id 1234_scan \
  --quiet
```

### 3. Python API

```python
from pathlib import Path
from src.who_layer import extract_who_features, map_to_who

# Extract features from Stage-2 outputs
output_dir = Path("results/streamlit_runs/1234_scan")
scan_id = "1234_scan"
features = extract_who_features(output_dir, scan_id)

# Map to WHO classification
stage1_pred = {
    "label": "glioma",
    "confidence": 0.87
}
who_result = map_to_who(features, stage1_pred)

# Access results
print(f"Tumor Family: {who_result['tumor_family']}")
print(f"Brain Volume: {who_result['features']['brain_volume_voxels']} voxels")
print(f"Tumor/Brain Ratio: {who_result['features']['tumor_to_brain_ratio']:.4f}")
```

---

## Output Format

### JSON Structure

```json
{
  "age_domain": "unknown",
  "tumor_family": "diffuse_glioma",
  "molecular": {
    "idh": "unknown",
    "codeletion_1p19q": "unknown",
    "mgmt": "unknown",
    "h3k27": "unknown"
  },
  "confidence": {
    "stage1_confidence": 0.87,
    "stage1_label": "glioma"
  },
  "disclaimers": [
    "WHO-aware (not WHO-complete): imaging-only estimates; confirm with clinical + pathology.",
    "Molecular markers are not predicted in this version.",
    "Age domain is unknown without patient metadata.",
    "This is a research tool and not approved for clinical diagnosis."
  ],
  "features": {
    "available": true,
    "reason": "success",
    "scan_id": "1234_scan",
    "output_dir": "results/streamlit_runs/1234_scan",
    "timestamp": "2026-01-07T15:30:00.123456",
    "brain_volume_voxels": 125000,
    "tumor_volume_voxels": 5000,
    "tumor_to_brain_ratio": 0.04,
    "bbox": {
      "min": {"x": 50, "y": 60, "z": 3},
      "max": {"x": 150, "y": 160, "z": 10}
    },
    "centroid": {
      "x": 100.5,
      "y": 110.3,
      "z": 6.8
    },
    "volume_shape": {
      "brain": [224, 224, 8],
      "tumor": [224, 224, 8]
    },
    "files": {
      "brain_nifti": {
        "exists": true,
        "path": "results/streamlit_runs/1234_scan/volumes/1234_scan_brain_3d.nii.gz",
        "size_bytes": 45678
      },
      "tumor_nifti": {
        "exists": true,
        "path": "results/streamlit_runs/1234_scan/volumes/1234_scan_tumor_mask_3d.nii.gz",
        "size_bytes": 12345
      }
    }
  },
  "timestamp": "2026-01-07T15:30:00.123456"
}
```

---

## Safety & Disclaimers

### Required Disclaimers (Always Included)

1. **"WHO-aware (not WHO-complete): imaging-only estimates; confirm with clinical + pathology."**
   - This system provides preliminary estimates based on imaging features only
   - Clinical diagnosis requires integration with patient history, symptoms, and pathology

2. **"Molecular markers are not predicted in this version."**
   - All molecular markers are placeholders ("unknown")
   - Actual molecular status requires genetic/pathology testing

3. **"Age domain is unknown without patient metadata."**
   - Patient age is critical for WHO classification
   - Current version does not have access to age information

4. **"This is a research tool and not approved for clinical diagnosis."**
   - For research and visualization purposes only
   - Not FDA-approved or clinically validated

### Graceful Failure

The WHO layer is designed to **never crash the main application**:

- If Stage-2 outputs are missing → Returns `available: false` with reason
- If NIfTI loading fails → Returns error in `features.reason`
- If WHO mapping fails → Returns safe defaults (unknown classifications)
- All errors are caught and logged, app continues normally

---

## Integration with Existing Pipeline

### Stage-1 (Classification)
- **No modifications** to Stage-1 logic
- WHO layer reads Stage-1 predictions (label + confidence)
- Displays preliminary WHO mapping (without volume features)

### Stage-2 (3D Reconstruction)
- **No modifications** to Stage-2 logic
- WHO layer reads Stage-2 NIfTI outputs from disk
- Extracts volume features after Stage-2 completes
- Saves `who_aware.json` alongside other outputs

### Toggle Behavior
- **Disabled (default):** WHO layer is completely inactive, zero overhead
- **Enabled:** WHO layer runs after Stage-1 and Stage-2, saves JSON

---

## Future Enhancements

### Planned Features
1. **Age Metadata Integration** - Accept patient age for pediatric/adult classification
2. **Molecular Marker Prediction** - Integrate ML models for IDH, MGMT, etc.
3. **WHO Grade Estimation** - Map to WHO grades (I-IV) based on imaging features
4. **Multi-Modal Integration** - Combine MRI sequences (T1, T2, FLAIR, etc.)
5. **Radiomics Features** - Extract texture, shape, intensity features
6. **Survival Prediction** - Estimate prognosis based on imaging + WHO classification

### Research Directions
- Train molecular marker classifiers on TCGA/TCIA datasets
- Validate WHO family mapping against pathology ground truth
- Integrate with clinical decision support systems

---

## Testing

### Unit Tests (Planned)
```bash
pytest tests/test_who_layer.py
```

### Integration Test
```bash
# Run full pipeline with WHO layer
python scripts/run_who_layer.py \
  --output_dir results/streamlit_runs/test_scan \
  --scan_id test_scan \
  --stage1_label glioma \
  --stage1_confidence 0.85
```

### Expected Output
- Exit code 0 if features extracted successfully
- Exit code 1 if feature extraction failed (non-critical)
- JSON file created at `<output_dir>/who_aware.json`

---

## Dependencies

**Required:**
- `numpy` - Array operations
- `nibabel` - NIfTI file loading
- `pathlib` - Path handling

**Optional:**
- None (WHO layer has no additional dependencies)

---

## License & Citation

Same license as AutoScanAI main project.

**Citation:**
```
AutoScanAI WHO-Aware Layer (2026)
Imaging-only WHO tumor family classification
Research tool - not for clinical use
```

---

## Contact & Support

For questions or issues with the WHO-Aware Layer:
1. Check this README
2. Review `src/who_layer/` source code
3. Run CLI with `--help` flag
4. Open GitHub issue (if applicable)

**Remember:** This is a research tool. Always confirm with clinical data and pathology.

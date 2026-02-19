# AutoScanAI
Deep Learning for Brain Tumor Detection, Classification, and Reference 3D Visualization

---

## 🌐 Web Applications (NEW!)

**Two interactive interfaces available:**

### Flask Web App (API + UI)

**Single-page upload interface with REST API**

```bash
# Install dependencies
pip install -r requirements.txt

# Start Flask server
python app.py

# Open browser
# Navigate to: http://localhost:5001
```

### Streamlit App (Two-Stage Pipeline)

**Interactive app with classification + optional 3D reconstruction**

```bash
# Install base dependencies
pip install -r requirements.txt
pip install streamlit

# Optional: For MedSAM refinement (HuggingFace mode)
pip install transformers accelerate safetensors

# Optional: For diffusion backend (demo mode - generates synthetic slices)
pip install diffusers transformers accelerate safetensors

# Start Streamlit app
streamlit run app_streamlit.py

# Browser opens automatically at http://localhost:8501
```

**Two-Stage Pipeline:**
1. **Stage 1: Classification** - ResNet-18 ensemble with motion detection, Grad-CAM, triage, and LLM explanation
2. **Stage 2: 3D Reconstruction** - Optional ResNet-50 segmentation + volume generation with AutoScanOrchestrator

**Configuration Options:**
- `use_medsam`: Enable MedSAM refinement (requires transformers)
- `medsam_model_id`: HuggingFace model (default: wanglab/medsam-vit-base)
- `medsam_ckpt`: Optional local checkpoint path
- `volume_backend`: heuristic (default, fast) or diffusion (demo, synthetic)
- `num_slices`: 4-32 slices (default: 16)
- `bbox_thresh`: Bounding box threshold (default: 0.30)
- `bbox_padding`: Padding around bbox (default: 15)

### Features

- 🧠 **ResNet-50 Primary Model** - Proven CNN for tumor segmentation
- 🎯 **Optional MedSAM Refinement** - Better boundary detection
- 📊 **Dual Volume Backends**:
  - Heuristic (default) - Fast, deterministic
  - Diffusion (demo) - Synthetic AI-generated slices
- 🔍 **Explainable AI** - GradCAM attention maps, bbox provenance
- 💾 **Export Formats** - NIfTI volumes, OBJ meshes
- ⚠️ **Safety First** - Prominent disclaimers, graceful fallbacks

### API Example

```bash
curl -X POST http://localhost:5001/api/analyze \
  -F "file=@uploads/scan.jpg" \
  -F "use_medsam=true" \
  -F "volume_backend=heuristic" \
  -F "num_slices=16" \
  | python3 -m json.tool
```

**Full Documentation:** [docs/FLASK_APP_GUIDE.md](docs/FLASK_APP_GUIDE.md)

---

## 🆕 Reference 3D Brain + Tumor Visualization

**Scientific Approach:** We render an anatomically realistic reference 3D brain from an atlas template, and we infer a 3D tumor blob by projecting a tumor mask derived from the uploaded 2D slice into the atlas volume. This is a visualization/reference feature, not patient-specific volumetric reconstruction.

### Quick Start
```bash
pip install -r requirements.txt
python src/run_reference_3d_from_2d.py path/to/mri_slice.jpg
```

### Features
- 🧠 **Atlas-Based Brain Reference** - Anatomically accurate 3D brain template
- 🎯 **GradCAM Tumor Localization** - AI attention-based tumor detection
- 📊 **Multi-View Visualization** - Interactive 3D rendering with PyVista
- 🎬 **Animated Rotations** - GIF exports for presentations
- 💾 **Medical Formats** - NIfTI volumes for clinical software (3D Slicer, ITK-SNAP)

### Important Note
This 3D feature creates a **reference visualization** by projecting 2D tumor information onto a standard brain atlas. For true patient-specific 3D reconstruction, a full 3D MRI scan (multiple slices) is required. See [docs/FUTURE_WORK_3D.md](docs/FUTURE_WORK_3D.md) for our roadmap.

---

## 🔬 External Validation (Kaggle Datasets)

Evaluate the calibrated ResNet50 model on external Kaggle brain MRI datasets to measure generalization and calibration performance.

### Quick Start

**Single Dataset Evaluation:**
```bash
python src/eval_external.py \
    --data_root /path/to/kaggle/dataset \
    --tag kaggle_dataset_1 \
    --format folders \
    --label_map_json configs/label_maps/example_capitalized.json
```

**Multiple Datasets (Suite):**
```bash
python scripts/run_external_suite.py \
    --config configs/external_eval_suite.json
```

### Supported Dataset Formats

1. **Folder-based** (ImageFolder style):
   ```
   dataset_root/
   ├── glioma/
   │   ├── image1.jpg
   │   └── image2.jpg
   ├── meningioma/
   ├── pituitary/
   └── notumor/
   ```

2. **CSV-based**:
   ```
   dataset_root/
   ├── images/
   │   ├── img001.jpg
   │   └── img002.jpg
   └── labels.csv  # columns: filename, label
   ```

### Label Mapping

Create a JSON file to map external labels to our 4 standard classes:

**Example: `configs/label_maps/my_dataset.json`**
```json
{
  "Glioma": "glioma",
  "Meningioma": "meningioma",
  "Pituitary": "pituitary",
  "No Tumor": "notumor",
  "Normal": "notumor"
}
```

**Standard classes:** `glioma`, `meningioma`, `pituitary`, `notumor`

**Note:** Samples with unmapped labels are automatically skipped and counted in the report.

### Output Package

Each evaluation produces a comprehensive results package:

```
results/external/<tag>/
├── metrics.json           # Complete metrics (accuracy, ECE, per-class)
├── confusion_matrix.png   # Confusion matrix visualization
├── reliability.png        # Reliability diagram with ECE
├── predictions.csv        # Per-sample predictions + confidence + entropy
└── README.txt            # Human-readable summary
```

**Summary across all datasets:**
```
results/external/summary.csv  # One row per dataset
```

### Example Commands

**Evaluate single dataset:**
```bash
# Auto-detect format
python src/eval_external.py \
    --data_root /path/to/dataset \
    --tag my_dataset \
    --format auto

# With custom label mapping
python src/eval_external.py \
    --data_root /path/to/dataset \
    --tag my_dataset \
    --format folders \
    --label_map_json configs/label_maps/my_mapping.json

# CSV format
python src/eval_external.py \
    --data_root /path/to/dataset \
    --tag my_dataset \
    --format csv \
    --csv_path /path/to/labels.csv
```

**Run full suite:**
```bash
# Edit configs/external_eval_suite.json with your dataset paths
python scripts/run_external_suite.py \
    --config configs/external_eval_suite.json \
    --batch_size 64 \
    --num_workers 4
```

### Metrics Computed

- **Accuracy**: Overall and per-class
- **ECE (Expected Calibration Error)**: Calibration quality (15 bins)
- **Confusion Matrix**: With counts and visualization
- **Reliability Diagram**: Confidence vs accuracy plot
- **Confidence**: Mean prediction confidence
- **Entropy**: Mean predictive entropy (uncertainty)
- **Per-sample predictions**: Full CSV with all predictions

### Creating a Config File

**Example: `configs/my_eval_suite.json`**
```json
{
  "description": "My external validation suite",
  "datasets": [
    {
      "tag": "kaggle_dataset_1",
      "data_root": "/path/to/dataset1",
      "format": "folders",
      "label_map": {
        "glioma": "glioma",
        "meningioma": "meningioma",
        "pituitary": "pituitary",
        "notumor": "notumor"
      }
    },
    {
      "tag": "kaggle_dataset_2",
      "data_root": "/path/to/dataset2",
      "format": "csv",
      "csv_path": "/path/to/dataset2/labels.csv",
      "label_map": {
        "Glioma": "glioma",
        "Meningioma": "meningioma",
        "Pituitary": "pituitary",
        "No Tumor": "notumor"
      }
    }
  ]
}
```

### Skip Behavior

If a dataset contains classes that cannot be mapped to our 4 standard classes:
- Those samples are **automatically skipped**
- Skipped count is reported in `metrics.json` and `README.txt`
- Only mapped samples are evaluated

**Example:**
```
Dataset has classes: glioma, meningioma, pituitary, notumor, astrocytoma
Label map only defines: glioma, meningioma, pituitary, notumor
Result: astrocytoma samples are skipped
```

### Model Used

- **Checkpoint**: `models/autoscanai_resnet50_multidomain_aug_ft_calibrated.pth`
- **Architecture**: ResNet50 with 1-channel input (grayscale), 4-class output
- **Calibration**: Temperature scaling applied (T printed during evaluation)
- **Preprocessing**: Grayscale → Resize(224) → Normalize(mean=[0.485], std=[0.229])

### Requirements

All dependencies are already in `requirements.txt`. Key packages:
- `torch`, `torchvision`
- `pandas`, `numpy`
- `matplotlib`, `seaborn`
- `scikit-learn`
- `tqdm`

---

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Run Inference / Demo

**Option 1: Flask Web App**
```bash
python app.py
# Open http://localhost:5001 and upload an MRI image
```

**Option 2: Streamlit App**
```bash
pip install streamlit
streamlit run app_streamlit.py
# Opens automatically at http://localhost:8501
```

**Option 3: Command Line**
```bash
# Single image prediction
python src/predict.py path/to/mri_image.jpg

# With GradCAM visualization
python src/run_reference_3d_from_2d.py path/to/mri_slice.jpg
```

### Run Tests

```bash
# Quick smoke tests (fast validation)
make test-smoke

# Full unit test suite
make test

# Specific test suites
make test-manifest   # Model manifest & integrity
make test-spatial    # Spatial metadata
make test-3d         # 3D visualization
make test-burden     # Tumor burden metrics
```

### Run Training

```bash
# Fine-tune on your dataset
python src/train.py \
    --data_root /path/to/dataset \
    --backbone resnet18 \
    --epochs 50 \
    --batch_size 32

# With reproducibility (same results every run)
AUTOSCANAI_SEED=42 python src/train.py --data_root /path/to/dataset
```

**Dataset format:** ImageFolder structure with class subfolders:
```
dataset/
├── train/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── val/
    └── ... (same structure)
```

---

## Understanding Explainability Output

AutoScanAI provides several explainability features to help interpret predictions:

### GradCAM Heatmaps

The **Grad-CAM** (Gradient-weighted Class Activation Mapping) overlay shows which regions the model focused on when making its prediction.

- **Red/Yellow areas**: High attention - the model considered these regions most important
- **Blue/Green areas**: Low attention - less influential to the prediction
- **Best case**: Heatmap highlights the actual tumor region (if present)

### Reliability Badge

Each prediction includes a reliability assessment:

| Badge | Meaning |
|-------|---------|
| 🟢 **Green** | High confidence, consistent attention pattern, single tumor region |
| 🟡 **Yellow** | Moderate confidence or minor concerns (e.g., multiple attention regions) |
| 🔴 **Red** | Low confidence, inconsistent patterns, or missing metadata - review carefully |

### Confidence Score

The percentage shown (e.g., "87% Glioma") indicates model certainty:
- **>90%**: Strong prediction
- **70-90%**: Moderate confidence
- **<70%**: Low confidence - consider additional review

### What to Look For

1. **GradCAM aligns with visible abnormality** - Good sign the model found the right region
2. **High confidence + Green badge** - Most reliable predictions
3. **Multiple disconnected attention regions** - May indicate uncertainty or multiple findings

**Note:** All outputs are for research/educational purposes. Clinical decisions require qualified medical professionals.

---

## Core Features: Tumor Detection and Classification

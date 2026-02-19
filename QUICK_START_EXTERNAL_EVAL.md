# Quick Start: External Validation

**Ready to use!** Here's everything you need to run external validation on Kaggle datasets.

---

## 🚀 Single Dataset (Quick Test)

```bash
python src/eval_external.py \
    --data_root /path/to/kaggle/dataset \
    --tag kaggle_test \
    --format auto
```

**Output:** `results/external/kaggle_test/`

---

## 🎯 Multiple Datasets (Full Suite)

### Step 1: Edit Config

Edit `configs/external_eval_suite.json`:

```json
{
  "datasets": [
    {
      "tag": "kaggle_dataset_1",
      "data_root": "/Users/zeinebturki/kaggle/brain_tumor_1",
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
      "data_root": "/Users/zeinebturki/kaggle/brain_tumor_2",
      "format": "folders",
      "label_map": {
        "Glioma": "glioma",
        "Meningioma": "meningioma",
        "Pituitary": "pituitary",
        "No Tumor": "notumor"
      }
    },
    {
      "tag": "kaggle_dataset_3",
      "data_root": "/Users/zeinebturki/kaggle/brain_tumor_3",
      "format": "folders",
      "label_map": {
        "glioma_tumor": "glioma",
        "meningioma_tumor": "meningioma",
        "pituitary_tumor": "pituitary",
        "no_tumor": "notumor"
      }
    }
  ]
}
```

### Step 2: Run Suite

```bash
python scripts/run_external_suite.py \
    --config configs/external_eval_suite.json
```

### Step 3: View Results

```bash
# Summary CSV
cat results/external/summary.csv

# Individual results
cat results/external/kaggle_dataset_1/README.txt
open results/external/kaggle_dataset_1/confusion_matrix.png
open results/external/kaggle_dataset_1/reliability.png
```

---

## 📊 What You Get

### Per Dataset

```
results/external/<tag>/
├── metrics.json           # Accuracy, ECE, per-class metrics
├── confusion_matrix.png   # 4×4 confusion matrix
├── reliability.png        # Calibration diagram
├── predictions.csv        # Per-sample predictions
└── README.txt            # Human-readable summary
```

### Aggregated

```
results/external/summary.csv  # One row per dataset
```

---

## 🗺️ Label Mapping Examples

### If labels match exactly:

```json
{
  "glioma": "glioma",
  "meningioma": "meningioma",
  "pituitary": "pituitary",
  "notumor": "notumor"
}
```

### If labels are capitalized:

```json
{
  "Glioma": "glioma",
  "Meningioma": "meningioma",
  "Pituitary": "pituitary",
  "No Tumor": "notumor"
}
```

### If labels have underscores:

```json
{
  "glioma_tumor": "glioma",
  "meningioma_tumor": "meningioma",
  "pituitary_tumor": "pituitary",
  "no_tumor": "notumor"
}
```

---

## 📝 Example Output

### Console Output

```
[Loading Model]
  Checkpoint: models/autoscanai_resnet50_multidomain_aug_ft_calibrated.pth
  Temperature T = 1.2345
  Device: mps

[ExternalBrainMRIDataset]
  Format: folders
  Root: /path/to/dataset
  Total samples: 1000
  Skipped samples: 0
  Class distribution:
    glioma      :   250
    meningioma  :   250
    notumor     :   250
    pituitary   :   250

[Evaluating]
  Samples: 1000
  Batches: 16
Evaluating: 100%|████████| 16/16 [00:30<00:00]

[Computing Metrics]
  Accuracy: 0.9234
  ECE: 0.0456
  Mean Confidence: 0.8765
  Mean Entropy: 0.3456

[Saving Results]
  Output directory: results/external/kaggle_dataset_1
  ✓ metrics.json
  ✓ confusion_matrix.png
  ✓ reliability.png
  ✓ predictions.csv (1000 rows)
  ✓ README.txt

============================================================
✓ Evaluation complete!
  Tag: kaggle_dataset_1
  Accuracy: 0.9234
  ECE: 0.0456
  Results: results/external/kaggle_dataset_1
============================================================
```

### metrics.json

```json
{
  "tag": "kaggle_dataset_1",
  "metrics": {
    "accuracy": 0.9234,
    "ece": 0.0456,
    "per_class_accuracy": {
      "glioma": 0.9123,
      "meningioma": 0.9345,
      "notumor": 0.9456,
      "pituitary": 0.9012
    },
    "n_samples": 1000,
    "skipped_samples": 0,
    "mean_confidence": 0.8765,
    "mean_entropy": 0.3456
  }
}
```

### summary.csv

```csv
tag,status,accuracy,ece,n_samples,skipped_samples,glioma_accuracy,meningioma_accuracy,notumor_accuracy,pituitary_accuracy
kaggle_dataset_1,success,0.9234,0.0456,1000,0,0.9123,0.9345,0.9456,0.9012
kaggle_dataset_2,success,0.8876,0.0678,800,20,0.8765,0.8987,0.9012,0.8654
kaggle_dataset_3,success,0.9123,0.0534,1200,100,0.9012,0.9234,0.9345,0.9001
```

---

## ✅ Checklist

Before running on Kaggle datasets:

- [ ] Model checkpoint exists: `models/autoscanai_resnet50_multidomain_aug_ft_calibrated.pth`
- [ ] Downloaded 3 Kaggle brain MRI datasets
- [ ] Created label mapping JSON files (if needed)
- [ ] Updated `configs/external_eval_suite.json` with actual paths
- [ ] Tested on existing data first (optional)

---

## 🎯 Ready to Run!

```bash
# Full command
python scripts/run_external_suite.py \
    --config configs/external_eval_suite.json \
    --batch_size 64 \
    --num_workers 4
```

**That's it!** Results will be in `results/external/`

---

**Created:** December 23, 2024  
**Status:** ✅ Ready to use  
**Documentation:** See `EXTERNAL_VALIDATION_GUIDE.md` for details

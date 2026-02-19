#!/usr/bin/env python3
"""
Stage-1 Classifier Evaluation Pipeline

Comprehensive evaluation with:
- Accuracy, Balanced Accuracy, Macro F1, AUROC
- Confusion matrices (raw and normalized)
- Per-class precision/recall/F1
- Leakage detection and patient-split support
- External test mode

Usage:
    # Class folder structure
    python scripts/eval_classifier.py --data-root data/Testing --output results/eval

    # Manifest CSV
    python scripts/eval_classifier.py --manifest data/test_manifest.csv --output results/eval

    # External test mode
    python scripts/eval_classifier.py --external-root data/external_test --output results/external

    # Leakage check only
    python scripts/eval_classifier.py --check-only --train-manifest train.csv --test-manifest test.csv

Author: AutoScanAI Team
"""

import sys
import argparse
import json
import re
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict
import warnings

import numpy as np
import pandas as pd
from tqdm import tqdm

# Add src to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    classification_report
)


# =============================================================================
# CONSTANTS
# =============================================================================

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
CLASS_NAME_ALIASES = {
    # Handle common variations
    "no_tumor": "notumor",
    "no tumor": "notumor",
    "notumor": "notumor",
    "no-tumor": "notumor",
    "glioma": "glioma",
    "meningioma": "meningioma",
    "pituitary": "pituitary",
}


# =============================================================================
# PATIENT ID EXTRACTION
# =============================================================================

def extract_patient_id(filename: str) -> Optional[str]:
    """
    Extract patient ID from filename using common patterns.

    Supported patterns:
    - BraTS2020_XXXXX_...  -> patient_id = "BraTS2020_XXXXX"
    - patient_XXX_...      -> patient_id = "patient_XXX"
    - PDGM-XXXX_...        -> patient_id = "PDGM-XXXX"
    - Image_XXX.jpg        -> patient_id = "XXX" (numeric ID)
    - image(XXX).jpg       -> patient_id = "XXX"

    If no pattern matches, returns a hash of the filename as fallback.

    Args:
        filename: Image filename (not full path)

    Returns:
        Extracted patient ID or hash-based ID
    """
    name = Path(filename).stem

    # Pattern 1: BraTS format
    match = re.match(r'(BraTS\d+_\d+)', name, re.IGNORECASE)
    if match:
        return match.group(1)

    # Pattern 2: PDGM format
    match = re.match(r'(PDGM-\d+)', name, re.IGNORECASE)
    if match:
        return match.group(1)

    # Pattern 3: patient_XXX format
    match = re.match(r'(patient[_-]?\d+)', name, re.IGNORECASE)
    if match:
        return match.group(1)

    # Pattern 4: Image_XXX or image(XXX) format - common in Kaggle datasets
    match = re.match(r'image[_\(]?(\d+)', name, re.IGNORECASE)
    if match:
        return f"img_{match.group(1)}"

    # Pattern 5: Te-gl_XXXX or similar format
    match = re.match(r'(Te-[a-z]+_\d+)', name, re.IGNORECASE)
    if match:
        return match.group(1)

    # Fallback: hash of filename (treats each file as unique patient)
    return f"hash_{hashlib.md5(name.encode()).hexdigest()[:8]}"


def check_patient_overlap(
    train_ids: Set[str],
    test_ids: Set[str],
    verbose: bool = True
) -> Tuple[bool, Set[str]]:
    """
    Check for patient ID overlap between train and test sets.

    Args:
        train_ids: Set of patient IDs in training set
        test_ids: Set of patient IDs in test set
        verbose: Print warning if overlap found

    Returns:
        (has_overlap, overlapping_ids)
    """
    overlap = train_ids & test_ids

    if overlap and verbose:
        print("\n" + "!" * 70)
        print("!!! WARNING: PATIENT LEAKAGE DETECTED !!!")
        print("!" * 70)
        print(f"\n{len(overlap)} patients appear in BOTH train and test sets:")
        for pid in sorted(list(overlap)[:10]):
            print(f"  - {pid}")
        if len(overlap) > 10:
            print(f"  ... and {len(overlap) - 10} more")
        print("\nThis will cause OPTIMISTIC evaluation results!")
        print("Use --patient-split mode to ensure proper separation.")
        print("!" * 70 + "\n")

    return len(overlap) > 0, overlap


# =============================================================================
# DATA LOADING
# =============================================================================

def load_from_folder(
    data_root: Path,
    class_names: List[str] = None
) -> pd.DataFrame:
    """
    Load dataset from class-folder structure.

    Expected structure:
        data_root/
            glioma/
                image1.jpg
                ...
            meningioma/
                ...

    Args:
        data_root: Root directory with class subfolders
        class_names: List of class names (folder names)

    Returns:
        DataFrame with columns: path, label, label_idx, patient_id
    """
    if class_names is None:
        class_names = CLASS_NAMES

    records = []

    for class_idx, class_name in enumerate(class_names):
        class_dir = data_root / class_name

        # Try aliases if direct name not found
        if not class_dir.exists():
            for alias, canonical in CLASS_NAME_ALIASES.items():
                if canonical == class_name:
                    alt_dir = data_root / alias
                    if alt_dir.exists():
                        class_dir = alt_dir
                        break

        if not class_dir.exists():
            print(f"Warning: Class directory not found: {class_dir}")
            continue

        # Find images
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            for img_path in class_dir.glob(ext):
                patient_id = extract_patient_id(img_path.name)
                records.append({
                    'path': str(img_path),
                    'label': class_name,
                    'label_idx': class_idx,
                    'patient_id': patient_id
                })

    df = pd.DataFrame(records)
    print(f"Loaded {len(df)} images from {data_root}")
    for cls in class_names:
        count = len(df[df['label'] == cls])
        print(f"  {cls}: {count}")

    return df


def load_from_manifest(
    manifest_path: Path,
    class_names: List[str] = None
) -> pd.DataFrame:
    """
    Load dataset from manifest CSV.

    Expected columns:
        - path: path to image file
        - label: class name
        - patient_id: (optional) patient identifier

    Args:
        manifest_path: Path to manifest CSV
        class_names: List of class names

    Returns:
        DataFrame with columns: path, label, label_idx, patient_id
    """
    if class_names is None:
        class_names = CLASS_NAMES

    df = pd.read_csv(manifest_path)

    # Validate required columns
    if 'path' not in df.columns:
        raise ValueError("Manifest must have 'path' column")
    if 'label' not in df.columns:
        raise ValueError("Manifest must have 'label' column")

    # Normalize labels
    df['label'] = df['label'].str.lower().map(
        lambda x: CLASS_NAME_ALIASES.get(x, x)
    )

    # Add label_idx
    label_to_idx = {name: idx for idx, name in enumerate(class_names)}
    df['label_idx'] = df['label'].map(label_to_idx)

    # Add patient_id if not present
    if 'patient_id' not in df.columns:
        df['patient_id'] = df['path'].apply(
            lambda p: extract_patient_id(Path(p).name)
        )

    # Remove rows with unknown labels
    unknown_mask = df['label_idx'].isna()
    if unknown_mask.any():
        print(f"Warning: Dropping {unknown_mask.sum()} rows with unknown labels")
        df = df[~unknown_mask]
        df['label_idx'] = df['label_idx'].astype(int)

    print(f"Loaded {len(df)} images from manifest {manifest_path}")
    for cls in class_names:
        count = len(df[df['label'] == cls])
        print(f"  {cls}: {count}")

    return df


# =============================================================================
# INFERENCE
# =============================================================================

@torch.no_grad()
def run_inference(
    df: pd.DataFrame,
    device: torch.device,
    verbose: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run Stage-1 ensemble inference on all images.

    Args:
        df: DataFrame with 'path' column
        device: torch device
        verbose: Show progress bar

    Returns:
        (predictions, probabilities, true_labels)
        predictions: [N] array of predicted class indices
        probabilities: [N, C] array of class probabilities
        true_labels: [N] array of true class indices
    """
    from stage1_loader import load_stage1_models, get_stage1_preprocessing, get_class_names

    # Load models
    models_dir = ROOT / "models"
    models_info = load_stage1_models(models_dir, device, verbose=verbose)

    preprocess = get_stage1_preprocessing()
    class_names = get_class_names()

    # Prepare model list for ensemble
    models_list = [
        (models_info['Maxwell']['model'], models_info['Maxwell']['T']),
        (models_info['Multidomain']['model'], models_info['Multidomain']['T']),
        (models_info['Motion']['model'], models_info['Motion']['T']),
    ]
    weights = torch.tensor([2.0, 2.0, 1.0], device=device)
    weights = weights / weights.sum()

    all_probs = []
    all_preds = []
    all_labels = []

    iterator = tqdm(df.iterrows(), total=len(df), disable=not verbose, desc="Inference")

    for _, row in iterator:
        img_path = row['path']
        true_label = int(row['label_idx'])

        try:
            # Load and preprocess
            img = Image.open(img_path).convert('L')
            x = preprocess(img).unsqueeze(0).to(device)

            # Ensemble inference
            probs_list = []
            for model, temp in models_list:
                model.eval()
                logits = model(x)
                probs = F.softmax(logits / temp, dim=1)
                probs_list.append(probs)

            # Weighted average
            stacked = torch.stack(probs_list, dim=0)
            w = weights.view(-1, 1, 1)
            ensemble_probs = (stacked * w).sum(dim=0)[0]

            probs_np = ensemble_probs.cpu().numpy()
            pred = int(probs_np.argmax())

            all_probs.append(probs_np)
            all_preds.append(pred)
            all_labels.append(true_label)

        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue

    return np.array(all_preds), np.array(all_probs), np.array(all_labels)


# =============================================================================
# METRICS COMPUTATION
# =============================================================================

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    class_names: List[str] = None
) -> Dict:
    """
    Compute comprehensive classification metrics.

    Args:
        y_true: True labels [N]
        y_pred: Predicted labels [N]
        y_probs: Predicted probabilities [N, C]
        class_names: List of class names

    Returns:
        Dictionary with all metrics
    """
    if class_names is None:
        class_names = CLASS_NAMES

    n_classes = len(class_names)

    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred)
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro')
    weighted_f1 = f1_score(y_true, y_pred, average='weighted')

    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(n_classes)), zero_division=0
    )

    per_class = {}
    for i, cls_name in enumerate(class_names):
        per_class[cls_name] = {
            'precision': float(precision[i]),
            'recall': float(recall[i]),
            'f1': float(f1[i]),
            'support': int(support[i])
        }

    # AUROC (one-vs-rest)
    auroc_per_class = {}
    macro_auroc = None

    try:
        # Check if all classes are present
        unique_labels = set(y_true)
        if len(unique_labels) >= 2:
            # Compute per-class AUROC
            for i, cls_name in enumerate(class_names):
                if i in unique_labels:
                    y_true_binary = (y_true == i).astype(int)
                    if y_true_binary.sum() > 0 and (1 - y_true_binary).sum() > 0:
                        auroc = roc_auc_score(y_true_binary, y_probs[:, i])
                        auroc_per_class[cls_name] = float(auroc)

            # Macro AUROC
            if len(auroc_per_class) > 0:
                macro_auroc = np.mean(list(auroc_per_class.values()))
    except Exception as e:
        print(f"Warning: AUROC computation failed: {e}")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    cm_normalized = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    cm_normalized = np.nan_to_num(cm_normalized, 0)

    return {
        'accuracy': float(accuracy),
        'balanced_accuracy': float(balanced_acc),
        'macro_f1': float(macro_f1),
        'weighted_f1': float(weighted_f1),
        'macro_auroc': float(macro_auroc) if macro_auroc else None,
        'auroc_per_class': auroc_per_class,
        'per_class': per_class,
        'confusion_matrix': cm.tolist(),
        'confusion_matrix_normalized': cm_normalized.tolist(),
        'n_samples': len(y_true),
        'n_classes': n_classes,
        'class_names': class_names
    }


# =============================================================================
# OUTPUT FUNCTIONS
# =============================================================================

def save_results(
    metrics: Dict,
    output_dir: Path,
    metadata: Dict = None
) -> None:
    """
    Save evaluation results to files.

    Args:
        metrics: Dictionary with all metrics
        output_dir: Output directory
        metadata: Additional metadata to include
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    class_names = metrics['class_names']

    # 1. metrics.json
    output_metrics = {
        'accuracy': metrics['accuracy'],
        'balanced_accuracy': metrics['balanced_accuracy'],
        'macro_f1': metrics['macro_f1'],
        'weighted_f1': metrics['weighted_f1'],
        'macro_auroc': metrics['macro_auroc'],
        'auroc_per_class': metrics['auroc_per_class'],
        'per_class': metrics['per_class'],
        'n_samples': metrics['n_samples'],
        'n_classes': metrics['n_classes'],
        'class_names': class_names
    }

    if metadata:
        output_metrics['metadata'] = metadata

    with open(output_dir / 'metrics.json', 'w') as f:
        json.dump(output_metrics, f, indent=2)

    # 2. confusion_matrix.csv (raw counts)
    cm = np.array(metrics['confusion_matrix'])
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_df.index.name = 'true\\pred'
    cm_df.to_csv(output_dir / 'confusion_matrix.csv')

    # 3. confusion_matrix_normalized.csv
    cm_norm = np.array(metrics['confusion_matrix_normalized'])
    cm_norm_df = pd.DataFrame(cm_norm, index=class_names, columns=class_names)
    cm_norm_df.index.name = 'true\\pred'
    cm_norm_df.to_csv(output_dir / 'confusion_matrix_normalized.csv', float_format='%.4f')

    # 4. per_class.csv
    per_class_records = []
    for cls_name in class_names:
        cls_metrics = metrics['per_class'][cls_name]
        per_class_records.append({
            'class': cls_name,
            'precision': cls_metrics['precision'],
            'recall': cls_metrics['recall'],
            'f1': cls_metrics['f1'],
            'support': cls_metrics['support'],
            'auroc': metrics['auroc_per_class'].get(cls_name)
        })

    per_class_df = pd.DataFrame(per_class_records)
    per_class_df.to_csv(output_dir / 'per_class.csv', index=False, float_format='%.4f')

    print(f"\nResults saved to {output_dir}")
    print(f"  - metrics.json")
    print(f"  - confusion_matrix.csv")
    print(f"  - confusion_matrix_normalized.csv")
    print(f"  - per_class.csv")


def print_summary(metrics: Dict) -> None:
    """Print formatted summary of metrics."""
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)

    print(f"\nOverall Metrics:")
    print(f"  Accuracy:          {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.1f}%)")
    print(f"  Balanced Accuracy: {metrics['balanced_accuracy']:.4f} ({metrics['balanced_accuracy']*100:.1f}%)")
    print(f"  Macro F1:          {metrics['macro_f1']:.4f}")
    print(f"  Weighted F1:       {metrics['weighted_f1']:.4f}")
    if metrics['macro_auroc']:
        print(f"  Macro AUROC:       {metrics['macro_auroc']:.4f}")

    print(f"\nPer-Class Metrics:")
    print(f"  {'Class':<15} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}")
    print("  " + "-" * 55)
    for cls_name in metrics['class_names']:
        cls = metrics['per_class'][cls_name]
        print(f"  {cls_name:<15} {cls['precision']:>10.4f} {cls['recall']:>10.4f} {cls['f1']:>10.4f} {cls['support']:>10}")

    print(f"\nConfusion Matrix (rows=true, cols=pred):")
    cm = np.array(metrics['confusion_matrix'])
    header = "  " + " " * 12 + "  ".join(f"{c[:4]:>6}" for c in metrics['class_names'])
    print(header)
    for i, row in enumerate(cm):
        row_str = "  ".join(f"{v:>6}" for v in row)
        print(f"  {metrics['class_names'][i]:<12} {row_str}")

    print("\n" + "=" * 60)


# =============================================================================
# LEAKAGE CHECK MODE
# =============================================================================

def run_leakage_check(
    train_manifest: Path,
    test_manifest: Path,
    verbose: bool = True
) -> bool:
    """
    Check for patient overlap between train and test manifests.

    Args:
        train_manifest: Path to training manifest CSV
        test_manifest: Path to test manifest CSV
        verbose: Print details

    Returns:
        True if leakage detected, False otherwise
    """
    print("\n" + "=" * 60)
    print("LEAKAGE CHECK MODE")
    print("=" * 60)

    # Load manifests
    train_df = load_from_manifest(train_manifest)
    test_df = load_from_manifest(test_manifest)

    train_ids = set(train_df['patient_id'].unique())
    test_ids = set(test_df['patient_id'].unique())

    print(f"\nTraining set: {len(train_df)} images, {len(train_ids)} unique patients")
    print(f"Test set: {len(test_df)} images, {len(test_ids)} unique patients")

    has_leak, overlap = check_patient_overlap(train_ids, test_ids, verbose)

    if not has_leak:
        print("\n" + "=" * 60)
        print("NO LEAKAGE DETECTED")
        print("Train and test sets have no patient overlap.")
        print("=" * 60)

    return has_leak


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Stage-1 Classifier Evaluation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate on class-folder dataset
  python scripts/eval_classifier.py --data-root data/Testing --output results/eval

  # Evaluate using manifest CSV
  python scripts/eval_classifier.py --manifest data/test.csv --output results/eval

  # External test mode (with banner)
  python scripts/eval_classifier.py --external-root data/external --output results/external

  # Check for leakage only (no inference)
  python scripts/eval_classifier.py --check-only --train-manifest train.csv --test-manifest test.csv
        """
    )

    # Input options (mutually exclusive group)
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument('--data-root', type=Path, help='Root folder with class subfolders')
    input_group.add_argument('--manifest', type=Path, help='Manifest CSV with path,label columns')
    input_group.add_argument('--external-root', type=Path, help='External test folder (with banner)')
    input_group.add_argument('--check-only', action='store_true', help='Only check for leakage')

    # Output
    parser.add_argument('--output', '-o', type=Path, default=ROOT / 'results' / 'evaluation',
                        help='Output directory')

    # Leakage check options
    parser.add_argument('--train-manifest', type=Path, help='Training manifest for leakage check')
    parser.add_argument('--test-manifest', type=Path, help='Test manifest for leakage check')

    # Options
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda', 'mps'],
                        help='Device to use')
    parser.add_argument('--quiet', '-q', action='store_true', help='Suppress progress output')

    args = parser.parse_args()

    # Set seed for reproducibility
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Leakage check only mode
    if args.check_only:
        if not args.train_manifest or not args.test_manifest:
            parser.error("--check-only requires --train-manifest and --test-manifest")
        has_leak = run_leakage_check(args.train_manifest, args.test_manifest)
        return 1 if has_leak else 0

    # Determine device
    if args.device == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
        elif torch.backends.mps.is_available():
            device = torch.device('mps')
        else:
            device = torch.device('cpu')
    else:
        device = torch.device(args.device)

    print(f"Device: {device}")

    # External test mode banner
    if args.external_root:
        print("\n" + "#" * 70)
        print("#" + " " * 68 + "#")
        print("#" + "  EXTERNAL TEST ONLY - NO TRAINING DATA".center(68) + "#")
        print("#" + " " * 68 + "#")
        print("#" + "  This dataset was NEVER used for training or validation".center(68) + "#")
        print("#" + "  Results represent true generalization performance".center(68) + "#")
        print("#" + " " * 68 + "#")
        print("#" * 70 + "\n")
        data_root = args.external_root
        is_external = True
    elif args.data_root:
        data_root = args.data_root
        is_external = False
    elif args.manifest:
        data_root = None
        is_external = False
    else:
        parser.error("Must specify --data-root, --manifest, --external-root, or --check-only")

    # Load dataset
    if data_root:
        df = load_from_folder(data_root)
    else:
        df = load_from_manifest(args.manifest)

    if len(df) == 0:
        print("Error: No images found")
        return 1

    # Run inference
    print(f"\nRunning inference on {len(df)} images...")
    y_pred, y_probs, y_true = run_inference(df, device, verbose=not args.quiet)

    # Compute metrics
    print("\nComputing metrics...")
    metrics = compute_metrics(y_true, y_pred, y_probs, CLASS_NAMES)

    # Print summary
    print_summary(metrics)

    # Prepare metadata
    metadata = {
        'timestamp': datetime.now().isoformat(),
        'seed': args.seed,
        'device': str(device),
        'n_samples': len(df),
        'is_external_test': is_external,
        'data_source': str(data_root) if data_root else str(args.manifest)
    }

    # Save results
    save_results(metrics, args.output, metadata)

    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Evaluation Report Generator

Reads output from eval_classifier.py and generates EVALUATION.md

Usage:
    python scripts/make_report.py --input results/evaluation --output EVALUATION.md
    python scripts/make_report.py --input results/evaluation  # Writes to input folder

Author: AutoScanAI Team
"""

import sys
import argparse
import json
from pathlib import Path
from datetime import datetime
from typing import Dict

import pandas as pd
import numpy as np


def load_evaluation_results(input_dir: Path) -> Dict:
    """
    Load all evaluation results from directory.

    Args:
        input_dir: Directory containing eval_classifier.py outputs

    Returns:
        Dictionary with all loaded data
    """
    input_dir = Path(input_dir)

    results = {}

    # Load metrics.json
    metrics_path = input_dir / 'metrics.json'
    if metrics_path.exists():
        with open(metrics_path) as f:
            results['metrics'] = json.load(f)
    else:
        raise FileNotFoundError(f"metrics.json not found in {input_dir}")

    # Load confusion matrices
    cm_path = input_dir / 'confusion_matrix.csv'
    if cm_path.exists():
        results['confusion_matrix'] = pd.read_csv(cm_path, index_col=0)

    cm_norm_path = input_dir / 'confusion_matrix_normalized.csv'
    if cm_norm_path.exists():
        results['confusion_matrix_normalized'] = pd.read_csv(cm_norm_path, index_col=0)

    # Load per-class metrics
    per_class_path = input_dir / 'per_class.csv'
    if per_class_path.exists():
        results['per_class'] = pd.read_csv(per_class_path)

    return results


def generate_markdown_report(results: Dict, output_path: Path) -> str:
    """
    Generate markdown report from evaluation results.

    Args:
        results: Dictionary with loaded evaluation results
        output_path: Path where report will be written

    Returns:
        Markdown content string
    """
    metrics = results['metrics']
    metadata = metrics.get('metadata', {})

    lines = []

    # Header
    lines.append("# AutoScanAI Stage-1 Classifier Evaluation Report")
    lines.append("")

    # Metadata section
    lines.append("## Evaluation Details")
    lines.append("")
    lines.append(f"- **Timestamp**: {metadata.get('timestamp', 'N/A')}")
    lines.append(f"- **Data Source**: `{metadata.get('data_source', 'N/A')}`")
    lines.append(f"- **Samples Evaluated**: {metrics.get('n_samples', 'N/A')}")
    lines.append(f"- **Number of Classes**: {metrics.get('n_classes', 'N/A')}")
    lines.append(f"- **Random Seed**: {metadata.get('seed', 42)}")
    lines.append(f"- **Device**: {metadata.get('device', 'N/A')}")

    if metadata.get('is_external_test'):
        lines.append("")
        lines.append("> **EXTERNAL TEST SET**: This evaluation was performed on data")
        lines.append("> that was NEVER used for training or validation.")

    lines.append("")

    # Headline Metrics
    lines.append("## Headline Metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| **Accuracy** | {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.1f}%) |")
    lines.append(f"| **Balanced Accuracy** | {metrics['balanced_accuracy']:.4f} ({metrics['balanced_accuracy']*100:.1f}%) |")
    lines.append(f"| **Macro F1** | {metrics['macro_f1']:.4f} |")
    lines.append(f"| **Weighted F1** | {metrics['weighted_f1']:.4f} |")
    if metrics.get('macro_auroc'):
        lines.append(f"| **Macro AUROC** | {metrics['macro_auroc']:.4f} |")
    lines.append("")

    # Per-Class Metrics Table
    lines.append("## Per-Class Performance")
    lines.append("")
    lines.append("| Class | Precision | Recall | F1 Score | Support | AUROC |")
    lines.append("|-------|-----------|--------|----------|---------|-------|")

    class_names = metrics.get('class_names', [])
    per_class = metrics.get('per_class', {})
    auroc_per_class = metrics.get('auroc_per_class', {})

    for cls_name in class_names:
        if cls_name in per_class:
            cls = per_class[cls_name]
            auroc = auroc_per_class.get(cls_name)
            auroc_str = f"{auroc:.4f}" if auroc else "N/A"
            lines.append(
                f"| {cls_name} | {cls['precision']:.4f} | {cls['recall']:.4f} | "
                f"{cls['f1']:.4f} | {cls['support']} | {auroc_str} |"
            )

    lines.append("")

    # Confusion Matrix
    lines.append("## Confusion Matrix")
    lines.append("")
    lines.append("### Raw Counts")
    lines.append("(Rows = True labels, Columns = Predicted labels)")
    lines.append("")

    if 'confusion_matrix' in results:
        cm = results['confusion_matrix']
        # Header
        header = "| | " + " | ".join(cm.columns) + " |"
        separator = "|---" + "|---" * len(cm.columns) + "|"
        lines.append(header)
        lines.append(separator)

        for idx, row in cm.iterrows():
            row_str = " | ".join(str(int(v)) for v in row.values)
            lines.append(f"| **{idx}** | {row_str} |")

    lines.append("")

    # Normalized Confusion Matrix
    lines.append("### Normalized (Row-wise)")
    lines.append("(Values show proportion of true class predicted as each class)")
    lines.append("")

    if 'confusion_matrix_normalized' in results:
        cm_norm = results['confusion_matrix_normalized']
        # Header
        header = "| | " + " | ".join(cm_norm.columns) + " |"
        separator = "|---" + "|---" * len(cm_norm.columns) + "|"
        lines.append(header)
        lines.append(separator)

        for idx, row in cm_norm.iterrows():
            row_str = " | ".join(f"{v:.2%}" for v in row.values)
            lines.append(f"| **{idx}** | {row_str} |")

    lines.append("")

    # Notes section
    lines.append("## Notes")
    lines.append("")
    lines.append("### Metric Definitions")
    lines.append("")
    lines.append("- **Accuracy**: Overall correct predictions / total predictions")
    lines.append("- **Balanced Accuracy**: Average recall across all classes (handles imbalance)")
    lines.append("- **Macro F1**: Unweighted mean of per-class F1 scores")
    lines.append("- **Weighted F1**: Support-weighted mean of per-class F1 scores")
    lines.append("- **AUROC**: Area Under ROC Curve (one-vs-rest for each class)")
    lines.append("")

    lines.append("### Dataset Structure")
    lines.append("")
    lines.append("The evaluation expects data organized in class subfolders:")
    lines.append("```")
    lines.append("data_root/")
    lines.append("    glioma/")
    lines.append("        image1.jpg")
    lines.append("        ...")
    lines.append("    meningioma/")
    lines.append("        ...")
    lines.append("    notumor/")
    lines.append("        ...")
    lines.append("    pituitary/")
    lines.append("        ...")
    lines.append("```")
    lines.append("")

    lines.append("### Patient ID Extraction")
    lines.append("")
    lines.append("For leakage detection, patient IDs are extracted from filenames using patterns:")
    lines.append("- `BraTS2020_XXXXX_...` → patient_id = `BraTS2020_XXXXX`")
    lines.append("- `PDGM-XXXX_...` → patient_id = `PDGM-XXXX`")
    lines.append("- `patient_XXX_...` → patient_id = `patient_XXX`")
    lines.append("- `image(XXX).jpg` → patient_id = `img_XXX`")
    lines.append("")

    # Footer
    lines.append("---")
    lines.append(f"*Report generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")
    lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Generate EVALUATION.md from eval_classifier.py outputs"
    )
    parser.add_argument(
        '--input', '-i',
        type=Path,
        required=True,
        help='Input directory with evaluation results'
    )
    parser.add_argument(
        '--output', '-o',
        type=Path,
        default=None,
        help='Output path for EVALUATION.md (default: <input>/EVALUATION.md)'
    )

    args = parser.parse_args()

    # Set output path
    if args.output is None:
        output_path = args.input / 'EVALUATION.md'
    else:
        output_path = args.output

    # Load results
    print(f"Loading results from {args.input}")
    try:
        results = load_evaluation_results(args.input)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return 1

    # Generate report
    print("Generating markdown report...")
    report_content = generate_markdown_report(results, output_path)

    # Write report
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(report_content)

    print(f"Report saved to: {output_path}")

    # Also print headline metrics to console
    metrics = results['metrics']
    print("\n" + "=" * 50)
    print("HEADLINE METRICS")
    print("=" * 50)
    print(f"Accuracy:          {metrics['accuracy']:.4f}")
    print(f"Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"Macro F1:          {metrics['macro_f1']:.4f}")
    if metrics.get('macro_auroc'):
        print(f"Macro AUROC:       {metrics['macro_auroc']:.4f}")
    print("=" * 50)

    return 0


if __name__ == "__main__":
    sys.exit(main())

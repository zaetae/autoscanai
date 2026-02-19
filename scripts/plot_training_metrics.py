#!/usr/bin/env python3
"""
Plot training metrics from JSON/CSV/TensorBoard logs.

Searches for training metrics in common locations and generates:
  - train/loss_curve.png (train vs val)
  - train/accuracy_curve.png (train vs val)

If multiple runs exist (resnet18/resnet50), plots both with legend.

Usage:
    python scripts/plot_training_metrics.py
    python scripts/plot_training_metrics.py --outdir my_demo
    python scripts/plot_training_metrics.py --metrics-dir results/
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# Try to import tensorboard
HAVE_TENSORBOARD = False
try:
    from tensorboard.backend.event_processing import event_accumulator
    HAVE_TENSORBOARD = True
except ImportError:
    pass


# Known locations for training metrics
METRICS_SEARCH_PATHS = [
    'models/training_history.json',
    'results/improved_training/training_history_*.json',
    'results/fine_tuning/*/history.json',
    'results/distillation/*history*.json',
    'training_history.json',
    'history.json',
]

# TensorBoard log directories
TENSORBOARD_PATHS = [
    'runs/',
    'logs/',
    'tensorboard/',
]


def find_metrics_files(base_dir: Path) -> List[Path]:
    """
    Find all training metrics files in the project.

    Args:
        base_dir: Base directory to search from

    Returns:
        List of paths to metrics files
    """
    found_files = []

    for pattern in METRICS_SEARCH_PATHS:
        matches = list(base_dir.glob(pattern))
        found_files.extend(matches)

    # Remove duplicates and sort
    found_files = sorted(set(found_files))
    return found_files


def find_tensorboard_logs(base_dir: Path) -> Dict[str, Path]:
    """
    Find TensorBoard event files.

    Args:
        base_dir: Base directory to search from

    Returns:
        Dictionary mapping run names to event file paths
    """
    tb_runs = {}

    for tb_path in TENSORBOARD_PATHS:
        tb_dir = base_dir / tb_path
        if tb_dir.exists():
            # Find event files
            for event_file in tb_dir.rglob('events.out.tfevents.*'):
                run_name = event_file.parent.name
                tb_runs[run_name] = event_file.parent

    return tb_runs


def load_json_metrics(filepath: Path) -> Optional[Dict]:
    """
    Load metrics from JSON file.

    Args:
        filepath: Path to JSON file

    Returns:
        Dictionary with metrics or None if failed
    """
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)

        # Handle nested 'history' key
        if 'history' in data:
            data = data['history']

        return data
    except Exception as e:
        print(f"  Warning: Could not load {filepath}: {e}")
        return None


def load_tensorboard_metrics(log_dir: Path) -> Optional[Dict]:
    """
    Load metrics from TensorBoard event files.

    Args:
        log_dir: Directory containing TensorBoard event files

    Returns:
        Dictionary with metrics or None if failed
    """
    if not HAVE_TENSORBOARD:
        return None

    try:
        ea = event_accumulator.EventAccumulator(str(log_dir))
        ea.Reload()

        metrics = {}
        tags = ea.Tags().get('scalars', [])

        for tag in tags:
            events = ea.Scalars(tag)
            # Normalize tag names
            normalized_tag = tag.lower().replace('/', '_').replace(' ', '_')
            metrics[normalized_tag] = [e.value for e in events]

        return metrics if metrics else None
    except Exception as e:
        print(f"  Warning: Could not load TensorBoard logs from {log_dir}: {e}")
        return None


def normalize_metrics(metrics: Dict) -> Dict:
    """
    Normalize metric names to standard format.

    Args:
        metrics: Raw metrics dictionary

    Returns:
        Normalized metrics dictionary
    """
    # Common name mappings
    name_map = {
        'loss': 'train_loss',
        'accuracy': 'train_acc',
        'acc': 'train_acc',
        'train_accuracy': 'train_acc',
        'val_accuracy': 'val_acc',
        'validation_loss': 'val_loss',
        'validation_acc': 'val_acc',
        'validation_accuracy': 'val_acc',
    }

    normalized = {}
    for key, value in metrics.items():
        key_lower = key.lower()
        new_key = name_map.get(key_lower, key_lower)
        normalized[new_key] = value

    return normalized


def infer_run_name(filepath: Path) -> str:
    """
    Infer a descriptive run name from the file path.

    Args:
        filepath: Path to metrics file

    Returns:
        Descriptive run name
    """
    path_str = str(filepath).lower()

    if 'resnet50' in path_str or 'maxwell50' in path_str:
        return 'ResNet-50'
    elif 'resnet18' in path_str or 'maxwell' in path_str:
        return 'ResNet-18'
    elif 'distillation' in path_str:
        return 'Distillation'
    elif 'fine_tuning' in path_str or 'finetune' in path_str:
        return 'Fine-tuning'
    elif 'improved' in path_str:
        return 'Improved Training'
    elif 'baseline' in path_str:
        return 'Baseline'
    else:
        # Use parent directory name or filename
        return filepath.parent.name or filepath.stem


def plot_loss_curves(
    runs: Dict[str, Dict],
    output_path: Path,
    title: str = "Training Loss Curves"
):
    """
    Plot loss curves for all runs.

    Args:
        runs: Dictionary mapping run names to metrics
        output_path: Path to save the plot
        title: Plot title
    """
    fig, ax = plt.subplots(figsize=(12, 7))

    colors = plt.cm.tab10.colors
    line_styles = ['-', '--', '-.', ':']

    has_data = False
    legend_entries = []

    for idx, (run_name, metrics) in enumerate(runs.items()):
        color = colors[idx % len(colors)]
        ls_train = line_styles[0]
        ls_val = line_styles[1]

        # Plot training loss
        if 'train_loss' in metrics and len(metrics['train_loss']) > 0:
            epochs = range(1, len(metrics['train_loss']) + 1)
            ax.plot(epochs, metrics['train_loss'], ls_train, color=color,
                   linewidth=2, marker='o', markersize=4,
                   label=f'{run_name} (Train)')
            has_data = True

        # Plot validation loss
        if 'val_loss' in metrics and len(metrics['val_loss']) > 0:
            epochs = range(1, len(metrics['val_loss']) + 1)
            ax.plot(epochs, metrics['val_loss'], ls_val, color=color,
                   linewidth=2, marker='s', markersize=4,
                   label=f'{run_name} (Val)')
            has_data = True

    if not has_data:
        ax.text(0.5, 0.5, 'No loss data available',
               ha='center', va='center', fontsize=14,
               transform=ax.transAxes)
    else:
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)

    ax.set_title(title, fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  ✓ Saved: {output_path}")


def plot_accuracy_curves(
    runs: Dict[str, Dict],
    output_path: Path,
    title: str = "Training Accuracy Curves"
):
    """
    Plot accuracy curves for all runs.

    Args:
        runs: Dictionary mapping run names to metrics
        output_path: Path to save the plot
        title: Plot title
    """
    fig, ax = plt.subplots(figsize=(12, 7))

    colors = plt.cm.tab10.colors
    line_styles = ['-', '--', '-.', ':']

    has_data = False

    for idx, (run_name, metrics) in enumerate(runs.items()):
        color = colors[idx % len(colors)]
        ls_train = line_styles[0]
        ls_val = line_styles[1]

        # Plot training accuracy
        if 'train_acc' in metrics and len(metrics['train_acc']) > 0:
            epochs = range(1, len(metrics['train_acc']) + 1)
            # Normalize to percentage if needed
            acc_values = metrics['train_acc']
            if max(acc_values) <= 1.0:
                acc_values = [v * 100 for v in acc_values]

            ax.plot(epochs, acc_values, ls_train, color=color,
                   linewidth=2, marker='o', markersize=4,
                   label=f'{run_name} (Train)')
            has_data = True

        # Plot validation accuracy
        if 'val_acc' in metrics and len(metrics['val_acc']) > 0:
            epochs = range(1, len(metrics['val_acc']) + 1)
            acc_values = metrics['val_acc']
            if max(acc_values) <= 1.0:
                acc_values = [v * 100 for v in acc_values]

            ax.plot(epochs, acc_values, ls_val, color=color,
                   linewidth=2, marker='s', markersize=4,
                   label=f'{run_name} (Val)')
            has_data = True

    if not has_data:
        ax.text(0.5, 0.5, 'No accuracy data available',
               ha='center', va='center', fontsize=14,
               transform=ax.transAxes)
    else:
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Accuracy (%)', fontsize=12)
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 105)

    ax.set_title(title, fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  ✓ Saved: {output_path}")


def plot_combined_metrics(
    runs: Dict[str, Dict],
    output_path: Path
):
    """
    Plot combined loss and accuracy in a single figure (2x1 subplot).

    Args:
        runs: Dictionary mapping run names to metrics
        output_path: Path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

    colors = plt.cm.tab10.colors

    # Plot Loss
    for idx, (run_name, metrics) in enumerate(runs.items()):
        color = colors[idx % len(colors)]

        if 'train_loss' in metrics:
            epochs = range(1, len(metrics['train_loss']) + 1)
            ax1.plot(epochs, metrics['train_loss'], '-', color=color,
                    linewidth=2, marker='o', markersize=3,
                    label=f'{run_name} (Train)')

        if 'val_loss' in metrics:
            epochs = range(1, len(metrics['val_loss']) + 1)
            ax1.plot(epochs, metrics['val_loss'], '--', color=color,
                    linewidth=2, marker='s', markersize=3,
                    label=f'{run_name} (Val)')

    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Loss', fontsize=11)
    ax1.set_title('Training & Validation Loss', fontsize=12, fontweight='bold')
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Plot Accuracy
    for idx, (run_name, metrics) in enumerate(runs.items()):
        color = colors[idx % len(colors)]

        if 'train_acc' in metrics:
            epochs = range(1, len(metrics['train_acc']) + 1)
            acc = metrics['train_acc']
            if max(acc) <= 1.0:
                acc = [v * 100 for v in acc]
            ax2.plot(epochs, acc, '-', color=color,
                    linewidth=2, marker='o', markersize=3,
                    label=f'{run_name} (Train)')

        if 'val_acc' in metrics:
            epochs = range(1, len(metrics['val_acc']) + 1)
            acc = metrics['val_acc']
            if max(acc) <= 1.0:
                acc = [v * 100 for v in acc]
            ax2.plot(epochs, acc, '--', color=color,
                    linewidth=2, marker='s', markersize=3,
                    label=f'{run_name} (Val)')

    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Accuracy (%)', fontsize=11)
    ax2.set_title('Training & Validation Accuracy', fontsize=12, fontweight='bold')
    ax2.legend(loc='best', fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 105)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  ✓ Saved: {output_path}")


def save_metrics_summary(runs: Dict[str, Dict], output_path: Path):
    """
    Save a summary of all training metrics to JSON.

    Args:
        runs: Dictionary mapping run names to metrics
        output_path: Path to save the summary
    """
    summary = {}

    for run_name, metrics in runs.items():
        run_summary = {
            'epochs': 0,
            'final_train_loss': None,
            'final_val_loss': None,
            'final_train_acc': None,
            'final_val_acc': None,
            'best_val_acc': None,
            'best_val_loss': None,
        }

        if 'train_loss' in metrics and metrics['train_loss']:
            run_summary['epochs'] = len(metrics['train_loss'])
            run_summary['final_train_loss'] = metrics['train_loss'][-1]

        if 'val_loss' in metrics and metrics['val_loss']:
            run_summary['final_val_loss'] = metrics['val_loss'][-1]
            run_summary['best_val_loss'] = min(metrics['val_loss'])

        if 'train_acc' in metrics and metrics['train_acc']:
            acc = metrics['train_acc'][-1]
            run_summary['final_train_acc'] = acc * 100 if acc <= 1.0 else acc

        if 'val_acc' in metrics and metrics['val_acc']:
            acc = metrics['val_acc'][-1]
            best_acc = max(metrics['val_acc'])
            run_summary['final_val_acc'] = acc * 100 if acc <= 1.0 else acc
            run_summary['best_val_acc'] = best_acc * 100 if best_acc <= 1.0 else best_acc

        summary[run_name] = run_summary

    with open(output_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"  ✓ Saved: {output_path}")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Plot training metrics from JSON/CSV/TensorBoard logs',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/plot_training_metrics.py
  python scripts/plot_training_metrics.py --outdir my_demo
  python scripts/plot_training_metrics.py --metrics-dir results/
        """
    )
    parser.add_argument(
        '--outdir',
        type=str,
        default=None,
        help='Output directory (default: demo_artifacts/<timestamp>)'
    )
    parser.add_argument(
        '--metrics-dir',
        type=str,
        default='.',
        help='Directory to search for metrics (default: current directory)'
    )

    args = parser.parse_args()

    # Determine output directory
    if args.outdir:
        base_dir = Path(args.outdir)
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        base_dir = Path('demo_artifacts') / timestamp

    # Create train subdirectory
    train_dir = base_dir / 'train'
    train_dir.mkdir(parents=True, exist_ok=True)

    # Project directory
    project_dir = Path(args.metrics_dir).resolve()

    print("="*70)
    print("Training Metrics Plotter")
    print("="*70)
    print(f"\nSearching in: {project_dir}")
    print(f"Output directory: {train_dir}")

    # Find metrics files
    print("\n[1/4] Searching for metrics files...")
    metrics_files = find_metrics_files(project_dir)
    print(f"  Found {len(metrics_files)} JSON/CSV files")

    # Find TensorBoard logs
    tb_runs = find_tensorboard_logs(project_dir)
    print(f"  Found {len(tb_runs)} TensorBoard runs")
    if HAVE_TENSORBOARD:
        print("  TensorBoard support: ✓")
    else:
        print("  TensorBoard support: ✗ (install tensorboard for TB logs)")

    # Load all metrics
    print("\n[2/4] Loading metrics...")
    all_runs = {}

    # Load JSON metrics
    for filepath in metrics_files:
        metrics = load_json_metrics(filepath)
        if metrics:
            normalized = normalize_metrics(metrics)
            run_name = infer_run_name(filepath)

            # Avoid duplicates by appending number
            base_name = run_name
            counter = 1
            while run_name in all_runs:
                run_name = f"{base_name} ({counter})"
                counter += 1

            all_runs[run_name] = normalized
            epochs = len(normalized.get('train_loss', normalized.get('train_acc', [])))
            print(f"  ✓ Loaded: {run_name} ({epochs} epochs)")

    # Load TensorBoard metrics
    for run_name, log_dir in tb_runs.items():
        metrics = load_tensorboard_metrics(log_dir)
        if metrics:
            normalized = normalize_metrics(metrics)
            tb_name = f"TB: {run_name}"
            all_runs[tb_name] = normalized
            epochs = len(normalized.get('train_loss', normalized.get('train_acc', [])))
            print(f"  ✓ Loaded: {tb_name} ({epochs} epochs)")

    if not all_runs:
        print("\n⚠ No training metrics found!")
        print("  Make sure there are training history files in the project directory.")
        print("  Supported formats: JSON, CSV, TensorBoard event files")

        # Generate empty plots with message
        all_runs = {'No Data': {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}}

    # Generate plots
    print(f"\n[3/4] Generating plots...")
    plot_loss_curves(
        all_runs,
        train_dir / 'loss_curve.png',
        title='Training vs Validation Loss'
    )

    plot_accuracy_curves(
        all_runs,
        train_dir / 'accuracy_curve.png',
        title='Training vs Validation Accuracy'
    )

    plot_combined_metrics(
        all_runs,
        train_dir / 'combined_metrics.png'
    )

    # Save summary
    print(f"\n[4/4] Saving metrics summary...")
    save_metrics_summary(all_runs, train_dir / 'metrics_summary.json')

    # Final summary
    print("\n" + "="*70)
    print("✅ Training metrics plots generated!")
    print("="*70)
    print(f"\nOutput directory: {train_dir.absolute()}")
    print(f"\nGenerated files:")
    for f in sorted(train_dir.glob('*')):
        size = f.stat().st_size / 1024
        print(f"  ✓ {f.name} ({size:.1f} KB)")

    print(f"\nRuns plotted ({len(all_runs)}):")
    for run_name in all_runs:
        metrics = all_runs[run_name]
        epochs = len(metrics.get('train_loss', metrics.get('train_acc', [])))
        print(f"  • {run_name}: {epochs} epochs")

    print("="*70)
    return 0


if __name__ == '__main__':
    sys.exit(main())

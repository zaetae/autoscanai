#!/usr/bin/env python3
"""
Dataset-Level Reconstruction Quality Evaluation

Phase 3: Scientific validation framework for comparing Phase 1 vs Phase 2
reconstruction quality across a dataset of MRI cases.

Outputs:
- metrics_phase1.csv: Baseline metrics (no Phase 2 features)
- metrics_phase2.csv: Full Phase 2 metrics
- metrics_delta.csv: Difference (Phase2 - Phase1)
- statistics.json: Mean, std, median, Cohen's d
- figures/: Boxplots comparing Phase 1 vs Phase 2

Usage:
    python src/evaluate_reconstruction_quality.py \
        --dataset datasets/brain_mri/ \
        --output runs/evaluation/ \
        --num-slices 64

Author: AutoScanAI Team
"""

import sys
import json
import argparse
import tempfile
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

try:
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
except ImportError as e:
    print(f"[ERROR] Missing dependency: {e}")
    print("[INFO] Install with: pip install pandas matplotlib")
    sys.exit(1)


# Metrics to evaluate
METRICS = [
    'volume_mm3',
    'surface_area_mm2',
    'compactness',
    'roughness',
    'z_asymmetry'
]


def _safe_metrics_dict(fill_value=np.nan) -> Dict[str, float]:
    """Return a dict with all METRICS keys set to fill_value."""
    return {m: fill_value for m in METRICS}


def _get_git_commit_hash() -> str:
    """Get current git commit hash, or 'unknown' if not available."""
    try:
        result = subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return 'unknown'


def write_run_manifest(output_dir: Path, args_dict: Dict) -> Path:
    """
    Write run manifest recording CLI invocation and configuration.

    Args:
        output_dir: Output directory
        args_dict: Dictionary of CLI arguments

    Returns:
        Path to manifest file
    """
    manifest = {
        'timestamp': datetime.now().isoformat(),
        'git_commit': _get_git_commit_hash(),
        'cli_args': args_dict,
        'phase2_config': {
            'perpixel_depth': True,
            'regularize_tumor': True,
            'regularization_strength': 'medium',
            'enforce_containment': True
        }
    }

    manifest_path = output_dir / 'run_manifest.json'
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2, default=str)

    return manifest_path


def write_summary_bundle(
    output_dir: Path,
    statistics: Dict,
    effects: Dict,
    counts_by_status: Dict[str, int],
    config: Dict,
    write_markdown: bool = False
) -> Dict[str, Path]:
    """
    Write comprehensive summary bundle (JSON and optionally Markdown).

    Args:
        output_dir: Output directory
        statistics: Phase1/Phase2 statistics
        effects: Effect sizes per metric
        counts_by_status: Counts of ok/no_tumor/error
        config: Evaluation configuration
        write_markdown: Also write summary.md

    Returns:
        Dictionary of output paths
    """
    paths = {}

    # Build summary bundle
    bundle = {
        'meta': {
            'timestamp': datetime.now().isoformat(),
            'git_commit': _get_git_commit_hash(),
            'dataset_path': str(config.get('dataset_dir', '')),
            'num_slices': config.get('num_slices', 64),
            'max_cases': config.get('max_cases'),
            'cases_evaluated': counts_by_status.get('total', 0)
        },
        'counts_by_status': counts_by_status,
        'statistics': {
            'phase1': statistics.get('phase1', {}),
            'phase2': statistics.get('phase2', {})
        },
        'effect_sizes': {}
    }

    # Add effect sizes with improved flag
    for metric, eff in effects.items():
        bundle['effect_sizes'][metric] = {
            'cohens_d': eff.get('cohens_d'),
            'interpretation': eff.get('interpretation'),
            'improved': eff.get('improved'),
            'mean_phase1': eff.get('mean_phase1'),
            'mean_phase2': eff.get('mean_phase2'),
            'delta': eff.get('delta')
        }

    # Write JSON
    bundle_path = output_dir / 'summary_bundle.json'
    with open(bundle_path, 'w') as f:
        json.dump(bundle, f, indent=2)
    paths['summary_bundle'] = bundle_path

    # Write Markdown if requested
    if write_markdown:
        md_path = output_dir / 'summary.md'
        with open(md_path, 'w') as f:
            f.write("# Evaluation Summary\n\n")
            f.write(f"**Timestamp:** {bundle['meta']['timestamp']}\n\n")
            f.write(f"**Git Commit:** `{bundle['meta']['git_commit']}`\n\n")
            f.write(f"**Dataset:** `{bundle['meta']['dataset_path']}`\n\n")
            f.write(f"**Num Slices:** {bundle['meta']['num_slices']}\n\n")

            f.write("## Case Counts\n\n")
            f.write("| Status | Count |\n")
            f.write("|--------|-------|\n")
            for status, count in counts_by_status.items():
                f.write(f"| {status} | {count} |\n")
            f.write("\n")

            f.write("## Effect Sizes (Cohen's d)\n\n")
            f.write("| Metric | Cohen's d | Interpretation | Improved? |\n")
            f.write("|--------|-----------|----------------|----------|\n")
            for metric, eff in bundle['effect_sizes'].items():
                d_val = eff['cohens_d']
                d_str = f"{d_val:.3f}" if d_val is not None else "N/A"
                interp = eff['interpretation'] or "N/A"
                improved = eff['improved']
                imp_str = "Yes" if improved is True else ("No" if improved is False else "-")
                f.write(f"| {metric} | {d_str} | {interp} | {imp_str} |\n")
            f.write("\n")

            f.write("## Output Files\n\n")
            f.write("- `metrics_phase1.csv` - Phase 1 (baseline) metrics per case\n")
            f.write("- `metrics_phase2.csv` - Phase 2 (full) metrics per case\n")
            f.write("- `metrics_delta.csv` - Difference (Phase2 - Phase1)\n")
            f.write("- `statistics.json` - Summary statistics\n")
            f.write("- `summary_bundle.json` - Complete evaluation bundle\n")
            f.write("- `run_manifest.json` - CLI invocation record\n")
            f.write("- `figures/` - Boxplot comparisons\n")

        paths['summary_md'] = md_path

    return paths


def write_output_readme(output_dir: Path) -> Path:
    """
    Write README explaining output artifacts.

    Args:
        output_dir: Output directory

    Returns:
        Path to README file
    """
    readme_path = output_dir / 'README.txt'
    with open(readme_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("PHASE 3 EVALUATION OUTPUT\n")
        f.write("=" * 60 + "\n\n")

        f.write("This directory contains the results of a Phase 1 vs Phase 2\n")
        f.write("reconstruction quality evaluation.\n\n")

        f.write("FILES:\n")
        f.write("-" * 40 + "\n")
        f.write("metrics_phase1.csv    Per-case metrics for Phase 1 (baseline)\n")
        f.write("metrics_phase2.csv    Per-case metrics for Phase 2 (full)\n")
        f.write("metrics_delta.csv     Difference (Phase2 - Phase1) per case\n")
        f.write("statistics.json       Summary stats (mean/std/median)\n")
        f.write("summary_bundle.json   Complete evaluation bundle for papers\n")
        f.write("run_manifest.json     CLI invocation and config record\n")
        f.write("summary.md            Human-readable summary (if --write-markdown)\n")
        f.write("figures/              Boxplot comparisons per metric\n\n")

        f.write("METRICS:\n")
        f.write("-" * 40 + "\n")
        for m in METRICS:
            f.write(f"  {m}\n")
        f.write("\n")

        f.write("STATUS VALUES:\n")
        f.write("-" * 40 + "\n")
        f.write("  ok        Tumor detected, metrics computed\n")
        f.write("  no_tumor  No tumor detected in image\n")
        f.write("  error     Processing error occurred\n\n")

        f.write("EFFECT SIZE INTERPRETATION (Cohen's d):\n")
        f.write("-" * 40 + "\n")
        f.write("  |d| < 0.2   negligible\n")
        f.write("  0.2-0.5     small\n")
        f.write("  0.5-0.8     medium\n")
        f.write("  |d| >= 0.8  large\n")

    return readme_path


class DatasetEvaluator:
    """
    Evaluates reconstruction quality across a dataset of MRI cases.

    Compares Phase 1 (baseline) vs Phase 2 (full) configurations.
    """

    def __init__(
        self,
        dataset_dir: Path,
        output_dir: Path,
        num_slices: int = 64,
        max_cases: Optional[int] = None,
        verbose: bool = True,
        write_markdown: bool = False
    ):
        """
        Initialize evaluator.

        Args:
            dataset_dir: Directory containing MRI images
            output_dir: Directory for evaluation outputs
            num_slices: Number of slices for reconstruction
            max_cases: Maximum cases to evaluate (None = all)
            verbose: Print progress messages
            write_markdown: Also output summary.md
        """
        self.dataset_dir = Path(dataset_dir)
        self.output_dir = Path(output_dir)
        self.num_slices = num_slices
        self.max_cases = max_cases
        self.verbose = verbose
        self.write_markdown = write_markdown

        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir = self.output_dir / "figures"
        self.figures_dir.mkdir(exist_ok=True)

        # Import pipeline components
        from brain_3d_reconstructor import Brain3DReconstructor
        from geometry_metrics import compute_all_metrics

        self.reconstructor = Brain3DReconstructor(device='cpu')
        self.compute_metrics = compute_all_metrics

    def discover_cases(self) -> List[Path]:
        """
        Find all MRI images in the dataset directory.

        Returns:
            List of image paths
        """
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
        cases = []

        for ext in extensions:
            cases.extend(self.dataset_dir.glob(ext))
            cases.extend(self.dataset_dir.glob(f"**/{ext}"))

        # Remove duplicates and sort
        cases = sorted(set(cases))

        if self.max_cases is not None:
            cases = cases[:self.max_cases]

        return cases

    def run_single_case(
        self,
        image_path: Path,
        phase: str,
        temp_dir: Path
    ) -> Dict[str, float]:
        """
        Run pipeline for a single case with specified configuration.

        Args:
            image_path: Path to MRI image
            phase: 'phase1' (baseline) or 'phase2' (full)
            temp_dir: Temporary directory for outputs

        Returns:
            Dictionary with status and metrics (NaN if no tumor or error)
        """
        case_id = image_path.stem

        # Configuration based on phase
        if phase == 'phase1':
            config = {
                'perpixel_depth': False,
                'regularize_tumor': False,
                'regularization_strength': 'medium',
                'enforce_containment': False
            }
        else:  # phase2
            config = {
                'perpixel_depth': True,
                'regularize_tumor': True,
                'regularization_strength': 'medium',
                'enforce_containment': True
            }

        try:
            # Run reconstruction
            recon_results = self.reconstructor.reconstruct_from_mri(
                image_path=image_path,
                output_dir=temp_dir,
                num_slices=self.num_slices,
                save_intermediate=False,
                volume_backend='heuristic',
                perpixel_depth=config['perpixel_depth'],
                regularize_tumor=config['regularize_tumor'],
                regularization_strength=config['regularization_strength'],
                enforce_containment=config['enforce_containment']
            )

            # Compute metrics if tumor exists
            tumor_mask = recon_results.get('tumor_mask_3d')
            if tumor_mask is not None and tumor_mask.any():
                metrics = self.compute_metrics(tumor_mask, spacing=(1.0, 1.0, 1.0))
                metrics['case_id'] = case_id
                metrics['status'] = 'ok'
                return metrics
            else:
                # No tumor detected - return NaN metrics
                metrics = _safe_metrics_dict(np.nan)
                metrics['case_id'] = case_id
                metrics['status'] = 'no_tumor'
                return metrics

        except Exception as e:
            if self.verbose:
                print(f"    [WARNING] Failed: {e}")
            # Error during processing - return NaN metrics
            metrics = _safe_metrics_dict(np.nan)
            metrics['case_id'] = case_id
            metrics['status'] = 'error'
            metrics['error'] = str(e)
            return metrics

    def run_all_cases(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Run evaluation on all cases in the dataset.

        Returns:
            (df_phase1, df_phase2) DataFrames with metrics (always one row per case)
        """
        cases = self.discover_cases()

        if len(cases) == 0:
            raise ValueError(f"No MRI images found in {self.dataset_dir}")

        if self.verbose:
            print(f"\n{'='*70}")
            print("DATASET EVALUATION")
            print(f"{'='*70}")
            print(f"Dataset: {self.dataset_dir}")
            print(f"Cases found: {len(cases)}")
            print(f"Num slices: {self.num_slices}")
            print(f"{'='*70}\n")

        phase1_results = []
        phase2_results = []

        for i, case_path in enumerate(cases):
            case_id = case_path.stem

            if self.verbose:
                print(f"[{i+1}/{len(cases)}] Processing: {case_id}")

            # Create temporary directory for this case
            with tempfile.TemporaryDirectory() as temp_base:
                temp_dir = Path(temp_base)

                # Run Phase 1
                if self.verbose:
                    print(f"  Phase 1 (baseline)...", end=" ", flush=True)
                metrics_p1 = self.run_single_case(case_path, 'phase1', temp_dir / 'p1')
                phase1_results.append(metrics_p1)
                if self.verbose:
                    status = metrics_p1.get('status', 'unknown')
                    if status == 'ok':
                        print("OK")
                    elif status == 'no_tumor':
                        print("no_tumor")
                    else:
                        print(f"error")

                # Run Phase 2
                if self.verbose:
                    print(f"  Phase 2 (full)...", end=" ", flush=True)
                metrics_p2 = self.run_single_case(case_path, 'phase2', temp_dir / 'p2')
                phase2_results.append(metrics_p2)
                if self.verbose:
                    status = metrics_p2.get('status', 'unknown')
                    if status == 'ok':
                        print("OK")
                    elif status == 'no_tumor':
                        print("no_tumor")
                    else:
                        print(f"error")

        # Convert to DataFrames with consistent column order
        columns = ['case_id', 'status'] + METRICS
        df_phase1 = pd.DataFrame(phase1_results)
        df_phase2 = pd.DataFrame(phase2_results)

        # Ensure columns exist and are in correct order
        for col in columns:
            if col not in df_phase1.columns:
                df_phase1[col] = np.nan
            if col not in df_phase2.columns:
                df_phase2[col] = np.nan

        # Reorder columns (keep any extra columns at end)
        extra_cols_p1 = [c for c in df_phase1.columns if c not in columns]
        extra_cols_p2 = [c for c in df_phase2.columns if c not in columns]
        df_phase1 = df_phase1[columns + extra_cols_p1]
        df_phase2 = df_phase2[columns + extra_cols_p2]

        return df_phase1, df_phase2

    def compute_statistics(self, df: pd.DataFrame, name: str) -> Dict:
        """
        Compute summary statistics for a metrics DataFrame.

        Args:
            df: DataFrame with metrics
            name: Name for this configuration

        Returns:
            Dictionary with statistics per metric
        """
        n_valid = (df['status'] == 'ok').sum() if 'status' in df.columns else len(df)
        stats = {'config': name, 'n_cases': len(df), 'n_valid': int(n_valid)}

        for metric in METRICS:
            if metric in df.columns:
                values = df[metric].dropna()
                if len(values) > 0:
                    stats[f'{metric}_mean'] = float(values.mean())
                    stats[f'{metric}_std'] = float(values.std()) if len(values) > 1 else 0.0
                    stats[f'{metric}_median'] = float(values.median())
                else:
                    stats[f'{metric}_mean'] = float('nan')
                    stats[f'{metric}_std'] = float('nan')
                    stats[f'{metric}_median'] = float('nan')

        return stats

    def compute_effect_sizes(
        self,
        df_phase1: pd.DataFrame,
        df_phase2: pd.DataFrame
    ) -> Dict[str, Dict]:
        """
        Compute Cohen's d effect size for Phase 2 vs Phase 1.

        Cohen's d = (mean2 - mean1) / pooled_std

        Interpretation:
        - |d| < 0.2: negligible
        - 0.2 <= |d| < 0.5: small
        - 0.5 <= |d| < 0.8: medium
        - |d| >= 0.8: large

        Args:
            df_phase1: Phase 1 metrics
            df_phase2: Phase 2 metrics

        Returns:
            Dictionary with effect sizes per metric
        """
        effects = {}

        # Align DataFrames by case_id
        merged = pd.merge(
            df_phase1, df_phase2,
            on='case_id',
            suffixes=('_p1', '_p2'),
            how='inner'
        )

        for metric in METRICS:
            col_p1 = f'{metric}_p1'
            col_p2 = f'{metric}_p2'

            if col_p1 in merged.columns and col_p2 in merged.columns:
                v1 = merged[col_p1].dropna()
                v2 = merged[col_p2].dropna()

                if len(v1) > 1 and len(v2) > 1:
                    mean1, mean2 = v1.mean(), v2.mean()
                    std1, std2 = v1.std(), v2.std()

                    # Pooled standard deviation
                    n1, n2 = len(v1), len(v2)
                    pooled_std = np.sqrt(
                        ((n1 - 1) * std1**2 + (n2 - 1) * std2**2) / (n1 + n2 - 2)
                    )

                    if pooled_std > 0:
                        cohens_d = (mean2 - mean1) / pooled_std
                    else:
                        cohens_d = 0.0

                    # Interpretation
                    abs_d = abs(cohens_d)
                    if abs_d < 0.2:
                        interpretation = 'negligible'
                    elif abs_d < 0.5:
                        interpretation = 'small'
                    elif abs_d < 0.8:
                        interpretation = 'medium'
                    else:
                        interpretation = 'large'

                    # Direction
                    if metric in ['compactness']:
                        # Higher is better
                        improved = bool(cohens_d > 0)
                    elif metric in ['roughness']:
                        # Lower is better (smoother)
                        improved = bool(cohens_d < 0)
                    else:
                        improved = None  # Neutral

                    effects[metric] = {
                        'cohens_d': float(cohens_d),
                        'interpretation': interpretation,
                        'improved': improved,
                        'mean_phase1': float(mean1),
                        'mean_phase2': float(mean2),
                        'delta': float(mean2 - mean1)
                    }

        return effects

    def create_boxplots(
        self,
        df_phase1: pd.DataFrame,
        df_phase2: pd.DataFrame
    ) -> List[Path]:
        """
        Create boxplot comparisons for each metric.

        Args:
            df_phase1: Phase 1 metrics
            df_phase2: Phase 2 metrics

        Returns:
            List of figure paths (may be empty if no valid data)
        """
        figure_paths = []
        skipped_metrics = []

        for metric in METRICS:
            if metric not in df_phase1.columns or metric not in df_phase2.columns:
                skipped_metrics.append(metric)
                continue

            v1 = df_phase1[metric].dropna().values
            v2 = df_phase2[metric].dropna().values

            # Require at least 2 values in each group for meaningful boxplot
            if len(v1) < 2 or len(v2) < 2:
                skipped_metrics.append(metric)
                continue

            # Create figure
            fig, ax = plt.subplots(figsize=(6, 5))

            # Boxplot
            bp = ax.boxplot(
                [v1, v2],
                labels=['Phase 1\n(Baseline)', 'Phase 2\n(Full)'],
                patch_artist=True,
                widths=0.6
            )

            # Colors
            colors = ['#E8E8E8', '#4A90D9']
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)

            # Labels
            metric_labels = {
                'volume_mm3': 'Volume (mm³)',
                'surface_area_mm2': 'Surface Area (mm²)',
                'compactness': 'Compactness (0-1)',
                'roughness': 'Roughness (SA/V^(2/3))',
                'z_asymmetry': 'Z-Asymmetry'
            }

            ax.set_ylabel(metric_labels.get(metric, metric))
            ax.set_title(f'{metric_labels.get(metric, metric)}: Phase 1 vs Phase 2')
            ax.grid(axis='y', alpha=0.3)

            # Add mean markers
            means = [np.mean(v1), np.mean(v2)]
            ax.scatter([1, 2], means, color='red', marker='D', s=50, zorder=3, label='Mean')
            ax.legend(loc='upper right')

            # Save
            fig_path = self.figures_dir / f'boxplot_{metric}.png'
            plt.tight_layout()
            plt.savefig(fig_path, dpi=150)
            plt.close(fig)

            figure_paths.append(fig_path)

        if len(figure_paths) == 0 and self.verbose:
            print("[INFO] No valid metrics to plot (need >= 2 non-NaN values per phase)")

        return figure_paths

    def save_results(
        self,
        df_phase1: pd.DataFrame,
        df_phase2: pd.DataFrame,
        statistics: Dict,
        effects: Dict
    ) -> Dict[str, Path]:
        """
        Save all evaluation results.

        Args:
            df_phase1: Phase 1 metrics
            df_phase2: Phase 2 metrics
            statistics: Summary statistics
            effects: Effect sizes

        Returns:
            Dictionary of output paths
        """
        paths = {}

        # Save Phase 1 CSV
        path_p1 = self.output_dir / 'metrics_phase1.csv'
        df_phase1.to_csv(path_p1, index=False)
        paths['phase1_csv'] = path_p1

        # Save Phase 2 CSV
        path_p2 = self.output_dir / 'metrics_phase2.csv'
        df_phase2.to_csv(path_p2, index=False)
        paths['phase2_csv'] = path_p2

        # Compute and save delta CSV (outer join to include all cases)
        if 'case_id' in df_phase1.columns and 'case_id' in df_phase2.columns:
            merged = pd.merge(
                df_phase1[['case_id'] + METRICS],
                df_phase2[['case_id'] + METRICS],
                on='case_id',
                suffixes=('_p1', '_p2'),
                how='outer'
            )

            delta_data = {'case_id': merged['case_id']}
            for metric in METRICS:
                col_p1 = f'{metric}_p1'
                col_p2 = f'{metric}_p2'
                if col_p1 in merged.columns and col_p2 in merged.columns:
                    # Delta is NaN if either value is NaN (handled by pandas)
                    delta_data[f'{metric}_delta'] = merged[col_p2] - merged[col_p1]

            df_delta = pd.DataFrame(delta_data)
            path_delta = self.output_dir / 'metrics_delta.csv'
            df_delta.to_csv(path_delta, index=False)
            paths['delta_csv'] = path_delta
        else:
            # Create empty delta CSV with proper columns
            delta_cols = ['case_id'] + [f'{m}_delta' for m in METRICS]
            df_delta = pd.DataFrame(columns=delta_cols)
            path_delta = self.output_dir / 'metrics_delta.csv'
            df_delta.to_csv(path_delta, index=False)
            paths['delta_csv'] = path_delta

        # Save statistics JSON
        stats_path = self.output_dir / 'statistics.json'
        with open(stats_path, 'w') as f:
            json.dump({
                'phase1': statistics['phase1'],
                'phase2': statistics['phase2'],
                'effect_sizes': effects
            }, f, indent=2)
        paths['statistics_json'] = stats_path

        return paths

    def run_evaluation(self) -> Dict:
        """
        Run complete evaluation pipeline.

        Returns:
            Dictionary with all results and paths
        """
        # Run all cases
        df_phase1, df_phase2 = self.run_all_cases()

        # Count cases by status
        counts_by_status = {'total': len(df_phase1)}
        if 'status' in df_phase1.columns:
            for status in ['ok', 'no_tumor', 'error']:
                counts_by_status[status] = int((df_phase1['status'] == status).sum())

        n_valid_p1 = counts_by_status.get('ok', 0)
        n_valid_p2 = (df_phase2['status'] == 'ok').sum() if 'status' in df_phase2.columns else 0

        if self.verbose:
            print(f"\n[INFO] Valid cases: Phase1={n_valid_p1}, Phase2={n_valid_p2}")

        # Compute statistics (handles NaN values gracefully)
        stats_p1 = self.compute_statistics(df_phase1, 'phase1')
        stats_p2 = self.compute_statistics(df_phase2, 'phase2')
        statistics = {'phase1': stats_p1, 'phase2': stats_p2}

        # Compute effect sizes (requires at least 2 valid cases per phase)
        effects = self.compute_effect_sizes(df_phase1, df_phase2)

        # Create visualizations (skips metrics without enough data)
        figure_paths = self.create_boxplots(df_phase1, df_phase2)

        # Save results (always creates CSVs)
        output_paths = self.save_results(df_phase1, df_phase2, statistics, effects)

        # Write run manifest
        config = {
            'dataset_dir': str(self.dataset_dir),
            'output_dir': str(self.output_dir),
            'num_slices': self.num_slices,
            'max_cases': self.max_cases
        }
        manifest_path = write_run_manifest(self.output_dir, config)
        output_paths['run_manifest'] = manifest_path

        # Write summary bundle
        bundle_paths = write_summary_bundle(
            self.output_dir,
            statistics,
            effects,
            counts_by_status,
            config,
            write_markdown=self.write_markdown
        )
        output_paths.update(bundle_paths)

        # Write README
        readme_path = write_output_readme(self.output_dir)
        output_paths['readme'] = readme_path

        # Print summary
        if self.verbose:
            self._print_summary(statistics, effects, output_paths)

        return {
            'df_phase1': df_phase1,
            'df_phase2': df_phase2,
            'statistics': statistics,
            'effect_sizes': effects,
            'figure_paths': figure_paths,
            'output_paths': output_paths,
            'counts_by_status': counts_by_status
        }

    def _print_summary(
        self,
        statistics: Dict,
        effects: Dict,
        output_paths: Dict[str, Path]
    ):
        """Print evaluation summary to stdout."""
        print(f"\n{'='*70}")
        print("EVALUATION SUMMARY")
        print(f"{'='*70}")

        print(f"\nCases evaluated: {statistics['phase1']['n_cases']}")

        print(f"\n{'Metric':<20} {'Phase 1 Mean':>15} {'Phase 2 Mean':>15} {'Cohens d':>12} {'Effect':>12}")
        print("-" * 74)

        for metric in METRICS:
            if metric in effects:
                eff = effects[metric]
                p1_mean = eff['mean_phase1']
                p2_mean = eff['mean_phase2']
                d = eff['cohens_d']
                interp = eff['interpretation']

                print(f"{metric:<20} {p1_mean:>15.4f} {p2_mean:>15.4f} {d:>12.3f} {interp:>12}")

        print(f"\n{'='*70}")
        print("OUTPUT FILES")
        print(f"{'='*70}")
        for name, path in output_paths.items():
            print(f"  {name}: {path}")
        print(f"{'='*70}\n")


def main():
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        description="Evaluate reconstruction quality across a dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full evaluation
  python src/evaluate_reconstruction_quality.py \\
    --dataset datasets/brain_mri/ \\
    --output runs/evaluation/ \\
    --num-slices 64

  # Quick test with limited cases
  python src/evaluate_reconstruction_quality.py \\
    --dataset datasets/brain_mri/ \\
    --output runs/evaluation/ \\
    --num-slices 32 \\
    --cases 5
        """
    )

    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Directory containing MRI images"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory for evaluation results"
    )
    parser.add_argument(
        "--num-slices",
        type=int,
        default=64,
        help="Number of slices for reconstruction (default: 64)"
    )
    parser.add_argument(
        "--cases",
        type=int,
        default=None,
        help="Maximum number of cases to evaluate (default: all)"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output"
    )
    parser.add_argument(
        "--write-markdown",
        action="store_true",
        help="Also output summary.md in addition to JSON"
    )

    args = parser.parse_args()

    # Validate dataset directory
    dataset_dir = Path(args.dataset)
    if not dataset_dir.exists():
        print(f"[ERROR] Dataset directory not found: {dataset_dir}")
        sys.exit(1)

    # Run evaluation
    try:
        evaluator = DatasetEvaluator(
            dataset_dir=dataset_dir,
            output_dir=Path(args.output),
            num_slices=args.num_slices,
            max_cases=args.cases,
            verbose=not args.quiet,
            write_markdown=args.write_markdown
        )

        results = evaluator.run_evaluation()
        print("\nEvaluation complete!")

    except Exception as e:
        print(f"\n[ERROR] Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

"""
BraTS Benchmark Evaluation - Evaluate segmentation against official BraTS metrics

This module provides evaluation tools following the official BraTS challenge
metrics for brain tumor segmentation:

Metrics:
- Dice Similarity Coefficient (DSC)
- Hausdorff Distance (95th percentile)
- Sensitivity (Recall)
- Specificity

Tumor Regions:
- WT (Whole Tumor): Labels 1, 2, 4
- TC (Tumor Core): Labels 1, 4
- ET (Enhancing Tumor): Label 4

Reference:
- BraTS Challenge: https://www.synapse.org/#!Synapse:syn51156910
- Evaluation code: https://github.com/BraTS/BraTS-2023

Usage:
    evaluator = BraTSEvaluator()
    results = evaluator.evaluate_case('pred.nii.gz', 'gt.nii.gz')
    print(f"Dice WT: {results['Dice_WT']:.4f}")
"""

import os
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import json
from datetime import datetime

try:
    import nibabel as nib
    NIBABEL_AVAILABLE = True
except ImportError:
    NIBABEL_AVAILABLE = False

try:
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial.distance import directed_hausdorff
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False


class BraTSEvaluator:
    """
    Evaluator for BraTS-style brain tumor segmentation.

    Computes official challenge metrics for three tumor regions:
    - WT (Whole Tumor): All tumor tissue (labels 1, 2, 4)
    - TC (Tumor Core): Core tumor without edema (labels 1, 4)
    - ET (Enhancing Tumor): Contrast-enhancing tumor only (label 4)
    """

    # BraTS label definitions
    LABELS = {
        0: 'Background',
        1: 'NCR/NET',  # Necrotic and Non-Enhancing Tumor core
        2: 'ED',       # Peritumoral Edema
        4: 'ET'        # GD-enhancing Tumor (note: label 3 is not used)
    }

    # Tumor region definitions
    REGIONS = {
        'WT': [1, 2, 4],  # Whole Tumor
        'TC': [1, 4],      # Tumor Core
        'ET': [4]          # Enhancing Tumor
    }

    # SOTA benchmark results for comparison
    SOTA_BENCHMARKS = {
        'nnU-Net_BraTS2020': {
            'Dice_WT': 0.8895, 'Dice_TC': 0.8506, 'Dice_ET': 0.8203,
            'HD95_WT': 8.498, 'HD95_TC': 17.337, 'HD95_ET': 17.805
        },
        'Swin_UNETR_BraTS2021': {
            'Dice_WT': 0.915, 'Dice_TC': 0.865, 'Dice_ET': 0.835,
            'HD95_WT': 5.5, 'HD95_TC': 9.8, 'HD95_ET': 12.5
        },
        'nnU-Net_BraTS2023': {
            'Dice_WT': 0.91, 'Dice_TC': 0.87, 'Dice_ET': 0.84,
            'HD95_WT': 6.0, 'HD95_TC': 10.0, 'HD95_ET': 15.0
        }
    }

    def __init__(self, verbose: bool = True):
        """
        Initialize the BraTS evaluator.

        Args:
            verbose: Print progress messages
        """
        self.verbose = verbose

        if not NIBABEL_AVAILABLE:
            raise ImportError("nibabel required. Install with: pip install nibabel")
        if not SCIPY_AVAILABLE:
            raise ImportError("scipy required. Install with: pip install scipy")

    def dice_score(
        self,
        pred: np.ndarray,
        gt: np.ndarray,
        labels: List[int]
    ) -> float:
        """
        Calculate Dice Similarity Coefficient for specific tumor region.

        Args:
            pred: Predicted segmentation mask
            gt: Ground truth segmentation mask
            labels: List of labels that define the region

        Returns:
            Dice score [0, 1]
        """
        pred_region = np.isin(pred, labels)
        gt_region = np.isin(gt, labels)

        intersection = np.sum(pred_region & gt_region)
        pred_sum = np.sum(pred_region)
        gt_sum = np.sum(gt_region)

        if pred_sum + gt_sum == 0:
            return 1.0  # Both empty = perfect match

        dice = (2.0 * intersection) / (pred_sum + gt_sum)
        return float(dice)

    def hausdorff_95(
        self,
        pred: np.ndarray,
        gt: np.ndarray,
        labels: List[int],
        voxel_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    ) -> float:
        """
        Calculate 95th percentile Hausdorff Distance for specific tumor region.

        Args:
            pred: Predicted segmentation mask
            gt: Ground truth segmentation mask
            labels: List of labels that define the region
            voxel_spacing: Voxel spacing in mm (x, y, z)

        Returns:
            Hausdorff distance (95th percentile) in mm
        """
        pred_region = np.isin(pred, labels)
        gt_region = np.isin(gt, labels)

        if not pred_region.any() and not gt_region.any():
            return 0.0  # Both empty
        if not pred_region.any() or not gt_region.any():
            return np.inf  # One empty, other not

        # Get surface points using distance transform
        pred_surface = self._get_surface_points(pred_region)
        gt_surface = self._get_surface_points(gt_region)

        if len(pred_surface) == 0 or len(gt_surface) == 0:
            return np.inf

        # Scale by voxel spacing
        pred_surface = pred_surface * np.array(voxel_spacing)
        gt_surface = gt_surface * np.array(voxel_spacing)

        # Compute distances
        distances_pred_to_gt = self._surface_distances(pred_surface, gt_surface)
        distances_gt_to_pred = self._surface_distances(gt_surface, pred_surface)

        all_distances = np.concatenate([distances_pred_to_gt, distances_gt_to_pred])

        return float(np.percentile(all_distances, 95))

    def sensitivity(
        self,
        pred: np.ndarray,
        gt: np.ndarray,
        labels: List[int]
    ) -> float:
        """
        Calculate Sensitivity (Recall/True Positive Rate).

        Args:
            pred: Predicted segmentation mask
            gt: Ground truth segmentation mask
            labels: List of labels that define the region

        Returns:
            Sensitivity [0, 1]
        """
        pred_region = np.isin(pred, labels)
        gt_region = np.isin(gt, labels)

        true_positive = np.sum(pred_region & gt_region)
        false_negative = np.sum(~pred_region & gt_region)

        if true_positive + false_negative == 0:
            return 1.0  # No ground truth = perfect

        return float(true_positive / (true_positive + false_negative))

    def specificity(
        self,
        pred: np.ndarray,
        gt: np.ndarray,
        labels: List[int]
    ) -> float:
        """
        Calculate Specificity (True Negative Rate).

        Args:
            pred: Predicted segmentation mask
            gt: Ground truth segmentation mask
            labels: List of labels that define the region

        Returns:
            Specificity [0, 1]
        """
        pred_region = np.isin(pred, labels)
        gt_region = np.isin(gt, labels)

        true_negative = np.sum(~pred_region & ~gt_region)
        false_positive = np.sum(pred_region & ~gt_region)

        if true_negative + false_positive == 0:
            return 1.0

        return float(true_negative / (true_negative + false_positive))

    def evaluate_case(
        self,
        pred_path: Union[str, Path, np.ndarray],
        gt_path: Union[str, Path, np.ndarray],
        voxel_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    ) -> Dict[str, float]:
        """
        Evaluate a single case against ground truth.

        Args:
            pred_path: Path to predicted segmentation or numpy array
            gt_path: Path to ground truth segmentation or numpy array
            voxel_spacing: Voxel spacing in mm

        Returns:
            Dictionary with all metrics for all regions
        """
        # Load predictions and ground truth
        if isinstance(pred_path, np.ndarray):
            pred = pred_path
        else:
            pred = nib.load(str(pred_path)).get_fdata().astype(np.int32)

        if isinstance(gt_path, np.ndarray):
            gt = gt_path
        else:
            gt = nib.load(str(gt_path)).get_fdata().astype(np.int32)

        # Ensure same shape
        if pred.shape != gt.shape:
            raise ValueError(f"Shape mismatch: pred={pred.shape}, gt={gt.shape}")

        results = {}

        # Compute metrics for each region
        for region_name, labels in self.REGIONS.items():
            # Dice
            results[f'Dice_{region_name}'] = self.dice_score(pred, gt, labels)

            # Hausdorff 95
            results[f'HD95_{region_name}'] = self.hausdorff_95(pred, gt, labels, voxel_spacing)

            # Sensitivity
            results[f'Sens_{region_name}'] = self.sensitivity(pred, gt, labels)

            # Specificity
            results[f'Spec_{region_name}'] = self.specificity(pred, gt, labels)

        return results

    def evaluate_dataset(
        self,
        pred_folder: Union[str, Path],
        gt_folder: Union[str, Path],
        output_csv: Optional[str] = None
    ) -> Dict:
        """
        Evaluate entire dataset and compute aggregate statistics.

        Args:
            pred_folder: Folder containing predicted segmentations
            gt_folder: Folder containing ground truth segmentations
            output_csv: Optional path to save results CSV

        Returns:
            Dictionary with per-case and aggregate results
        """
        pred_folder = Path(pred_folder)
        gt_folder = Path(gt_folder)

        # Find all prediction files
        pred_files = list(pred_folder.glob('*.nii.gz')) + list(pred_folder.glob('*.nii'))

        all_results = []
        case_names = []

        for pred_path in sorted(pred_files):
            case_name = pred_path.stem.replace('.nii', '').replace('_seg', '')

            # Find corresponding ground truth
            gt_path = None
            for suffix in ['_seg.nii.gz', '_seg.nii', '.nii.gz', '.nii']:
                candidate = gt_folder / f"{case_name}{suffix}"
                if candidate.exists():
                    gt_path = candidate
                    break

            if gt_path is None:
                if self.verbose:
                    print(f"[Eval] Warning: No GT found for {case_name}")
                continue

            if self.verbose:
                print(f"[Eval] Evaluating {case_name}...")

            try:
                case_results = self.evaluate_case(pred_path, gt_path)
                all_results.append(case_results)
                case_names.append(case_name)
            except Exception as e:
                if self.verbose:
                    print(f"[Eval] Error evaluating {case_name}: {e}")

        if not all_results:
            raise ValueError("No cases evaluated successfully")

        # Compute aggregate statistics
        aggregate = {}
        metric_names = list(all_results[0].keys())

        for metric in metric_names:
            all_values = [r[metric] for r in all_results]
            valid_values = [v for v in all_values if not np.isinf(v)]
            n_invalid = len(all_values) - len(valid_values)

            if valid_values:
                aggregate[f'{metric}_mean'] = np.mean(valid_values)
                aggregate[f'{metric}_std'] = np.std(valid_values)
                aggregate[f'{metric}_median'] = np.median(valid_values)
            else:
                aggregate[f'{metric}_mean'] = np.nan
                aggregate[f'{metric}_std'] = np.nan
                aggregate[f'{metric}_median'] = np.nan

            # Track number of failed cases (infinite values) for this metric
            aggregate[f'{metric}_n_valid'] = len(valid_values)
            aggregate[f'{metric}_n_failed'] = n_invalid

            if n_invalid > 0 and self.verbose:
                print(f"[Eval] Warning: {n_invalid}/{len(all_values)} cases had infinite {metric}")

        # Save to CSV if requested
        if output_csv and PANDAS_AVAILABLE:
            df_data = []
            for name, results in zip(case_names, all_results):
                row = {'case': name}
                row.update(results)
                df_data.append(row)

            df = pd.DataFrame(df_data)
            df.to_csv(output_csv, index=False)
            if self.verbose:
                print(f"[Eval] Results saved to {output_csv}")

        return {
            'n_cases': len(all_results),
            'per_case': dict(zip(case_names, all_results)),
            'aggregate': aggregate
        }

    def compare_with_sota(self, results: Dict) -> Dict:
        """
        Compare results with SOTA benchmarks.

        Args:
            results: Dictionary with aggregate results

        Returns:
            Comparison dictionary
        """
        comparison = {}

        aggregate = results.get('aggregate', results)

        for method_name, benchmarks in self.SOTA_BENCHMARKS.items():
            comparison[method_name] = {}

            for metric in ['Dice_WT', 'Dice_TC', 'Dice_ET', 'HD95_WT', 'HD95_TC', 'HD95_ET']:
                if f'{metric}_mean' in aggregate:
                    yours = aggregate[f'{metric}_mean']
                    sota = benchmarks.get(metric, np.nan)

                    if 'Dice' in metric:
                        # Higher is better for Dice
                        diff = yours - sota
                        better = diff > 0
                    else:
                        # Lower is better for HD95
                        diff = sota - yours
                        better = diff > 0

                    comparison[method_name][metric] = {
                        'yours': yours,
                        'sota': sota,
                        'difference': diff,
                        'better': better
                    }

        return comparison

    def print_results_summary(self, results: Dict):
        """Print formatted results summary."""
        print("\n" + "=" * 70)
        print("BraTS EVALUATION RESULTS")
        print("=" * 70)

        aggregate = results.get('aggregate', results)

        print(f"\nCases evaluated: {results.get('n_cases', 'N/A')}")

        print("\n{:<15} {:<12} {:<12} {:<12}".format('Metric', 'WT', 'TC', 'ET'))
        print("-" * 50)

        for metric_type in ['Dice', 'HD95', 'Sens', 'Spec']:
            values = []
            for region in ['WT', 'TC', 'ET']:
                key = f'{metric_type}_{region}_mean'
                val = aggregate.get(key, np.nan)
                if metric_type in ['Dice', 'Sens', 'Spec']:
                    values.append(f"{val:.4f}" if not np.isnan(val) else "N/A")
                else:
                    values.append(f"{val:.2f}" if not np.isnan(val) else "N/A")

            print("{:<15} {:<12} {:<12} {:<12}".format(metric_type, *values))

        # Report any failed cases (infinite HD95 values)
        total_failed = 0
        for region in ['WT', 'TC', 'ET']:
            n_failed = aggregate.get(f'HD95_{region}_n_failed', 0)
            total_failed += n_failed

        if total_failed > 0:
            print("\n" + "-" * 50)
            print("Cases with infinite HD95 (empty prediction or ground truth):")
            for region in ['WT', 'TC', 'ET']:
                n_failed = aggregate.get(f'HD95_{region}_n_failed', 0)
                n_valid = aggregate.get(f'HD95_{region}_n_valid', 0)
                if n_failed > 0:
                    print(f"  {region}: {n_failed}/{n_failed + n_valid} cases failed")

        print("\n" + "=" * 70)

    def generate_report(
        self,
        results: Dict,
        output_path: Union[str, Path],
        include_comparison: bool = True
    ):
        """
        Generate a comprehensive evaluation report.

        Args:
            results: Evaluation results dictionary
            output_path: Path for output report (JSON)
            include_comparison: Include SOTA comparison
        """
        report = {
            'timestamp': datetime.now().isoformat(),
            'n_cases': results.get('n_cases', 0),
            'aggregate_metrics': results.get('aggregate', {}),
        }

        if include_comparison:
            report['sota_comparison'] = self.compare_with_sota(results)

        # Add per-case results if available
        if 'per_case' in results:
            report['per_case_results'] = results['per_case']

        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)

        if self.verbose:
            print(f"[Report] Saved to {output_path}")

    def _get_surface_points(self, binary_mask: np.ndarray) -> np.ndarray:
        """Extract surface points from binary mask using erosion."""
        from scipy.ndimage import binary_erosion

        eroded = binary_erosion(binary_mask)
        surface = binary_mask & ~eroded

        return np.argwhere(surface)

    def _surface_distances(
        self,
        points_a: np.ndarray,
        points_b: np.ndarray
    ) -> np.ndarray:
        """Compute distances from points_a to nearest point in points_b."""
        from scipy.spatial import cKDTree

        tree = cKDTree(points_b)
        distances, _ = tree.query(points_a)

        return distances


def download_brats_info():
    """Print information about downloading BraTS dataset."""
    print("=" * 70)
    print("BraTS DATASET DOWNLOAD INFORMATION")
    print("=" * 70)
    print("")
    print("BraTS 2023 Challenge Data:")
    print("-" * 50)
    print("1. Register at: https://www.synapse.org/#!Synapse:syn51156910")
    print("2. Accept data use agreement")
    print("3. Download from Synapse portal")
    print("")
    print("Dataset Structure:")
    print("-" * 50)
    print("data/brats2023/")
    print("  ├── BraTS-GLI-00000-000/")
    print("  │   ├── BraTS-GLI-00000-000-t1n.nii.gz")
    print("  │   ├── BraTS-GLI-00000-000-t1c.nii.gz")
    print("  │   ├── BraTS-GLI-00000-000-t2w.nii.gz")
    print("  │   ├── BraTS-GLI-00000-000-t2f.nii.gz")
    print("  │   └── BraTS-GLI-00000-000-seg.nii.gz")
    print("  └── ...")
    print("")
    print("Preprocessing (already applied to BraTS data):")
    print("-" * 50)
    print("- Co-registered to SRI24 atlas")
    print("- Resampled to 1mm³ isotropic")
    print("- Skull-stripped")
    print("")
    print("=" * 70)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='BraTS Benchmark Evaluation')
    parser.add_argument('--pred', type=str, help='Prediction file or folder')
    parser.add_argument('--gt', type=str, help='Ground truth file or folder')
    parser.add_argument('--output', type=str, default=None, help='Output CSV/JSON path')
    parser.add_argument('--download-info', action='store_true',
                        help='Show BraTS download information')
    parser.add_argument('--compare-sota', action='store_true',
                        help='Compare with SOTA benchmarks')

    args = parser.parse_args()

    if args.download_info:
        download_brats_info()
    elif args.pred and args.gt:
        evaluator = BraTSEvaluator(verbose=True)

        pred_path = Path(args.pred)
        gt_path = Path(args.gt)

        if pred_path.is_file() and gt_path.is_file():
            # Single case evaluation
            results = evaluator.evaluate_case(pred_path, gt_path)
            print("\nResults:")
            for metric, value in results.items():
                print(f"  {metric}: {value:.4f}")
        else:
            # Dataset evaluation
            results = evaluator.evaluate_dataset(
                pred_path, gt_path,
                output_csv=args.output if args.output and args.output.endswith('.csv') else None
            )
            evaluator.print_results_summary(results)

            if args.compare_sota:
                comparison = evaluator.compare_with_sota(results)
                print("\nComparison with SOTA:")
                for method, metrics in comparison.items():
                    print(f"\n{method}:")
                    for metric, data in metrics.items():
                        symbol = "✓" if data['better'] else "✗"
                        print(f"  {metric}: {data['yours']:.4f} vs {data['sota']:.4f} ({symbol})")

            if args.output and args.output.endswith('.json'):
                evaluator.generate_report(results, args.output)
    else:
        parser.print_help()

#!/usr/bin/env python3
"""
Test Suite for Dataset Evaluation Framework (Phase 3)
Runs with: python tests/test_dataset_evaluation.py
"""

import os
import sys
import json
import tempfile
from pathlib import Path
import numpy as np

# Force non-interactive matplotlib backend before any imports
os.environ['MPLBACKEND'] = 'Agg'

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    import pandas as pd
except ImportError:
    pd = None


def create_synthetic_images(dataset_dir: Path, n=3):
    """Create n deterministic PNG images (case_001.png, etc.)."""
    from PIL import Image
    np.random.seed(42)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    for i in range(n):
        size = 128
        arr = np.zeros((size, size), dtype=np.uint8)
        # Simple gradient with circle
        y, x = np.mgrid[0:size, 0:size]
        center = size // 2
        dist = np.sqrt((x - center)**2 + (y - center)**2)
        arr[dist < 40] = 150 + i * 20
        arr[dist < 15 + i * 3] = 220

        img = Image.fromarray(arr)
        img.save(dataset_dir / f"case_{i+1:03d}.png")
    return dataset_dir


def create_mock_dataframes(n_cases=5, seed=42, with_status=False):
    """Create synthetic Phase1/Phase2 metrics DataFrames."""
    np.random.seed(seed)
    case_ids = [f'case_{i:03d}' for i in range(n_cases)]

    df1 = pd.DataFrame({
        'case_id': case_ids,
        'volume_mm3': np.random.uniform(1000, 2000, n_cases),
        'surface_area_mm2': np.random.uniform(400, 600, n_cases),
        'compactness': np.random.uniform(0.4, 0.6, n_cases),
        'roughness': np.random.uniform(6.0, 8.0, n_cases),
        'z_asymmetry': np.random.uniform(0.9, 1.1, n_cases)
    })
    df2 = pd.DataFrame({
        'case_id': case_ids,
        'volume_mm3': np.random.uniform(1000, 2000, n_cases),
        'surface_area_mm2': np.random.uniform(350, 550, n_cases),
        'compactness': np.random.uniform(0.6, 0.8, n_cases),
        'roughness': np.random.uniform(4.5, 6.0, n_cases),
        'z_asymmetry': np.random.uniform(0.95, 1.05, n_cases)
    })
    if with_status:
        df1['status'] = 'ok'
        df2['status'] = 'ok'
    return df1, df2


# ==================== TESTS ====================

def test_discover_cases_finds_3_images():
    """discover_cases() should find exactly 3 PNG files."""
    from evaluate_reconstruction_quality import DatasetEvaluator

    with tempfile.TemporaryDirectory() as tmp:
        dataset_dir = create_synthetic_images(Path(tmp) / "data", n=3)
        evaluator = DatasetEvaluator(
            dataset_dir=dataset_dir,
            output_dir=Path(tmp) / "out",
            verbose=False
        )
        cases = evaluator.discover_cases()
        assert len(cases) == 3, f"Expected 3 cases, got {len(cases)}"
        for c in cases:
            assert c.suffix == '.png'
    print("  PASS: discover_cases finds 3 images")


def test_run_evaluation_creates_csvs_and_figures():
    """save_results() should create CSVs and boxplots."""
    from evaluate_reconstruction_quality import DatasetEvaluator, METRICS

    df1, df2 = create_mock_dataframes(n_cases=5)

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "output"
        out_dir.mkdir()

        evaluator = DatasetEvaluator(
            dataset_dir=Path(tmp),
            output_dir=out_dir,
            verbose=False
        )
        # figures_dir is created by __init__, no need to create again

        stats = {
            'phase1': evaluator.compute_statistics(df1, 'phase1'),
            'phase2': evaluator.compute_statistics(df2, 'phase2')
        }
        effects = evaluator.compute_effect_sizes(df1, df2)
        paths = evaluator.save_results(df1, df2, stats, effects)

        # Check CSVs exist
        assert paths['phase1_csv'].exists(), "metrics_phase1.csv missing"
        assert paths['phase2_csv'].exists(), "metrics_phase2.csv missing"
        assert paths['delta_csv'].exists(), "metrics_delta.csv missing"
        assert paths['statistics_json'].exists(), "statistics.json missing"

        # Create boxplots
        fig_paths = evaluator.create_boxplots(df1, df2)
        assert len(fig_paths) == len(METRICS), f"Expected {len(METRICS)} figures"
        for fp in fig_paths:
            assert fp.exists(), f"Figure missing: {fp}"
            assert fp.suffix == '.png'

    print("  PASS: CSVs and figures created")


def test_determinism_two_runs_identical_csv():
    """Two runs with same seed produce identical DataFrames."""
    from evaluate_reconstruction_quality import DatasetEvaluator

    df1_a, df2_a = create_mock_dataframes(n_cases=5, seed=42)
    df1_b, df2_b = create_mock_dataframes(n_cases=5, seed=42)

    assert df1_a.equals(df1_b), "Phase1 DataFrames differ between runs"
    assert df2_a.equals(df2_b), "Phase2 DataFrames differ between runs"

    with tempfile.TemporaryDirectory() as tmp:
        evaluator = DatasetEvaluator(
            dataset_dir=Path(tmp),
            output_dir=Path(tmp) / "out",
            verbose=False
        )
        stats_a = evaluator.compute_statistics(df1_a, 'test')
        stats_b = evaluator.compute_statistics(df1_b, 'test')
        assert stats_a == stats_b, "Statistics differ between identical inputs"

    print("  PASS: Two runs produce identical results")


def test_effect_size_computation_no_nan():
    """Cohen's d should not be NaN when n>1; handles zero variance safely."""
    from evaluate_reconstruction_quality import DatasetEvaluator

    # Test with normal variance
    df1, df2 = create_mock_dataframes(n_cases=5)

    with tempfile.TemporaryDirectory() as tmp:
        evaluator = DatasetEvaluator(
            dataset_dir=Path(tmp),
            output_dir=Path(tmp) / "out",
            verbose=False
        )
        effects = evaluator.compute_effect_sizes(df1, df2)

        for metric, eff in effects.items():
            d = eff['cohens_d']
            assert not np.isnan(d), f"Cohen's d is NaN for {metric}"
            assert np.isfinite(d), f"Cohen's d is infinite for {metric}"

        # Test zero-variance case (all identical values)
        df_zero = df1.copy()
        df_zero['compactness'] = 0.5  # constant
        df_zero2 = df2.copy()
        df_zero2['compactness'] = 0.7  # constant but different

        effects_zero = evaluator.compute_effect_sizes(df_zero, df_zero2)
        if 'compactness' in effects_zero:
            d_zero = effects_zero['compactness']['cohens_d']
            # Should be 0.0 when pooled_std=0, not NaN
            assert not np.isnan(d_zero), "Cohen's d is NaN for zero-variance"

    print("  PASS: Cohen's d handles all cases without NaN")


def test_statistics_keys():
    """compute_statistics returns expected keys for all metrics."""
    from evaluate_reconstruction_quality import DatasetEvaluator, METRICS

    df1, _ = create_mock_dataframes(n_cases=3)

    with tempfile.TemporaryDirectory() as tmp:
        evaluator = DatasetEvaluator(
            dataset_dir=Path(tmp),
            output_dir=Path(tmp) / "out",
            verbose=False
        )
        stats = evaluator.compute_statistics(df1, 'test')

        assert 'n_cases' in stats
        assert stats['n_cases'] == 3

        for m in METRICS:
            assert f'{m}_mean' in stats, f"Missing {m}_mean"
            assert f'{m}_std' in stats, f"Missing {m}_std"
            assert f'{m}_median' in stats, f"Missing {m}_median"

    print("  PASS: Statistics have expected keys")


def test_effect_size_interpretation():
    """Effect size interpretation is valid (negligible/small/medium/large)."""
    from evaluate_reconstruction_quality import DatasetEvaluator

    df1, df2 = create_mock_dataframes(n_cases=5)

    with tempfile.TemporaryDirectory() as tmp:
        evaluator = DatasetEvaluator(
            dataset_dir=Path(tmp),
            output_dir=Path(tmp) / "out",
            verbose=False
        )
        effects = evaluator.compute_effect_sizes(df1, df2)

        valid = {'negligible', 'small', 'medium', 'large'}
        for metric, eff in effects.items():
            assert eff['interpretation'] in valid, f"Invalid interpretation for {metric}"

    print("  PASS: Effect size interpretations valid")


def test_delta_csv_correct():
    """Delta CSV has correct column names and values."""
    from evaluate_reconstruction_quality import DatasetEvaluator

    df1, df2 = create_mock_dataframes(n_cases=3)

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "output"
        out_dir.mkdir()

        evaluator = DatasetEvaluator(
            dataset_dir=Path(tmp),
            output_dir=out_dir,
            verbose=False
        )

        stats = {
            'phase1': evaluator.compute_statistics(df1, 'phase1'),
            'phase2': evaluator.compute_statistics(df2, 'phase2')
        }
        effects = evaluator.compute_effect_sizes(df1, df2)
        paths = evaluator.save_results(df1, df2, stats, effects)

        df_delta = pd.read_csv(paths['delta_csv'])
        assert 'case_id' in df_delta.columns
        assert 'compactness_delta' in df_delta.columns

        # Compactness delta should be ~positive (phase2 > phase1)
        mean_delta = df_delta['compactness_delta'].mean()
        assert mean_delta > 0, f"Expected positive compactness delta, got {mean_delta}"

    print("  PASS: Delta CSV correct")


def test_max_cases_limit():
    """max_cases parameter limits discovered cases."""
    from evaluate_reconstruction_quality import DatasetEvaluator

    with tempfile.TemporaryDirectory() as tmp:
        dataset_dir = create_synthetic_images(Path(tmp) / "data", n=5)
        evaluator = DatasetEvaluator(
            dataset_dir=dataset_dir,
            output_dir=Path(tmp) / "out",
            max_cases=2,
            verbose=False
        )
        cases = evaluator.discover_cases()
        assert len(cases) == 2, f"Expected 2 cases with max_cases=2, got {len(cases)}"

    print("  PASS: max_cases limit respected")


def test_end_to_end_run_evaluation_no_tumor_is_ok():
    """run_evaluation() completes without exceptions and produces valid outputs."""
    from evaluate_reconstruction_quality import DatasetEvaluator

    with tempfile.TemporaryDirectory() as tmp:
        # Create 3 synthetic images
        dataset_dir = create_synthetic_images(Path(tmp) / "data", n=3)
        out_dir = Path(tmp) / "output"

        evaluator = DatasetEvaluator(
            dataset_dir=dataset_dir,
            output_dir=out_dir,
            num_slices=16,
            max_cases=3,
            verbose=False
        )

        # Run full evaluation - should NOT crash
        results = evaluator.run_evaluation()

        # Check CSVs exist
        assert results['output_paths']['phase1_csv'].exists(), "metrics_phase1.csv missing"
        assert results['output_paths']['phase2_csv'].exists(), "metrics_phase2.csv missing"
        assert results['output_paths']['delta_csv'].exists(), "metrics_delta.csv missing"

        # Check status column exists
        df_p1 = pd.read_csv(results['output_paths']['phase1_csv'])
        df_p2 = pd.read_csv(results['output_paths']['phase2_csv'])

        assert 'status' in df_p1.columns, "status column missing in phase1 CSV"
        assert 'status' in df_p2.columns, "status column missing in phase2 CSV"

        # Each CSV should have 3 rows (one per case)
        assert len(df_p1) == 3, f"Expected 3 rows in phase1 CSV, got {len(df_p1)}"
        assert len(df_p2) == 3, f"Expected 3 rows in phase2 CSV, got {len(df_p2)}"

        # Status values should all be valid
        p1_statuses = set(df_p1['status'].unique())
        p2_statuses = set(df_p2['status'].unique())
        valid_statuses = {'ok', 'no_tumor', 'error'}
        assert p1_statuses.issubset(valid_statuses), f"Invalid status in phase1: {p1_statuses}"
        assert p2_statuses.issubset(valid_statuses), f"Invalid status in phase2: {p2_statuses}"

        # Verify delta CSV has expected structure
        df_delta = pd.read_csv(results['output_paths']['delta_csv'])
        assert 'case_id' in df_delta.columns, "case_id missing in delta CSV"
        assert 'compactness_delta' in df_delta.columns, "compactness_delta missing"

    print("  PASS: run_evaluation completes with valid outputs")


def test_statistics_with_all_nan():
    """compute_statistics handles all-NaN metrics without crashing."""
    from evaluate_reconstruction_quality import DatasetEvaluator, METRICS

    # Create DataFrame with all NaN metrics
    df_nan = pd.DataFrame({
        'case_id': ['case_001', 'case_002', 'case_003'],
        'status': ['no_tumor', 'no_tumor', 'no_tumor'],
        'volume_mm3': [np.nan, np.nan, np.nan],
        'surface_area_mm2': [np.nan, np.nan, np.nan],
        'compactness': [np.nan, np.nan, np.nan],
        'roughness': [np.nan, np.nan, np.nan],
        'z_asymmetry': [np.nan, np.nan, np.nan],
    })

    with tempfile.TemporaryDirectory() as tmp:
        evaluator = DatasetEvaluator(
            dataset_dir=Path(tmp),
            output_dir=Path(tmp) / "out",
            verbose=False
        )
        # Should not crash
        stats = evaluator.compute_statistics(df_nan, 'test')

        assert stats['n_cases'] == 3
        assert stats['n_valid'] == 0
        # All metric stats should be NaN
        for m in METRICS:
            assert np.isnan(stats[f'{m}_mean']), f"{m}_mean should be NaN"

    print("  PASS: Statistics handles all-NaN metrics")


def test_boxplots_skip_insufficient_data():
    """create_boxplots skips metrics with <2 valid values without crashing."""
    from evaluate_reconstruction_quality import DatasetEvaluator, METRICS

    # Create DataFrames with only 1 valid value each
    df1 = pd.DataFrame({
        'case_id': ['case_001', 'case_002'],
        'status': ['ok', 'no_tumor'],
        'volume_mm3': [1500.0, np.nan],
        'surface_area_mm2': [500.0, np.nan],
        'compactness': [0.5, np.nan],
        'roughness': [7.0, np.nan],
        'z_asymmetry': [1.0, np.nan],
    })
    df2 = pd.DataFrame({
        'case_id': ['case_001', 'case_002'],
        'status': ['ok', 'no_tumor'],
        'volume_mm3': [1600.0, np.nan],
        'surface_area_mm2': [480.0, np.nan],
        'compactness': [0.6, np.nan],
        'roughness': [6.0, np.nan],
        'z_asymmetry': [1.0, np.nan],
    })

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "output"
        out_dir.mkdir()

        evaluator = DatasetEvaluator(
            dataset_dir=Path(tmp),
            output_dir=out_dir,
            verbose=False
        )

        # Should not crash, but return empty list (need >=2 values for boxplot)
        fig_paths = evaluator.create_boxplots(df1, df2)

        # No figures should be created (only 1 valid value per metric)
        assert len(fig_paths) == 0, f"Expected 0 figures with insufficient data, got {len(fig_paths)}"

    print("  PASS: Boxplots skip metrics with insufficient data")


# ==================== RUNNER ====================

def run_all_tests():
    """Run all tests and report results."""
    print("\n" + "=" * 60)
    print("DATASET EVALUATION TEST SUITE")
    print("=" * 60)

    if pd is None:
        print("\n[ERROR] pandas not installed. Cannot run tests.")
        return False

    tests = [
        test_discover_cases_finds_3_images,
        test_run_evaluation_creates_csvs_and_figures,
        test_determinism_two_runs_identical_csv,
        test_effect_size_computation_no_nan,
        test_statistics_keys,
        test_effect_size_interpretation,
        test_delta_csv_correct,
        test_max_cases_limit,
        test_end_to_end_run_evaluation_no_tumor_is_ok,
        test_statistics_with_all_nan,
        test_boxplots_skip_insufficient_data,
    ]

    passed = 0
    failed = 0

    for test in tests:
        name = test.__name__
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"  [FAIL] {name}: {e}")
            failed += 1
        except Exception as e:
            print(f"  [ERROR] {name}: {type(e).__name__}: {e}")
            failed += 1

    print("\n" + "=" * 60)
    print(f"SUMMARY: {passed} passed, {failed} failed")
    print("=" * 60 + "\n")

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)

#!/usr/bin/env python3
"""
Test Suite for Evaluation Bundle Outputs (Phase 3 Final Polish)
Runs with: python tests/test_evaluation_bundle_outputs.py
"""

import os
import sys
import json
import tempfile
from pathlib import Path
import numpy as np

# Force non-interactive matplotlib backend
os.environ['MPLBACKEND'] = 'Agg'

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    import pandas as pd
except ImportError:
    pd = None


def create_synthetic_images(dataset_dir: Path, n=3):
    """Create n deterministic PNG images."""
    from PIL import Image
    np.random.seed(42)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    for i in range(n):
        size = 128
        arr = np.zeros((size, size), dtype=np.uint8)
        y, x = np.mgrid[0:size, 0:size]
        center = size // 2
        dist = np.sqrt((x - center)**2 + (y - center)**2)
        arr[dist < 40] = 150 + i * 20
        arr[dist < 15 + i * 3] = 220
        img = Image.fromarray(arr)
        img.save(dataset_dir / f"case_{i+1:03d}.png")
    return dataset_dir


# ==================== TESTS ====================

def test_bundle_files_exist():
    """run_evaluation() creates all expected bundle files."""
    from evaluate_reconstruction_quality import DatasetEvaluator

    with tempfile.TemporaryDirectory() as tmp:
        dataset_dir = create_synthetic_images(Path(tmp) / "data", n=3)
        out_dir = Path(tmp) / "output"

        evaluator = DatasetEvaluator(
            dataset_dir=dataset_dir,
            output_dir=out_dir,
            num_slices=16,
            max_cases=3,
            verbose=False,
            write_markdown=False
        )

        results = evaluator.run_evaluation()
        paths = results['output_paths']

        # Check core CSVs
        assert paths['phase1_csv'].exists(), "metrics_phase1.csv missing"
        assert paths['phase2_csv'].exists(), "metrics_phase2.csv missing"
        assert paths['delta_csv'].exists(), "metrics_delta.csv missing"
        assert paths['statistics_json'].exists(), "statistics.json missing"

        # Check new bundle files
        assert paths['run_manifest'].exists(), "run_manifest.json missing"
        assert paths['summary_bundle'].exists(), "summary_bundle.json missing"
        assert paths['readme'].exists(), "README.txt missing"

    print("  PASS: All bundle files exist")


def test_run_manifest_contents():
    """run_manifest.json contains expected keys."""
    from evaluate_reconstruction_quality import DatasetEvaluator

    with tempfile.TemporaryDirectory() as tmp:
        dataset_dir = create_synthetic_images(Path(tmp) / "data", n=2)
        out_dir = Path(tmp) / "output"

        evaluator = DatasetEvaluator(
            dataset_dir=dataset_dir,
            output_dir=out_dir,
            num_slices=16,
            max_cases=2,
            verbose=False
        )

        results = evaluator.run_evaluation()

        with open(results['output_paths']['run_manifest'], 'r') as f:
            manifest = json.load(f)

        # Check required keys
        assert 'timestamp' in manifest, "timestamp missing"
        assert 'git_commit' in manifest, "git_commit missing"
        assert 'cli_args' in manifest, "cli_args missing"
        assert 'phase2_config' in manifest, "phase2_config missing"

        # Verify cli_args has expected fields
        assert 'num_slices' in manifest['cli_args'], "num_slices missing from cli_args"
        assert manifest['cli_args']['num_slices'] == 16

    print("  PASS: run_manifest.json has expected keys")


def test_summary_bundle_contents():
    """summary_bundle.json contains expected structure."""
    from evaluate_reconstruction_quality import DatasetEvaluator

    with tempfile.TemporaryDirectory() as tmp:
        dataset_dir = create_synthetic_images(Path(tmp) / "data", n=3)
        out_dir = Path(tmp) / "output"

        evaluator = DatasetEvaluator(
            dataset_dir=dataset_dir,
            output_dir=out_dir,
            num_slices=16,
            max_cases=3,
            verbose=False
        )

        results = evaluator.run_evaluation()

        with open(results['output_paths']['summary_bundle'], 'r') as f:
            bundle = json.load(f)

        # Check required top-level keys
        assert 'meta' in bundle, "meta missing"
        assert 'counts_by_status' in bundle, "counts_by_status missing"
        assert 'statistics' in bundle, "statistics missing"
        assert 'effect_sizes' in bundle, "effect_sizes missing"

        # Check meta fields
        meta = bundle['meta']
        assert 'timestamp' in meta, "timestamp missing from meta"
        assert 'git_commit' in meta, "git_commit missing from meta"
        assert 'dataset_path' in meta, "dataset_path missing from meta"
        assert 'num_slices' in meta, "num_slices missing from meta"
        assert 'cases_evaluated' in meta, "cases_evaluated missing from meta"

        # Check counts
        counts = bundle['counts_by_status']
        assert 'total' in counts, "total missing from counts"
        assert counts['total'] == 3, f"Expected 3 cases, got {counts['total']}"

        # Check statistics has phase1/phase2
        assert 'phase1' in bundle['statistics'], "phase1 missing from statistics"
        assert 'phase2' in bundle['statistics'], "phase2 missing from statistics"

    print("  PASS: summary_bundle.json has expected structure")


def test_write_markdown_flag():
    """--write-markdown creates summary.md."""
    from evaluate_reconstruction_quality import DatasetEvaluator

    with tempfile.TemporaryDirectory() as tmp:
        dataset_dir = create_synthetic_images(Path(tmp) / "data", n=2)
        out_dir = Path(tmp) / "output"

        # Without markdown
        evaluator1 = DatasetEvaluator(
            dataset_dir=dataset_dir,
            output_dir=out_dir,
            num_slices=16,
            max_cases=2,
            verbose=False,
            write_markdown=False
        )
        results1 = evaluator1.run_evaluation()
        assert 'summary_md' not in results1['output_paths'], \
            "summary_md should not exist when write_markdown=False"
        assert not (out_dir / 'summary.md').exists(), \
            "summary.md should not exist when write_markdown=False"

        # With markdown (new output dir)
        out_dir2 = Path(tmp) / "output2"
        evaluator2 = DatasetEvaluator(
            dataset_dir=dataset_dir,
            output_dir=out_dir2,
            num_slices=16,
            max_cases=2,
            verbose=False,
            write_markdown=True
        )
        results2 = evaluator2.run_evaluation()
        assert 'summary_md' in results2['output_paths'], \
            "summary_md should exist when write_markdown=True"
        assert results2['output_paths']['summary_md'].exists(), \
            "summary.md file should exist"

        # Check markdown content
        md_content = results2['output_paths']['summary_md'].read_text()
        assert '# Evaluation Summary' in md_content, "Missing header in markdown"
        assert 'Cohen' in md_content, "Missing effect size table in markdown"

    print("  PASS: write_markdown flag works correctly")


def test_readme_exists():
    """README.txt is created with expected content."""
    from evaluate_reconstruction_quality import DatasetEvaluator

    with tempfile.TemporaryDirectory() as tmp:
        dataset_dir = create_synthetic_images(Path(tmp) / "data", n=2)
        out_dir = Path(tmp) / "output"

        evaluator = DatasetEvaluator(
            dataset_dir=dataset_dir,
            output_dir=out_dir,
            num_slices=16,
            max_cases=2,
            verbose=False
        )

        results = evaluator.run_evaluation()
        readme_path = results['output_paths']['readme']

        assert readme_path.exists(), "README.txt missing"

        content = readme_path.read_text()
        assert 'PHASE 3 EVALUATION OUTPUT' in content, "Missing header"
        assert 'metrics_phase1.csv' in content, "Missing file description"
        assert 'Cohen' in content, "Missing effect size explanation"

    print("  PASS: README.txt created with expected content")


def test_counts_by_status_in_results():
    """run_evaluation() returns counts_by_status."""
    from evaluate_reconstruction_quality import DatasetEvaluator

    with tempfile.TemporaryDirectory() as tmp:
        dataset_dir = create_synthetic_images(Path(tmp) / "data", n=3)
        out_dir = Path(tmp) / "output"

        evaluator = DatasetEvaluator(
            dataset_dir=dataset_dir,
            output_dir=out_dir,
            num_slices=16,
            max_cases=3,
            verbose=False
        )

        results = evaluator.run_evaluation()

        assert 'counts_by_status' in results, "counts_by_status missing from results"
        counts = results['counts_by_status']
        assert 'total' in counts, "total missing"
        assert counts['total'] == 3

        # Should have ok/no_tumor/error keys
        valid_keys = {'total', 'ok', 'no_tumor', 'error'}
        assert set(counts.keys()) == valid_keys, f"Unexpected keys: {counts.keys()}"

    print("  PASS: counts_by_status in results")


def test_effect_sizes_in_bundle():
    """Effect sizes in bundle have improved boolean."""
    from evaluate_reconstruction_quality import DatasetEvaluator

    with tempfile.TemporaryDirectory() as tmp:
        dataset_dir = create_synthetic_images(Path(tmp) / "data", n=3)
        out_dir = Path(tmp) / "output"

        evaluator = DatasetEvaluator(
            dataset_dir=dataset_dir,
            output_dir=out_dir,
            num_slices=16,
            max_cases=3,
            verbose=False
        )

        results = evaluator.run_evaluation()

        with open(results['output_paths']['summary_bundle'], 'r') as f:
            bundle = json.load(f)

        # Check effect_sizes structure (may be empty if no valid cases)
        effect_sizes = bundle['effect_sizes']
        for metric, eff in effect_sizes.items():
            assert 'cohens_d' in eff, f"cohens_d missing for {metric}"
            assert 'interpretation' in eff, f"interpretation missing for {metric}"
            assert 'improved' in eff, f"improved missing for {metric}"

    print("  PASS: Effect sizes have improved field")


# ==================== RUNNER ====================

def run_all_tests():
    """Run all tests and report results."""
    print("\n" + "=" * 60)
    print("EVALUATION BUNDLE OUTPUTS TEST SUITE")
    print("=" * 60)

    if pd is None:
        print("\n[ERROR] pandas not installed. Cannot run tests.")
        return False

    tests = [
        test_bundle_files_exist,
        test_run_manifest_contents,
        test_summary_bundle_contents,
        test_write_markdown_flag,
        test_readme_exists,
        test_counts_by_status_in_results,
        test_effect_sizes_in_bundle,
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

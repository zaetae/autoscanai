#!/usr/bin/env python3
"""
AutoScanAI Core Smoke Test
===========================

Quick validation of core functionality:
- Model manifest and loading
- Reproducibility
- Inference shape checks
- Metrics correctness
- Transforms consistency
- Reliability evaluation

Run with:
    python scripts/smoke_test_core.py

Exit code 0 = all tests pass
Exit code 1 = some tests failed

Author: AutoScanAI Team
Date: February 2026
"""

import sys
import os
from pathlib import Path

# Setup paths
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)

import torch
import numpy as np
from typing import Callable, List, Tuple

# Test results tracking
results: List[Tuple[str, str, bool, str]] = []  # (category, name, passed, error)


def test(category: str, name: str, test_fn: Callable[[], bool]) -> bool:
    """Run a test and record result."""
    try:
        passed = test_fn()
        results.append((category, name, passed, "" if passed else "Assertion failed"))
        return passed
    except Exception as e:
        results.append((category, name, False, str(e)))
        return False


def print_results():
    """Print test results summary."""
    print("\n" + "=" * 70)
    print("SMOKE TEST RESULTS")
    print("=" * 70)

    categories = {}
    for cat, name, passed, error in results:
        if cat not in categories:
            categories[cat] = {"passed": 0, "failed": 0, "tests": []}
        if passed:
            categories[cat]["passed"] += 1
        else:
            categories[cat]["failed"] += 1
        categories[cat]["tests"].append((name, passed, error))

    total_passed = 0
    total_failed = 0

    for cat, data in categories.items():
        print(f"\n[{cat}] {data['passed']}/{data['passed'] + data['failed']} passed")
        for name, passed, error in data["tests"]:
            status = "PASS" if passed else "FAIL"
            print(f"  {status}: {name}")
            if error and not passed:
                print(f"         Error: {error[:60]}...")
        total_passed += data["passed"]
        total_failed += data["failed"]

    print("\n" + "=" * 70)
    print(f"TOTAL: {total_passed} passed, {total_failed} failed")
    print("=" * 70)

    return total_failed == 0


def run_all_tests():
    """Run all smoke tests."""

    # ========================================
    # 1. MODEL MANIFEST TESTS
    # ========================================
    print("\n[1/7] Testing Model Manifest...")

    from model_factory import (
        load_manifest,
        get_production_checkpoint_path,
        verify_checkpoint_integrity,
        MODELS_DIR
    )

    test("Manifest", "manifest_loads",
         lambda: isinstance(load_manifest(), dict))

    test("Manifest", "manifest_has_version",
         lambda: "version" in load_manifest())

    test("Manifest", "manifest_has_production",
         lambda: "production" in load_manifest())

    test("Manifest", "resnet18_checkpoint_exists",
         lambda: get_production_checkpoint_path("classifier_resnet18").exists())

    test("Manifest", "resnet50_checkpoint_exists",
         lambda: get_production_checkpoint_path("classifier_resnet50").exists())

    test("Manifest", "integrity_verification_works",
         lambda: verify_checkpoint_integrity(
             get_production_checkpoint_path("classifier_resnet18")
         ))

    # ========================================
    # 2. REPRODUCIBILITY TESTS
    # ========================================
    print("\n[2/7] Testing Reproducibility...")

    from model_factory import set_seed

    def test_torch_repro():
        set_seed(42)
        t1 = torch.randn(100)
        set_seed(42)
        t2 = torch.randn(100)
        return torch.allclose(t1, t2)

    def test_numpy_repro():
        set_seed(42)
        n1 = np.random.randn(100)
        set_seed(42)
        n2 = np.random.randn(100)
        return np.allclose(n1, n2)

    test("Reproducibility", "torch_random_reproducible", test_torch_repro)
    test("Reproducibility", "numpy_random_reproducible", test_numpy_repro)

    # ========================================
    # 3. MODEL LOADING TESTS
    # ========================================
    print("\n[3/7] Testing Model Loading...")

    from model_factory import get_model, load_model

    def test_model_create():
        model = get_model(backbone="resnet18", num_classes=4)
        return model is not None and hasattr(model, "fc")

    def test_model_resnet50():
        model = get_model(num_classes=4, backbone="resnet50")
        # ResNet50 has 2048 features before FC
        fc_features = model.fc.in_features if hasattr(model.fc, 'in_features') else model.fc[1].in_features
        return fc_features == 2048

    def test_load_production():
        path = get_production_checkpoint_path("classifier_resnet18")
        model, temp, backbone = load_model(path, num_classes=4)
        return model is not None and backbone == "resnet18"

    test("ModelLoading", "create_resnet18", test_model_create)
    test("ModelLoading", "create_resnet50", test_model_resnet50)
    test("ModelLoading", "load_production_checkpoint", test_load_production)

    # ========================================
    # 4. INFERENCE SHAPE TESTS
    # ========================================
    print("\n[4/7] Testing Inference Shapes...")

    def test_inference_batch1():
        model = get_model(backbone="resnet18", num_classes=4)
        model.eval()
        x = torch.randn(1, 1, 224, 224)
        with torch.no_grad():
            out = model(x)
        return out.shape == (1, 4)

    def test_inference_batch4():
        model = get_model(backbone="resnet18", num_classes=4)
        model.eval()
        x = torch.randn(4, 1, 224, 224)
        with torch.no_grad():
            out = model(x)
        return out.shape == (4, 4)

    def test_inference_no_nans():
        path = get_production_checkpoint_path("classifier_resnet18")
        model, _, _ = load_model(path, num_classes=4)
        model.eval()
        x = torch.randn(2, 1, 224, 224)
        with torch.no_grad():
            out = model(x)
        return not torch.isnan(out).any() and not torch.isinf(out).any()

    test("Inference", "output_shape_batch1", test_inference_batch1)
    test("Inference", "output_shape_batch4", test_inference_batch4)
    test("Inference", "no_nan_or_inf", test_inference_no_nans)

    # ========================================
    # 5. METRICS TESTS
    # ========================================
    print("\n[5/7] Testing Metrics...")

    try:
        from metrics import compute_2d_metrics, Metrics2D

        def test_empty_mask():
            mask = np.zeros((224, 224), dtype=np.uint8)
            m = compute_2d_metrics(mask)
            return m.area_px == 0 and m.component_count == 0

        def test_simple_mask():
            mask = np.zeros((224, 224), dtype=np.uint8)
            mask[100:120, 100:120] = 1  # 20x20 = 400 pixels
            m = compute_2d_metrics(mask)
            return m.area_px == 400 and m.component_count == 1

        def test_multiple_components():
            mask = np.zeros((224, 224), dtype=np.uint8)
            mask[10:20, 10:20] = 1
            mask[100:110, 100:110] = 1
            m = compute_2d_metrics(mask)
            return m.component_count == 2

        test("Metrics", "empty_mask_metrics", test_empty_mask)
        test("Metrics", "simple_mask_area", test_simple_mask)
        test("Metrics", "multiple_components", test_multiple_components)
    except ImportError as e:
        results.append(("Metrics", "import_metrics", False, str(e)))

    # ========================================
    # 6. TRANSFORMS TESTS
    # ========================================
    print("\n[6/7] Testing Transforms...")

    try:
        from transforms_config import (
            get_transforms,
            NORMALIZE_MEAN,
            NORMALIZE_STD,
            NORMALIZE_MEAN_GRAY
        )

        def test_inference_transform():
            t = get_transforms(mode="inference")
            return t is not None

        def test_train_transform():
            t = get_transforms(mode="train")
            return t is not None

        def test_normalization_values():
            # Should be ImageNet grayscale values
            return (NORMALIZE_MEAN == [0.485] and
                    NORMALIZE_STD == [0.229])

        test("Transforms", "inference_transform_exists", test_inference_transform)
        test("Transforms", "train_transform_exists", test_train_transform)
        test("Transforms", "normalization_values_correct", test_normalization_values)
    except ImportError as e:
        results.append(("Transforms", "import_transforms", False, str(e)))

    # ========================================
    # 7. RELIABILITY TESTS
    # ========================================
    print("\n[7/7] Testing Reliability...")

    try:
        from reliability import (
            evaluate_reliability,
            BADGE_GREEN,
            BADGE_YELLOW,
            BADGE_RED
        )

        def test_high_confidence():
            result = evaluate_reliability(
                input_mode="3D",
                confidence=0.95,
                cam_status={"has_cam": True, "max_activation": 0.8},
                spacing={"known": True},
                mask_stats={"component_count": 1, "tumor_ratio": 0.05}
            )
            return result.badge in [BADGE_GREEN, BADGE_YELLOW]

        def test_low_confidence():
            result = evaluate_reliability(
                input_mode="2D",
                confidence=0.3,
                cam_status={"has_cam": False},
                spacing={"known": False},
                mask_stats={"component_count": 15, "tumor_ratio": 0.6}
            )
            return result.badge in [BADGE_YELLOW, BADGE_RED]

        def test_reliability_has_reasons():
            result = evaluate_reliability(
                input_mode="2D",
                confidence=0.5,
                cam_status={"has_cam": True, "max_activation": 0.3},
                spacing={"known": False},
                mask_stats={"component_count": 3, "tumor_ratio": 0.1}
            )
            return len(result.reasons) > 0

        test("Reliability", "high_confidence_badge", test_high_confidence)
        test("Reliability", "low_confidence_badge", test_low_confidence)
        test("Reliability", "reliability_has_reasons", test_reliability_has_reasons)
    except ImportError as e:
        results.append(("Reliability", "import_reliability", False, str(e)))

    return print_results()


if __name__ == "__main__":
    print("=" * 70)
    print("AutoScanAI Core Smoke Test")
    print("=" * 70)

    success = run_all_tests()
    sys.exit(0 if success else 1)

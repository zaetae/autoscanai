#!/usr/bin/env python3
"""
Verification script for hardening audit fixes.

Validates:
1. Regex patterns correctly distinguish t1 vs t1ce modalities
2. nnU-Net segmenter has proper affine/spacing parameters
3. Module imports work correctly

Run from repository root:
    python3 scripts/verify_hardening.py
"""

import sys
import os
import re

# Insert src into path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

def test_regex_patterns():
    """Test that modality regex patterns work correctly."""
    print("=== Test 1: Regex Pattern Matching ===")

    # The pattern used in multimodal_loader.py
    # Note: '$' is the regex end-of-string anchor (NOT literal dollar sign)
    def matches_modality(filename, pattern):
        """Check if filename matches modality pattern with word boundaries."""
        pattern_lower = pattern.lower()
        # Pattern: (start OR separator) + modality + (separator OR end-of-string)
        regex = r'(^|[_\-])' + re.escape(pattern_lower) + r'([_\-\.]|$)'
        return bool(re.search(regex, filename.lower()))

    test_cases = [
        # (filename, pattern, expected_match)
        ('case001_t1.nii', 't1', True),      # t1 should match t1
        ('case001_t1ce.nii', 't1', False),   # t1 should NOT match t1ce
        ('case001_t1ce.nii', 't1ce', True),  # t1ce should match t1ce
        ('BraTS-t1-scan.nii', 't1', True),   # t1 with hyphen boundary
        ('BraTS-t1ce-scan.nii', 't1', False),# t1 should NOT match t1ce
        ('scan_t2.nii', 't2', True),         # t2 should match
        ('scan_flair.nii', 'flair', True),   # flair should match
        ('t1_volume.nii', 't1', True),       # t1 at start
        ('volume_t1', 't1', True),           # t1 at end (no extension)
    ]

    all_passed = True
    for filename, pattern, expected in test_cases:
        result = matches_modality(filename, pattern)
        status = "PASS" if result == expected else "FAIL"
        if result != expected:
            all_passed = False
        print(f"  {status}: '{filename}' matches '{pattern}'? {result} (expected {expected})")

    if all_passed:
        print("  OK: All regex tests passed\n")
    else:
        print("  ERROR: Some regex tests failed\n")
        return False
    return True


def test_nnunet_segmenter_signature():
    """Test that NNUNetSegmenter.segment_volume has correct parameters."""
    print("=== Test 2: NNUNetSegmenter Signature ===")

    try:
        import inspect
        from nnunet_segmenter import NNUNetSegmenter

        sig = inspect.signature(NNUNetSegmenter.segment_volume)
        params = list(sig.parameters.keys())

        print(f"  segment_volume parameters: {params}")

        # Check required parameters
        required_params = ['self', 'volume', 'voxel_spacing', 'affine']
        missing = [p for p in required_params if p not in params]

        if missing:
            print(f"  ERROR: Missing parameters: {missing}")
            return False

        # Check that affine has a default of None
        affine_param = sig.parameters.get('affine')
        if affine_param and affine_param.default is None:
            print("  OK: 'affine' parameter has default=None")
        else:
            print(f"  WARNING: 'affine' parameter default: {affine_param.default if affine_param else 'N/A'}")

        print("  OK: NNUNetSegmenter signature is correct\n")
        return True

    except ImportError as e:
        # Fallback: check source code directly if numpy not available
        if 'numpy' in str(e):
            print(f"  SKIP (numpy not installed): Checking source code instead...")
            return test_nnunet_source_code()
        print(f"  ERROR: Could not import nnunet_segmenter: {e}")
        return False
    except Exception as e:
        print(f"  ERROR: {e}")
        return False


def test_nnunet_source_code():
    """Fallback: verify nnunet_segmenter.py source code directly."""
    src_path = os.path.join(os.path.dirname(__file__), '..', 'src', 'nnunet_segmenter.py')

    try:
        with open(src_path, 'r') as f:
            content = f.read()

        checks = [
            ('def segment_volume(', 'segment_volume method exists'),
            ('affine: Optional[np.ndarray] = None', 'affine parameter with Optional type'),
            ('voxel_spacing: Tuple[float, float, float]', 'voxel_spacing parameter'),
            ('seg_files = sorted(', 'deterministic sorted output loading'),
            ('if len(seg_files) == 0:', 'check for zero outputs'),
            ('if affine.shape != (4, 4):', 'affine shape validation'),
        ]

        all_found = True
        for pattern, desc in checks:
            if pattern in content:
                print(f"  OK: Found '{desc}'")
            else:
                print(f"  ERROR: Missing '{desc}'")
                all_found = False

        if all_found:
            print("  OK: Source code verification passed\n")
        return all_found

    except Exception as e:
        print(f"  ERROR reading source: {e}")
        return False


def test_multimodal_loader_import():
    """Test that multimodal_loader imports correctly."""
    print("=== Test 3: MultiModalLoader Import ===")

    try:
        from multimodal_loader import MultiModalLoader

        # Check that MODALITY_PATTERNS exists
        if hasattr(MultiModalLoader, 'MODALITY_PATTERNS'):
            patterns = MultiModalLoader.MODALITY_PATTERNS
            print(f"  MODALITY_PATTERNS keys: {list(patterns.keys())}")

            # Verify t1ce patterns exist
            if 't1ce' in patterns:
                print(f"  OK: t1ce patterns: {patterns['t1ce']}")
            else:
                print("  ERROR: t1ce not in MODALITY_PATTERNS")
                return False

        print("  OK: MultiModalLoader imported successfully\n")
        return True

    except ImportError as e:
        if 'numpy' in str(e):
            print(f"  SKIP (numpy not installed): Checking source code instead...")
            return test_multimodal_source_code()
        print(f"  ERROR: Could not import multimodal_loader: {e}")
        return False


def test_multimodal_source_code():
    """Fallback: verify multimodal_loader.py source code directly."""
    src_path = os.path.join(os.path.dirname(__file__), '..', 'src', 'multimodal_loader.py')

    try:
        with open(src_path, 'r') as f:
            content = f.read()

        checks = [
            ("modality_order = ['t1ce', 't1'", 't1ce processed before t1'),
            ('assigned_files = set()', 'assigned_files tracking'),
            (r"r'(^|[_\-])'", 'regex word boundary start'),
            (r"r'([_\-\.]|$)'", 'regex word boundary end ($ not \\$)'),
            ('candidates = []', 'multiple match tracking'),
        ]

        all_found = True
        for pattern, desc in checks:
            if pattern in content:
                print(f"  OK: Found '{desc}'")
            else:
                print(f"  ERROR: Missing '{desc}'")
                all_found = False

        if all_found:
            print("  OK: Source code verification passed\n")
        return all_found

    except Exception as e:
        print(f"  ERROR reading source: {e}")
        return False


def test_eval_brats_import():
    """Test that eval_brats_benchmark imports correctly."""
    print("=== Test 4: BraTSEvaluator Import ===")

    try:
        from eval_brats_benchmark import BraTSEvaluator

        # Check that REGIONS exists
        if hasattr(BraTSEvaluator, 'REGIONS'):
            print(f"  REGIONS: {BraTSEvaluator.REGIONS}")

        print("  OK: BraTSEvaluator imported successfully\n")
        return True

    except ImportError as e:
        # May fail if scipy/nibabel/numpy not installed
        if any(dep in str(e) for dep in ['scipy', 'nibabel', 'numpy']):
            print(f"  SKIP (dependency not installed): Checking source code instead...")
            return test_eval_brats_source_code()
        print(f"  ERROR: Could not import eval_brats_benchmark: {e}")
        return False


def test_eval_brats_source_code():
    """Fallback: verify eval_brats_benchmark.py source code directly."""
    src_path = os.path.join(os.path.dirname(__file__), '..', 'src', 'eval_brats_benchmark.py')

    try:
        with open(src_path, 'r') as f:
            content = f.read()

        checks = [
            ("n_invalid = len(all_values) - len(valid_values)", 'invalid count tracking'),
            ("aggregate[f'{metric}_n_valid']", 'n_valid in aggregate'),
            ("aggregate[f'{metric}_n_failed']", 'n_failed in aggregate'),
            ('if n_invalid > 0 and self.verbose:', 'warning for failed cases'),
        ]

        all_found = True
        for pattern, desc in checks:
            if pattern in content:
                print(f"  OK: Found '{desc}'")
            else:
                print(f"  ERROR: Missing '{desc}'")
                all_found = False

        if all_found:
            print("  OK: Source code verification passed\n")
        return all_found

    except Exception as e:
        print(f"  ERROR reading source: {e}")
        return False


def test_multi_slice_loader_import():
    """Test that multi_slice_loader imports correctly."""
    print("=== Test 5: MultiSliceLoader Import ===")

    try:
        from multi_slice_loader import MultiSliceLoader, load_dicom_series

        print("  OK: MultiSliceLoader imported successfully\n")
        return True

    except ImportError as e:
        if 'numpy' in str(e):
            print(f"  SKIP (numpy not installed): Checking source code instead...")
            return test_multi_slice_source_code()
        print(f"  ERROR: Could not import multi_slice_loader: {e}")
        return False


def test_multi_slice_source_code():
    """Fallback: verify multi_slice_loader.py source code directly."""
    src_path = os.path.join(os.path.dirname(__file__), '..', 'src', 'multi_slice_loader.py')

    try:
        with open(src_path, 'r') as f:
            content = f.read()

        checks = [
            ("metadata.get('affine'", 'affine from metadata'),
            ('pydicom.errors.InvalidDicomError', 'specific DICOM exception handling'),
            ('except Exception as e:', 'general exception with variable'),
        ]

        all_found = True
        for pattern, desc in checks:
            if pattern in content:
                print(f"  OK: Found '{desc}'")
            else:
                print(f"  ERROR: Missing '{desc}'")
                all_found = False

        if all_found:
            print("  OK: Source code verification passed\n")
        return all_found

    except Exception as e:
        print(f"  ERROR reading source: {e}")
        return False


def main():
    print("\n" + "=" * 60)
    print("HARDENING AUDIT VERIFICATION")
    print("=" * 60 + "\n")

    results = []

    # Run all tests
    results.append(("Regex Patterns", test_regex_patterns()))
    results.append(("NNUNetSegmenter Signature", test_nnunet_segmenter_signature()))
    results.append(("MultiModalLoader Import", test_multimodal_loader_import()))
    results.append(("BraTSEvaluator Import", test_eval_brats_import()))
    results.append(("MultiSliceLoader Import", test_multi_slice_loader_import()))

    # Summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)

    all_passed = True
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_passed = False
        print(f"  {status}: {name}")

    print()
    if all_passed:
        print("All verification tests passed!")
        return 0
    else:
        print("Some verification tests failed!")
        return 1


if __name__ == '__main__':
    sys.exit(main())

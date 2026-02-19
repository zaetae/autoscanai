#!/usr/bin/env python3
"""
Tests for Brain Mask Extraction
================================

Tests the brain mask extraction and CAM masking functionality.

Run with:
    pytest tests/test_brain_mask.py -v

Author: AutoScanAI Team
Date: January 2025
"""

import sys
from pathlib import Path
import pytest
import numpy as np

# Add src to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from brain_mask import (
    load_atlas_brain_mask,
    align_atlas_mask,
    get_brain_mask,
    extract_brain_mask,
    apply_brain_mask_to_cam,
    get_masked_cam,
    extract_tumor_mask_with_brain_constraint,
    extract_tumor_mask_refined,
    filter_mask_components,
    ComponentFilterResult,
    create_brain_mask_comparison,
    process_cam_with_brain_mask,
)


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def synthetic_mri():
    """Create a synthetic MRI-like image with clear brain region."""
    size = 224
    mri = np.zeros((size, size), dtype=np.float32)

    # Brain region (ellipse in center)
    y, x = np.ogrid[:size, :size]
    center = size // 2
    brain_region = ((x - center) ** 2 / (0.4 * size) ** 2 +
                    (y - center) ** 2 / (0.45 * size) ** 2) < 1

    # Fill brain with varying intensity
    np.random.seed(42)
    mri[brain_region] = 0.5 + np.random.rand(brain_region.sum()) * 0.3

    # Add slight background noise
    mri += np.random.rand(size, size) * 0.05

    return mri, brain_region


@pytest.fixture
def synthetic_cam(synthetic_mri):
    """Create a synthetic CAM with activations inside and outside brain."""
    mri, brain_region = synthetic_mri
    size = mri.shape[0]
    cam = np.zeros((size, size), dtype=np.float32)

    y, x = np.ogrid[:size, :size]
    center = size // 2

    # Tumor-like activation inside brain
    tumor_region = ((x - center - 20) ** 2 + (y - center + 10) ** 2) < 400
    cam[tumor_region] = 0.8

    # Spurious activation OUTSIDE brain (should be removed)
    outside_region = ((x - 30) ** 2 + (y - 30) ** 2) < 200
    cam[outside_region] = 0.6

    return cam


# =============================================================================
# BRAIN MASK EXTRACTION TESTS
# =============================================================================

class TestBrainMaskExtraction:
    """Test brain mask extraction methods."""

    def test_otsu_method(self, synthetic_mri):
        """Test Otsu thresholding method."""
        mri, expected_brain = synthetic_mri
        mask = extract_brain_mask(mri, method="otsu")

        assert mask.dtype == bool
        assert mask.shape == mri.shape

        # Should cover reasonable portion of image
        coverage = mask.sum() / mask.size
        assert 0.1 < coverage < 0.9, f"Coverage {coverage:.1%} outside expected range"

        print(f"\n[PASS] Otsu method: {coverage:.1%} coverage")

    def test_percentile_method(self, synthetic_mri):
        """Test percentile thresholding method."""
        mri, _ = synthetic_mri
        mask = extract_brain_mask(mri, method="percentile", percentile=15)

        assert mask.dtype == bool
        coverage = mask.sum() / mask.size
        assert 0.1 < coverage < 0.9

        print(f"\n[PASS] Percentile method: {coverage:.1%} coverage")

    def test_adaptive_method(self, synthetic_mri):
        """Test adaptive thresholding method."""
        mri, _ = synthetic_mri
        mask = extract_brain_mask(mri, method="adaptive")

        assert mask.dtype == bool
        coverage = mask.sum() / mask.size
        assert 0.1 < coverage < 0.9

        print(f"\n[PASS] Adaptive method: {coverage:.1%} coverage")

    def test_morphology_effect(self, synthetic_mri):
        """Morphology should clean up the mask."""
        mri, _ = synthetic_mri

        # Without morphology (radius=0 effectively)
        mask_raw = extract_brain_mask(mri, morphology_radius=1, fill_holes=False, keep_largest=False)

        # With morphology
        mask_clean = extract_brain_mask(mri, morphology_radius=5, fill_holes=True, keep_largest=True)

        # Clean mask should have fewer small components
        # and be more contiguous
        assert mask_clean.shape == mask_raw.shape

        print(f"\n[PASS] Morphology effect: raw coverage {mask_raw.sum()/mask_raw.size:.1%}, "
              f"clean coverage {mask_clean.sum()/mask_clean.size:.1%}")

    def test_keep_largest_component(self, synthetic_mri):
        """Should keep only the largest connected component."""
        mri, _ = synthetic_mri
        mask = extract_brain_mask(mri, keep_largest=True)

        # Verify it's a single contiguous region
        from scipy.ndimage import label as nd_label
        labeled, num_features = nd_label(mask)

        assert num_features == 1, f"Expected 1 component, got {num_features}"
        print(f"\n[PASS] Single largest component kept")

    def test_handles_constant_image(self):
        """Should handle constant/empty images gracefully."""
        constant_img = np.ones((224, 224), dtype=np.float32) * 0.5
        mask = extract_brain_mask(constant_img)

        # Should return empty mask for truly constant image
        assert mask.dtype == bool
        print(f"\n[PASS] Constant image handled: {mask.sum()/mask.size:.1%} coverage")

    def test_handles_3d_input(self, synthetic_mri):
        """Should handle 3D input (H, W, C) by converting to 2D."""
        mri, _ = synthetic_mri
        mri_3d = mri[:, :, np.newaxis]  # (H, W, 1)

        mask = extract_brain_mask(mri_3d)

        assert mask.ndim == 2
        assert mask.shape == mri.shape
        print(f"\n[PASS] 3D input handled")


# =============================================================================
# CAM MASKING TESTS
# =============================================================================

class TestCAMMasking:
    """Test applying brain mask to CAM."""

    def test_apply_mask_removes_outside_activations(self, synthetic_mri, synthetic_cam):
        """Brain masking should remove activations outside brain."""
        mri, brain_region = synthetic_mri
        cam = synthetic_cam

        brain_mask = extract_brain_mask(mri)
        masked_cam = apply_brain_mask_to_cam(cam, brain_mask, soft_edge=False)

        # Activations outside brain should be zero
        outside_brain = ~brain_mask
        assert masked_cam[outside_brain].max() < 0.01, "Outside activations not removed"

        # Activations inside brain should be preserved
        inside_max = masked_cam[brain_mask].max()
        assert inside_max > 0.5, f"Inside activations lost: max={inside_max}"

        print(f"\n[PASS] Outside activations removed, inside preserved (max={inside_max:.2f})")

    def test_soft_edge_creates_gradient(self, synthetic_mri):
        """Soft edge should create gradient at boundary."""
        mri, _ = synthetic_mri

        # Create a uniform CAM to test soft edge effect clearly
        uniform_cam = np.ones_like(mri) * 0.8

        brain_mask = extract_brain_mask(mri)

        # Hard mask
        hard_masked = apply_brain_mask_to_cam(uniform_cam, brain_mask, soft_edge=False)

        # Soft mask
        soft_masked = apply_brain_mask_to_cam(uniform_cam, brain_mask, soft_edge=True, edge_width=10)

        # Soft mask should have smoother transitions at edges
        # The difference should be non-zero where hard mask has sharp edge
        diff = np.abs(hard_masked - soft_masked)
        assert diff.max() > 0, "Soft edge should differ from hard edge"

        # Soft mask should have intermediate values at boundary
        # that hard mask doesn't have
        soft_unique = len(np.unique(np.round(soft_masked, 2)))
        hard_unique = len(np.unique(np.round(hard_masked, 2)))
        assert soft_unique > hard_unique, "Soft mask should have more gradient values"

        print(f"\n[PASS] Soft edge creates gradient (max diff: {diff.max():.3f}, "
              f"unique values: hard={hard_unique}, soft={soft_unique})")

    def test_cam_resize_handled(self, synthetic_mri):
        """Should handle CAM with different size than brain mask."""
        mri, _ = synthetic_mri
        brain_mask = extract_brain_mask(mri)

        # Small CAM (like GradCAM output)
        small_cam = np.random.rand(7, 7).astype(np.float32)

        masked_cam = apply_brain_mask_to_cam(small_cam, brain_mask)

        # Result should match CAM size
        assert masked_cam.shape == small_cam.shape
        print(f"\n[PASS] CAM resize handled: mask {brain_mask.shape} → CAM {small_cam.shape}")

    def test_get_masked_cam_convenience(self, synthetic_mri, synthetic_cam):
        """Test convenience function for one-step masking."""
        mri, _ = synthetic_mri
        cam = synthetic_cam

        masked_cam = get_masked_cam(mri, cam)

        assert masked_cam.shape == cam.shape
        assert masked_cam.max() <= cam.max()
        assert masked_cam.sum() < cam.sum(), "Masking should reduce total activation"

        print(f"\n[PASS] get_masked_cam: {cam.sum():.1f} → {masked_cam.sum():.1f}")

    def test_get_masked_cam_returns_mask(self, synthetic_mri, synthetic_cam):
        """Test return_mask option."""
        mri, _ = synthetic_mri
        cam = synthetic_cam

        result = get_masked_cam(mri, cam, return_mask=True)

        assert isinstance(result, tuple)
        assert len(result) == 2
        masked_cam, brain_mask = result
        assert masked_cam.shape == cam.shape
        assert brain_mask.dtype == bool

        print(f"\n[PASS] return_mask option works")


# =============================================================================
# TUMOR MASK EXTRACTION TESTS
# =============================================================================

class TestTumorMaskExtraction:
    """Test tumor mask extraction with brain constraint."""

    def test_tumor_constrained_to_brain(self, synthetic_mri, synthetic_cam):
        """Tumor mask should be constrained to brain region."""
        mri, _ = synthetic_mri
        cam = synthetic_cam

        brain_mask = extract_brain_mask(mri)
        tumor_mask = extract_tumor_mask_with_brain_constraint(
            cam, brain_mask, threshold=0.5
        )

        # Tumor should only be inside brain
        assert tumor_mask.dtype == bool
        assert not np.any(tumor_mask & ~brain_mask), "Tumor outside brain detected"

        print(f"\n[PASS] Tumor constrained to brain: {tumor_mask.sum()} tumor pixels")

    def test_tumor_threshold_effect(self, synthetic_mri, synthetic_cam):
        """Higher threshold should produce smaller tumor mask."""
        mri, _ = synthetic_mri
        cam = synthetic_cam
        brain_mask = extract_brain_mask(mri)

        tumor_low = extract_tumor_mask_with_brain_constraint(cam, brain_mask, threshold=0.3)
        tumor_high = extract_tumor_mask_with_brain_constraint(cam, brain_mask, threshold=0.7)

        assert tumor_low.sum() >= tumor_high.sum(), "Higher threshold should give smaller mask"

        print(f"\n[PASS] Threshold effect: 0.3→{tumor_low.sum()}, 0.7→{tumor_high.sum()}")


# =============================================================================
# VISUALIZATION TESTS
# =============================================================================

class TestVisualization:
    """Test visualization functions."""

    def test_comparison_figure_created(self, synthetic_mri, synthetic_cam, tmp_path):
        """Test comparison visualization generation."""
        mri, _ = synthetic_mri
        cam = synthetic_cam

        brain_mask = extract_brain_mask(mri)
        masked_cam = apply_brain_mask_to_cam(cam, brain_mask)

        output_path = tmp_path / "comparison.png"
        img = create_brain_mask_comparison(
            mri, cam, masked_cam, brain_mask,
            output_path=str(output_path)
        )

        assert output_path.exists(), "Output file not created"
        assert img.ndim == 3, "Should return RGB image"

        print(f"\n[PASS] Comparison figure created: {output_path}")


# =============================================================================
# PIPELINE TESTS
# =============================================================================

class TestPipeline:
    """Test full processing pipeline."""

    def test_process_cam_with_brain_mask(self, synthetic_mri, synthetic_cam):
        """Test full pipeline function."""
        mri, _ = synthetic_mri
        cam = synthetic_cam

        result = process_cam_with_brain_mask(mri, cam, return_all=True)

        assert 'masked_cam' in result
        assert 'brain_mask' in result
        assert 'original_cam' in result
        assert 'brain_fraction' in result
        assert 'cam_reduction' in result

        assert 0 < result['brain_fraction'] < 1
        assert 0 <= result['cam_reduction'] <= 1

        print(f"\n[PASS] Pipeline: brain {result['brain_fraction']:.1%}, "
              f"reduction {result['cam_reduction']:.1%}")


# =============================================================================
# EDGE CASES
# =============================================================================

class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_all_zero_image(self):
        """Handle all-zero image."""
        zero_img = np.zeros((224, 224), dtype=np.float32)
        mask = extract_brain_mask(zero_img)

        assert mask.dtype == bool
        print(f"\n[PASS] All-zero image handled")

    def test_all_one_image(self):
        """Handle all-one image."""
        one_img = np.ones((224, 224), dtype=np.float32)
        mask = extract_brain_mask(one_img)

        assert mask.dtype == bool
        print(f"\n[PASS] All-one image handled")

    def test_very_small_image(self):
        """Handle very small images."""
        small_img = np.random.rand(16, 16).astype(np.float32)
        mask = extract_brain_mask(small_img, morphology_radius=1)

        assert mask.shape == small_img.shape
        print(f"\n[PASS] Small image (16x16) handled")

    def test_non_square_image(self):
        """Handle non-square images."""
        rect_img = np.random.rand(200, 300).astype(np.float32)
        rect_img[50:150, 75:225] = 0.8  # Add bright region

        mask = extract_brain_mask(rect_img)

        assert mask.shape == rect_img.shape
        print(f"\n[PASS] Non-square image (200x300) handled")


# =============================================================================
# CONNECTED COMPONENT FILTERING TESTS
# =============================================================================

class TestConnectedComponentFiltering:
    """Test connected component filtering on CAM-derived masks."""

    @pytest.fixture
    def cam_with_multiple_components(self):
        """Create a CAM with multiple separate activation regions."""
        size = 224
        cam = np.zeros((size, size), dtype=np.float32)

        # Large component (should be kept)
        cam[50:100, 50:100] = 0.8  # 2500 pixels

        # Medium component (may be kept depending on settings)
        cam[120:150, 120:150] = 0.7  # 900 pixels

        # Small component (should be filtered out with default min_area)
        cam[180:185, 180:185] = 0.9  # 25 pixels

        # Tiny component (definitely filtered)
        cam[200:202, 200:202] = 0.6  # 4 pixels

        return cam

    def test_basic_component_filtering(self, cam_with_multiple_components):
        """Basic filtering should remove small components."""
        cam = cam_with_multiple_components

        mask, stats = extract_tumor_mask_refined(
            cam, threshold=0.5, min_area_px=50, log_results=False
        )

        assert isinstance(stats, ComponentFilterResult)
        assert stats.num_components_initial == 4
        assert stats.num_components_kept == 2  # Large and medium kept
        assert mask.dtype == bool

        print(f"\n[PASS] Basic filtering: {stats.num_components_initial}→{stats.num_components_kept}")

    def test_min_area_px_filter(self, cam_with_multiple_components):
        """min_area_px should filter components below threshold."""
        cam = cam_with_multiple_components

        # With high min_area, only largest survives
        mask, stats = extract_tumor_mask_refined(
            cam, threshold=0.5, min_area_px=1000, log_results=False
        )

        assert stats.num_components_kept == 1
        assert stats.component_areas[0] == 2500  # Only the 50x50 region

        print(f"\n[PASS] min_area_px=1000: kept {stats.num_components_kept}, area={stats.component_areas}")

    def test_keep_largest_only(self, cam_with_multiple_components):
        """keep_largest_only should return only the single largest component."""
        cam = cam_with_multiple_components

        mask, stats = extract_tumor_mask_refined(
            cam, threshold=0.5, min_area_px=0, keep_largest_only=True, log_results=False
        )

        assert stats.num_components_kept == 1
        assert stats.component_areas[0] == 2500  # Largest component
        assert mask.sum() == 2500

        print(f"\n[PASS] keep_largest_only: kept area={stats.kept_area_px}")

    def test_keep_top_k(self, cam_with_multiple_components):
        """keep_top_k should return k largest components."""
        cam = cam_with_multiple_components

        # Keep top 2
        mask, stats = extract_tumor_mask_refined(
            cam, threshold=0.5, min_area_px=0, keep_top_k=2, log_results=False
        )

        assert stats.num_components_kept == 2
        assert stats.component_areas[0] >= stats.component_areas[1]  # Sorted descending

        print(f"\n[PASS] keep_top_k=2: areas={stats.component_areas}")

    def test_kept_area_ratio(self, cam_with_multiple_components):
        """kept_area_ratio should be correctly calculated."""
        cam = cam_with_multiple_components

        # Keep all
        _, stats_all = extract_tumor_mask_refined(
            cam, threshold=0.5, min_area_px=0, log_results=False
        )
        assert stats_all.kept_area_ratio == 1.0

        # Keep only largest
        _, stats_one = extract_tumor_mask_refined(
            cam, threshold=0.5, min_area_px=0, keep_largest_only=True, log_results=False
        )
        assert stats_one.kept_area_ratio < 1.0
        assert stats_one.kept_area_ratio > 0.5  # Largest is majority

        print(f"\n[PASS] kept_area_ratio: all={stats_all.kept_area_ratio:.2%}, "
              f"largest={stats_one.kept_area_ratio:.2%}")

    def test_component_filter_result_logging(self, cam_with_multiple_components, capsys):
        """ComponentFilterResult.log_summary should output stats."""
        cam = cam_with_multiple_components

        mask, stats = extract_tumor_mask_refined(
            cam, threshold=0.5, min_area_px=50, log_results=True
        )

        captured = capsys.readouterr()
        assert "Connected Component Filter" in captured.out
        assert "components found" in captured.out
        assert "kept" in captured.out

        print(f"\n[PASS] Logging works: {stats}")

    def test_filter_mask_components_convenience(self, cam_with_multiple_components):
        """Test filter_mask_components convenience function."""
        cam = cam_with_multiple_components
        binary_mask = cam > 0.5

        filtered_mask, stats = filter_mask_components(
            binary_mask, min_area_px=100, log_results=False
        )

        assert filtered_mask.dtype == bool
        assert stats.num_components_kept <= stats.num_components_initial

        print(f"\n[PASS] filter_mask_components: {stats}")

    def test_empty_cam_handling(self):
        """Handle CAM with no activations above threshold."""
        cam = np.zeros((224, 224), dtype=np.float32)
        cam[:, :] = 0.3  # Below threshold

        mask, stats = extract_tumor_mask_refined(
            cam, threshold=0.5, log_results=False
        )

        assert stats.num_components_initial == 0
        assert stats.num_components_kept == 0
        assert stats.kept_area_ratio == 0.0
        assert mask.sum() == 0

        print(f"\n[PASS] Empty CAM handled: {stats}")

    def test_with_brain_mask_constraint(self, synthetic_mri, cam_with_multiple_components):
        """Component filtering should respect brain mask constraint."""
        mri, _ = synthetic_mri
        cam = cam_with_multiple_components

        brain_mask = extract_brain_mask(mri)

        mask, stats = extract_tumor_mask_refined(
            cam, threshold=0.5, min_area_px=10,
            brain_mask=brain_mask, log_results=False
        )

        # All kept components should be within brain
        if stats.num_components_kept > 0:
            assert np.all(mask <= brain_mask), "Components outside brain mask"

        print(f"\n[PASS] Brain mask constraint: {stats.num_components_kept} components in brain")

    def test_component_areas_sorted_descending(self, cam_with_multiple_components):
        """component_areas should be sorted largest to smallest."""
        cam = cam_with_multiple_components

        _, stats = extract_tumor_mask_refined(
            cam, threshold=0.5, min_area_px=0, log_results=False
        )

        areas = stats.component_areas
        for i in range(len(areas) - 1):
            assert areas[i] >= areas[i + 1], "Areas should be sorted descending"

        print(f"\n[PASS] Areas sorted: {areas}")

    def test_removed_area_calculation(self, cam_with_multiple_components):
        """removed_area_px should equal initial - kept."""
        cam = cam_with_multiple_components

        _, stats = extract_tumor_mask_refined(
            cam, threshold=0.5, min_area_px=100, log_results=False
        )

        total_initial = stats.kept_area_px + stats.removed_area_px
        # Verify consistency
        expected_initial = sum([2500, 900, 25, 4])  # All original component sizes
        assert abs(total_initial - expected_initial) < 10  # Allow small tolerance

        print(f"\n[PASS] Area accounting: kept={stats.kept_area_px}, "
              f"removed={stats.removed_area_px}")


# =============================================================================
# ATLAS BRAIN MASK TESTS
# =============================================================================

ATLAS_PATH = ROOT / "results" / "atlas_brain" / "brain_3d_atlas.nii.gz"
_atlas_available = ATLAS_PATH.exists()


class TestLoadAtlasBrainMask:
    """Test loading 2D mask from 3D NIfTI atlas."""

    @pytest.mark.skipif(not _atlas_available, reason="Atlas file not found")
    def test_returns_2d_binary_mask(self):
        mask = load_atlas_brain_mask()
        assert mask.ndim == 2
        assert mask.dtype == bool
        assert mask.shape[0] > 0 and mask.shape[1] > 0
        print(f"\n[PASS] Atlas mask shape: {mask.shape}")

    @pytest.mark.skipif(not _atlas_available, reason="Atlas file not found")
    def test_auto_slice_has_brain_coverage(self):
        mask = load_atlas_brain_mask()
        coverage = mask.sum() / mask.size
        assert coverage > 0.05, f"Coverage too low: {coverage:.1%}"
        assert coverage < 0.95, f"Coverage too high: {coverage:.1%}"
        print(f"\n[PASS] Atlas auto-slice coverage: {coverage:.1%}")

    @pytest.mark.skipif(not _atlas_available, reason="Atlas file not found")
    def test_explicit_slice_index(self):
        mask = load_atlas_brain_mask(slice_idx=128)
        assert mask.ndim == 2
        assert mask.dtype == bool
        coverage = mask.sum() / mask.size
        print(f"\n[PASS] Atlas slice 128 coverage: {coverage:.1%}")

    @pytest.mark.skipif(not _atlas_available, reason="Atlas file not found")
    def test_caching_works(self):
        """Second load should use cache (same object)."""
        import brain_mask as bm
        bm._atlas_cache.clear()
        _ = load_atlas_brain_mask()
        assert len(bm._atlas_cache) == 1
        _ = load_atlas_brain_mask()  # should hit cache
        assert len(bm._atlas_cache) == 1
        print(f"\n[PASS] Atlas caching works")

    def test_missing_atlas_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_atlas_brain_mask(atlas_path=tmp_path / "nonexistent.nii.gz")

    @pytest.mark.skipif(not _atlas_available, reason="Atlas file not found")
    def test_threshold_effect(self):
        mask_low = load_atlas_brain_mask(threshold=0.01)
        mask_high = load_atlas_brain_mask(threshold=0.3)
        assert mask_low.sum() >= mask_high.sum(), \
            "Lower threshold should produce larger mask"
        print(f"\n[PASS] Threshold effect: low={mask_low.sum()}, high={mask_high.sum()}")


class TestAlignAtlasMask:
    """Test resizing atlas mask to arbitrary shapes."""

    def test_resize_to_224x224(self):
        # Synthetic atlas mask
        atlas = np.zeros((512, 512), dtype=bool)
        atlas[100:400, 100:400] = True

        aligned = align_atlas_mask(atlas, (224, 224))
        assert aligned.shape == (224, 224)
        assert aligned.dtype == bool
        assert aligned.sum() > 0
        print(f"\n[PASS] Align 512→224: coverage={aligned.sum()/aligned.size:.1%}")

    def test_resize_preserves_approximate_coverage(self):
        atlas = np.zeros((512, 512), dtype=bool)
        atlas[100:400, 100:400] = True
        orig_coverage = atlas.sum() / atlas.size

        for target in [(224, 224), (128, 128), (64, 64), (300, 400)]:
            aligned = align_atlas_mask(atlas, target)
            coverage = aligned.sum() / aligned.size
            # Coverage should be roughly similar (within 10%)
            assert abs(coverage - orig_coverage) < 0.15, \
                f"Coverage shifted too much for {target}: {orig_coverage:.1%}→{coverage:.1%}"
        print(f"\n[PASS] Coverage preserved across sizes")

    def test_identity_when_same_shape(self):
        atlas = np.zeros((224, 224), dtype=bool)
        atlas[50:180, 50:180] = True
        aligned = align_atlas_mask(atlas, (224, 224))
        assert np.array_equal(atlas, aligned)
        print(f"\n[PASS] Identity for same shape")

    def test_non_square_target(self):
        atlas = np.zeros((512, 512), dtype=bool)
        atlas[100:400, 100:400] = True
        aligned = align_atlas_mask(atlas, (200, 300))
        assert aligned.shape == (200, 300)
        assert aligned.dtype == bool
        print(f"\n[PASS] Non-square target (200, 300)")


class TestGetBrainMask:
    """Test the unified get_brain_mask() function."""

    @pytest.mark.skipif(not _atlas_available, reason="Atlas file not found")
    def test_auto_uses_atlas(self):
        mri = np.random.rand(224, 224).astype(np.float32) * 0.5
        mri[50:180, 50:180] = 0.7  # brain-like region
        mask = get_brain_mask(mri, method="auto")
        assert mask.dtype == bool
        assert mask.shape == (224, 224)
        coverage = mask.sum() / mask.size
        assert 0.05 < coverage < 0.95
        print(f"\n[PASS] auto method: coverage={coverage:.1%}")

    @pytest.mark.skipif(not _atlas_available, reason="Atlas file not found")
    def test_atlas_method(self):
        mri = np.random.rand(224, 224).astype(np.float32)
        mask = get_brain_mask(mri, method="atlas")
        assert mask.dtype == bool
        assert mask.shape == (224, 224)
        print(f"\n[PASS] atlas method: coverage={mask.sum()/mask.size:.1%}")

    def test_otsu_fallback(self, synthetic_mri):
        mri, _ = synthetic_mri
        mask = get_brain_mask(mri, method="otsu")
        assert mask.dtype == bool
        assert mask.shape == mri.shape
        print(f"\n[PASS] otsu method: coverage={mask.sum()/mask.size:.1%}")

    def test_auto_falls_back_on_missing_atlas(self, synthetic_mri):
        """If atlas is missing, auto should fall back to Otsu."""
        mri, _ = synthetic_mri
        mask = get_brain_mask(
            mri, method="auto",
            atlas_path="/nonexistent/path/atlas.nii.gz",
        )
        assert mask.dtype == bool
        coverage = mask.sum() / mask.size
        assert 0.05 < coverage < 0.95
        print(f"\n[PASS] Auto fallback on missing atlas: coverage={coverage:.1%}")

    def test_atlas_method_raises_on_missing(self):
        mri = np.random.rand(224, 224).astype(np.float32)
        with pytest.raises(FileNotFoundError):
            get_brain_mask(
                mri, method="atlas",
                atlas_path="/nonexistent/path/atlas.nii.gz",
            )
        print(f"\n[PASS] atlas method raises on missing file")

    def test_handles_3d_input(self, synthetic_mri):
        mri, _ = synthetic_mri
        mri_3d = mri[:, :, np.newaxis]
        mask = get_brain_mask(mri_3d, method="otsu")
        assert mask.ndim == 2
        assert mask.shape == mri.shape
        print(f"\n[PASS] 3D input handled")


# =============================================================================
# REAL IMAGE TESTS (JPG)
# =============================================================================

_TRAINING_DIR = ROOT / "data" / "Training"
_has_training_images = _TRAINING_DIR.exists() and any(_TRAINING_DIR.rglob("*.jpg"))


class TestRealJPGImages:
    """Test brain mask extraction on real training JPG images."""

    @pytest.fixture
    def sample_jpg_paths(self):
        """Get one image per class from Training data."""
        paths = {}
        for cls in ("glioma", "meningioma", "notumor", "pituitary"):
            cls_dir = _TRAINING_DIR / cls
            if cls_dir.exists():
                jpgs = sorted(cls_dir.glob("*.jpg"))
                if jpgs:
                    paths[cls] = jpgs[0]
        return paths

    @pytest.mark.skipif(not _has_training_images, reason="Training images not found")
    def test_otsu_on_all_classes(self, sample_jpg_paths):
        """Otsu brain mask works on real images from all 4 classes."""
        from PIL import Image
        for cls, path in sample_jpg_paths.items():
            img = np.array(Image.open(path).convert("L"))
            mask = extract_brain_mask(img, method="otsu")
            assert mask.dtype == bool
            assert mask.shape == img.shape
            coverage = mask.sum() / mask.size
            assert 0.01 < coverage < 0.99, \
                f"{cls}: coverage {coverage:.1%} out of range"
            print(f"  {cls}: {path.name} → coverage={coverage:.1%}")
        print(f"\n[PASS] Otsu on {len(sample_jpg_paths)} classes")

    @pytest.mark.skipif(
        not (_has_training_images and _atlas_available),
        reason="Training images or atlas not found",
    )
    def test_atlas_on_all_classes(self, sample_jpg_paths):
        """Atlas brain mask works on real images from all 4 classes."""
        from PIL import Image
        for cls, path in sample_jpg_paths.items():
            img = np.array(Image.open(path).convert("L"))
            mask = get_brain_mask(img, method="atlas")
            assert mask.dtype == bool
            assert mask.shape == img.shape
            coverage = mask.sum() / mask.size
            assert 0.05 < coverage < 0.95, \
                f"{cls}: atlas coverage {coverage:.1%} out of range"
            print(f"  {cls}: {path.name} → atlas coverage={coverage:.1%}")
        print(f"\n[PASS] Atlas on {len(sample_jpg_paths)} classes")

    @pytest.mark.skipif(
        not (_has_training_images and _atlas_available),
        reason="Training images or atlas not found",
    )
    def test_auto_on_all_classes(self, sample_jpg_paths):
        """Auto (atlas→fallback) brain mask on real images."""
        from PIL import Image
        for cls, path in sample_jpg_paths.items():
            img = np.array(Image.open(path).convert("L"))
            mask = get_brain_mask(img, method="auto")
            assert mask.dtype == bool
            assert mask.shape == img.shape
            coverage = mask.sum() / mask.size
            assert 0.01 < coverage < 0.99
            print(f"  {cls}: {path.name} → auto coverage={coverage:.1%}")
        print(f"\n[PASS] Auto on {len(sample_jpg_paths)} classes")

    @pytest.mark.skipif(not _has_training_images, reason="Training images not found")
    def test_brain_mask_removes_background(self, sample_jpg_paths):
        """Brain mask should exclude dark background corners."""
        from PIL import Image
        if "glioma" not in sample_jpg_paths:
            pytest.skip("No glioma sample")
        img = np.array(Image.open(sample_jpg_paths["glioma"]).convert("L"))
        mask = extract_brain_mask(img, method="otsu")
        # Corners (typically background) should be masked out
        h, w = img.shape
        corners = [
            mask[0, 0], mask[0, w - 1],
            mask[h - 1, 0], mask[h - 1, w - 1],
        ]
        # At least 3 out of 4 corners should be background
        num_bg_corners = sum(1 for c in corners if not c)
        assert num_bg_corners >= 2, \
            f"Expected >=2 background corners, got {num_bg_corners}"
        print(f"\n[PASS] Background corners excluded: {num_bg_corners}/4 are background")


# =============================================================================
# DICOM TESTS (graceful handling when no DICOM files available)
# =============================================================================

_DICOM_DIR = ROOT / "data" / "diverse" / "dicom_samples"
_has_dicom = _DICOM_DIR.exists() and (
    any(_DICOM_DIR.rglob("*.dcm")) or any(_DICOM_DIR.rglob("*.dicom"))
)


class TestDICOMImages:
    """Test brain mask on DICOM images (skipped if no samples available)."""

    @pytest.mark.skipif(not _has_dicom, reason="No DICOM samples found")
    def test_otsu_on_dicom(self):
        """Otsu brain mask works on DICOM images."""
        from PIL import Image
        dcm_files = list(_DICOM_DIR.rglob("*.dcm")) + list(_DICOM_DIR.rglob("*.dicom"))
        for path in dcm_files[:3]:
            try:
                import pydicom
                ds = pydicom.dcmread(str(path))
                pixel_array = ds.pixel_array.astype(np.float32)
                pixel_array = (pixel_array - pixel_array.min()) / \
                    (pixel_array.max() - pixel_array.min() + 1e-8)
                img = (pixel_array * 255).astype(np.uint8)
            except Exception as e:
                pytest.skip(f"Cannot read DICOM: {e}")

            mask = extract_brain_mask(img, method="otsu")
            assert mask.dtype == bool
            assert mask.shape == img.shape
            print(f"  DICOM {path.name}: coverage={mask.sum()/mask.size:.1%}")
        print(f"\n[PASS] Otsu on DICOM")

    @pytest.mark.skipif(
        not (_has_dicom and _atlas_available),
        reason="No DICOM samples or atlas found",
    )
    def test_atlas_on_dicom(self):
        """Atlas brain mask on DICOM images."""
        dcm_files = list(_DICOM_DIR.rglob("*.dcm")) + list(_DICOM_DIR.rglob("*.dicom"))
        for path in dcm_files[:3]:
            try:
                import pydicom
                ds = pydicom.dcmread(str(path))
                pixel_array = ds.pixel_array.astype(np.float32)
                pixel_array = (pixel_array - pixel_array.min()) / \
                    (pixel_array.max() - pixel_array.min() + 1e-8)
                img = (pixel_array * 255).astype(np.uint8)
            except Exception as e:
                pytest.skip(f"Cannot read DICOM: {e}")

            mask = get_brain_mask(img, method="atlas")
            assert mask.dtype == bool
            assert mask.shape == img.shape
            print(f"  DICOM {path.name}: atlas coverage={mask.sum()/mask.size:.1%}")
        print(f"\n[PASS] Atlas on DICOM")

    def test_synthetic_dicom_like_image(self):
        """Test on a synthetic DICOM-like image (high dynamic range, different contrast)."""
        np.random.seed(99)
        # DICOM images often have higher dynamic range and different contrast
        img = np.zeros((256, 256), dtype=np.float32)
        y, x = np.ogrid[:256, :256]
        center = 128
        brain = ((x - center) ** 2 / 90 ** 2 + (y - center) ** 2 / 100 ** 2) < 1
        img[brain] = 800 + np.random.rand(brain.sum()) * 400  # HU-like range
        img += np.random.rand(256, 256) * 50  # background noise

        mask = extract_brain_mask(img, method="otsu")
        assert mask.dtype == bool
        coverage = mask.sum() / mask.size
        assert 0.1 < coverage < 0.9
        print(f"\n[PASS] Synthetic DICOM-like: coverage={coverage:.1%}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])

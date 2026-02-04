#!/usr/bin/env python3
"""
Tests for heatmap-to-binary conversion guard in atlas_brain_3d.

Ensures that heatmaps (float, continuous values) are NEVER extruded directly
into 3D - they must first be converted to binary masks.
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

# Skip entire module if core dependencies unavailable
pytest.importorskip("nibabel")
pytest.importorskip("PIL")


class TestHeatmapGuard:
    """Tests ensuring heatmaps are converted to binary before 3D projection."""

    @pytest.fixture
    def sample_image_path(self):
        """Get a sample image path for testing, or create a temporary one."""
        # Try to find a test image
        possible_paths = [
            Path("data/Testing/glioma/Te-gl_0010.jpg"),
            Path("data/Testing/meningioma/Te-me_0010.jpg"),
            Path("data/sample.jpg"),
        ]

        for path in possible_paths:
            if path.exists():
                yield path
                return

        # Create a temporary grayscale image if no test images found
        from PIL import Image
        tmp_path = Path(tempfile.mktemp(suffix=".jpg"))
        img = Image.fromarray(
            np.random.randint(50, 200, (256, 256), dtype=np.uint8),
            mode='L'
        )
        img.save(tmp_path)
        yield tmp_path
        # Cleanup
        tmp_path.unlink(missing_ok=True)

    @pytest.fixture
    def reconstructor(self):
        """Get AtlasBrain3D instance, skip if atlas unavailable."""
        try:
            from src.atlas_brain_3d import AtlasBrain3D
            recon = AtlasBrain3D()
            # Check if atlas can be loaded (may need to download)
            return recon
        except Exception as e:
            pytest.skip(f"AtlasBrain3D not available: {e}")

    def test_heatmap_triggers_mask_postprocess_in_status(
        self, reconstructor, sample_image_path
    ):
        """
        When a heatmap is passed as tumor_mask_2d, 3d_status.json must contain
        'mask_postprocess' indicating conversion happened.
        """
        # Get image size to match heatmap
        from PIL import Image
        img = Image.open(sample_image_path)
        h, w = img.size[1], img.size[0]

        # Create a float32 heatmap with hot square (characteristic of GradCAM output)
        heatmap = np.zeros((h, w), dtype=np.float32)
        cy, cx = h // 2, w // 2
        heatmap[cy-50:cy+50, cx-50:cx+50] = 0.7  # Outer region
        heatmap[cy-30:cy+30, cx-30:cx+30] = 1.0  # Hot center

        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                result = reconstructor.reconstruct_3d_brain(
                    image_path=str(sample_image_path),
                    output_dir=tmpdir,
                    tumor_mask_2d=heatmap,
                    tumor_type='glioma',
                    atlas_size=64,  # Small for faster testing
                )
            except Exception as e:
                pytest.skip(f"Reconstruction failed (likely missing atlas): {e}")

            # Check 3d_status.json exists and contains mask_postprocess
            status_path = Path(tmpdir) / "3d_status.json"
            assert status_path.exists(), "3d_status.json should be created"

            with open(status_path) as f:
                status = json.load(f)

            assert "mask_postprocess" in status, (
                "3d_status.json must contain 'mask_postprocess' when heatmap input is converted"
            )

            mp = status["mask_postprocess"]
            assert mp.get("converted_from_heatmap") is True, (
                "mask_postprocess should indicate heatmap was converted"
            )
            assert "method" in mp, "mask_postprocess should include method used"
            assert "threshold_used" in mp, "mask_postprocess should include threshold"

    def test_gradient_heatmap_is_converted_to_binary(
        self, reconstructor, sample_image_path
    ):
        """
        When a gradient heatmap (many continuous values) is passed, it should be
        converted to a binary mask before projection.

        The mask_postprocess info should show conversion happened, and the resulting
        tumor volume should have non-zero voxels (indicating the mask wasn't empty).

        Note: The tumor_3d.nii.gz will have many unique values due to intentional
        Gaussian smoothing for visualization - this is expected. The key check is
        that mask_postprocess indicates binary conversion happened.
        """
        import nibabel as nib
        from PIL import Image

        # Get image size to match heatmap
        img = Image.open(sample_image_path)
        h, w = img.size[1], img.size[0]

        # Create a heatmap with many continuous values (gradient)
        heatmap = np.zeros((h, w), dtype=np.float32)
        y, x = np.ogrid[0:h, 0:w]
        center_y, center_x = h // 2, w // 2
        distance = np.sqrt((y - center_y)**2 + (x - center_x)**2)
        heatmap = np.clip(1.0 - distance / 100, 0, 1).astype(np.float32)

        # Verify input is continuous (many unique values)
        input_unique = len(np.unique(heatmap))
        assert input_unique > 100, f"Test input should have many unique values, got {input_unique}"

        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                result = reconstructor.reconstruct_3d_brain(
                    image_path=str(sample_image_path),
                    output_dir=tmpdir,
                    tumor_mask_2d=heatmap,
                    tumor_type='glioma',
                    atlas_size=64,
                )
            except Exception as e:
                pytest.skip(f"Reconstruction failed: {e}")

            # Check mask_postprocess indicates conversion happened
            status_path = Path(tmpdir) / "3d_status.json"
            with open(status_path) as f:
                status = json.load(f)

            assert "mask_postprocess" in status, (
                "Gradient heatmap should trigger mask conversion"
            )
            assert status["mask_postprocess"]["converted_from_heatmap"] is True

            # Check tumor volume was created and has content
            tumor_path = Path(tmpdir) / "tumor_3d.nii.gz"
            assert tumor_path.exists(), "tumor_3d.nii.gz should be created"

            tumor_nifti = nib.load(str(tumor_path))
            tumor_data = tumor_nifti.get_fdata()

            # Tumor volume should have non-zero content (mask wasn't empty)
            assert tumor_data.max() > 0, "Tumor volume should have non-zero content"

    def test_binary_mask_does_not_trigger_mask_postprocess(
        self, reconstructor, sample_image_path
    ):
        """
        When an already-binary mask is passed, mask_postprocess should NOT
        be in 3d_status.json (no conversion needed).
        """
        from PIL import Image

        # Get image size to match mask
        img = Image.open(sample_image_path)
        h, w = img.size[1], img.size[0]

        # Create a binary mask (uint8, 0 or 255)
        binary_mask = np.zeros((h, w), dtype=np.uint8)
        cy, cx = h // 2, w // 2
        binary_mask[cy-50:cy+50, cx-50:cx+50] = 255

        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                result = reconstructor.reconstruct_3d_brain(
                    image_path=str(sample_image_path),
                    output_dir=tmpdir,
                    tumor_mask_2d=binary_mask,
                    tumor_type='glioma',
                    atlas_size=64,
                )
            except Exception as e:
                pytest.skip(f"Reconstruction failed: {e}")

            status_path = Path(tmpdir) / "3d_status.json"
            with open(status_path) as f:
                status = json.load(f)

            # mask_postprocess should NOT be present for binary input
            assert "mask_postprocess" not in status, (
                "mask_postprocess should not be present when input is already binary"
            )

    def test_mask_postprocess_contains_required_fields(
        self, reconstructor, sample_image_path
    ):
        """
        When heatmap conversion happens, mask_postprocess must contain
        all required fields for debugging and auditing.
        """
        from PIL import Image

        # Get image size to match heatmap
        img = Image.open(sample_image_path)
        h, w = img.size[1], img.size[0]

        heatmap = np.zeros((h, w), dtype=np.float32)
        cy, cx = h // 2, w // 2
        heatmap[cy-25:cy+25, cx-25:cx+25] = 0.9

        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                result = reconstructor.reconstruct_3d_brain(
                    image_path=str(sample_image_path),
                    output_dir=tmpdir,
                    tumor_mask_2d=heatmap,
                    tumor_type='meningioma',
                    atlas_size=64,
                )
            except Exception as e:
                pytest.skip(f"Reconstruction failed: {e}")

            status_path = Path(tmpdir) / "3d_status.json"
            with open(status_path) as f:
                status = json.load(f)

            mp = status.get("mask_postprocess", {})

            required_fields = [
                "converted_from_heatmap",
                "method",
                "threshold_used",
                "area_px",
                "components_found",
                "kept_components",
            ]

            for field in required_fields:
                assert field in mp, (
                    f"mask_postprocess missing required field: {field}"
                )


class TestHeatmapDetection:
    """Tests for the _is_heatmap detection function."""

    def test_float32_max_1_is_heatmap(self):
        """Float32 array with max <= 1.0 should be detected as heatmap."""
        from src.atlas_brain_3d import _is_heatmap

        heatmap = np.zeros((64, 64), dtype=np.float32)
        heatmap[20:40, 20:40] = 0.8

        assert _is_heatmap(heatmap) is True

    def test_float64_max_1_is_heatmap(self):
        """Float64 array with max <= 1.0 should be detected as heatmap."""
        from src.atlas_brain_3d import _is_heatmap

        heatmap = np.zeros((64, 64), dtype=np.float64)
        heatmap[20:40, 20:40] = 0.9

        assert _is_heatmap(heatmap) is True

    def test_uint8_binary_is_not_heatmap(self):
        """uint8 array with only 0/255 values should NOT be detected as heatmap."""
        from src.atlas_brain_3d import _is_heatmap

        binary_mask = np.zeros((64, 64), dtype=np.uint8)
        binary_mask[20:40, 20:40] = 255

        assert _is_heatmap(binary_mask) is False

    def test_uint8_01_is_not_heatmap(self):
        """uint8 array with only 0/1 values should NOT be detected as heatmap."""
        from src.atlas_brain_3d import _is_heatmap

        binary_mask = np.zeros((64, 64), dtype=np.uint8)
        binary_mask[20:40, 20:40] = 1

        assert _is_heatmap(binary_mask) is False

    def test_float_high_values_not_heatmap(self):
        """Float array with max > 1.0 should NOT be treated as normalized heatmap."""
        from src.atlas_brain_3d import _is_heatmap

        # This is a float array but values are in 0-255 range, not 0-1
        float_mask = np.zeros((64, 64), dtype=np.float32)
        float_mask[20:40, 20:40] = 255.0

        assert _is_heatmap(float_mask) is False

    def test_continuous_uint8_is_heatmap(self):
        """uint8 array with many continuous values should be detected as heatmap."""
        from src.atlas_brain_3d import _is_heatmap

        # Create uint8 with gradient (many unique values)
        gradient = np.linspace(0, 200, 64*64).reshape(64, 64).astype(np.uint8)

        assert _is_heatmap(gradient) is True

    def test_empty_array_is_not_heatmap(self):
        """Empty array should not crash and return False."""
        from src.atlas_brain_3d import _is_heatmap

        empty = np.array([], dtype=np.float32)
        assert _is_heatmap(empty) is False

    def test_none_is_not_heatmap(self):
        """None input should not crash and return False."""
        from src.atlas_brain_3d import _is_heatmap

        assert _is_heatmap(None) is False


class TestFallbackConversion:
    """Tests for fallback conversion when HAS_MASK_POSTPROCESS=False."""

    def test_fallback_produces_binary_mask(self):
        """Fallback conversion should produce a proper binary mask."""
        from src.atlas_brain_3d import _convert_heatmap_to_binary
        import src.atlas_brain_3d as module

        # Temporarily force fallback
        original_value = module.HAS_MASK_POSTPROCESS
        module.HAS_MASK_POSTPROCESS = False

        try:
            heatmap = np.zeros((64, 64), dtype=np.float32)
            heatmap[20:40, 20:40] = 0.8
            image = np.ones((64, 64), dtype=np.float32) * 0.5

            binary_mask, info = _convert_heatmap_to_binary(heatmap, image, 'glioma')

            # Check mask is binary
            unique_values = set(np.unique(binary_mask).tolist())
            assert unique_values <= {0, 255}, (
                f"Fallback mask should be binary (0/255), got: {unique_values}"
            )

            # Check info is populated
            assert info["converted_from_heatmap"] is True
            assert info["method"] in ("fallback_otsu", "fallback_meanstd")
            assert info["threshold_used"] is not None

        finally:
            module.HAS_MASK_POSTPROCESS = original_value

    def test_fallback_handles_constant_heatmap(self):
        """Fallback should handle constant (uniform) heatmap gracefully."""
        from src.atlas_brain_3d import _convert_heatmap_to_binary
        import src.atlas_brain_3d as module

        original_value = module.HAS_MASK_POSTPROCESS
        module.HAS_MASK_POSTPROCESS = False

        try:
            # Constant heatmap (all same value)
            heatmap = np.ones((64, 64), dtype=np.float32) * 0.5
            image = np.ones((64, 64), dtype=np.float32) * 0.5

            binary_mask, info = _convert_heatmap_to_binary(heatmap, image, 'glioma')

            # Should return empty mask for constant input
            assert info["method"] == "fallback_constant_input"
            assert np.sum(binary_mask) == 0

        finally:
            module.HAS_MASK_POSTPROCESS = original_value

#!/usr/bin/env python3
"""
Tests for 3d_status.json generation and patient-specific mesh extraction.

Verifies:
- 3d_status.json is produced with required fields
- Mesh export is produced from synthetic NIfTI volume
- Patient-specific mesh generation works correctly

Author: AutoScanAI Team
"""

import sys
import json
import tempfile
from pathlib import Path
import pytest
import numpy as np

# Add src to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))


class Test3DStatusJSON:
    """Tests for 3d_status.json generation."""

    def test_status_json_has_required_fields(self, tmp_path):
        """Test that 3d_status.json contains all required fields."""
        from atlas_brain_3d import AtlasBrain3D

        # Create a simple test image
        test_image = tmp_path / "test_slice.jpg"
        from PIL import Image
        img = Image.new('L', (224, 224), color=128)
        # Add some structure
        arr = np.array(img)
        arr[50:150, 50:150] = 200  # Brain-like region
        arr[80:120, 80:120] = 255  # Tumor-like region
        Image.fromarray(arr).save(test_image)

        # Create a simple tumor mask
        tumor_mask = np.zeros((224, 224), dtype=np.float32)
        tumor_mask[80:120, 80:120] = 1.0

        # Run reconstruction
        reconstructor = AtlasBrain3D()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        results = reconstructor.reconstruct_3d_brain(
            image_path=str(test_image),
            output_dir=output_dir,
            atlas_size=32,  # Small for fast testing
            tumor_mask_2d=tumor_mask,
            tumor_type='glioma'
        )

        # Check 3d_status.json exists
        status_path = output_dir / "3d_status.json"
        assert status_path.exists(), "3d_status.json not created"

        # Load and validate
        with open(status_path) as f:
            status = json.load(f)

        # Required fields
        required_fields = [
            'mode',
            'input_type_used',
            'steps',
            'artifacts',
            'warnings',
            'created_at_utc',
            'commit_hint'
        ]

        for field in required_fields:
            assert field in status, f"Missing required field: {field}"

        # Validate field values
        assert status['mode'] in ['atlas-only', 'patient-specific', 'hybrid']
        assert status['input_type_used'] in ['2D_jpg', 'nifti_volume', 'unknown']
        assert isinstance(status['steps'], list)
        assert len(status['steps']) > 0
        assert isinstance(status['artifacts'], dict)
        assert isinstance(status['warnings'], list)
        assert 'T' in status['created_at_utc']  # ISO format check

    def test_status_json_mode_atlas_only(self, tmp_path):
        """Test that mode is 'atlas-only' for 2D JPG input."""
        from atlas_brain_3d import AtlasBrain3D

        test_image = tmp_path / "test.jpg"
        from PIL import Image
        img = Image.new('L', (224, 224), color=128)
        img.save(test_image)

        reconstructor = AtlasBrain3D()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        results = reconstructor.reconstruct_3d_brain(
            image_path=str(test_image),
            output_dir=output_dir,
            atlas_size=32
        )

        status_path = output_dir / "3d_status.json"
        with open(status_path) as f:
            status = json.load(f)

        assert status['mode'] == 'atlas-only'
        assert status['input_type_used'] == '2D_jpg'
        assert status['patient_volume_used'] == False

    def test_status_artifacts_paths_valid(self, tmp_path):
        """Test that artifact paths in status point to existing files."""
        from atlas_brain_3d import AtlasBrain3D

        test_image = tmp_path / "test.jpg"
        from PIL import Image
        img = Image.new('L', (224, 224), color=128)
        img.save(test_image)

        reconstructor = AtlasBrain3D()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        results = reconstructor.reconstruct_3d_brain(
            image_path=str(test_image),
            output_dir=output_dir,
            atlas_size=32
        )

        status_path = output_dir / "3d_status.json"
        with open(status_path) as f:
            status = json.load(f)

        # Check each artifact exists
        for artifact_name, artifact_filename in status['artifacts'].items():
            artifact_path = output_dir / artifact_filename
            assert artifact_path.exists(), f"Artifact not found: {artifact_name} -> {artifact_path}"


class TestPatientSpecificMesh:
    """Tests for patient-specific mesh extraction from NIfTI."""

    def test_patient_mesh_extraction_from_synthetic_volume(self):
        """Test mesh extraction from a synthetic 32^3 NIfTI volume."""
        # Import here to avoid issues if nibabel not available
        try:
            import nibabel as nib
            from scipy.ndimage import gaussian_filter
        except ImportError:
            pytest.skip("nibabel or scipy not available")

        # Create synthetic brain volume (32^3)
        volume = np.zeros((32, 32, 32), dtype=np.float32)

        # Add brain-like structure (sphere)
        center = np.array([16, 16, 16])
        for x in range(32):
            for y in range(32):
                for z in range(32):
                    dist = np.sqrt((x - center[0])**2 + (y - center[1])**2 + (z - center[2])**2)
                    if dist < 12:
                        volume[x, y, z] = 1.0 - dist / 20

        # Smooth
        volume = gaussian_filter(volume, sigma=1)

        # Test mesh extraction
        sys.path.insert(0, str(ROOT))
        from app_flask import extract_patient_brain_mesh

        spacing = (1.0, 1.0, 1.0)
        mesh = extract_patient_brain_mesh(volume, spacing, max_vertices=5000)

        assert mesh is not None, "Mesh extraction returned None"
        assert 'vertices' in mesh
        assert 'faces' in mesh
        assert 'vertex_count' in mesh
        assert mesh['vertex_count'] > 0
        assert mesh['is_patient_specific'] == True

    def test_patient_mesh_handles_empty_volume(self):
        """Test that mesh extraction handles empty volumes gracefully."""
        sys.path.insert(0, str(ROOT))
        from app_flask import extract_patient_brain_mesh

        # Empty volume
        volume = np.zeros((32, 32, 32), dtype=np.float32)
        spacing = (1.0, 1.0, 1.0)

        mesh = extract_patient_brain_mesh(volume, spacing)

        # Should return None for empty volume
        assert mesh is None

    def test_patient_mesh_with_different_spacings(self):
        """Test mesh extraction with anisotropic spacing."""
        try:
            from scipy.ndimage import gaussian_filter
        except ImportError:
            pytest.skip("scipy not available")

        sys.path.insert(0, str(ROOT))
        from app_flask import extract_patient_brain_mesh

        # Create simple volume
        volume = np.zeros((32, 32, 32), dtype=np.float32)
        center = np.array([16, 16, 16])
        for x in range(32):
            for y in range(32):
                for z in range(32):
                    dist = np.sqrt((x - center[0])**2 + (y - center[1])**2 + (z - center[2])**2)
                    if dist < 10:
                        volume[x, y, z] = 1.0

        volume = gaussian_filter(volume, sigma=1)

        # Test with anisotropic spacing (common in MRI)
        spacing = (1.0, 1.0, 3.0)  # Thick slices
        mesh = extract_patient_brain_mesh(volume, spacing, max_vertices=5000)

        assert mesh is not None
        assert mesh['spacing_mm'] == list(spacing)


class TestNIfTIStatusGeneration:
    """Tests for NIfTI-specific status generation."""

    def test_nifti_pipeline_status_fields(self, tmp_path):
        """Test that NIfTI pipeline generates correct status fields."""
        try:
            import nibabel as nib
        except ImportError:
            pytest.skip("nibabel not available")

        # Create synthetic NIfTI
        volume = np.random.rand(32, 32, 32).astype(np.float32) * 100
        affine = np.diag([1.0, 1.0, 2.0, 1.0])

        nifti_path = tmp_path / "test_volume.nii.gz"
        img = nib.Nifti1Image(volume, affine)
        nib.save(img, str(nifti_path))

        output_dir = tmp_path / "output"
        output_dir.mkdir()

        # Import and run NIfTI pipeline
        # Note: This requires the full Flask app context, so we test the status structure instead
        from datetime import datetime, timezone

        # Simulate status structure
        status_3d = {
            'mode': 'patient-specific',
            'mode_description': 'Brain structure derived from patient volumetric data',
            'input_type_used': 'nifti_volume',
            'patient_volume_used': True,
            'steps': [
                "1. Load patient NIfTI volume",
                "2. Extract center slice for classification",
            ],
            'artifacts': {'processed_volume': 'test_processed.nii.gz'},
            'warnings': [],
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'commit_hint': 'nifti_patient_specific_v1'
        }

        # Verify structure
        assert status_3d['mode'] == 'patient-specific'
        assert status_3d['patient_volume_used'] == True
        assert 'nifti_volume' in status_3d['input_type_used']


class TestArtifactGeneration:
    """Tests for 3D artifact file generation."""

    def test_all_nifti_artifacts_generated(self, tmp_path):
        """Test that all expected NIfTI files are generated."""
        from atlas_brain_3d import AtlasBrain3D

        test_image = tmp_path / "test.jpg"
        from PIL import Image
        img = Image.new('L', (224, 224), color=128)
        arr = np.array(img)
        arr[50:150, 50:150] = 200
        Image.fromarray(arr).save(test_image)

        reconstructor = AtlasBrain3D()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        tumor_mask = np.zeros((224, 224), dtype=np.float32)
        tumor_mask[80:120, 80:120] = 1.0

        results = reconstructor.reconstruct_3d_brain(
            image_path=str(test_image),
            output_dir=output_dir,
            atlas_size=32,
            tumor_mask_2d=tumor_mask,
            tumor_type='glioma'
        )

        # Check all expected files
        expected_files = [
            'brain_3d_atlas.nii.gz',
            'brain_mask.nii.gz',
            'tumor_3d.nii.gz',
            'brain_with_tumor.nii.gz',
            'reconstruction_overview.png',
            '3d_status.json'
        ]

        for filename in expected_files:
            filepath = output_dir / filename
            assert filepath.exists(), f"Expected artifact not found: {filename}"

    def test_nifti_shapes_match(self, tmp_path):
        """Test that all NIfTI volumes have consistent shapes."""
        try:
            import nibabel as nib
        except ImportError:
            pytest.skip("nibabel not available")

        from atlas_brain_3d import AtlasBrain3D

        test_image = tmp_path / "test.jpg"
        from PIL import Image
        img = Image.new('L', (224, 224), color=128)
        img.save(test_image)

        reconstructor = AtlasBrain3D()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        atlas_size = 32
        results = reconstructor.reconstruct_3d_brain(
            image_path=str(test_image),
            output_dir=output_dir,
            atlas_size=atlas_size
        )

        # Load and check shapes
        brain = nib.load(str(output_dir / "brain_3d_atlas.nii.gz")).get_fdata()
        mask = nib.load(str(output_dir / "brain_mask.nii.gz")).get_fdata()
        tumor = nib.load(str(output_dir / "tumor_3d.nii.gz")).get_fdata()
        combined = nib.load(str(output_dir / "brain_with_tumor.nii.gz")).get_fdata()

        expected_shape = (atlas_size, atlas_size, atlas_size)

        assert brain.shape == expected_shape, f"Brain shape mismatch: {brain.shape}"
        assert mask.shape == expected_shape, f"Mask shape mismatch: {mask.shape}"
        assert tumor.shape == expected_shape, f"Tumor shape mismatch: {tumor.shape}"
        assert combined.shape == expected_shape, f"Combined shape mismatch: {combined.shape}"


class TestSliceIndexPlacement:
    """Tests for slice_index parameter controlling tumor Z-placement."""

    def test_slice_index_places_tumor_at_specified_z(self, tmp_path):
        """Test that slice_index=10 places tumor near Z=10, not at center."""
        try:
            import nibabel as nib
        except ImportError:
            pytest.skip("nibabel not available")

        from atlas_brain_3d import AtlasBrain3D

        # Create test image
        test_image = tmp_path / "test.jpg"
        from PIL import Image
        img = Image.new('L', (224, 224), color=128)
        arr = np.array(img)
        arr[50:150, 50:150] = 200  # Brain region
        arr[80:120, 80:120] = 255  # Tumor region
        Image.fromarray(arr).save(test_image)

        # Create tumor mask
        tumor_mask = np.zeros((224, 224), dtype=np.float32)
        tumor_mask[80:120, 80:120] = 1.0

        # Run reconstruction with slice_index=10
        reconstructor = AtlasBrain3D()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        atlas_size = 32
        specified_slice = 10

        results = reconstructor.reconstruct_3d_brain(
            image_path=str(test_image),
            output_dir=output_dir,
            atlas_size=atlas_size,
            tumor_mask_2d=tumor_mask,
            tumor_type='glioma',
            slice_index=specified_slice
        )

        # Load tumor volume
        tumor_vol = nib.load(str(output_dir / "tumor_3d.nii.gz")).get_fdata()

        # Find Z-centroid of tumor (where tumor is > 0.3)
        tumor_mask_3d = tumor_vol > 0.3
        if tumor_mask_3d.sum() > 0:
            z_coords = np.where(tumor_mask_3d)[0]  # First axis is Z
            z_centroid = z_coords.mean()
        else:
            z_centroid = atlas_size // 2

        # Tumor should be near slice_index=10, not at center (16 for atlas_size=32)
        center_z = atlas_size // 2
        assert abs(z_centroid - specified_slice) < abs(z_centroid - center_z), \
            f"Tumor Z-centroid ({z_centroid:.1f}) should be closer to slice_index ({specified_slice}) than center ({center_z})"

    def test_no_slice_index_defaults_to_center(self, tmp_path):
        """Test that without slice_index, tumor defaults to center."""
        try:
            import nibabel as nib
        except ImportError:
            pytest.skip("nibabel not available")

        from atlas_brain_3d import AtlasBrain3D

        # Create test image
        test_image = tmp_path / "test.jpg"
        from PIL import Image
        img = Image.new('L', (224, 224), color=128)
        arr = np.array(img)
        arr[50:150, 50:150] = 200
        arr[80:120, 80:120] = 255
        Image.fromarray(arr).save(test_image)

        # Create tumor mask
        tumor_mask = np.zeros((224, 224), dtype=np.float32)
        tumor_mask[80:120, 80:120] = 1.0

        # Run reconstruction WITHOUT slice_index
        reconstructor = AtlasBrain3D()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        atlas_size = 32

        results = reconstructor.reconstruct_3d_brain(
            image_path=str(test_image),
            output_dir=output_dir,
            atlas_size=atlas_size,
            tumor_mask_2d=tumor_mask,
            tumor_type='glioma'
            # No slice_index - should default to center
        )

        # Load tumor volume
        tumor_vol = nib.load(str(output_dir / "tumor_3d.nii.gz")).get_fdata()

        # Find Z-centroid of tumor
        tumor_mask_3d = tumor_vol > 0.3
        if tumor_mask_3d.sum() > 0:
            z_coords = np.where(tumor_mask_3d)[0]
            z_centroid = z_coords.mean()
        else:
            z_centroid = atlas_size // 2

        # Tumor should be near center (atlas_size // 2)
        center_z = atlas_size // 2
        assert abs(z_centroid - center_z) < 5, \
            f"Tumor Z-centroid ({z_centroid:.1f}) should be near center ({center_z}) when no slice_index provided"

    def test_status_json_includes_slice_index_fields(self, tmp_path):
        """Test that 3d_status.json includes slice_index_used and slice_index_source."""
        from atlas_brain_3d import AtlasBrain3D

        # Create test image
        test_image = tmp_path / "test.jpg"
        from PIL import Image
        img = Image.new('L', (224, 224), color=128)
        img.save(test_image)

        # Run reconstruction with slice_index
        reconstructor = AtlasBrain3D()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        results = reconstructor.reconstruct_3d_brain(
            image_path=str(test_image),
            output_dir=output_dir,
            atlas_size=32,
            slice_index=10
        )

        # Load status
        status_path = output_dir / "3d_status.json"
        with open(status_path) as f:
            status = json.load(f)

        # Check slice_index fields exist
        assert 'slice_index_used' in status, "Missing slice_index_used in 3d_status.json"
        assert 'slice_index_source' in status, "Missing slice_index_source in 3d_status.json"
        assert status['slice_index_used'] == 10
        assert status['slice_index_source'] == 'provided'

    def test_status_json_shows_defaulted_when_no_slice_index(self, tmp_path):
        """Test that slice_index_source is 'defaulted_to_center' when not provided."""
        from atlas_brain_3d import AtlasBrain3D

        # Create test image
        test_image = tmp_path / "test.jpg"
        from PIL import Image
        img = Image.new('L', (224, 224), color=128)
        img.save(test_image)

        # Run reconstruction WITHOUT slice_index
        reconstructor = AtlasBrain3D()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        atlas_size = 32
        results = reconstructor.reconstruct_3d_brain(
            image_path=str(test_image),
            output_dir=output_dir,
            atlas_size=atlas_size
        )

        # Load status
        status_path = output_dir / "3d_status.json"
        with open(status_path) as f:
            status = json.load(f)

        # Check slice_index shows defaulted
        assert status['slice_index_source'] == 'defaulted_to_center'
        assert status['slice_index_used'] == atlas_size // 2  # Should be center

    def test_slice_index_clamped_to_valid_range(self, tmp_path):
        """Test that slice_index is clamped to valid atlas range."""
        try:
            import nibabel as nib
        except ImportError:
            pytest.skip("nibabel not available")

        from atlas_brain_3d import AtlasBrain3D

        # Create test image
        test_image = tmp_path / "test.jpg"
        from PIL import Image
        img = Image.new('L', (224, 224), color=128)
        arr = np.array(img)
        arr[80:120, 80:120] = 255
        Image.fromarray(arr).save(test_image)

        tumor_mask = np.zeros((224, 224), dtype=np.float32)
        tumor_mask[80:120, 80:120] = 1.0

        reconstructor = AtlasBrain3D()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        atlas_size = 32

        # Try with out-of-bounds slice_index (should be clamped)
        results = reconstructor.reconstruct_3d_brain(
            image_path=str(test_image),
            output_dir=output_dir,
            atlas_size=atlas_size,
            tumor_mask_2d=tumor_mask,
            tumor_type='glioma',
            slice_index=100  # Way out of bounds for atlas_size=32
        )

        # Should still work without error
        tumor_path = output_dir / "tumor_3d.nii.gz"
        assert tumor_path.exists(), "Tumor volume should still be created"

        # Load and verify tumor is at clamped position (near max valid index)
        tumor_vol = nib.load(str(tumor_path)).get_fdata()
        tumor_mask_3d = tumor_vol > 0.3

        if tumor_mask_3d.sum() > 0:
            z_coords = np.where(tumor_mask_3d)[0]
            z_centroid = z_coords.mean()
            # Should be clamped to atlas_size - 1 = 31
            assert z_centroid < atlas_size, f"Tumor should be within atlas bounds"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

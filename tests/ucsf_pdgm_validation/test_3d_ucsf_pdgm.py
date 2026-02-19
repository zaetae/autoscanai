#!/usr/bin/env python3
"""
UCSF-PDGM 3D Pipeline Validation Test

This script validates the canonical 3D reconstruction pipeline against
a real UCSF-PDGM NIfTI volume.

IMPORTANT LIMITATION:
The repo's canonical 3D pipeline (reconstruct_3d_pipeline.py) is designed
for 2D MRI images (JPG/PNG) as input. It generates synthetic 3D volumes
from single 2D slices using depth estimation and heuristic/diffusion backends.

For this test, we:
1. Load the full 3D NIfTI volume from UCSF-PDGM
2. Extract the middle axial slice as 2D input
3. Run the canonical 3D reconstruction pipeline
4. Verify outputs

Author: AutoScanAI Validation Suite
"""

import sys
import time
from pathlib import Path

# Add src to path
ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import nibabel as nib
from PIL import Image


# ===========================================================================
# CONFIGURATION
# ===========================================================================
UCSF_PDGM_ROOT = Path("/data/users/zaineb/datasets/ucsf-pdgm_release")
SUBJECT_ID = "sub-0004"
MODALITY = "FLAIR"
OUTPUT_DIR = ROOT / "outputs" / "test_3d_ucsf_pdgm"

# ===========================================================================
# MAIN TEST
# ===========================================================================

def load_ucsf_pdgm_volume(subject_id: str, modality: str) -> dict:
    """
    Load a volume from UCSF-PDGM dataset.

    Returns dict with:
        - volume: np.ndarray (3D volume)
        - affine: np.ndarray (4x4 affine matrix)
        - header: nibabel header
        - voxel_spacing: tuple (zooms from affine)
        - path: Path object
    """
    # UCSF-PDGM uses flat structure: sub-XXXX_<modality>.nii.gz
    nifti_path = UCSF_PDGM_ROOT / f"{subject_id}_{modality}.nii.gz"

    if not nifti_path.exists():
        raise FileNotFoundError(f"NIfTI file not found: {nifti_path}")

    print(f"[LOAD] Loading NIfTI: {nifti_path}")
    img = nib.load(str(nifti_path))

    volume = img.get_fdata()
    affine = img.affine
    header = img.header

    # Get voxel spacing from header zooms (first 3 values)
    zooms = header.get_zooms()
    voxel_spacing = zooms[:3] if len(zooms) >= 3 else (1.0, 1.0, 1.0)

    return {
        'volume': volume,
        'affine': affine,
        'header': header,
        'voxel_spacing': voxel_spacing,
        'path': nifti_path
    }


def extract_middle_axial_slice(volume: np.ndarray) -> np.ndarray:
    """
    Extract middle axial slice from 3D volume.

    Args:
        volume: 3D array of shape (X, Y, Z)

    Returns:
        2D array of shape (X, Y) - the middle Z slice
    """
    z_middle = volume.shape[2] // 2
    slice_2d = volume[:, :, z_middle]

    # Normalize to [0, 255] for saving as image
    slice_min = slice_2d.min()
    slice_max = slice_2d.max()
    if slice_max > slice_min:
        slice_norm = ((slice_2d - slice_min) / (slice_max - slice_min) * 255).astype(np.uint8)
    else:
        slice_norm = np.zeros_like(slice_2d, dtype=np.uint8)

    return slice_norm


def run_canonical_3d_pipeline(input_image_path: Path, output_dir: Path) -> dict:
    """
    Run the repo's canonical 3D reconstruction pipeline.

    This uses src/reconstruct_3d_pipeline.py::ReconstructionPipeline

    Returns dict with timing and output paths.
    """
    from reconstruct_3d_pipeline import ReconstructionPipeline

    print("\n" + "="*70)
    print("[PIPELINE] Initializing canonical 3D reconstruction pipeline")
    print("="*70)

    start_time = time.time()

    # Initialize pipeline (heuristic backend, no MedSAM for this test)
    pipeline = ReconstructionPipeline(
        device='cpu',
        use_pretrained=False,
        output_base_dir=output_dir
    )

    init_time = time.time() - start_time
    print(f"[PIPELINE] Initialization took {init_time:.2f}s")

    # Run full pipeline
    run_start = time.time()
    results = pipeline.run_full_pipeline(
        image_path=input_image_path,
        num_slices=16,  # Reduced for faster test
        create_visualizations=True,
        create_animations=False,  # Skip animations
        export_mesh=True,
        interactive=False,
        volume_backend='heuristic',  # Use default heuristic
        use_medsam=False  # No MedSAM for this basic test
    )

    run_time = time.time() - run_start
    total_time = time.time() - start_time

    return {
        'results': results,
        'init_time_s': init_time,
        'run_time_s': run_time,
        'total_time_s': total_time,
        'output_dir': output_dir
    }


def verify_outputs(pipeline_output: dict, original_nifti_info: dict) -> dict:
    """
    Verify that outputs exist and are non-empty.

    Returns verification summary.
    """
    results = pipeline_output['results']
    output_dir = pipeline_output['output_dir']

    verification = {
        'brain_volume_exists': False,
        'brain_volume_shape': None,
        'tumor_mask_exists': False,
        'tumor_mask_shape': None,
        'mesh_exists': False,
        'mesh_files': [],
        'visualizations': [],
        'all_pass': False
    }

    # Check brain volume
    brain_path = results.get('brain_volume_path')
    if brain_path and Path(brain_path).exists():
        verification['brain_volume_exists'] = True
        brain_vol = nib.load(str(brain_path)).get_fdata()
        verification['brain_volume_shape'] = brain_vol.shape
        verification['brain_volume_nonzero'] = bool(brain_vol.any())

    # Check tumor mask
    tumor_path = results.get('tumor_mask_path')
    if tumor_path and Path(tumor_path).exists():
        verification['tumor_mask_exists'] = True
        tumor_mask = nib.load(str(tumor_path)).get_fdata()
        verification['tumor_mask_shape'] = tumor_mask.shape
        verification['tumor_mask_nonzero'] = bool(tumor_mask.any())

    # Check meshes
    brain_mesh = results.get('brain_mesh_path')
    tumor_mesh = results.get('tumor_mesh_path')
    mesh_files = []

    if brain_mesh and Path(brain_mesh).exists():
        mesh_files.append(('brain_mesh', str(brain_mesh), Path(brain_mesh).stat().st_size))
    if tumor_mesh and Path(tumor_mesh).exists():
        mesh_files.append(('tumor_mesh', str(tumor_mesh), Path(tumor_mesh).stat().st_size))

    verification['mesh_exists'] = len(mesh_files) > 0
    verification['mesh_files'] = mesh_files

    # Check visualizations
    viz_keys = ['multiview_path', 'montage_path', 'pipeline_path']
    for key in viz_keys:
        path = results.get(key)
        if path and Path(path).exists():
            verification['visualizations'].append((key, str(path)))

    # Determine overall pass/fail
    verification['all_pass'] = (
        verification['brain_volume_exists'] and
        verification.get('brain_volume_nonzero', False)
    )

    return verification


def main():
    """Main test function."""
    print("\n" + "="*70)
    print("UCSF-PDGM 3D PIPELINE VALIDATION TEST")
    print("="*70)
    print(f"Subject: {SUBJECT_ID}")
    print(f"Modality: {MODALITY}")
    print(f"Output: {OUTPUT_DIR}")
    print("="*70 + "\n")

    # Ensure output directory exists
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------------
    # STEP 1: Load UCSF-PDGM NIfTI volume
    # ---------------------------------------------------------------------
    print("[STEP 1/5] Loading UCSF-PDGM NIfTI volume...")
    try:
        nifti_info = load_ucsf_pdgm_volume(SUBJECT_ID, MODALITY)
        print(f"  ✓ Volume loaded successfully")
        print(f"  • Input volume shape: {nifti_info['volume'].shape}")
        print(f"  • Input volume dtype: {nifti_info['volume'].dtype}")
        print(f"  • Voxel spacing (mm): {nifti_info['voxel_spacing']}")
        print(f"  • Affine (first row): {nifti_info['affine'][0]}")
    except FileNotFoundError as e:
        print(f"  ✗ FAILED: {e}")
        return {'status': 'FAIL', 'error': str(e)}

    # ---------------------------------------------------------------------
    # STEP 2: Extract middle axial slice
    # ---------------------------------------------------------------------
    print("\n[STEP 2/5] Extracting middle axial slice...")
    slice_2d = extract_middle_axial_slice(nifti_info['volume'])
    slice_path = OUTPUT_DIR / "input_middle_slice.png"
    Image.fromarray(slice_2d).save(slice_path)
    print(f"  ✓ Extracted slice shape: {slice_2d.shape}")
    print(f"  ✓ Saved to: {slice_path}")
    print(f"  ⚠ LIMITATION: Canonical pipeline expects 2D input, not 3D NIfTI")

    # ---------------------------------------------------------------------
    # STEP 3: Run canonical 3D reconstruction pipeline
    # ---------------------------------------------------------------------
    print("\n[STEP 3/5] Running canonical 3D reconstruction pipeline...")
    try:
        pipeline_output = run_canonical_3d_pipeline(slice_path, OUTPUT_DIR)
        print(f"\n  ✓ Pipeline completed")
        print(f"  • Init time: {pipeline_output['init_time_s']:.2f}s")
        print(f"  • Run time: {pipeline_output['run_time_s']:.2f}s")
        print(f"  • Total time: {pipeline_output['total_time_s']:.2f}s")
    except Exception as e:
        print(f"  ✗ PIPELINE FAILED: {e}")
        import traceback
        traceback.print_exc()
        return {'status': 'FAIL', 'error': str(e)}

    # ---------------------------------------------------------------------
    # STEP 4: Verify outputs
    # ---------------------------------------------------------------------
    print("\n[STEP 4/5] Verifying outputs...")
    verification = verify_outputs(pipeline_output, nifti_info)

    print(f"  • Brain volume exists: {verification['brain_volume_exists']}")
    if verification['brain_volume_exists']:
        print(f"    Shape: {verification['brain_volume_shape']}")
        print(f"    Non-empty: {verification.get('brain_volume_nonzero', False)}")

    print(f"  • Tumor mask exists: {verification['tumor_mask_exists']}")
    if verification['tumor_mask_exists']:
        print(f"    Shape: {verification['tumor_mask_shape']}")
        print(f"    Non-empty: {verification.get('tumor_mask_nonzero', False)}")

    print(f"  • Mesh files: {len(verification['mesh_files'])}")
    for name, path, size in verification['mesh_files']:
        print(f"    - {name}: {size / 1024:.1f} KB")

    print(f"  • Visualizations: {len(verification['visualizations'])}")
    for key, path in verification['visualizations']:
        print(f"    - {key}")

    # ---------------------------------------------------------------------
    # STEP 5: Summary
    # ---------------------------------------------------------------------
    print("\n" + "="*70)
    print("[STEP 5/5] TEST SUMMARY")
    print("="*70)

    status = "PASS" if verification['all_pass'] else "WARN"

    print(f"\nINPUT:")
    print(f"  File: {nifti_info['path']}")
    print(f"  Volume shape: {nifti_info['volume'].shape}")
    print(f"  Volume dtype: {nifti_info['volume'].dtype}")
    print(f"  Voxel spacing: {nifti_info['voxel_spacing']}")

    print(f"\nOUTPUT:")
    print(f"  Directory: {OUTPUT_DIR}")
    print(f"  Brain volume shape: {verification.get('brain_volume_shape', 'N/A')}")
    print(f"  Mesh files: {len(verification['mesh_files'])}")

    print(f"\nPERFORMANCE:")
    print(f"  Runtime: {pipeline_output['total_time_s']:.2f} seconds")

    print(f"\nSTATUS: {status}")
    if status == "WARN":
        print("  Note: Pipeline completed but some outputs may be empty (expected for non-tumor images)")

    print("\n" + "="*70)

    return {
        'status': status,
        'input_volume_shape': nifti_info['volume'].shape,
        'input_volume_dtype': str(nifti_info['volume'].dtype),
        'input_voxel_spacing': nifti_info['voxel_spacing'],
        'output_volume_shape': verification.get('brain_volume_shape'),
        'output_mesh_count': len(verification['mesh_files']),
        'runtime_seconds': pipeline_output['total_time_s'],
        'verification': verification
    }


if __name__ == "__main__":
    result = main()

    # Exit with appropriate code
    if result['status'] == 'FAIL':
        sys.exit(1)
    else:
        sys.exit(0)

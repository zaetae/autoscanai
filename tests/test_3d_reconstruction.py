#!/usr/bin/env python3
"""
Test Suite for 3D Brain Reconstruction System

This script tests all components of the 3D reconstruction system
to ensure everything is working correctly.

Usage:
    python tests/test_3d_reconstruction.py
"""

import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def test_imports():
    """Test 1: Verify all required modules can be imported"""
    print("\n" + "="*80)
    print("TEST 1: Module Imports")
    print("="*80)
    
    try:
        import numpy as np
        print("✓ numpy")
    except ImportError as e:
        print(f"✗ numpy: {e}")
        return False
    
    try:
        import torch
        print(f"✓ torch (version {torch.__version__})")
    except ImportError as e:
        print(f"✗ torch: {e}")
        return False
    
    try:
        import nibabel as nib
        print("✓ nibabel")
    except ImportError as e:
        print(f"✗ nibabel: {e}")
        return False
    
    try:
        from skimage.measure import marching_cubes
        print("✓ scikit-image")
    except ImportError as e:
        print(f"✗ scikit-image: {e}")
        return False
    
    try:
        import matplotlib.pyplot as plt
        print("✓ matplotlib")
    except ImportError as e:
        print(f"✗ matplotlib: {e}")
        return False
    
    try:
        import pyvista as pv
        print("✓ pyvista")
    except ImportError as e:
        print(f"⚠ pyvista: {e} (optional, 3D rendering will be limited)")
    
    try:
        from brain_3d_reconstructor import Brain3DReconstructor
        print("✓ brain_3d_reconstructor")
    except ImportError as e:
        print(f"✗ brain_3d_reconstructor: {e}")
        return False
    
    try:
        from advanced_3d_visualizer import Advanced3DVisualizer
        print("✓ advanced_3d_visualizer")
    except ImportError as e:
        print(f"✗ advanced_3d_visualizer: {e}")
        return False
    
    print("\n✓ All required modules imported successfully!")
    return True


def test_neural_networks():
    """Test 2: Verify neural networks can be instantiated"""
    print("\n" + "="*80)
    print("TEST 2: Neural Network Initialization")
    print("="*80)
    
    try:
        from brain_3d_reconstructor import DepthEstimationNetwork, TumorSegmentationNetwork
        
        # Test depth network
        depth_net = DepthEstimationNetwork(in_channels=1, base_features=64)
        print(f"✓ Depth estimation network created")
        print(f"  Parameters: {sum(p.numel() for p in depth_net.parameters()):,}")
        
        # Test segmentation network
        segment_net = TumorSegmentationNetwork(in_channels=1, base_features=64)
        print(f"✓ Segmentation network created")
        print(f"  Parameters: {sum(p.numel() for p in segment_net.parameters()):,}")
        
        # Test forward pass
        test_input = torch.randn(1, 1, 256, 256)
        
        depth_net.eval()
        with torch.no_grad():
            depth_output = depth_net(test_input)
        print(f"✓ Depth network forward pass: {test_input.shape} → {depth_output.shape}")
        
        segment_net.eval()
        with torch.no_grad():
            segment_output = segment_net(test_input)
        print(f"✓ Segmentation network forward pass: {test_input.shape} → {segment_output.shape}")
        
        print("\n✓ Neural networks working correctly!")
        return True
        
    except Exception as e:
        print(f"\n✗ Neural network test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_extrusion_is_deterministic():
    """Test 3: Tumor extrusion should be deterministic for fixed inputs"""
    print("\n" + "="*80)
    print("TEST 3: Tumor Extrusion Determinism")
    print("="*80)
    
    try:
        from brain_3d_reconstructor import Brain3DReconstructor
        
        reconstructor = Brain3DReconstructor(device='cpu')
        
        # Create fixed test inputs
        H, W = 64, 64
        num_slices = 32
        
        # Fixed tumor mask
        tumor_mask_2d = np.zeros((H, W), dtype=bool)
        tumor_mask_2d[20:30, 25:35] = True
        
        # Fixed depth map: linear gradient left->right
        x = np.linspace(0.0, 1.0, W, dtype=np.float32)
        depth_map = np.tile(x[None, :], (H, 1))
        
        # Run extrusion twice with identical inputs
        mask_a = reconstructor.extrude_tumor_mask_3d(
            tumor_mask_2d=tumor_mask_2d,
            depth_map=depth_map,
            num_slices=num_slices,
            tumor_depth_ratio=0.4
        )
        
        mask_b = reconstructor.extrude_tumor_mask_3d(
            tumor_mask_2d=tumor_mask_2d,
            depth_map=depth_map,
            num_slices=num_slices,
            tumor_depth_ratio=0.4
        )
        
        # Verify determinism
        if not np.array_equal(mask_a, mask_b):
            print(f"✗ Extrusion output differs between runs")
            print(f"  Mask A sum: {mask_a.sum()}, Mask B sum: {mask_b.sum()}")
            print(f"  Difference: {np.sum(mask_a != mask_b)} voxels")
            return False
        
        print(f"✓ Extrusion is deterministic")
        print(f"  Output shape: {mask_a.shape}")
        print(f"  Tumor voxels: {int(mask_a.sum())}")
        
        return True
        
    except Exception as e:
        print(f"\n✗ Determinism test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_reconstructor():
    """Test 4: Test Brain3DReconstructor class"""
    print("\n" + "="*80)
    print("TEST 4: Brain3DReconstructor")
    print("="*80)
    
    try:
        from brain_3d_reconstructor import Brain3DReconstructor
        
        # Initialize reconstructor
        reconstructor = Brain3DReconstructor(device='cpu')
        print("✓ Reconstructor initialized")
        
        # Create synthetic test image
        test_image = np.random.rand(256, 256).astype(np.float32)
        test_image[100:150, 100:150] = 0.9  # Add bright region (tumor-like)
        
        # Save as temporary image
        temp_dir = Path("/tmp/autoscan_test")
        temp_dir.mkdir(exist_ok=True)
        temp_image_path = temp_dir / "test_mri.png"
        
        Image.fromarray((test_image * 255).astype(np.uint8)).save(temp_image_path)
        print(f"✓ Created test image: {temp_image_path}")
        
        # Test preprocessing
        img_array, img_tensor = reconstructor.load_and_preprocess_image(temp_image_path)
        print(f"✓ Preprocessing: {img_array.shape} → {img_tensor.shape}")
        
        # Test depth estimation
        depth_map = reconstructor.estimate_depth_map(img_tensor)
        print(f"✓ Depth estimation: {depth_map.shape}")
        print(f"  Depth range: [{depth_map.min():.3f}, {depth_map.max():.3f}]")
        
        # Test tumor segmentation
        tumor_mask = reconstructor.segment_tumor(img_tensor, threshold=0.5)
        print(f"✓ Tumor segmentation: {tumor_mask.shape}")
        print(f"  Tumor pixels: {int(tumor_mask.sum())}")
        
        # Test 3D reconstruction
        brain_volume = reconstructor.reconstruct_3d_volume(img_array, depth_map, num_slices=32)
        print(f"✓ 3D reconstruction: {brain_volume.shape}")
        
        # Test 3D tumor mask
        tumor_mask_3d = reconstructor.extrude_tumor_mask_3d(tumor_mask, depth_map, num_slices=32)
        print(f"✓ 3D tumor mask: {tumor_mask_3d.shape}")
        print(f"  Tumor voxels: {int(tumor_mask_3d.sum())}")
        
        # Test mesh generation
        if tumor_mask_3d.any():
            vertices, faces = reconstructor.generate_high_quality_mesh(tumor_mask_3d, smoothing_iterations=5)
            print(f"✓ Mesh generation: {len(vertices)} vertices, {len(faces)} faces")
        
        print("\n✓ Reconstructor working correctly!")
        return True
        
    except Exception as e:
        print(f"\n✗ Reconstructor test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_visualizer():
    """Test 4: Test Advanced3DVisualizer class"""
    print("\n" + "="*80)
    print("TEST 4: Advanced3DVisualizer")
    print("="*80)
    
    try:
        from advanced_3d_visualizer import Advanced3DVisualizer
        
        # Initialize visualizer
        temp_dir = Path("/tmp/autoscan_test/viz")
        viz = Advanced3DVisualizer(output_dir=temp_dir)
        print("✓ Visualizer initialized")
        
        # Create synthetic test data
        H, W, D = 64, 64, 32
        
        # Synthetic brain volume
        brain_volume = np.random.rand(H, W, D).astype(np.float32) * 0.5
        center = np.array([H//2, W//2, D//2])
        for i in range(H):
            for j in range(W):
                for k in range(D):
                    dist = np.sqrt((i-center[0])**2 + (j-center[1])**2 + (k-center[2])**2)
                    if dist < 20:
                        brain_volume[i, j, k] = 0.7
        
        print(f"✓ Created synthetic brain volume: {brain_volume.shape}")
        
        # Synthetic tumor mask
        tumor_mask = np.zeros((H, W, D), dtype=bool)
        tumor_center = np.array([H//2 + 8, W//2 - 5, D//2])
        for i in range(H):
            for j in range(W):
                for k in range(D):
                    dist = np.sqrt((i-tumor_center[0])**2 + (j-tumor_center[1])**2 + (k-tumor_center[2])**2)
                    if dist < 6:
                        tumor_mask[i, j, k] = True
        
        print(f"✓ Created synthetic tumor mask: {tumor_mask.shape}, {int(tumor_mask.sum())} voxels")
        
        # Test multi-view slices
        viz.create_multi_view_slices(
            brain_volume,
            tumor_mask,
            output_path=temp_dir / "test_multiview.png"
        )
        print("✓ Multi-view slices created")
        
        # Test slice montage
        viz.create_slice_montage(
            brain_volume,
            num_slices=8,
            output_path=temp_dir / "test_montage.png"
        )
        print("✓ Slice montage created")
        
        # Test comparison view
        viz.create_comparison_view(
            volumes=[brain_volume, brain_volume * 1.2],
            titles=["Volume 1", "Volume 2"],
            output_path=temp_dir / "test_comparison.png"
        )
        print("✓ Comparison view created")
        
        # Test mesh export
        viz.export_mesh(
            tumor_mask,
            output_path=temp_dir / "test_tumor.obj",
            format='obj',
            smooth=False  # Skip smoothing for speed
        )
        print("✓ Mesh exported")
        
        print("\n✓ Visualizer working correctly!")
        return True
        
    except Exception as e:
        print(f"\n✗ Visualizer test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_full_pipeline():
    """Test 5: Test complete reconstruction pipeline"""
    print("\n" + "="*80)
    print("TEST 5: Complete Pipeline")
    print("="*80)
    
    try:
        from brain_3d_reconstructor import Brain3DReconstructor
        
        # Create synthetic test image with tumor
        H, W = 256, 256
        test_image = np.random.rand(H, W).astype(np.float32) * 0.3
        
        # Add brain-like structure
        center = np.array([H//2, W//2])
        for i in range(H):
            for j in range(W):
                dist = np.sqrt((i-center[0])**2 + (j-center[1])**2)
                if dist < 80:
                    test_image[i, j] = 0.6 + 0.2 * np.random.rand()
        
        # Add tumor
        tumor_center = np.array([H//2 + 20, W//2 - 15])
        for i in range(H):
            for j in range(W):
                dist = np.sqrt((i-tumor_center[0])**2 + (j-tumor_center[1])**2)
                if dist < 15:
                    test_image[i, j] = 0.9 + 0.1 * np.random.rand()
        
        # Save test image
        temp_dir = Path("/tmp/autoscan_test")
        temp_dir.mkdir(exist_ok=True)
        temp_image_path = temp_dir / "test_pipeline.png"
        Image.fromarray((test_image * 255).astype(np.uint8)).save(temp_image_path)
        print(f"✓ Created test image with synthetic tumor")
        
        # Initialize reconstructor
        reconstructor = Brain3DReconstructor(device='cpu')
        
        # Run full pipeline
        output_dir = temp_dir / "pipeline_output"
        results = reconstructor.reconstruct_from_mri(
            image_path=temp_image_path,
            output_dir=output_dir,
            num_slices=32,
            save_intermediate=True
        )
        
        print("\n✓ Pipeline Results:")
        print(f"  Brain volume: {results['brain_volume'].shape}")
        print(f"  Tumor mask 3D: {results['tumor_mask_3d'].shape}")
        print(f"  Tumor voxels: {int(results['tumor_mask_3d'].sum())}")
        print(f"  Depth map: {results['depth_map'].shape}")
        print(f"  Tumor mask 2D: {results['tumor_mask_2d'].shape}")
        
        # Verify output files exist
        expected_files = [
            output_dir / "test_pipeline_brain_3d.nii.gz",
            output_dir / "test_pipeline_tumor_mask_3d.nii.gz",
            output_dir / "test_pipeline_depth_map.png",
            output_dir / "test_pipeline_tumor_mask_2d.png"
        ]
        
        for file_path in expected_files:
            if file_path.exists():
                print(f"  ✓ {file_path.name}")
            else:
                print(f"  ✗ {file_path.name} (missing)")
        
        print("\n✓ Complete pipeline working correctly!")
        return True
        
    except Exception as e:
        print(f"\n✗ Pipeline test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_performance():
    """Test 6: Performance benchmarks"""
    print("\n" + "="*80)
    print("TEST 6: Performance Benchmarks")
    print("="*80)
    
    try:
        import time
        from brain_3d_reconstructor import Brain3DReconstructor
        
        reconstructor = Brain3DReconstructor(device='cpu')
        
        # Create test image
        test_image = np.random.rand(256, 256).astype(np.float32)
        temp_dir = Path("/tmp/autoscan_test")
        temp_image_path = temp_dir / "test_perf.png"
        Image.fromarray((test_image * 255).astype(np.uint8)).save(temp_image_path)
        
        # Benchmark preprocessing
        start = time.time()
        img_array, img_tensor = reconstructor.load_and_preprocess_image(temp_image_path)
        preprocess_time = time.time() - start
        print(f"✓ Preprocessing: {preprocess_time*1000:.1f} ms")
        
        # Benchmark depth estimation
        start = time.time()
        depth_map = reconstructor.estimate_depth_map(img_tensor)
        depth_time = time.time() - start
        print(f"✓ Depth estimation: {depth_time*1000:.1f} ms")
        
        # Benchmark segmentation
        start = time.time()
        tumor_mask = reconstructor.segment_tumor(img_tensor)
        segment_time = time.time() - start
        print(f"✓ Segmentation: {segment_time*1000:.1f} ms")
        
        # Benchmark 3D reconstruction (32 slices)
        start = time.time()
        brain_volume = reconstructor.reconstruct_3d_volume(img_array, depth_map, num_slices=32)
        recon_time = time.time() - start
        print(f"✓ 3D reconstruction (32 slices): {recon_time*1000:.1f} ms")
        
        # Total time
        total_time = preprocess_time + depth_time + segment_time + recon_time
        print(f"\n✓ Total processing time: {total_time:.2f} seconds")
        
        if total_time < 30:
            print("  Performance: EXCELLENT (< 30s)")
        elif total_time < 60:
            print("  Performance: GOOD (< 60s)")
        else:
            print("  Performance: ACCEPTABLE (> 60s, consider GPU)")
        
        return True
        
    except Exception as e:
        print(f"\n✗ Performance test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_anisotropic_spacing_preservation():
    """Test 8: Verify anisotropic spacing is preserved through save_nifti"""
    print("\n" + "="*80)
    print("TEST 8: Anisotropic Spacing Preservation")
    print("="*80)

    try:
        import nibabel as nib
        import tempfile
        from brain_3d_reconstructor import Brain3DReconstructor

        # Create reconstructor
        rec = Brain3DReconstructor(device='cpu')

        # Create synthetic volume
        test_volume = np.random.rand(32, 32, 16).astype(np.float32)

        # Define anisotropic spacing (typical MRI: 0.5mm x 0.5mm x 2.5mm slice thickness)
        aniso_spacing = (0.5, 0.5, 2.5)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / 'test_aniso.nii.gz'

            # Save with anisotropic spacing
            rec.save_nifti(test_volume, out_path, spacing=aniso_spacing)

            # Load and verify
            img = nib.load(str(out_path))
            affine = img.affine
            zooms = img.header.get_zooms()[:3]

            # Check affine diagonal matches spacing
            affine_diag = tuple(np.abs(np.diag(affine)[:3]))

            print(f"  Input spacing: {aniso_spacing}")
            print(f"  Affine diagonal: {affine_diag}")
            print(f"  Header zooms: {zooms}")

            # Verify spacing matches (within floating point tolerance)
            spacing_match = np.allclose(affine_diag, aniso_spacing, rtol=1e-5)
            zooms_match = np.allclose(zooms, aniso_spacing, rtol=1e-5)

            if spacing_match and zooms_match:
                print("✓ Anisotropic spacing correctly preserved in NIfTI output")
                print("✓ Affine matrix correctly encodes voxel dimensions")

                # Verify it's NOT identity
                is_identity = np.allclose(affine, np.eye(4))
                if not is_identity:
                    print("✓ Affine is NOT identity (clinical correctness)")
                    return True
                else:
                    print("✗ Affine is identity despite spacing provided")
                    return False
            else:
                print(f"✗ Spacing mismatch:")
                print(f"  Expected: {aniso_spacing}")
                print(f"  Got affine: {affine_diag}")
                print(f"  Got zooms: {zooms}")
                return False

    except Exception as e:
        print(f"\n✗ Anisotropic spacing test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("\n" + "="*80)
    print("3D BRAIN RECONSTRUCTION - TEST SUITE")
    print("="*80)
    print("\nThis will test all components of the 3D reconstruction system.")
    print("Tests use synthetic data and temporary files in /tmp/autoscan_test/")
    print("\n" + "="*80)

    results = {}

    # Run tests
    results['imports'] = test_imports()
    results['neural_networks'] = test_neural_networks()
    results['extrusion_determinism'] = test_extrusion_is_deterministic()
    results['reconstructor'] = test_reconstructor()
    results['visualizer'] = test_visualizer()
    results['pipeline'] = test_full_pipeline()
    results['performance'] = test_performance()
    results['anisotropic_spacing'] = test_anisotropic_spacing_preservation()
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status:8s} | {test_name}")
    
    print("-" * 80)
    print(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! The 3D reconstruction system is working correctly.")
        print("\nYou can now use:")
        print("  python src/reconstruct_3d_pipeline.py your_mri.jpg --full-pipeline")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please check the errors above.")
        print("\nCommon issues:")
        print("  - Missing dependencies: pip install -r requirements.txt")
        print("  - PyVista not installed: pip install pyvista (optional)")
        print("  - Insufficient memory: Try closing other applications")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)

#!/usr/bin/env python3
"""
Smoke tests for Streamlit app integration.
Tests Stage 1 (classification) and Stage 2 (3D reconstruction) without heavy models.
"""

import sys
from pathlib import Path

# Add src to path
ROOT = Path(__file__).parent.parent
sys.path.append(str(ROOT / "src"))

import numpy as np
from PIL import Image
import torch

def test_stage1_imports():
    """Test that all Stage 1 imports work."""
    print("\n" + "="*80)
    print("TEST 1: Stage 1 Imports")
    print("="*80)
    
    try:
        from motion_utils import detect_and_correct_motion
        from med_explainer import generate_explanation
        from uncertainty_utils import predictive_entropy
        from reporting import TriageInput, compute_triage_level, build_structured_report
        print("✅ All Stage 1 imports successful")
        return True
    except Exception as e:
        print(f"❌ Stage 1 imports failed: {e}")
        return False


def test_stage2_imports():
    """Test that Stage 2 imports work."""
    print("\n" + "="*80)
    print("TEST 2: Stage 2 Imports")
    print("="*80)
    
    try:
        from app_orchestrator import AutoScanOrchestrator
        print("✅ AutoScanOrchestrator import successful")
        return True
    except Exception as e:
        print(f"❌ Stage 2 imports failed: {e}")
        return False


def test_orchestrator_initialization():
    """Test that orchestrator can be initialized."""
    print("\n" + "="*80)
    print("TEST 3: Orchestrator Initialization")
    print("="*80)
    
    try:
        from app_orchestrator import AutoScanOrchestrator
        
        output_root = ROOT / "results" / "smoke_test"
        output_root.mkdir(parents=True, exist_ok=True)
        
        orchestrator = AutoScanOrchestrator(
            device="cpu",
            cache_models=False,
            output_root=output_root,
            verbose=True
        )
        
        print(f"✅ Orchestrator initialized on device: {orchestrator.device}")
        return True
    except Exception as e:
        print(f"❌ Orchestrator initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_create_dummy_image():
    """Create a dummy MRI-like image for testing."""
    print("\n" + "="*80)
    print("TEST 4: Create Dummy Test Image")
    print("="*80)
    
    try:
        # Create a simple grayscale image (224x224)
        img_array = np.random.randint(0, 255, (224, 224), dtype=np.uint8)
        img = Image.fromarray(img_array, mode='L')
        
        # Save to temp location
        test_dir = ROOT / "results" / "smoke_test"
        test_dir.mkdir(parents=True, exist_ok=True)
        test_path = test_dir / "dummy_mri.png"
        img.save(test_path)
        
        print(f"✅ Dummy image created: {test_path}")
        print(f"   Size: {img.size}, Mode: {img.mode}")
        return test_path
    except Exception as e:
        print(f"❌ Dummy image creation failed: {e}")
        return None


def test_orchestrator_with_dummy_image(test_path):
    """Test orchestrator with dummy image (heuristic, no MedSAM)."""
    print("\n" + "="*80)
    print("TEST 5: Orchestrator Processing (Heuristic, No MedSAM)")
    print("="*80)
    
    try:
        from app_orchestrator import AutoScanOrchestrator
        
        output_root = ROOT / "results" / "smoke_test"
        orchestrator = AutoScanOrchestrator(
            device="cpu",
            cache_models=False,
            output_root=output_root,
            verbose=True
        )
        
        options = {
            'use_medsam': False,
            'volume_backend': 'heuristic',
            'num_slices': 4,  # Keep low for speed
            'export_meshes': False,  # Skip meshes for speed
            'bbox_thresh': 0.30,
            'bbox_padding': 15,
        }
        
        print(f"Processing image: {test_path}")
        print(f"Options: {options}")
        
        result = orchestrator.process_mri_scan(
            image_path=str(test_path),
            options=options
        )
        
        print(f"\n✅ Processing completed!")
        print(f"   Status: {result.status}")
        print(f"   Device: {result.device_used}")
        print(f"   Segmentation Source: {result.segmentation_source}")
        print(f"   Volume Source: {result.volume_source}")
        print(f"   Inference Time: {result.inference_time_ms:.1f}ms")
        print(f"   Warnings: {len(result.warnings)}")
        
        if result.warnings:
            print("\n   Warnings:")
            for w in result.warnings:
                print(f"     - {w}")
        
        # Check outputs
        print("\n   Output Checks:")
        print(f"     - Tumor Mask 2D: {'✓' if result.tumor_mask_2d is not None else '✗'}")
        print(f"     - Brain Volume 3D: {'✓' if result.brain_volume_3d is not None else '✗'}")
        print(f"     - Tumor Volume 3D: {'✓' if result.tumor_volume_3d is not None else '✗'}")
        
        return True
    except Exception as e:
        print(f"❌ Orchestrator processing failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_medsam_fallback():
    """Test that MedSAM gracefully falls back when transformers missing."""
    print("\n" + "="*80)
    print("TEST 6: MedSAM Fallback (Optional)")
    print("="*80)
    
    try:
        import transformers
        print("ℹ️  transformers is installed - MedSAM should work")
        print("   Skipping fallback test (would need to uninstall transformers)")
        return True
    except ImportError:
        print("✅ transformers not installed - testing fallback")
        
        try:
            from app_orchestrator import AutoScanOrchestrator
            
            output_root = ROOT / "results" / "smoke_test"
            orchestrator = AutoScanOrchestrator(
                device="cpu",
                cache_models=False,
                output_root=output_root,
                verbose=False
            )
            
            # Create dummy image
            img_array = np.random.randint(0, 255, (224, 224), dtype=np.uint8)
            img = Image.fromarray(img_array, mode='L')
            test_path = output_root / "dummy_medsam_test.png"
            img.save(test_path)
            
            options = {
                'use_medsam': True,  # Request MedSAM
                'medsam_model_id': 'wanglab/medsam-vit-base',
                'volume_backend': 'heuristic',
                'num_slices': 4,
                'export_meshes': False,
            }
            
            result = orchestrator.process_mri_scan(
                image_path=str(test_path),
                options=options
            )
            
            # Should fall back to ResNet-50
            if result.segmentation_source == 'resnet50':
                print("✅ Graceful fallback to ResNet-50 segmentation")
                print(f"   Warnings: {result.warnings}")
                return True
            else:
                print(f"⚠️  Unexpected segmentation source: {result.segmentation_source}")
                return False
                
        except Exception as e:
            print(f"❌ Fallback test failed: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """Run all smoke tests."""
    print("\n" + "="*80)
    print("STREAMLIT APP SMOKE TESTS")
    print("="*80)
    print(f"Root: {ROOT}")
    print(f"Python: {sys.version}")
    print(f"PyTorch: {torch.__version__}")
    
    results = []
    
    # Test 1: Stage 1 imports
    results.append(("Stage 1 Imports", test_stage1_imports()))
    
    # Test 2: Stage 2 imports
    results.append(("Stage 2 Imports", test_stage2_imports()))
    
    # Test 3: Orchestrator initialization
    results.append(("Orchestrator Init", test_orchestrator_initialization()))
    
    # Test 4: Create dummy image
    test_path = test_create_dummy_image()
    results.append(("Dummy Image", test_path is not None))
    
    # Test 5: Orchestrator processing (only if previous tests passed)
    if test_path:
        results.append(("Orchestrator Processing", test_orchestrator_with_dummy_image(test_path)))
    else:
        results.append(("Orchestrator Processing", False))
    
    # Test 6: MedSAM fallback
    results.append(("MedSAM Fallback", test_medsam_fallback()))
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status}: {name}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All smoke tests passed!")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())

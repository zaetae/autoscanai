#!/usr/bin/env python3
"""
Smoke test for Stage 2 (3D Reconstruction) via AutoScanOrchestrator.
Tests with heuristic backend, no MedSAM, minimal slices for speed.
"""

import sys
from pathlib import Path

# Add src to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

def main():
    print("\n" + "="*80)
    print("SMOKE TEST: Stage 2 (AutoScanOrchestrator)")
    print("="*80)
    print(f"Root: {ROOT}")
    
    # Import orchestrator
    try:
        from app_orchestrator import AutoScanOrchestrator
        print("✅ AutoScanOrchestrator imported successfully")
    except Exception as e:
        print(f"❌ Failed to import AutoScanOrchestrator: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    # Find a test image
    test_image = None
    for pattern in ["uploads/*.jpg", "uploads/*.png", "data/*.jpg", "data/*.png"]:
        matches = list(ROOT.glob(pattern))
        if matches:
            test_image = matches[0]
            break
    
    if not test_image or not test_image.exists():
        print("❌ No test image found in uploads/ or data/")
        print("   Please place a test MRI image in uploads/ directory")
        return 1
    
    print(f"✅ Test image: {test_image}")
    
    # Initialize orchestrator
    try:
        orchestrator = AutoScanOrchestrator(
            device="cpu",
            cache_models=False,
            verbose=True
        )
        print(f"✅ Orchestrator initialized (device: {orchestrator.device})")
    except Exception as e:
        print(f"❌ Failed to initialize orchestrator: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    # Configure options (minimal for speed)
    options = {
        'use_medsam': False,  # No MedSAM for smoke test
        'volume_backend': 'heuristic',  # Fast, deterministic
        'num_slices': 8,  # Minimal for speed
        'export_meshes': True,  # Test mesh export
        'bbox_thresh': 0.30,
        'bbox_padding': 15,
    }
    
    print("\nConfiguration:")
    for key, value in options.items():
        print(f"  {key}: {value}")
    
    # Run processing
    print("\n" + "-"*80)
    print("Running 3D reconstruction...")
    print("-"*80)
    
    try:
        result = orchestrator.process_mri_scan(
            image_path=str(test_image),
            options=options
        )
        
        print("\n" + "="*80)
        print("RESULTS")
        print("="*80)
        print(f"Status: {result.status}")
        print(f"Device: {result.device_used}")
        print(f"Inference Time: {result.inference_time_ms:.1f}ms")
        print(f"Segmentation Source: {result.segmentation_source}")
        print(f"Bbox Source: {result.bbox_source}")
        print(f"Volume Source: {result.volume_source}")
        print(f"Warnings: {len(result.warnings)}")
        
        if result.warnings:
            print("\nWarnings:")
            for w in result.warnings:
                print(f"  - {w}")
        
        # Check outputs
        print("\nOutput Checks:")
        checks = [
            ("Tumor Mask 2D", result.tumor_mask_2d is not None),
            ("Brain Volume 3D", result.brain_volume_3d is not None),
            ("Tumor Volume 3D", result.tumor_volume_3d is not None),
            ("GradCAM Heatmap", result.gradcam_heatmap is not None),
            ("Depth Map", result.depth_map is not None),
        ]
        
        for name, passed in checks:
            status = "✅" if passed else "❌"
            print(f"  {status} {name}")
        
        # Check file paths
        print("\nGenerated Files:")
        if result.brain_mesh_path:
            exists = result.brain_mesh_path.exists()
            status = "✅" if exists else "❌"
            print(f"  {status} Brain Mesh: {result.brain_mesh_path}")
        
        if result.tumor_mesh_path:
            exists = result.tumor_mesh_path.exists()
            status = "✅" if exists else "❌"
            print(f"  {status} Tumor Mesh: {result.tumor_mesh_path}")
        
        # Check metadata
        print("\nMetadata:")
        print(f"  Models: {result.metadata.get('models', {})}")
        
        # Verify output directory exists and contains expected files
        print("\nOutput Directory Verification:")
        if result.brain_mesh_path:
            output_dir = result.brain_mesh_path.parent.parent
            print(f"  Output Directory: {output_dir}")
            
            # Check for expected files
            volumes_dir = output_dir / "volumes"
            meshes_dir = output_dir / "meshes"
            
            if volumes_dir.exists():
                nii_files = list(volumes_dir.glob("*.nii.gz"))
                print(f"  ✅ Volumes directory exists with {len(nii_files)} NIfTI files")
            else:
                print(f"  ❌ Volumes directory not found")
            
            if meshes_dir.exists():
                obj_files = list(meshes_dir.glob("*.obj"))
                print(f"  ✅ Meshes directory exists with {len(obj_files)} OBJ files")
            else:
                print(f"  ❌ Meshes directory not found")
        
        # Success criteria
        if result.status in ["success", "partial"]:
            print("\n" + "="*80)
            print("✅ SMOKE TEST PASSED")
            print("="*80)
            return 0
        else:
            print("\n" + "="*80)
            print(f"❌ SMOKE TEST FAILED: Status = {result.status}")
            print("="*80)
            return 1
            
    except Exception as e:
        print("\n" + "="*80)
        print(f"❌ SMOKE TEST FAILED: {e}")
        print("="*80)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

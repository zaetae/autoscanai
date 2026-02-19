#!/usr/bin/env python3
"""
Example: 3D Brain and Tumor Reconstruction

This script demonstrates how to use the advanced 3D reconstruction system
to create accurate 3D models from a single 2D MRI slice.

Usage:
    python examples/example_3d_reconstruction.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from brain_3d_reconstructor import Brain3DReconstructor
from advanced_3d_visualizer import Advanced3DVisualizer
import numpy as np
from PIL import Image


def example_basic_reconstruction():
    """
    Example 1: Basic 3D reconstruction from MRI image
    """
    print("\n" + "="*80)
    print("EXAMPLE 1: Basic 3D Reconstruction")
    print("="*80 + "\n")
    
    # Initialize reconstructor
    reconstructor = Brain3DReconstructor(device='cpu')
    
    # Path to your MRI image
    # Replace this with your actual MRI image path
    image_path = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI/data/sample_mri.jpg")
    
    if not image_path.exists():
        print(f"[INFO] Sample image not found at {image_path}")
        print("[INFO] Please provide a valid MRI image path")
        return
    
    # Output directory
    output_dir = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI/results/example_reconstruction")
    
    # Run reconstruction
    results = reconstructor.reconstruct_from_mri(
        image_path=image_path,
        output_dir=output_dir,
        num_slices=64,
        save_intermediate=True
    )
    
    print("\n✓ Basic reconstruction complete!")
    print(f"  Brain volume shape: {results['brain_volume'].shape}")
    print(f"  Tumor voxels: {int(results['tumor_mask_3d'].sum())}")


def example_custom_parameters():
    """
    Example 2: Reconstruction with custom parameters
    """
    print("\n" + "="*80)
    print("EXAMPLE 2: Custom Parameters")
    print("="*80 + "\n")
    
    reconstructor = Brain3DReconstructor(device='cpu')
    
    # Load and preprocess with custom size
    image_path = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI/data/sample_mri.jpg")
    
    if not image_path.exists():
        print("[INFO] Sample image not found. Skipping this example.")
        return
    
    # Custom preprocessing
    img_array, img_tensor = reconstructor.load_and_preprocess_image(
        image_path,
        target_size=(512, 512)  # Higher resolution
    )
    
    # Estimate depth
    depth_map = reconstructor.estimate_depth_map(img_tensor)
    
    # Segment tumor with custom threshold
    tumor_mask = reconstructor.segment_tumor(img_tensor, threshold=0.3)
    
    # Reconstruct with custom parameters
    brain_volume = reconstructor.reconstruct_3d_volume(
        img_array,
        depth_map,
        num_slices=128,  # More slices for higher resolution
        depth_scale=1.5   # More depth variation
    )
    
    print(f"\n✓ Custom reconstruction complete!")
    print(f"  Volume shape: {brain_volume.shape}")
    print(f"  Depth range: [{depth_map.min():.3f}, {depth_map.max():.3f}]")


def example_visualization():
    """
    Example 3: Creating visualizations from existing volumes
    """
    print("\n" + "="*80)
    print("EXAMPLE 3: Advanced Visualization")
    print("="*80 + "\n")
    
    # Initialize visualizer
    viz = Advanced3DVisualizer(
        output_dir=Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI/results/example_viz")
    )
    
    # For this example, we'll create synthetic data
    # In practice, you'd load real NIfTI files
    
    # Create synthetic brain volume
    H, W, D = 128, 128, 64
    brain_volume = np.random.rand(H, W, D).astype(np.float32) * 0.5
    
    # Add a spherical "brain" structure
    center = np.array([H//2, W//2, D//2])
    for i in range(H):
        for j in range(W):
            for k in range(D):
                dist = np.sqrt((i-center[0])**2 + (j-center[1])**2 + (k-center[2])**2)
                if dist < 40:
                    brain_volume[i, j, k] = 0.7 + 0.3 * np.random.rand()
    
    # Create synthetic tumor
    tumor_mask = np.zeros((H, W, D), dtype=bool)
    tumor_center = np.array([H//2 + 15, W//2 - 10, D//2])
    for i in range(H):
        for j in range(W):
            for k in range(D):
                dist = np.sqrt((i-tumor_center[0])**2 + (j-tumor_center[1])**2 + (k-tumor_center[2])**2)
                if dist < 8:
                    tumor_mask[i, j, k] = True
    
    # Create visualizations
    print("[VIZ] Creating multi-view slices...")
    viz.create_multi_view_slices(
        brain_volume,
        tumor_mask,
        title="Example 3D Reconstruction"
    )
    
    print("[VIZ] Creating slice montage...")
    viz.create_slice_montage(brain_volume, num_slices=16)
    
    print("[VIZ] Rendering 3D mesh...")
    viz.render_3d_mesh(
        tumor_mask,
        color='red',
        opacity=0.8,
        smooth=True
    )
    
    print("\n✓ Visualization complete!")


def example_mesh_export():
    """
    Example 4: Exporting 3D meshes
    """
    print("\n" + "="*80)
    print("EXAMPLE 4: Mesh Export")
    print("="*80 + "\n")
    
    viz = Advanced3DVisualizer()
    
    # Create synthetic tumor mask
    H, W, D = 64, 64, 64
    tumor_mask = np.zeros((H, W, D), dtype=bool)
    center = np.array([H//2, W//2, D//2])
    
    for i in range(H):
        for j in range(W):
            for k in range(D):
                dist = np.sqrt((i-center[0])**2 + (j-center[1])**2 + (k-center[2])**2)
                if dist < 15:
                    tumor_mask[i, j, k] = True
    
    # Export in different formats
    output_dir = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI/results/example_meshes")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("[EXPORT] Exporting OBJ mesh...")
    viz.export_mesh(
        tumor_mask,
        output_path=output_dir / "tumor.obj",
        format='obj',
        smooth=True
    )
    
    print("\n✓ Mesh export complete!")
    print(f"  Mesh saved to: {output_dir / 'tumor.obj'}")
    print("  You can import this mesh into Blender, MeshLab, or other 3D software")


def example_comparison():
    """
    Example 5: Comparing multiple reconstructions
    """
    print("\n" + "="*80)
    print("EXAMPLE 5: Comparison Visualization")
    print("="*80 + "\n")
    
    viz = Advanced3DVisualizer()
    
    # Create three different synthetic volumes
    H, W, D = 128, 128, 64
    
    # Volume 1: Baseline
    vol1 = np.random.rand(H, W, D).astype(np.float32) * 0.5
    
    # Volume 2: With small tumor
    vol2 = vol1.copy()
    center = np.array([H//2, W//2, D//2])
    for i in range(H):
        for j in range(W):
            for k in range(D):
                dist = np.sqrt((i-center[0])**2 + (j-center[1])**2 + (k-center[2])**2)
                if dist < 8:
                    vol2[i, j, k] = 0.9
    
    # Volume 3: With larger tumor
    vol3 = vol1.copy()
    for i in range(H):
        for j in range(W):
            for k in range(D):
                dist = np.sqrt((i-center[0])**2 + (j-center[1])**2 + (k-center[2])**2)
                if dist < 12:
                    vol3[i, j, k] = 0.9
    
    # Create comparison
    print("[VIZ] Creating comparison view...")
    viz.create_comparison_view(
        volumes=[vol1, vol2, vol3],
        titles=["Baseline", "Small Tumor", "Large Tumor"]
    )
    
    print("\n✓ Comparison complete!")


def example_complete_pipeline():
    """
    Example 6: Complete pipeline from image to all outputs
    """
    print("\n" + "="*80)
    print("EXAMPLE 6: Complete Pipeline")
    print("="*80 + "\n")
    
    # This demonstrates the full workflow
    image_path = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI/data/sample_mri.jpg")
    
    if not image_path.exists():
        print("[INFO] Sample image not found. Skipping this example.")
        print("[INFO] To run this example, provide a valid MRI image path")
        return
    
    # Initialize components
    reconstructor = Brain3DReconstructor(device='cpu')
    viz = Advanced3DVisualizer()
    
    output_dir = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI/results/complete_example")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Reconstruct
    print("\n[STEP 1] Running 3D reconstruction...")
    results = reconstructor.reconstruct_from_mri(
        image_path=image_path,
        output_dir=output_dir / "volumes",
        num_slices=64
    )
    
    # Step 2: Visualize
    print("\n[STEP 2] Creating visualizations...")
    viz.output_dir = output_dir / "visualizations"
    viz.output_dir.mkdir(exist_ok=True)
    
    viz.create_multi_view_slices(
        results['brain_volume'],
        results['tumor_mask_3d']
    )
    
    viz.visualize_reconstruction_pipeline(
        results['original_image'],
        results['depth_map'],
        results['tumor_mask_2d'],
        results['brain_volume'],
        results['tumor_mask_3d']
    )
    
    # Step 3: Export mesh
    if results['tumor_mask_3d'].any():
        print("\n[STEP 3] Exporting 3D mesh...")
        mesh_dir = output_dir / "meshes"
        mesh_dir.mkdir(exist_ok=True)
        
        viz.export_mesh(
            results['tumor_mask_3d'],
            output_path=mesh_dir / "tumor.obj"
        )
    
    print("\n✓ Complete pipeline finished!")
    print(f"  All outputs saved to: {output_dir}")


def main():
    """Run all examples"""
    print("\n" + "="*80)
    print("3D BRAIN RECONSTRUCTION - EXAMPLES")
    print("="*80)
    print("\nThis script demonstrates various features of the 3D reconstruction system.")
    print("Some examples use synthetic data for demonstration purposes.")
    print("\n" + "="*80 + "\n")
    
    # Run examples
    try:
        # Example 1: Basic reconstruction
        # example_basic_reconstruction()
        
        # Example 2: Custom parameters
        # example_custom_parameters()
        
        # Example 3: Visualization (uses synthetic data)
        example_visualization()
        
        # Example 4: Mesh export (uses synthetic data)
        example_mesh_export()
        
        # Example 5: Comparison (uses synthetic data)
        example_comparison()
        
        # Example 6: Complete pipeline
        # example_complete_pipeline()
        
        print("\n" + "="*80)
        print("ALL EXAMPLES COMPLETED")
        print("="*80)
        print("\nTo run examples with real MRI data:")
        print("  1. Place your MRI image at: data/sample_mri.jpg")
        print("  2. Uncomment the relevant example functions in main()")
        print("  3. Run: python examples/example_3d_reconstruction.py")
        print("\n" + "="*80 + "\n")
        
    except Exception as e:
        print(f"\n[ERROR] Example failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

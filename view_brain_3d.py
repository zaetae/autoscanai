#!/usr/bin/env python3
"""
Enhanced Interactive 3D Brain Viewer

Shows the actual brain structure with proper volume rendering
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import nibabel as nib
from skimage.measure import marching_cubes
import pyvista as pv

def load_nifti_volume(nifti_path):
    """Load NIfTI volume."""
    print(f"Loading: {nifti_path}")
    img = nib.load(str(nifti_path))
    volume = img.get_fdata()
    print(f"  Volume shape: {volume.shape}")
    print(f"  Value range: {volume.min():.3f} to {volume.max():.3f}")
    return volume

def create_brain_mesh(volume, threshold_percentile=30, smoothing=15):
    """
    Create 3D mesh from brain volume.
    
    Uses adaptive thresholding to capture brain structure.
    """
    print(f"\nCreating brain mesh...")
    
    # Use percentile-based threshold for better brain structure
    threshold = np.percentile(volume[volume > 0], threshold_percentile)
    print(f"  Using threshold: {threshold:.3f} ({threshold_percentile}th percentile)")
    
    try:
        # Extract isosurface
        verts, faces, normals, values = marching_cubes(
            volume,
            level=threshold,
            spacing=(1.0, 1.0, 1.0)
        )
        
        print(f"  Generated {len(verts):,} vertices and {len(faces):,} faces")
        
        # Create PyVista mesh
        faces_pv = np.hstack([[3] + list(face) for face in faces])
        mesh = pv.PolyData(verts, faces_pv)
        
        # Smooth
        if smoothing > 0:
            print(f"  Smoothing mesh...")
            mesh = mesh.smooth(n_iter=smoothing, relaxation_factor=0.1)
        
        # Compute normals
        mesh = mesh.compute_normals()
        
        return mesh
    
    except Exception as e:
        print(f"  Error: {e}")
        return None

def create_tumor_mesh(volume, threshold=0.5, smoothing=10):
    """Create mesh from tumor mask."""
    print(f"\nCreating tumor mesh...")
    
    # Check if there's actual tumor data
    tumor_voxels = (volume > threshold).sum()
    total_voxels = volume.size
    tumor_percent = (tumor_voxels / total_voxels) * 100
    
    print(f"  Tumor voxels: {tumor_voxels:,} ({tumor_percent:.1f}% of volume)")
    
    # If tumor is too large (>50%), it's likely a false detection
    if tumor_percent > 50:
        print(f"  ⚠ Warning: Tumor detected in {tumor_percent:.1f}% of volume")
        print(f"  This suggests the network needs training.")
        print(f"  Showing anyway for demonstration...")
    
    if tumor_voxels == 0:
        print(f"  No tumor detected")
        return None
    
    try:
        verts, faces, normals, values = marching_cubes(
            volume,
            level=threshold,
            spacing=(1.0, 1.0, 1.0)
        )
        
        print(f"  Generated {len(verts):,} vertices and {len(faces):,} faces")
        
        faces_pv = np.hstack([[3] + list(face) for face in faces])
        mesh = pv.PolyData(verts, faces_pv)
        
        if smoothing > 0:
            mesh = mesh.smooth(n_iter=smoothing, relaxation_factor=0.1)
        
        mesh = mesh.compute_normals()
        
        return mesh
    
    except Exception as e:
        print(f"  Error: {e}")
        return None

def view_interactive_brain(
    brain_path=None,
    tumor_path=None,
    brain_threshold=30,
    show_brain=True,
    show_tumor=True,
    brain_color='beige',
    tumor_color='red',
    brain_opacity=0.8,
    tumor_opacity=1.0
):
    """Launch interactive 3D viewer with proper brain rendering."""
    
    plotter = pv.Plotter(window_size=(1400, 1000))
    plotter.set_background('white')
    
    meshes_added = False
    
    # Add brain mesh
    if brain_path and show_brain:
        brain_volume = load_nifti_volume(brain_path)
        brain_mesh = create_brain_mesh(
            brain_volume,
            threshold_percentile=brain_threshold,
            smoothing=15
        )
        
        if brain_mesh:
            plotter.add_mesh(
                brain_mesh,
                color=brain_color,
                opacity=brain_opacity,
                smooth_shading=True,
                specular=0.5,
                specular_power=15,
                name='brain'
            )
            meshes_added = True
            print(f"  ✓ Brain mesh added")
    
    # Add tumor mesh
    if tumor_path and show_tumor:
        tumor_volume = load_nifti_volume(tumor_path)
        tumor_mesh = create_tumor_mesh(tumor_volume, threshold=0.5, smoothing=10)
        
        if tumor_mesh:
            plotter.add_mesh(
                tumor_mesh,
                color=tumor_color,
                opacity=tumor_opacity,
                smooth_shading=True,
                specular=0.8,
                specular_power=20,
                name='tumor'
            )
            meshes_added = True
            print(f"  ✓ Tumor mesh added")
    
    if not meshes_added:
        print("\n✗ No meshes to display!")
        return
    
    # Enhanced lighting for better 3D perception
    plotter.add_light(pv.Light(position=(10, 10, 10), intensity=0.6, light_type='scene light'))
    plotter.add_light(pv.Light(position=(-10, -10, 10), intensity=0.4, light_type='scene light'))
    plotter.add_light(pv.Light(position=(0, 10, -10), intensity=0.3, light_type='scene light'))
    
    # Add axes
    plotter.add_axes(
        xlabel='Left ← → Right',
        ylabel='Back ← → Front',
        zlabel='Bottom ← → Top',
        line_width=3
    )
    
    # Add instructions
    instructions = [
        "🧠 INTERACTIVE 3D BRAIN VIEWER",
        "",
        "🖱️  MOUSE CONTROLS:",
        "   • Left Click + Drag → Rotate 360°",
        "   • Right Click + Drag → Pan/Move",
        "   • Scroll Wheel → Zoom In/Out",
        "   • Middle Click → Reset View",
        "",
        "⌨️  KEYBOARD SHORTCUTS:",
        "   • 'q' → Quit Viewer",
        "   • 'r' → Reset Camera",
        "   • 's' → Save Screenshot",
        "   • 'w' → Toggle Wireframe",
        "   • 'u' → Toggle Surface/Points",
        "",
        "💡 TIP: Drag to rotate and see",
        "    the brain from all angles!"
    ]
    
    plotter.add_text(
        '\n'.join(instructions),
        position='upper_left',
        font_size=11,
        color='black',
        font='arial'
    )
    
    # Set good initial camera position
    plotter.camera_position = [
        (300, 300, 300),  # Camera position
        (128, 128, 16),   # Focal point (center of brain)
        (0, 0, 1)         # View up direction
    ]
    
    print("\n" + "="*80)
    print("🧠 LAUNCHING INTERACTIVE 3D BRAIN VIEWER")
    print("="*80)
    print("\n✨ The 3D viewer window should open now!")
    print("\n🖱️  Use your mouse to:")
    print("   • LEFT CLICK + DRAG to rotate the brain")
    print("   • RIGHT CLICK + DRAG to move the view")
    print("   • SCROLL WHEEL to zoom in/out")
    print("\n⌨️  Keyboard shortcuts:")
    print("   • Press 'r' to reset the camera view")
    print("   • Press 's' to save a screenshot")
    print("   • Press 'q' to quit")
    print("\n" + "="*80 + "\n")
    
    plotter.show()
    print("\n✓ Viewer closed")

def main():
    parser = argparse.ArgumentParser(
        description='Interactive 3D Brain Viewer with Rotation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # View brain only (recommended)
  python view_brain_3d.py results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz
  
  # View brain with tumor
  python view_brain_3d.py \\
      results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz \\
      --tumor results/demo_test/Te-me_0304/Te-me_0304_tumor_mask_3d.nii.gz
  
  # Adjust brain detail level (lower = more detail)
  python view_brain_3d.py results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz --threshold 20
  
  # Brain only, semi-transparent
  python view_brain_3d.py results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz --brain-opacity 0.5
        """
    )
    
    parser.add_argument('brain', type=str, help='Path to brain NIfTI file')
    parser.add_argument('--tumor', type=str, help='Path to tumor NIfTI file (optional)')
    parser.add_argument('--threshold', type=int, default=30, help='Brain threshold percentile (default: 30)')
    parser.add_argument('--no-brain', action='store_true', help='Hide brain mesh')
    parser.add_argument('--no-tumor', action='store_true', help='Hide tumor mesh')
    parser.add_argument('--brain-color', type=str, default='beige', help='Brain color')
    parser.add_argument('--tumor-color', type=str, default='red', help='Tumor color')
    parser.add_argument('--brain-opacity', type=float, default=0.8, help='Brain opacity (0-1)')
    parser.add_argument('--tumor-opacity', type=float, default=1.0, help='Tumor opacity (0-1)')
    
    args = parser.parse_args()
    
    brain_path = Path(args.brain)
    tumor_path = Path(args.tumor) if args.tumor else None
    
    if not brain_path.exists():
        print(f"Error: Brain file not found: {brain_path}")
        sys.exit(1)
    
    if tumor_path and not tumor_path.exists():
        print(f"Error: Tumor file not found: {tumor_path}")
        sys.exit(1)
    
    view_interactive_brain(
        brain_path=brain_path,
        tumor_path=tumor_path,
        brain_threshold=args.threshold,
        show_brain=not args.no_brain,
        show_tumor=not args.no_tumor,
        brain_color=args.brain_color,
        tumor_color=args.tumor_color,
        brain_opacity=args.brain_opacity,
        tumor_opacity=args.tumor_opacity
    )

if __name__ == '__main__':
    main()

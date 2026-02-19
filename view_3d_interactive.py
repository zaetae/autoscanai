#!/usr/bin/env python3
"""
Interactive 3D Viewer for Brain and Tumor Reconstruction

This script provides a fully interactive 3D viewer where you can:
- Rotate the 3D model with your mouse
- Zoom in/out
- Pan around
- View from any angle
- Toggle between brain and tumor views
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
    img = nib.load(str(nifti_path))
    volume = img.get_fdata()
    return volume

def create_mesh_from_volume(volume, threshold=0.5, smoothing_iterations=10):
    """
    Create 3D mesh from volume using marching cubes.
    
    Args:
        volume: 3D numpy array
        threshold: Isosurface threshold
        smoothing_iterations: Number of smoothing iterations
    
    Returns:
        PyVista mesh
    """
    print(f"Creating mesh from volume of shape {volume.shape}...")
    
    # For binary masks, use threshold 0.5
    # For intensity volumes, use mean intensity
    if volume.max() <= 1.0:
        level = threshold
    else:
        level = volume.mean()
    
    try:
        # Extract isosurface using marching cubes
        verts, faces, normals, values = marching_cubes(
            volume,
            level=level,
            spacing=(1.0, 1.0, 1.0)
        )
        
        print(f"  Generated {len(verts)} vertices and {len(faces)} faces")
        
        # Create PyVista mesh
        faces_pv = np.hstack([[3] + list(face) for face in faces])
        mesh = pv.PolyData(verts, faces_pv)
        
        # Smooth the mesh
        if smoothing_iterations > 0:
            print(f"  Smoothing mesh ({smoothing_iterations} iterations)...")
            mesh = mesh.smooth(n_iter=smoothing_iterations, relaxation_factor=0.1)
        
        # Compute normals for better lighting
        mesh = mesh.compute_normals()
        
        return mesh
    
    except Exception as e:
        print(f"Error creating mesh: {e}")
        return None

def view_interactive_3d(
    brain_path=None,
    tumor_path=None,
    show_brain=True,
    show_tumor=True,
    brain_color='lightgray',
    tumor_color='red',
    brain_opacity=0.3,
    tumor_opacity=1.0,
    window_size=(1200, 900)
):
    """
    Launch interactive 3D viewer.
    
    Args:
        brain_path: Path to brain NIfTI file
        tumor_path: Path to tumor NIfTI file
        show_brain: Show brain mesh
        show_tumor: Show tumor mesh
        brain_color: Color for brain mesh
        tumor_color: Color for tumor mesh
        brain_opacity: Opacity for brain (0-1)
        tumor_opacity: Opacity for tumor (0-1)
        window_size: Window size (width, height)
    """
    # Create plotter
    plotter = pv.Plotter(window_size=window_size)
    plotter.set_background('black')
    
    meshes_added = False
    
    # Load and add brain mesh
    if brain_path and show_brain:
        print(f"\nLoading brain volume: {brain_path}")
        brain_volume = load_nifti_volume(brain_path)
        brain_mesh = create_mesh_from_volume(brain_volume, threshold=0.3, smoothing_iterations=15)
        
        if brain_mesh:
            plotter.add_mesh(
                brain_mesh,
                color=brain_color,
                opacity=brain_opacity,
                smooth_shading=True,
                name='brain'
            )
            meshes_added = True
            print(f"  ✓ Brain mesh added (opacity={brain_opacity})")
    
    # Load and add tumor mesh
    if tumor_path and show_tumor:
        print(f"\nLoading tumor volume: {tumor_path}")
        tumor_volume = load_nifti_volume(tumor_path)
        
        # Check if tumor exists
        if tumor_volume.max() > 0:
            tumor_mesh = create_mesh_from_volume(tumor_volume, threshold=0.5, smoothing_iterations=10)
            
            if tumor_mesh:
                plotter.add_mesh(
                    tumor_mesh,
                    color=tumor_color,
                    opacity=tumor_opacity,
                    smooth_shading=True,
                    name='tumor'
                )
                meshes_added = True
                print(f"  ✓ Tumor mesh added (opacity={tumor_opacity})")
        else:
            print("  ⚠ No tumor detected in volume")
    
    if not meshes_added:
        print("\n✗ No meshes to display!")
        return
    
    # Add lighting
    plotter.add_light(pv.Light(position=(10, 10, 10), intensity=0.8))
    plotter.add_light(pv.Light(position=(-10, -10, 10), intensity=0.5))
    
    # Add axes
    plotter.add_axes(
        xlabel='X (Left-Right)',
        ylabel='Y (Front-Back)',
        zlabel='Z (Top-Bottom)'
    )
    
    # Add text instructions
    instructions = [
        "INTERACTIVE 3D VIEWER",
        "",
        "Mouse Controls:",
        "  • Left Click + Drag: Rotate",
        "  • Right Click + Drag: Pan",
        "  • Scroll Wheel: Zoom",
        "  • Middle Click: Reset View",
        "",
        "Keyboard:",
        "  • 'q': Quit",
        "  • 'r': Reset Camera",
        "  • 's': Screenshot",
        "  • 'w': Wireframe Toggle"
    ]
    
    plotter.add_text(
        '\n'.join(instructions),
        position='upper_left',
        font_size=10,
        color='white'
    )
    
    # Set camera position for good initial view
    plotter.camera_position = 'iso'
    
    # Show the plot
    print("\n" + "="*80)
    print("LAUNCHING INTERACTIVE 3D VIEWER")
    print("="*80)
    print("\nControls:")
    print("  • Left Click + Drag: Rotate the 3D model")
    print("  • Right Click + Drag: Pan/move the view")
    print("  • Scroll Wheel: Zoom in/out")
    print("  • Press 'r': Reset camera to default view")
    print("  • Press 's': Save screenshot")
    print("  • Press 'q': Quit viewer")
    print("\nClose the window or press 'q' to exit.")
    print("="*80 + "\n")
    
    plotter.show()

def main():
    parser = argparse.ArgumentParser(
        description='Interactive 3D Viewer for Brain and Tumor Reconstruction',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # View brain only
  python view_3d_interactive.py --brain results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz
  
  # View tumor only
  python view_3d_interactive.py --tumor results/demo_test/Te-me_0304/Te-me_0304_tumor_mask_3d.nii.gz
  
  # View both brain and tumor
  python view_3d_interactive.py \\
      --brain results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz \\
      --tumor results/demo_test/Te-me_0304/Te-me_0304_tumor_mask_3d.nii.gz
  
  # View tumor with transparent brain
  python view_3d_interactive.py \\
      --brain results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz \\
      --tumor results/demo_test/Te-me_0304/Te-me_0304_tumor_mask_3d.nii.gz \\
      --brain-opacity 0.2
  
  # View tumor only with custom color
  python view_3d_interactive.py \\
      --tumor results/demo_test/Te-me_0304/Te-me_0304_tumor_mask_3d.nii.gz \\
      --tumor-color yellow
        """
    )
    
    parser.add_argument('--brain', type=str, help='Path to brain NIfTI file')
    parser.add_argument('--tumor', type=str, help='Path to tumor NIfTI file')
    parser.add_argument('--no-brain', action='store_true', help='Hide brain mesh')
    parser.add_argument('--no-tumor', action='store_true', help='Hide tumor mesh')
    parser.add_argument('--brain-color', type=str, default='lightgray', help='Brain color (default: lightgray)')
    parser.add_argument('--tumor-color', type=str, default='red', help='Tumor color (default: red)')
    parser.add_argument('--brain-opacity', type=float, default=0.3, help='Brain opacity 0-1 (default: 0.3)')
    parser.add_argument('--tumor-opacity', type=float, default=1.0, help='Tumor opacity 0-1 (default: 1.0)')
    parser.add_argument('--window-size', type=int, nargs=2, default=[1200, 900], help='Window size (width height)')
    
    args = parser.parse_args()
    
    # Check if at least one file is provided
    if not args.brain and not args.tumor:
        print("Error: Please provide at least one file (--brain or --tumor)")
        parser.print_help()
        sys.exit(1)
    
    # Convert paths
    brain_path = Path(args.brain) if args.brain else None
    tumor_path = Path(args.tumor) if args.tumor else None
    
    # Check files exist
    if brain_path and not brain_path.exists():
        print(f"Error: Brain file not found: {brain_path}")
        sys.exit(1)
    
    if tumor_path and not tumor_path.exists():
        print(f"Error: Tumor file not found: {tumor_path}")
        sys.exit(1)
    
    # Launch viewer
    view_interactive_3d(
        brain_path=brain_path,
        tumor_path=tumor_path,
        show_brain=not args.no_brain,
        show_tumor=not args.no_tumor,
        brain_color=args.brain_color,
        tumor_color=args.tumor_color,
        brain_opacity=args.brain_opacity,
        tumor_opacity=args.tumor_opacity,
        window_size=tuple(args.window_size)
    )

if __name__ == '__main__':
    main()

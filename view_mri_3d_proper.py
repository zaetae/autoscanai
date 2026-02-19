#!/usr/bin/env python3
"""
Proper 3D MRI Viewer - Shows actual brain structure

This viewer uses surface rendering with proper thresholding to show
the REAL brain structure from your MRI data.
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import nibabel as nib
from skimage.measure import marching_cubes
from scipy.ndimage import gaussian_filter
import pyvista as pv

def load_nifti_volume(nifti_path):
    """Load NIfTI volume."""
    print(f"Loading: {nifti_path}")
    img = nib.load(str(nifti_path))
    volume = img.get_fdata()
    print(f"  Volume shape: {volume.shape}")
    print(f"  Value range: {volume.min():.3f} to {volume.max():.3f}")
    return volume

def create_brain_surface(volume, threshold_percentile=40, smoothing=5):
    """
    Create brain surface mesh using marching cubes.
    
    Args:
        volume: 3D numpy array
        threshold_percentile: Percentile for thresholding (lower = more detail)
        smoothing: Gaussian smoothing sigma
    """
    print(f"\n[INFO] Creating brain surface...")
    
    # Smooth slightly to reduce noise
    if smoothing > 0:
        print(f"  Applying smoothing (sigma={smoothing})...")
        volume_smooth = gaussian_filter(volume, sigma=smoothing)
    else:
        volume_smooth = volume
    
    # Calculate threshold
    non_zero = volume_smooth[volume_smooth > 0]
    if len(non_zero) == 0:
        print("  Error: No non-zero voxels found!")
        return None
    
    threshold = np.percentile(non_zero, threshold_percentile)
    print(f"  Using threshold: {threshold:.4f} ({threshold_percentile}th percentile)")
    
    # Count voxels above threshold
    brain_voxels = (volume_smooth > threshold).sum()
    total_voxels = volume_smooth.size
    percent = (brain_voxels / total_voxels) * 100
    print(f"  Brain voxels: {brain_voxels:,} ({percent:.1f}% of volume)")
    
    try:
        # Extract surface using marching cubes
        print(f"  Extracting surface with marching cubes...")
        verts, faces, normals, values = marching_cubes(
            volume_smooth,
            level=threshold,
            spacing=(1.0, 1.0, 1.0),
            step_size=1
        )
        
        print(f"  ✓ Generated {len(verts):,} vertices and {len(faces):,} faces")
        
        # Create PyVista mesh
        faces_pv = np.hstack([[3] + list(face) for face in faces])
        mesh = pv.PolyData(verts, faces_pv)
        
        # Compute normals for better lighting
        mesh = mesh.compute_normals(cell_normals=False, point_normals=True)
        
        # Optional: Smooth the mesh slightly
        mesh = mesh.smooth(n_iter=10, relaxation_factor=0.05)
        
        return mesh
    
    except Exception as e:
        print(f"  Error creating mesh: {e}")
        return None

def view_brain_3d(
    brain_path,
    threshold=40,
    smoothing=5,
    color='beige',
    show_edges=False
):
    """
    View brain using surface rendering.
    """
    print("\n" + "="*80)
    print("3D BRAIN SURFACE VIEWER")
    print("="*80)
    
    # Load volume
    volume = load_nifti_volume(brain_path)
    
    # Create surface mesh
    mesh = create_brain_surface(volume, threshold_percentile=threshold, smoothing=smoothing)
    
    if mesh is None:
        print("\n✗ Failed to create brain mesh!")
        return
    
    # Create plotter
    plotter = pv.Plotter(window_size=(1400, 1000))
    plotter.set_background('white')
    
    # Add brain mesh
    plotter.add_mesh(
        mesh,
        color=color,
        smooth_shading=True,
        specular=0.5,
        specular_power=20,
        show_edges=show_edges,
        edge_color='gray' if show_edges else None
    )
    
    # Add better lighting
    light1 = pv.Light(position=(10, 10, 10), intensity=0.6)
    light2 = pv.Light(position=(-10, -10, 10), intensity=0.4)
    light3 = pv.Light(position=(0, 10, -10), intensity=0.3)
    plotter.add_light(light1)
    plotter.add_light(light2)
    plotter.add_light(light3)
    
    # Add axes
    plotter.add_axes(
        xlabel='Left ← → Right',
        ylabel='Back ← → Front',
        zlabel='Bottom ← → Top',
        line_width=3
    )
    
    # Add instructions
    instructions = [
        "🧠 3D BRAIN VIEWER",
        "",
        "Showing REAL brain structure",
        "from your MRI data",
        "",
        "🖱️  MOUSE:",
        "  • Left Drag → Rotate",
        "  • Right Drag → Pan",
        "  • Scroll → Zoom",
        "",
        "⌨️  KEYBOARD:",
        "  • 'q' → Quit",
        "  • 'r' → Reset View",
        "  • 's' → Screenshot",
        "  • 'w' → Wireframe",
        "",
        f"Threshold: {threshold}%",
        f"Vertices: {mesh.n_points:,}",
        f"Faces: {mesh.n_cells:,}"
    ]
    
    plotter.add_text(
        '\n'.join(instructions),
        position='upper_left',
        font_size=11,
        color='black'
    )
    
    # Set camera
    plotter.camera_position = [
        (volume.shape[0] * 2, volume.shape[1] * 2, volume.shape[2] * 2),
        (volume.shape[0] // 2, volume.shape[1] // 2, volume.shape[2] // 2),
        (0, 0, 1)
    ]
    
    print("\n" + "="*80)
    print("🧠 LAUNCHING 3D VIEWER")
    print("="*80)
    print("\n✨ Showing REAL brain structure from your MRI!")
    print("\n🖱️  Drag to rotate and explore")
    print("💡 If you want more/less detail, adjust --threshold")
    print("   Lower threshold = more detail")
    print("   Higher threshold = smoother surface")
    print("\n" + "="*80 + "\n")
    
    plotter.show()
    print("\n✓ Viewer closed")

def main():
    parser = argparse.ArgumentParser(
        description='3D Brain Surface Viewer - Shows Real Brain Structure',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # View with default settings
  python view_mri_3d_proper.py results/atlas_brain/brain_3d_atlas.nii.gz
  
  # More detail (lower threshold)
  python view_mri_3d_proper.py brain.nii.gz --threshold 30
  
  # Less detail (higher threshold, smoother)
  python view_mri_3d_proper.py brain.nii.gz --threshold 50
  
  # Show mesh edges
  python view_mri_3d_proper.py brain.nii.gz --show-edges
  
  # Different color
  python view_mri_3d_proper.py brain.nii.gz --color pink
  
  # Less smoothing (more detail)
  python view_mri_3d_proper.py brain.nii.gz --smoothing 2
        """
    )
    
    parser.add_argument('brain', type=str, help='Path to brain NIfTI file')
    parser.add_argument('--threshold', type=int, default=40,
                       help='Threshold percentile (default: 40, lower=more detail)')
    parser.add_argument('--smoothing', type=int, default=5,
                       help='Smoothing sigma (default: 5, lower=more detail)')
    parser.add_argument('--color', type=str, default='beige',
                       help='Brain color (default: beige)')
    parser.add_argument('--show-edges', action='store_true',
                       help='Show mesh edges')
    
    args = parser.parse_args()
    
    brain_path = Path(args.brain)
    
    if not brain_path.exists():
        print(f"Error: File not found: {brain_path}")
        sys.exit(1)
    
    view_brain_3d(
        brain_path=brain_path,
        threshold=args.threshold,
        smoothing=args.smoothing,
        color=args.color,
        show_edges=args.show_edges
    )

if __name__ == '__main__':
    main()

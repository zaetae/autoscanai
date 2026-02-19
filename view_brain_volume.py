#!/usr/bin/env python3
"""
Volume Rendering 3D Brain Viewer

Shows the FULL 3D brain volume (not just surface) using volume rendering.
This gives you a solid brain that you can see through and rotate.
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import nibabel as nib
import pyvista as pv

def load_nifti_volume(nifti_path):
    """Load NIfTI volume."""
    print(f"Loading: {nifti_path}")
    img = nib.load(str(nifti_path))
    volume = img.get_fdata()
    print(f"  Volume shape: {volume.shape}")
    print(f"  Value range: {volume.min():.3f} to {volume.max():.3f}")
    return volume

def view_brain_volume(
    brain_path,
    opacity='sigmoid',
    cmap='bone',
    show_slices=False
):
    """
    View 3D brain using volume rendering.
    
    This shows the FULL volume, not just the surface.
    """
    print("\n" + "="*80)
    print("VOLUME RENDERING 3D BRAIN VIEWER")
    print("="*80)
    
    # Load volume
    volume = load_nifti_volume(brain_path)
    
    # Normalize to 0-255 for better visualization
    volume_normalized = ((volume - volume.min()) / (volume.max() - volume.min()) * 255).astype(np.uint8)
    
    # Create PyVista plotter
    plotter = pv.Plotter(window_size=(1400, 1000))
    plotter.set_background('black')
    
    # Create volume from numpy array
    # PyVista expects (nz, ny, nx) order
    volume_pv = volume_normalized.transpose(2, 1, 0)
    
    # Create PyVista ImageData
    grid = pv.ImageData()
    grid.dimensions = np.array(volume_pv.shape) + 1
    grid.spacing = (1, 1, 1)
    grid.origin = (0, 0, 0)
    
    # Add the volume data
    grid.cell_data["values"] = volume_pv.flatten(order="F")
    
    print("\n[INFO] Creating volume rendering...")
    print(f"  Grid dimensions: {grid.dimensions}")
    print(f"  Using opacity: {opacity}")
    print(f"  Using colormap: {cmap}")
    
    # Add volume rendering
    plotter.add_volume(
        grid,
        cmap=cmap,
        opacity=opacity,
        shade=True,
        show_scalar_bar=False
    )
    
    # Optionally add slice planes
    if show_slices:
        print("  Adding slice planes...")
        # Add orthogonal slice planes
        slices = grid.slice_orthogonal()
        plotter.add_mesh(slices, opacity=0.5, cmap=cmap)
    
    # Add axes
    plotter.add_axes(
        xlabel='X',
        ylabel='Y',
        zlabel='Z',
        line_width=3
    )
    
    # Add instructions
    instructions = [
        "🧠 VOLUME RENDERING VIEWER",
        "",
        "This shows the FULL 3D brain volume",
        "You can see through it and rotate!",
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
        "",
        "💡 The brain is semi-transparent",
        "   so you can see the structure!"
    ]
    
    plotter.add_text(
        '\n'.join(instructions),
        position='upper_left',
        font_size=11,
        color='white'
    )
    
    # Set camera
    plotter.camera_position = 'iso'
    
    print("\n" + "="*80)
    print("🧠 LAUNCHING VOLUME VIEWER")
    print("="*80)
    print("\n✨ You should see a SOLID 3D brain (not hollow!)")
    print("\n🖱️  Controls:")
    print("   • Drag to rotate and see the full brain")
    print("   • Scroll to zoom in/out")
    print("   • The brain is semi-transparent so you can see inside")
    print("\n" + "="*80 + "\n")
    
    plotter.show()
    print("\n✓ Viewer closed")

def main():
    parser = argparse.ArgumentParser(
        description='Volume Rendering 3D Brain Viewer',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # View brain with volume rendering (shows full solid brain)
  python view_brain_volume.py results/realistic_3d/brain_3d_realistic.nii.gz
  
  # Different opacity modes
  python view_brain_volume.py brain.nii.gz --opacity linear
  python view_brain_volume.py brain.nii.gz --opacity sigmoid
  
  # Different colormaps
  python view_brain_volume.py brain.nii.gz --cmap bone
  python view_brain_volume.py brain.nii.gz --cmap gray
  python view_brain_volume.py brain.nii.gz --cmap viridis
  
  # Show slice planes
  python view_brain_volume.py brain.nii.gz --show-slices
        """
    )
    
    parser.add_argument('brain', type=str, help='Path to brain NIfTI file')
    parser.add_argument('--opacity', type=str, default='sigmoid',
                       choices=['linear', 'sigmoid', 'geom', 'geom_r'],
                       help='Opacity transfer function')
    parser.add_argument('--cmap', type=str, default='bone',
                       help='Colormap (bone, gray, viridis, etc.)')
    parser.add_argument('--show-slices', action='store_true',
                       help='Show orthogonal slice planes')
    
    args = parser.parse_args()
    
    brain_path = Path(args.brain)
    
    if not brain_path.exists():
        print(f"Error: File not found: {brain_path}")
        sys.exit(1)
    
    view_brain_volume(
        brain_path=brain_path,
        opacity=args.opacity,
        cmap=args.cmap,
        show_slices=args.show_slices
    )

if __name__ == '__main__':
    main()

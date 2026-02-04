#!/usr/bin/env python3
"""
Simple 3D Brain Viewer for Streamlit

Creates interactive 3D visualizations without needing Slicer CLI.
Uses matplotlib for static 3D renders that work in Streamlit.
"""

import numpy as np
import nibabel as nib
from pathlib import Path
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from skimage.measure import marching_cubes
from scipy.ndimage import gaussian_filter
import io


def create_3d_renders(nifti_path, output_dir, threshold_percentile=45):
    """
    Create multiple 3D render views from NIfTI file.
    
    Args:
        nifti_path: Path to NIfTI file
        output_dir: Directory to save renders
        threshold_percentile: Percentile for surface threshold
    
    Returns:
        dict with paths to generated images
    """
    nifti_path = Path(nifti_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nCreating 3D renders from: {nifti_path.name}")
    
    # Load volume
    img = nib.load(str(nifti_path))
    volume = img.get_fdata()
    
    # Minimal smoothing to preserve brain surface details
    volume = gaussian_filter(volume, sigma=1.0)
    
    # Threshold
    non_zero = volume[volume > 0]
    if len(non_zero) == 0:
        raise ValueError("Volume is empty")
    
    threshold = np.percentile(non_zero, threshold_percentile)
    
    # Extract surface with finer detail
    print("  Extracting 3D surface...")
    verts, faces, normals, values = marching_cubes(
        volume,
        level=threshold,
        spacing=(1.0, 1.0, 1.0),
        step_size=1  # Finer detail (was 2)
    )
    
    print(f"  Vertices: {len(verts):,}, Faces: {len(faces):,}")
    
    # Decimate if too many vertices (for performance)
    if len(verts) > 100000:
        from skimage.measure import mesh_surface_area
        # Use a simpler decimation: just use every Nth face
        step = max(1, len(faces) // 50000)  # Target ~50k faces
        faces = faces[::step]
        
        # Remove unused vertices and reindex faces
        used_verts = np.unique(faces.flatten())
        old_to_new = np.full(len(verts), -1, dtype=int)
        old_to_new[used_verts] = np.arange(len(used_verts))
        verts = verts[used_verts]
        faces = old_to_new[faces]
        
        print(f"  Decimated to: {len(verts):,} vertices, {len(faces):,} faces")
    
    # Create renders from different angles
    views = [
        ('front', 30, 45),      # elevation, azimuth
        ('side', 30, 135),
        ('top', 90, 0),
        ('angle', 45, 60),
    ]
    
    renders = {}
    
    for view_name, elev, azim in views:
        print(f"  Rendering {view_name} view...")
        
        fig = plt.figure(figsize=(10, 10), facecolor='black')
        ax = fig.add_subplot(111, projection='3d', facecolor='black')
        
        # Create brain-like coloring based on depth and curvature
        # Use multiple coordinates for better depth perception
        x_values = verts[:, 0]
        y_values = verts[:, 1]
        z_values = verts[:, 2]
        
        # Normalize coordinates
        x_norm = (x_values - x_values.min()) / (x_values.max() - x_values.min() + 1e-8)
        y_norm = (y_values - y_values.min()) / (y_values.max() - y_values.min() + 1e-8)
        z_norm = (z_values - z_values.min()) / (z_values.max() - z_values.min() + 1e-8)
        
        # Combine for depth-based coloring (emphasize z and y for brain-like appearance)
        depth_color = 0.4 * x_norm + 0.3 * y_norm + 0.3 * z_norm
        
        # Create realistic brain color map
        from matplotlib.colors import LinearSegmentedColormap
        colors_brain = ['#B8968D', '#C8A696', '#D4B5A8', '#E0C4BA', '#D4B5A8']  # Realistic brain tissue colors
        n_bins = 100
        cmap = LinearSegmentedColormap.from_list('brain', colors_brain, N=n_bins)
        
        # Plot surface with better lighting
        surf = ax.plot_trisurf(
            verts[:, 0], verts[:, 1], verts[:, 2],
            triangles=faces,
            cmap=cmap,
            alpha=0.95,
            edgecolor='none',
            shade=True,
            lightsource=plt.matplotlib.colors.LightSource(azdeg=45, altdeg=60),
            antialiased=True,
            linewidth=0
        )
        
        # Map colors based on combined depth for better perception
        surf.set_array(depth_color)
        
        # Set view angle
        ax.view_init(elev=elev, azim=azim)
        
        # Remove axes
        ax.set_axis_off()
        ax.set_box_aspect([1, 1, 1])
        
        # Set limits
        max_range = np.array([
            verts[:, 0].max() - verts[:, 0].min(),
            verts[:, 1].max() - verts[:, 1].min(),
            verts[:, 2].max() - verts[:, 2].min()
        ]).max() / 2.0
        
        mid_x = (verts[:, 0].max() + verts[:, 0].min()) * 0.5
        mid_y = (verts[:, 1].max() + verts[:, 1].min()) * 0.5
        mid_z = (verts[:, 2].max() + verts[:, 2].min()) * 0.5
        
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
        # Save
        output_path = output_dir / f"brain_3d_{view_name}.png"
        plt.savefig(output_path, dpi=150, bbox_inches='tight', 
                   facecolor='black', edgecolor='none')
        plt.close()
        
        renders[f'view_{view_name}'] = output_path
    
    # Create combined view
    print("  Creating combined view...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 16), facecolor='white',
                            subplot_kw={'projection': '3d'})
    fig.suptitle('3D Brain Reconstruction - Multiple Views', 
                fontsize=20, fontweight='bold')
    
    # Import colormap
    from matplotlib.colors import LinearSegmentedColormap
    colors_brain = ['#B8968D', '#C8A696', '#D4B5A8', '#E0C4BA', '#D4B5A8']
    cmap = LinearSegmentedColormap.from_list('brain', colors_brain, N=100)
    
    # Calculate depth-based coloring
    x_norm = (verts[:, 0] - verts[:, 0].min()) / (verts[:, 0].max() - verts[:, 0].min() + 1e-8)
    y_norm = (verts[:, 1] - verts[:, 1].min()) / (verts[:, 1].max() - verts[:, 1].min() + 1e-8)
    z_norm = (verts[:, 2] - verts[:, 2].min()) / (verts[:, 2].max() - verts[:, 2].min() + 1e-8)
    depth_color = 0.4 * x_norm + 0.3 * y_norm + 0.3 * z_norm
    
    for idx, (view_name, elev, azim) in enumerate(views):
        ax = axes[idx // 2, idx % 2]
        ax.set_facecolor('black')
        
        surf = ax.plot_trisurf(
            verts[:, 0], verts[:, 1], verts[:, 2],
            triangles=faces,
            cmap=cmap,
            alpha=0.95,
            edgecolor='none',
            shade=True,
            lightsource=plt.matplotlib.colors.LightSource(azdeg=45, altdeg=60),
            antialiased=True
        )
        surf.set_array(depth_color)
        
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        ax.set_box_aspect([1, 1, 1])
        ax.set_title(f'{view_name.title()} View', fontsize=14, pad=10)
        
        # Set limits
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    combined_path = output_dir / "brain_3d_combined.png"
    plt.savefig(combined_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    renders['combined'] = combined_path
    
    print("  ✓ All renders created!")
    
    return renders


def create_rotating_gif(nifti_path, output_path, num_frames=36, threshold_percentile=45):
    """
    Create a rotating GIF of the 3D brain.
    
    Args:
        nifti_path: Path to NIfTI file
        output_path: Path to save GIF
        num_frames: Number of frames in rotation
        threshold_percentile: Percentile for surface threshold
    """
    try:
        from PIL import Image
    except ImportError:
        print("PIL not available, skipping GIF creation")
        return None
    
    print(f"\nCreating rotating GIF...")
    
    # Load and process volume
    img = nib.load(str(nifti_path))
    volume = img.get_fdata()
    volume = gaussian_filter(volume, sigma=1.0)  # Minimal smoothing
    
    non_zero = volume[volume > 0]
    threshold = np.percentile(non_zero, threshold_percentile)
    
    verts, faces, normals, values = marching_cubes(
        volume, level=threshold, spacing=(1.0, 1.0, 1.0), step_size=1  # Finer detail
    )
    
    # Decimate if needed
    if len(verts) > 100000:
        step = max(1, len(faces) // 50000)
        faces = faces[::step]
        
        # Remove unused vertices and reindex
        used_verts = np.unique(faces.flatten())
        old_to_new = np.full(len(verts), -1, dtype=int)
        old_to_new[used_verts] = np.arange(len(used_verts))
        verts = verts[used_verts]
        faces = old_to_new[faces]
    
    # Prepare coloring
    from matplotlib.colors import LinearSegmentedColormap
    colors_brain = ['#B8968D', '#C8A696', '#D4B5A8', '#E0C4BA', '#D4B5A8']
    cmap = LinearSegmentedColormap.from_list('brain', colors_brain, N=100)
    
    # Calculate depth-based coloring
    x_norm = (verts[:, 0] - verts[:, 0].min()) / (verts[:, 0].max() - verts[:, 0].min() + 1e-8)
    y_norm = (verts[:, 1] - verts[:, 1].min()) / (verts[:, 1].max() - verts[:, 1].min() + 1e-8)
    z_norm = (verts[:, 2] - verts[:, 2].min()) / (verts[:, 2].max() - verts[:, 2].min() + 1e-8)
    depth_color = 0.4 * x_norm + 0.3 * y_norm + 0.3 * z_norm
    
    # Create frames
    frames = []
    angles = np.linspace(0, 360, num_frames, endpoint=False)
    
    for i, azim in enumerate(angles):
        if i % 6 == 0:
            print(f"  Frame {i+1}/{num_frames}...")
        
        fig = plt.figure(figsize=(8, 8), facecolor='black')
        ax = fig.add_subplot(111, projection='3d', facecolor='black')
        
        surf = ax.plot_trisurf(
            verts[:, 0], verts[:, 1], verts[:, 2],
            triangles=faces,
            cmap=cmap,
            alpha=0.95,
            edgecolor='none',
            shade=True,
            lightsource=plt.matplotlib.colors.LightSource(azdeg=45, altdeg=60),
            antialiased=True
        )
        surf.set_array(depth_color)
        
        ax.view_init(elev=30, azim=azim)
        ax.set_axis_off()
        ax.set_box_aspect([1, 1, 1])
        
        # Save to buffer
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight',
                   facecolor='black', edgecolor='none')
        buf.seek(0)
        frames.append(Image.open(buf))
        plt.close()
    
    # Save as GIF
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=100,  # ms per frame
        loop=0
    )
    
    print(f"  ✓ GIF saved: {output_path}")
    return output_path


if __name__ == "__main__":
    # Test
    test_nifti = Path("test_3d_output/brain_3d_atlas.nii.gz")
    
    if test_nifti.exists():
        output_dir = Path("test_3d_renders")
        
        print("\n" + "="*60)
        print("TESTING 3D RENDER GENERATION")
        print("="*60)
        
        renders = create_3d_renders(test_nifti, output_dir)
        
        print("\nGenerated files:")
        for name, path in renders.items():
            print(f"  ✓ {name}: {path}")
        
        # Create GIF
        gif_path = output_dir / "brain_rotating.gif"
        create_rotating_gif(test_nifti, gif_path, num_frames=24)
        
        print("\n" + "="*60)
        print("✓ TEST COMPLETE")
        print("="*60)
        print(f"\nCheck {output_dir}/ for results!")
    else:
        print(f"Test file not found: {test_nifti}")
        print("Run test_3d_standalone.py first.")

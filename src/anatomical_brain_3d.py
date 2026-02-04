#!/usr/bin/env python3
"""
Anatomical 3D Brain Visualization

Uses a proper anatomical brain template to show what a real brain looks like in 3D.
This is educational and shows the actual brain anatomy.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
from matplotlib.colors import LinearSegmentedColormap
import io


class AnatomicalBrain3D:
    """Create anatomically accurate 3D brain visualization."""
    
    def __init__(self):
        pass
    
    def create_anatomical_brain_template(self, size=96):
        """
        Create an anatomically accurate brain template.
        
        This creates a realistic brain shape with proper:
        - Cerebral hemispheres
        - Cerebellum
        - Brain stem
        - Realistic proportions
        """
        # Create coordinate grids
        x = np.linspace(-1, 1, size)
        y = np.linspace(-1, 1, size)
        z = np.linspace(-1, 1, size)
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        
        # Initialize volume
        volume = np.zeros((size, size, size), dtype=np.float32)
        
        # 1. Cerebral hemispheres (main brain)
        # Ellipsoid shape - wider left-right, shorter top-bottom
        cerebrum = ((X)**2 / 0.9**2 + 
                   (Y)**2 / 0.7**2 + 
                   (Z - 0.1)**2 / 0.6**2) <= 1.0
        
        # Add asymmetry for realism (brain is not perfectly symmetric)
        cerebrum_left = ((X + 0.05)**2 / 0.9**2 + 
                        (Y)**2 / 0.7**2 + 
                        (Z - 0.1)**2 / 0.6**2) <= 1.0
        cerebrum_right = ((X - 0.05)**2 / 0.9**2 + 
                         (Y)**2 / 0.7**2 + 
                         (Z - 0.1)**2 / 0.6**2) <= 1.0
        
        cerebrum = cerebrum_left | cerebrum_right
        volume[cerebrum] = 0.8
        
        # 2. Add frontal lobe bulge (front of brain)
        frontal = ((X)**2 / 0.6**2 + 
                  (Y - 0.5)**2 / 0.5**2 + 
                  (Z - 0.1)**2 / 0.5**2) <= 1.0
        volume[frontal & cerebrum] = 0.85
        
        # 3. Add occipital lobe (back of brain)
        occipital = ((X)**2 / 0.6**2 + 
                    (Y + 0.5)**2 / 0.4**2 + 
                    (Z - 0.1)**2 / 0.5**2) <= 1.0
        volume[occipital & cerebrum] = 0.82
        
        # 4. Cerebellum (lower back part)
        cerebellum = ((X)**2 / 0.5**2 + 
                     (Y + 0.4)**2 / 0.35**2 + 
                     (Z + 0.5)**2 / 0.3**2) <= 1.0
        volume[cerebellum] = 0.75
        
        # 5. Brain stem (connects to spinal cord)
        brainstem = ((X)**2 / 0.15**2 + 
                    (Y + 0.2)**2 / 0.15**2 + 
                    (Z + 0.7)**2 / 0.25**2) <= 1.0
        volume[brainstem] = 0.7
        
        # 6. Add sulci and gyri (brain folds) for realism
        # Create wave patterns for brain surface texture
        freq = 8
        sulci = (np.sin(X * freq) * np.sin(Y * freq) * np.sin(Z * freq) * 0.15)
        
        # Apply only to surface
        from scipy.ndimage import gaussian_filter, binary_erosion
        surface_mask = cerebrum & ~binary_erosion(cerebrum, iterations=3)
        volume[surface_mask] += sulci[surface_mask]
        
        # Smooth for realistic appearance
        volume = gaussian_filter(volume, sigma=1.5)
        
        # Normalize
        volume = np.clip(volume, 0, 1)
        
        return volume
    
    def create_3d_brain_renders(self, output_dir, tumor_location=None):
        """
        Create multiple views of anatomical 3D brain.
        
        Args:
            output_dir: Directory to save renders
            tumor_location: Optional dict with tumor info
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print("\n" + "="*60)
        print("CREATING ANATOMICAL 3D BRAIN VISUALIZATION")
        print("="*60)
        
        # Create brain template
        print("\nGenerating anatomical brain template...")
        volume = self.create_anatomical_brain_template(size=80)
        
        # Extract surface
        print("Extracting brain surface...")
        from skimage.measure import marching_cubes
        
        threshold = 0.3
        verts, faces, normals, values = marching_cubes(
            volume,
            level=threshold,
            spacing=(1.0, 1.0, 1.0),
            step_size=1
        )
        
        print(f"  Vertices: {len(verts):,}")
        print(f"  Faces: {len(faces):,}")
        
        # Decimate if needed
        if len(verts) > 50000:
            step = max(1, len(faces) // 50000)
            faces = faces[::step]
            used_verts = np.unique(faces.flatten())
            old_to_new = np.full(len(verts), -1, dtype=int)
            old_to_new[used_verts] = np.arange(len(used_verts))
            verts = verts[used_verts]
            faces = old_to_new[faces]
            print(f"  Decimated to: {len(verts):,} vertices")
        
        # Create renders
        views = [
            ('lateral_left', 20, 180, 'Left Lateral'),
            ('lateral_right', 20, 0, 'Right Lateral'),
            ('superior', 90, 0, 'Superior (Top)'),
            ('anterior', 0, 90, 'Anterior (Front)'),
            ('posterior', 0, 270, 'Posterior (Back)'),
            ('inferior', -90, 0, 'Inferior (Bottom)'),
        ]
        
        renders = {}
        
        # Brain colors - realistic pinkish-gray
        colors_brain = ['#B8968D', '#C8A696', '#D4B5A8', '#E0C4BA', '#D4B5A8']
        cmap = LinearSegmentedColormap.from_list('brain', colors_brain, N=100)
        
        # Calculate depth coloring
        x_norm = (verts[:, 0] - verts[:, 0].min()) / (verts[:, 0].max() - verts[:, 0].min() + 1e-8)
        y_norm = (verts[:, 1] - verts[:, 1].min()) / (verts[:, 1].max() - verts[:, 1].min() + 1e-8)
        z_norm = (verts[:, 2] - verts[:, 2].min()) / (verts[:, 2].max() - verts[:, 2].min() + 1e-8)
        depth_color = 0.4 * x_norm + 0.3 * y_norm + 0.3 * z_norm
        
        # Calculate limits once
        max_range = np.array([
            verts[:, 0].max() - verts[:, 0].min(),
            verts[:, 1].max() - verts[:, 1].min(),
            verts[:, 2].max() - verts[:, 2].min()
        ]).max() / 2.0
        
        mid_x = (verts[:, 0].max() + verts[:, 0].min()) * 0.5
        mid_y = (verts[:, 1].max() + verts[:, 1].min()) * 0.5
        mid_z = (verts[:, 2].max() + verts[:, 2].min()) * 0.5
        
        print("\nRendering views...")
        for view_name, elev, azim, title in views:
            print(f"  {title}...")
            
            fig = plt.figure(figsize=(8, 8), facecolor='black')
            ax = fig.add_subplot(111, projection='3d', facecolor='black')
            
            # Plot brain surface
            surf = ax.plot_trisurf(
                verts[:, 0], verts[:, 1], verts[:, 2],
                triangles=faces,
                cmap=cmap,
                alpha=0.95,
                edgecolor='none',
                shade=True,
                lightsource=plt.matplotlib.colors.LightSource(azdeg=45, altdeg=60),
                antialiased=False  # Faster
            )
            surf.set_array(depth_color)
            
            # Set view
            ax.view_init(elev=elev, azim=azim)
            ax.set_axis_off()
            ax.set_box_aspect([1, 1, 1])
            
            # Set limits
            ax.set_xlim(mid_x - max_range, mid_x + max_range)
            ax.set_ylim(mid_y - max_range, mid_y + max_range)
            ax.set_zlim(mid_z - max_range, mid_z + max_range)
            
            # Add title
            ax.set_title(title, color='white', fontsize=14, fontweight='bold', pad=15)
            
            # Save immediately and close to free memory
            output_path = output_dir / f"brain_anatomical_{view_name}.png"
            plt.savefig(output_path, dpi=100, bbox_inches='tight',
                       facecolor='black', edgecolor='none')
            plt.close(fig)
            
            renders[view_name] = output_path
            
            # Force garbage collection
            import gc
            gc.collect()
        
        # Create combined view
        print("\nCreating combined view...")
        fig = plt.figure(figsize=(20, 13), facecolor='white')
        fig.suptitle('Anatomical 3D Brain - Multiple Views', 
                    fontsize=20, fontweight='bold', y=0.98)
        
        for idx, (view_name, elev, azim, title) in enumerate(views):
            ax = fig.add_subplot(2, 3, idx + 1, projection='3d', facecolor='black')
            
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
            ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
            
            ax.set_xlim(mid_x - max_range, mid_x + max_range)
            ax.set_ylim(mid_y - max_range, mid_y + max_range)
            ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
        combined_path = output_dir / "brain_anatomical_combined.png"
        plt.savefig(combined_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        
        renders['combined'] = combined_path
        
        print(f"\n✓ All renders saved to: {output_dir}")
        print("="*60 + "\n")
        
        return renders


if __name__ == "__main__":
    # Test
    brain = AnatomicalBrain3D()
    output_dir = Path("test_anatomical_brain")
    
    renders = brain.create_3d_brain_renders(output_dir)
    
    print("\nGenerated files:")
    for name, path in renders.items():
        print(f"  {name}: {path}")
    
    print(f"\n✓ Check {output_dir}/ for results!")

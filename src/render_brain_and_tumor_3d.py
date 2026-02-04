#!/usr/bin/env python3
"""
3D Rendering of Brain + Tumor using PyVista

Renders anatomical brain atlas and tumor as separate meshes with
proper transparency and coloring.

Requires: pyvista, imageio (for GIF)
"""

import numpy as np
import nibabel as nib
from pathlib import Path
from skimage.measure import marching_cubes
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt


class BrainTumorRenderer:
    """Render 3D brain and tumor meshes."""
    
    def __init__(self, use_pyvista=True):
        """
        Initialize renderer.
        
        Args:
            use_pyvista: Use PyVista if available, else matplotlib
        """
        import platform
        import os
        
        # On macOS in non-main threads (like Streamlit), disable PyVista to avoid NSWindow crash
        # PyVista requires main thread for window creation on macOS
        if platform.system() == 'Darwin' and use_pyvista:
            # Check if we're in a threading environment (Streamlit)
            import threading
            if threading.current_thread() != threading.main_thread():
                print("⚠️  Running on macOS in non-main thread - using matplotlib fallback for safety")
                use_pyvista = False
        
        self.use_pyvista = use_pyvista
        
        if use_pyvista:
            try:
                # Set environment variable for off-screen rendering before importing
                os.environ['PYVISTA_OFF_SCREEN'] = 'true'
                
                import pyvista as pv
                self.pv = pv
                self.has_pyvista = True
                print("✓ Using PyVista for high-quality rendering")
            except ImportError:
                print("Warning: PyVista not available, falling back to matplotlib")
                self.has_pyvista = False
            except Exception as e:
                print(f"Warning: PyVista initialization failed ({e}), falling back to matplotlib")
                self.has_pyvista = False
        else:
            self.has_pyvista = False
            print("✓ Using matplotlib for rendering")
    
    def load_volumes(self, brain_path, tumor_path):
        """
        Load brain and tumor NIfTI volumes.
        
        Args:
            brain_path: Path to brain atlas NIfTI
            tumor_path: Path to tumor mask NIfTI
            
        Returns:
            brain_volume, tumor_volume: numpy arrays
        """
        brain_nifti = nib.load(str(brain_path))
        brain_volume = brain_nifti.get_fdata()
        
        tumor_nifti = nib.load(str(tumor_path))
        tumor_volume = tumor_nifti.get_fdata()
        
        return brain_volume, tumor_volume
    
    def extract_surface(self, volume, threshold, smooth_sigma=1.0):
        """
        Extract surface mesh using marching cubes.
        
        For smooth results, volume should be float (0..1) and threshold=0.5.
        
        Args:
            volume: 3D numpy array (float 0..1 or binary)
            threshold: isosurface threshold
            smooth_sigma: Gaussian smoothing before extraction (0 to disable)
            
        Returns:
            verts, faces: mesh vertices and faces
        """
        # Smooth volume if requested
        if smooth_sigma > 0:
            volume_smooth = gaussian_filter(volume.astype(float), sigma=smooth_sigma)
        else:
            volume_smooth = volume.astype(float)
        
        # Extract surface with marching cubes
        verts, faces, normals, values = marching_cubes(
            volume_smooth,
            level=threshold,
            spacing=(1.0, 1.0, 1.0),
            step_size=1
        )
        
        return verts, faces
    
    def render_with_pyvista(self, brain_verts, brain_faces, 
                           tumor_verts, tumor_faces,
                           output_path, show_interactive=False,
                           brain_opacity=0.2, tumor_opacity=1.0):
        """
        Render using PyVista (high quality).
        
        Args:
            brain_verts, brain_faces: brain mesh
            tumor_verts, tumor_faces: tumor mesh
            output_path: where to save PNG
            show_interactive: show interactive window
        """
        if not self.has_pyvista:
            raise RuntimeError("PyVista not available")
        
        # Create PyVista meshes
        brain_mesh = self._create_pyvista_mesh(brain_verts, brain_faces)
        tumor_mesh = self._create_pyvista_mesh(tumor_verts, tumor_faces)
        
        # Create plotter
        plotter = self.pv.Plotter(off_screen=not show_interactive)
        
        # Add brain mesh (semi-transparent, smooth)
        plotter.add_mesh(
            brain_mesh,
            color='lightgray',
            opacity=brain_opacity,
            smooth_shading=True,
            specular=0.5,
            specular_power=15,
            lighting=True
        )
        
        # Add tumor mesh (solid, red, smooth)
        plotter.add_mesh(
            tumor_mesh,
            color='red',
            opacity=tumor_opacity,
            smooth_shading=True,
            specular=0.8,
            specular_power=20,
            lighting=True
        )
        
        # Set camera and lighting
        plotter.camera_position = 'xy'
        plotter.add_light(self.pv.Light(position=(1, 1, 1), intensity=0.8))
        plotter.add_light(self.pv.Light(position=(-1, -1, 1), intensity=0.3))
        
        # Zoom to brain bounds
        plotter.reset_camera()
        plotter.camera.zoom(1.3)
        
        # Set background
        plotter.set_background('white')
        
        # Save screenshot
        if output_path:
            plotter.screenshot(str(output_path))
            print(f"  ✓ Saved: {output_path.name}")
        
        # Show interactive
        if show_interactive:
            plotter.show()
        else:
            plotter.close()
    
    def render_with_matplotlib(self, brain_verts, brain_faces,
                              tumor_verts, tumor_faces,
                              output_path):
        """
        Render using matplotlib (fallback).
        
        Args:
            brain_verts, brain_faces: brain mesh
            tumor_verts, tumor_faces: tumor mesh
            output_path: where to save PNG
        """
        from mpl_toolkits.mplot3d import Axes3D
        
        fig = plt.figure(figsize=(12, 12), facecolor='white')
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot brain (semi-transparent)
        ax.plot_trisurf(
            brain_verts[:, 0], brain_verts[:, 1], brain_verts[:, 2],
            triangles=brain_faces,
            color='lightgray',
            alpha=0.2,
            edgecolor='none',
            shade=True
        )
        
        # Plot tumor (solid)
        ax.plot_trisurf(
            tumor_verts[:, 0], tumor_verts[:, 1], tumor_verts[:, 2],
            triangles=tumor_faces,
            color='red',
            alpha=1.0,
            edgecolor='none',
            shade=True
        )
        
        # Set view
        ax.view_init(elev=20, azim=45)
        ax.set_box_aspect([1, 1, 1])
        ax.axis('off')
        
        # Set title
        ax.set_title('3D Brain + Tumor', fontsize=16, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"  ✓ Saved: {output_path.name}")
    
    def create_rotating_gif(self, brain_verts, brain_faces,
                           tumor_verts, tumor_faces,
                           output_path, num_frames=36):
        """
        Create rotating GIF animation.
        
        Args:
            brain_verts, brain_faces: brain mesh
            tumor_verts, tumor_faces: tumor mesh
            output_path: where to save GIF
            num_frames: number of rotation frames
        """
        if self.has_pyvista:
            self._create_gif_pyvista(brain_verts, brain_faces,
                                    tumor_verts, tumor_faces,
                                    output_path, num_frames)
        else:
            self._create_gif_matplotlib(brain_verts, brain_faces,
                                       tumor_verts, tumor_faces,
                                       output_path, num_frames)
    
    def _create_gif_pyvista(self, brain_verts, brain_faces,
                           tumor_verts, tumor_faces,
                           output_path, num_frames):
        """Create GIF using PyVista."""
        brain_mesh = self._create_pyvista_mesh(brain_verts, brain_faces)
        tumor_mesh = self._create_pyvista_mesh(tumor_verts, tumor_faces)
        
        plotter = self.pv.Plotter(off_screen=True)
        plotter.add_mesh(brain_mesh, color='lightgray', opacity=0.2, smooth_shading=True)
        plotter.add_mesh(tumor_mesh, color='red', opacity=1.0, smooth_shading=True)
        plotter.set_background('white')
        
        # Generate frames
        plotter.open_gif(str(output_path))
        
        for angle in np.linspace(0, 360, num_frames, endpoint=False):
            plotter.camera_position = 'xy'
            plotter.camera.azimuth = angle
            plotter.write_frame()
        
        plotter.close()
        print(f"  ✓ Saved: {output_path.name}")
    
    def _create_gif_matplotlib(self, brain_verts, brain_faces,
                              tumor_verts, tumor_faces,
                              output_path, num_frames):
        """Create GIF using matplotlib."""
        import imageio
        from mpl_toolkits.mplot3d import Axes3D
        
        frames = []
        
        for i, angle in enumerate(np.linspace(0, 360, num_frames, endpoint=False)):
            if i % 6 == 0:
                print(f"  Frame {i+1}/{num_frames}...")
            
            fig = plt.figure(figsize=(8, 8), facecolor='white')
            ax = fig.add_subplot(111, projection='3d')
            
            ax.plot_trisurf(
                brain_verts[:, 0], brain_verts[:, 1], brain_verts[:, 2],
                triangles=brain_faces,
                color='lightgray',
                alpha=0.2,
                edgecolor='none'
            )
            
            ax.plot_trisurf(
                tumor_verts[:, 0], tumor_verts[:, 1], tumor_verts[:, 2],
                triangles=tumor_faces,
                color='red',
                alpha=1.0,
                edgecolor='none'
            )
            
            ax.view_init(elev=20, azim=angle)
            ax.set_box_aspect([1, 1, 1])
            ax.axis('off')
            
            # Save to buffer
            import io
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='white')
            buf.seek(0)
            frames.append(imageio.imread(buf))
            plt.close()
            buf.close()
        
        # Save GIF
        imageio.mimsave(output_path, frames, duration=0.1)
        print(f"  ✓ Saved: {output_path.name}")
    
    def _create_pyvista_mesh(self, verts, faces):
        """Create PyVista mesh from vertices and faces."""
        # PyVista faces format: [n_points, v1, v2, v3, n_points, v4, v5, v6, ...]
        faces_pv = np.hstack([[3] + list(face) for face in faces])
        mesh = self.pv.PolyData(verts, faces_pv)
        return mesh
    
    def render_brain_tumor(self, brain_path, tumor_path, output_dir,
                          brain_threshold=0.5, tumor_threshold=0.5,
                          brain_opacity=0.2, tumor_opacity=1.0,
                          create_gif=True, show_interactive=False):
        """
        Complete rendering pipeline.
        
        Args:
            brain_path: Path to brain NIfTI
            tumor_path: Path to tumor NIfTI
            output_dir: Where to save outputs
            brain_threshold: Threshold for brain surface
            tumor_threshold: Threshold for tumor surface
            create_gif: Generate rotating GIF
            show_interactive: Show interactive window (PyVista only)
            
        Returns:
            dict with paths to generated files
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n{'='*60}")
        print(f"RENDERING 3D BRAIN + TUMOR")
        print(f"{'='*60}")
        
        # Load volumes
        print("\n[1/4] Loading volumes...")
        brain_volume, tumor_volume = self.load_volumes(brain_path, tumor_path)
        print(f"  Brain: {brain_volume.shape}")
        print(f"  Tumor: {tumor_volume.shape}")
        
        # Extract brain surface
        print(f"\n[2/4] Extracting brain surface (threshold={brain_threshold})...")
        # For binary mask, use no smoothing; for intensity, use light smoothing
        brain_smooth = 0 if brain_volume.max() <= 1.1 else 0.5
        brain_verts, brain_faces = self.extract_surface(brain_volume, brain_threshold, smooth_sigma=brain_smooth)
        print(f"  Brain mesh: {len(brain_verts):,} vertices, {len(brain_faces):,} faces")
        
        # Decimate brain if too large
        if len(brain_verts) > 50000:
            print(f"  Decimating brain mesh...")
            step = max(1, len(brain_faces) // 30000)
            brain_faces = brain_faces[::step]
            used_verts = np.unique(brain_faces.flatten())
            old_to_new = np.full(len(brain_verts), -1, dtype=int)
            old_to_new[used_verts] = np.arange(len(used_verts))
            brain_verts = brain_verts[used_verts]
            brain_faces = old_to_new[brain_faces]
            print(f"  Decimated to: {len(brain_verts):,} vertices")
        
        # Extract tumor surface (smooth float volume, use iso=0.5)
        print(f"\n[3/4] Extracting tumor surface (threshold={tumor_threshold})...")
        tumor_verts, tumor_faces = self.extract_surface(tumor_volume, tumor_threshold, smooth_sigma=0)
        print(f"  Tumor mesh: {len(tumor_verts):,} vertices, {len(tumor_faces):,} faces")
        
        # Render static image
        print(f"\n[4/4] Rendering...")
        snapshot_path = output_dir / "brain_tumor_3d.png"
        
        if self.has_pyvista:
            print("  Using PyVista (high quality)...")
            self.render_with_pyvista(brain_verts, brain_faces,
                                    tumor_verts, tumor_faces,
                                    snapshot_path, show_interactive,
                                    brain_opacity, tumor_opacity)
        else:
            print("  Using matplotlib (fallback)...")
            self.render_with_matplotlib(brain_verts, brain_faces,
                                       tumor_verts, tumor_faces,
                                       snapshot_path)
        
        paths = {'snapshot': snapshot_path}
        
        # Create GIF
        if create_gif:
            print(f"\nCreating rotating GIF...")
            gif_path = output_dir / "brain_tumor_rotating.gif"
            self.create_rotating_gif(brain_verts, brain_faces,
                                    tumor_verts, tumor_faces,
                                    gif_path, num_frames=36)
            paths['gif'] = gif_path
        
        print(f"\n{'='*60}")
        print(f"✓ RENDERING COMPLETE")
        print(f"{'='*60}\n")
        
        return paths


if __name__ == "__main__":
    # Test
    import sys
    
    brain_path = Path("test_reference_3d/atlas_brain_reference.nii.gz")
    tumor_path = Path("test_reference_3d/tumor_mask_baseline.nii.gz")
    
    if not brain_path.exists() or not tumor_path.exists():
        print("Test files not found. Run reference_3d_brain_tumor.py first.")
        sys.exit(1)
    
    renderer = BrainTumorRenderer(use_pyvista=True)
    paths = renderer.render_brain_tumor(
        brain_path,
        tumor_path,
        output_dir=Path("test_renders"),
        create_gif=True,
        show_interactive=False
    )
    
    print("\n✓ Test complete!")
    print("Generated files:")
    for key, path in paths.items():
        print(f"  {key}: {path}")

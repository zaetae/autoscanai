"""
Advanced 3D Visualization for Brain and Tumor Reconstructions

Provides high-quality rendering, interactive visualization, and export capabilities
for 3D brain and tumor models.

Features:
- Multi-view rendering (axial, sagittal, coronal)
- Interactive 3D mesh visualization
- High-quality mesh export (OBJ, STL, PLY)
- Animated rotation videos
- Side-by-side comparisons
- Overlay visualizations

Author: AutoScanAI Team
"""

import numpy as np
import nibabel as nib
from pathlib import Path
from typing import Optional, Tuple, List
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.animation as animation
from skimage.measure import marching_cubes

try:
    import pyvista as pv
    PYVISTA_AVAILABLE = True
except ImportError:
    PYVISTA_AVAILABLE = False
    print("[WARN] PyVista not available. 3D mesh rendering will be limited.")


class Advanced3DVisualizer:
    """
    Advanced visualization tools for 3D brain and tumor reconstructions.
    """
    
    def __init__(self, output_dir: Optional[Path] = None):
        """
        Initialize visualizer.
        
        Args:
            output_dir: Directory for saving visualizations
        """
        if output_dir is None:
            output_dir = Path("/Users/zeinebturki/AutoScanAI/results/3d_visualizations")
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Custom colormaps
        self.brain_cmap = 'gray'
        self.tumor_cmap = self._create_tumor_colormap()
    
    def _create_tumor_colormap(self):
        """Create custom colormap for tumor visualization"""
        colors = ['black', 'darkred', 'red', 'orange', 'yellow']
        n_bins = 256
        cmap = LinearSegmentedColormap.from_list('tumor', colors, N=n_bins)
        return cmap
    
    def load_nifti(self, path: Path) -> np.ndarray:
        """Load NIfTI volume"""
        img = nib.load(str(path))
        return img.get_fdata()
    
    def create_multi_view_slices(
        self,
        volume: np.ndarray,
        tumor_mask: Optional[np.ndarray] = None,
        output_path: Optional[Path] = None,
        title: str = "3D Brain Reconstruction"
    ):
        """
        Create multi-view slice visualization (axial, sagittal, coronal).
        
        Args:
            volume: 3D brain volume (H, W, D)
            tumor_mask: Optional 3D tumor mask for overlay
            output_path: Path to save figure
            title: Figure title
        """
        H, W, D = volume.shape
        
        # Get center slices
        axial_slice = volume[:, :, D // 2]  # XY plane
        sagittal_slice = volume[:, W // 2, :]  # XZ plane
        coronal_slice = volume[H // 2, :, :]  # YZ plane
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        # Row 1: Brain only
        axes[0, 0].imshow(axial_slice.T, cmap=self.brain_cmap, origin='lower')
        axes[0, 0].set_title('Axial View (XY)')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(sagittal_slice.T, cmap=self.brain_cmap, origin='lower')
        axes[0, 1].set_title('Sagittal View (XZ)')
        axes[0, 1].axis('off')
        
        axes[0, 2].imshow(coronal_slice.T, cmap=self.brain_cmap, origin='lower')
        axes[0, 2].set_title('Coronal View (YZ)')
        axes[0, 2].axis('off')
        
        # Row 2: Brain with tumor overlay
        if tumor_mask is not None:
            tumor_axial = tumor_mask[:, :, D // 2]
            tumor_sagittal = tumor_mask[:, W // 2, :]
            tumor_coronal = tumor_mask[H // 2, :, :]
            
            # Axial with overlay
            axes[1, 0].imshow(axial_slice.T, cmap=self.brain_cmap, origin='lower')
            axes[1, 0].imshow(
                np.ma.masked_where(~tumor_axial.T, tumor_axial.T),
                cmap=self.tumor_cmap,
                alpha=0.6,
                origin='lower'
            )
            axes[1, 0].set_title('Axial + Tumor')
            axes[1, 0].axis('off')
            
            # Sagittal with overlay
            axes[1, 1].imshow(sagittal_slice.T, cmap=self.brain_cmap, origin='lower')
            axes[1, 1].imshow(
                np.ma.masked_where(~tumor_sagittal.T, tumor_sagittal.T),
                cmap=self.tumor_cmap,
                alpha=0.6,
                origin='lower'
            )
            axes[1, 1].set_title('Sagittal + Tumor')
            axes[1, 1].axis('off')
            
            # Coronal with overlay
            axes[1, 2].imshow(coronal_slice.T, cmap=self.brain_cmap, origin='lower')
            axes[1, 2].imshow(
                np.ma.masked_where(~tumor_coronal.T, tumor_coronal.T),
                cmap=self.tumor_cmap,
                alpha=0.6,
                origin='lower'
            )
            axes[1, 2].set_title('Coronal + Tumor')
            axes[1, 2].axis('off')
        else:
            # Hide second row if no tumor mask
            for ax in axes[1, :]:
                ax.axis('off')
        
        plt.tight_layout()
        
        if output_path is None:
            output_path = self.output_dir / "multi_view_slices.png"
        
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"[INFO] Saved multi-view slices: {output_path}")
    
    def create_slice_montage(
        self,
        volume: np.ndarray,
        num_slices: int = 16,
        output_path: Optional[Path] = None,
        title: str = "3D Volume Montage"
    ):
        """
        Create montage of evenly-spaced slices through volume.
        
        Args:
            volume: 3D volume (H, W, D)
            num_slices: Number of slices to show
            output_path: Path to save figure
            title: Figure title
        """
        H, W, D = volume.shape
        
        # Calculate grid dimensions
        cols = 4
        rows = (num_slices + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
        fig.suptitle(title, fontsize=14, fontweight='bold')
        
        axes = axes.flatten() if num_slices > 1 else [axes]
        
        # Select evenly-spaced slices
        slice_indices = np.linspace(0, D - 1, num_slices, dtype=int)
        
        for idx, z in enumerate(slice_indices):
            if idx < len(axes):
                axes[idx].imshow(volume[:, :, z].T, cmap=self.brain_cmap, origin='lower')
                axes[idx].set_title(f'Slice {z}/{D-1}')
                axes[idx].axis('off')
        
        # Hide unused subplots
        for idx in range(num_slices, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if output_path is None:
            output_path = self.output_dir / "slice_montage.png"
        
        plt.savefig(output_path, dpi=200, bbox_inches='tight')
        plt.close()
        
        print(f"[INFO] Saved slice montage: {output_path}")
    
    def render_3d_mesh(
        self,
        mask_3d: np.ndarray,
        output_path: Optional[Path] = None,
        color: str = 'red',
        opacity: float = 0.8,
        smooth: bool = True,
        show_interactive: bool = False
    ):
        """
        Render 3D mesh from binary mask using PyVista.
        
        Args:
            mask_3d: Binary 3D mask (H, W, D)
            output_path: Path to save screenshot
            color: Mesh color
            opacity: Mesh opacity (0-1)
            smooth: Apply smoothing
            show_interactive: Open interactive window
        """
        if not PYVISTA_AVAILABLE:
            print("[WARN] PyVista not available. Skipping 3D mesh rendering.")
            return
        
        if not mask_3d.any():
            print("[WARN] Empty mask. Skipping mesh rendering.")
            return
        
        # Generate mesh using marching cubes
        try:
            vertices, faces, normals, values = marching_cubes(
                mask_3d.astype(np.float32),
                level=0.5
            )
        except Exception as e:
            print(f"[ERROR] Marching cubes failed: {e}")
            return
        
        # Create PyVista mesh
        faces_pv = np.hstack([
            np.full((faces.shape[0], 1), 3),
            faces
        ]).astype(np.int64).ravel()
        
        mesh = pv.PolyData(vertices, faces_pv)
        
        # Apply smoothing
        if smooth:
            mesh = mesh.smooth(n_iter=100, relaxation_factor=0.1)
        
        # Compute normals for better lighting
        mesh.compute_normals(inplace=True)
        
        # Create plotter
        plotter = pv.Plotter(off_screen=not show_interactive)
        plotter.add_mesh(
            mesh,
            color=color,
            opacity=opacity,
            smooth_shading=True,
            specular=0.5,
            specular_power=15
        )
        plotter.add_axes()
        plotter.set_background('white')
        
        # Save screenshot
        if output_path is None:
            output_path = self.output_dir / "3d_mesh.png"
        
        plotter.show(screenshot=str(output_path), auto_close=not show_interactive)
        
        print(f"[INFO] Saved 3D mesh rendering: {output_path}")
        
        if show_interactive:
            plotter.show()
    
    def create_rotating_gif(
        self,
        mask_3d: np.ndarray,
        output_path: Optional[Path] = None,
        color: str = 'red',
        opacity: float = 0.8,
        n_frames: int = 36,
        smooth: bool = True
    ):
        """
        Create rotating GIF animation of 3D mesh.
        
        Args:
            mask_3d: Binary 3D mask (H, W, D)
            output_path: Path to save GIF
            color: Mesh color
            opacity: Mesh opacity
            n_frames: Number of frames in rotation
            smooth: Apply smoothing
        """
        if not PYVISTA_AVAILABLE:
            print("[WARN] PyVista not available. Skipping GIF creation.")
            return
        
        if not mask_3d.any():
            print("[WARN] Empty mask. Skipping GIF creation.")
            return
        
        # Generate mesh
        try:
            vertices, faces, normals, values = marching_cubes(
                mask_3d.astype(np.float32),
                level=0.5
            )
        except Exception as e:
            print(f"[ERROR] Marching cubes failed: {e}")
            return
        
        faces_pv = np.hstack([
            np.full((faces.shape[0], 1), 3),
            faces
        ]).astype(np.int64).ravel()
        
        mesh = pv.PolyData(vertices, faces_pv)
        
        if smooth:
            mesh = mesh.smooth(n_iter=100, relaxation_factor=0.1)
        
        mesh.compute_normals(inplace=True)
        
        # Create animation
        plotter = pv.Plotter(off_screen=True)
        plotter.add_mesh(
            mesh,
            color=color,
            opacity=opacity,
            smooth_shading=True,
            specular=0.5,
            specular_power=15
        )
        plotter.set_background('white')
        
        if output_path is None:
            output_path = self.output_dir / "3d_rotation.gif"
        
        # Record rotation
        plotter.open_gif(str(output_path))
        
        angle_step = 360 / n_frames
        for i in range(n_frames):
            plotter.camera.azimuth = i * angle_step
            plotter.write_frame()
        
        plotter.close()
        
        print(f"[INFO] Saved rotating GIF: {output_path}")
    
    def export_mesh(
        self,
        mask_3d: np.ndarray,
        output_path: Path,
        format: str = 'obj',
        smooth: bool = True,
        smooth_iters: int = 100,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        decimate_target: Optional[float] = None
    ):
        """
        Export 3D mesh to file (OBJ, STL, PLY) with spacing and decimation support.
        
        Args:
            mask_3d: Binary 3D mask (H, W, D)
            output_path: Output file path
            format: File format ('obj', 'stl', 'ply')
            smooth: Apply smoothing
            smooth_iters: Number of smoothing iterations (default: 100)
            spacing: Voxel spacing (sx, sy, sz) in mm (default: 1.0, 1.0, 1.0)
            decimate_target: Target reduction fraction for decimation (0.0-1.0), None to skip
        """
        if not mask_3d.any():
            print("[WARN] Empty mask. Skipping mesh export.")
            return
        
        # Generate mesh with spacing
        try:
            vertices, faces, normals, values = marching_cubes(
                mask_3d.astype(np.float32),
                level=0.5,
                spacing=spacing
            )
        except Exception as e:
            print(f"[ERROR] Marching cubes failed: {e}")
            return
        
        # Apply smoothing and decimation if requested
        if smooth and PYVISTA_AVAILABLE:
            faces_pv = np.hstack([
                np.full((faces.shape[0], 1), 3),
                faces
            ]).astype(np.int64).ravel()
            
            mesh = pv.PolyData(vertices, faces_pv)
            
            # Smooth
            mesh = mesh.smooth(n_iter=smooth_iters, relaxation_factor=0.1)
            
            # Decimate if requested
            if decimate_target is not None and 0.0 < decimate_target < 1.0:
                original_faces = mesh.n_cells
                mesh = mesh.decimate(decimate_target)
                print(f"[INFO] Decimated mesh: {original_faces} → {mesh.n_cells} faces ({decimate_target*100:.1f}% reduction)")
            
            mesh.save(str(output_path))
            
            print(f"[INFO] Exported mesh: {output_path} ({mesh.n_points} vertices, {mesh.n_cells} faces)")
        else:
            # Manual export for OBJ format
            if format.lower() == 'obj':
                self._export_obj(vertices, faces, output_path)
            else:
                print(f"[WARN] Format {format} not supported without PyVista")
    
    def export_brain_and_tumor_meshes(
        self,
        brain_volume: np.ndarray,
        tumor_mask: np.ndarray,
        output_dir: Path,
        stem: str,
        brain_iso_threshold: float = 0.3,
        smooth_iters: int = 100,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        decimate_target: Optional[float] = None
    ):
        """
        Export both brain and tumor meshes separately.
        
        Args:
            brain_volume: 3D brain volume (H, W, D)
            tumor_mask: Binary tumor mask (H, W, D)
            output_dir: Output directory
            stem: File stem for naming
            brain_iso_threshold: Iso-surface threshold for brain mesh (default: 0.3)
            smooth_iters: Smoothing iterations
            spacing: Voxel spacing (sx, sy, sz)
            decimate_target: Decimation target (0.0-1.0), None to skip
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Export brain mesh
        print("\n[MESH] Exporting brain mesh...")
        brain_mask = brain_volume > brain_iso_threshold
        if brain_mask.any():
            brain_mesh_path = output_dir / f"{stem}_brain.obj"
            self.export_mesh(
                mask_3d=brain_mask,
                output_path=brain_mesh_path,
                format='obj',
                smooth=True,
                smooth_iters=smooth_iters,
                spacing=spacing,
                decimate_target=decimate_target
            )
        else:
            print("[WARN] Brain mask is empty, skipping brain mesh export")
        
        # Export tumor mesh
        print("\n[MESH] Exporting tumor mesh...")
        if tumor_mask.any():
            tumor_mesh_path = output_dir / f"{stem}_tumor.obj"
            self.export_mesh(
                mask_3d=tumor_mask,
                output_path=tumor_mesh_path,
                format='obj',
                smooth=True,
                smooth_iters=smooth_iters,
                spacing=spacing,
                decimate_target=decimate_target
            )
        else:
            print("[WARN] Tumor mask is empty, skipping tumor mesh export")
    
    def _export_obj(self, vertices: np.ndarray, faces: np.ndarray, output_path: Path):
        """Export mesh to OBJ format"""
        with open(output_path, 'w') as f:
            f.write("# OBJ file generated by AutoScanAI\n")
            
            # Write vertices
            for v in vertices:
                f.write(f"v {v[0]} {v[1]} {v[2]}\n")
            
            # Write faces (OBJ uses 1-based indexing)
            for face in faces:
                f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")
        
        print(f"[INFO] Exported OBJ mesh: {output_path}")
    
    def create_comparison_view(
        self,
        volumes: List[np.ndarray],
        titles: List[str],
        output_path: Optional[Path] = None,
        slice_index: Optional[int] = None
    ):
        """
        Create side-by-side comparison of multiple volumes.
        
        Args:
            volumes: List of 3D volumes
            titles: List of titles for each volume
            output_path: Path to save figure
            slice_index: Specific slice index (default: center)
        """
        n_volumes = len(volumes)
        
        if slice_index is None:
            slice_index = volumes[0].shape[2] // 2
        
        fig, axes = plt.subplots(1, n_volumes, figsize=(5 * n_volumes, 5))
        
        if n_volumes == 1:
            axes = [axes]
        
        for idx, (vol, title) in enumerate(zip(volumes, titles)):
            slice_2d = vol[:, :, slice_index]
            axes[idx].imshow(slice_2d.T, cmap=self.brain_cmap, origin='lower')
            axes[idx].set_title(title, fontsize=12, fontweight='bold')
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if output_path is None:
            output_path = self.output_dir / "comparison_view.png"
        
        plt.savefig(output_path, dpi=200, bbox_inches='tight')
        plt.close()
        
        print(f"[INFO] Saved comparison view: {output_path}")
    
    def visualize_reconstruction_pipeline(
        self,
        original_image: np.ndarray,
        depth_map: np.ndarray,
        tumor_mask_2d: np.ndarray,
        brain_volume: np.ndarray,
        tumor_mask_3d: np.ndarray,
        output_path: Optional[Path] = None
    ):
        """
        Create comprehensive visualization of entire reconstruction pipeline.
        
        Args:
            original_image: Original 2D MRI slice
            depth_map: Estimated depth map
            tumor_mask_2d: 2D tumor segmentation
            brain_volume: Reconstructed 3D brain volume
            tumor_mask_3d: 3D tumor mask
            output_path: Path to save figure
        """
        fig = plt.figure(figsize=(18, 10))
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)
        
        # Row 1: Input and 2D processing
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(original_image, cmap='gray')
        ax1.set_title('Input MRI Slice', fontweight='bold')
        ax1.axis('off')
        
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(depth_map, cmap='viridis')
        ax2.set_title('Estimated Depth Map', fontweight='bold')
        ax2.axis('off')
        
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.imshow(original_image, cmap='gray')
        ax3.imshow(
            np.ma.masked_where(~tumor_mask_2d, tumor_mask_2d),
            cmap=self.tumor_cmap,
            alpha=0.6
        )
        ax3.set_title('2D Tumor Segmentation', fontweight='bold')
        ax3.axis('off')
        
        # Row 2: 3D reconstruction views
        D = brain_volume.shape[2]
        
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.imshow(brain_volume[:, :, D//2].T, cmap='gray', origin='lower')
        ax4.set_title('3D Brain (Axial)', fontweight='bold')
        ax4.axis('off')
        
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.imshow(brain_volume[:, brain_volume.shape[1]//2, :].T, cmap='gray', origin='lower')
        ax5.set_title('3D Brain (Sagittal)', fontweight='bold')
        ax5.axis('off')
        
        ax6 = fig.add_subplot(gs[1, 2])
        ax6.imshow(brain_volume[brain_volume.shape[0]//2, :, :].T, cmap='gray', origin='lower')
        ax6.set_title('3D Brain (Coronal)', fontweight='bold')
        ax6.axis('off')
        
        # Row 3: 3D tumor views
        ax7 = fig.add_subplot(gs[2, 0])
        ax7.imshow(brain_volume[:, :, D//2].T, cmap='gray', origin='lower')
        ax7.imshow(
            np.ma.masked_where(~tumor_mask_3d[:, :, D//2].T, tumor_mask_3d[:, :, D//2].T),
            cmap=self.tumor_cmap,
            alpha=0.6,
            origin='lower'
        )
        ax7.set_title('3D Tumor (Axial)', fontweight='bold')
        ax7.axis('off')
        
        ax8 = fig.add_subplot(gs[2, 1])
        W = brain_volume.shape[1]
        ax8.imshow(brain_volume[:, W//2, :].T, cmap='gray', origin='lower')
        ax8.imshow(
            np.ma.masked_where(~tumor_mask_3d[:, W//2, :].T, tumor_mask_3d[:, W//2, :].T),
            cmap=self.tumor_cmap,
            alpha=0.6,
            origin='lower'
        )
        ax8.set_title('3D Tumor (Sagittal)', fontweight='bold')
        ax8.axis('off')
        
        ax9 = fig.add_subplot(gs[2, 2])
        H = brain_volume.shape[0]
        ax9.imshow(brain_volume[H//2, :, :].T, cmap='gray', origin='lower')
        ax9.imshow(
            np.ma.masked_where(~tumor_mask_3d[H//2, :, :].T, tumor_mask_3d[H//2, :, :].T),
            cmap=self.tumor_cmap,
            alpha=0.6,
            origin='lower'
        )
        ax9.set_title('3D Tumor (Coronal)', fontweight='bold')
        ax9.axis('off')
        
        # Statistics panel
        ax_stats = fig.add_subplot(gs[:, 3])
        ax_stats.axis('off')
        
        stats_text = f"""
RECONSTRUCTION STATISTICS

Input Image:
  • Size: {original_image.shape[0]} × {original_image.shape[1]}
  • Type: 2D MRI Slice

Depth Estimation:
  • Min depth: {depth_map.min():.3f}
  • Max depth: {depth_map.max():.3f}
  • Mean depth: {depth_map.mean():.3f}

2D Tumor Segmentation:
  • Pixels: {int(tumor_mask_2d.sum())}
  • Area: {tumor_mask_2d.sum() / tumor_mask_2d.size * 100:.2f}%

3D Reconstruction:
  • Volume size: {brain_volume.shape[0]} × {brain_volume.shape[1]} × {brain_volume.shape[2]}
  • Total voxels: {brain_volume.size:,}

3D Tumor:
  • Voxels: {int(tumor_mask_3d.sum())}
  • Volume: {tumor_mask_3d.sum() / tumor_mask_3d.size * 100:.2f}%
  • Estimated size: {tumor_mask_3d.sum() * 0.001:.2f} cm³
        """
        
        ax_stats.text(
            0.1, 0.95,
            stats_text,
            transform=ax_stats.transAxes,
            fontsize=10,
            verticalalignment='top',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3)
        )
        
        fig.suptitle(
            'Complete 3D Reconstruction Pipeline',
            fontsize=16,
            fontweight='bold',
            y=0.98
        )
        
        if output_path is None:
            output_path = self.output_dir / "reconstruction_pipeline.png"
        
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"[INFO] Saved pipeline visualization: {output_path}")


def main():
    """Command-line interface for visualization"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Advanced 3D Visualization for Brain Reconstructions"
    )
    parser.add_argument(
        "brain_volume",
        type=str,
        help="Path to 3D brain volume NIfTI file"
    )
    parser.add_argument(
        "--tumor_mask",
        type=str,
        help="Path to 3D tumor mask NIfTI file (optional)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/Users/zeinebturki/AutoScanAI/results/3d_visualizations",
        help="Output directory for visualizations"
    )
    parser.add_argument(
        "--create_gif",
        action="store_true",
        help="Create rotating GIF animation"
    )
    parser.add_argument(
        "--export_mesh",
        type=str,
        help="Export mesh to file (specify path)"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Show interactive 3D visualization"
    )
    
    args = parser.parse_args()
    
    # Initialize visualizer
    visualizer = Advanced3DVisualizer(output_dir=Path(args.output_dir))
    
    # Load volumes
    print(f"[INFO] Loading brain volume: {args.brain_volume}")
    brain_volume = visualizer.load_nifti(Path(args.brain_volume))
    
    tumor_mask = None
    if args.tumor_mask:
        print(f"[INFO] Loading tumor mask: {args.tumor_mask}")
        tumor_mask = visualizer.load_nifti(Path(args.tumor_mask)).astype(bool)
    
    # Create visualizations
    stem = Path(args.brain_volume).stem.replace('.nii', '')
    
    print("\n[INFO] Creating multi-view slices...")
    visualizer.create_multi_view_slices(
        brain_volume,
        tumor_mask,
        output_path=visualizer.output_dir / f"{stem}_multiview.png"
    )
    
    print("[INFO] Creating slice montage...")
    visualizer.create_slice_montage(
        brain_volume,
        output_path=visualizer.output_dir / f"{stem}_montage.png"
    )
    
    if tumor_mask is not None:
        print("[INFO] Rendering 3D tumor mesh...")
        visualizer.render_3d_mesh(
            tumor_mask,
            output_path=visualizer.output_dir / f"{stem}_tumor_3d.png",
            show_interactive=args.interactive
        )
        
        if args.create_gif:
            print("[INFO] Creating rotating GIF...")
            visualizer.create_rotating_gif(
                tumor_mask,
                output_path=visualizer.output_dir / f"{stem}_tumor_rotation.gif"
            )
        
        if args.export_mesh:
            print(f"[INFO] Exporting mesh to: {args.export_mesh}")
            visualizer.export_mesh(
                tumor_mask,
                Path(args.export_mesh)
            )
    
    print("\n✓ Visualization complete!")


if __name__ == "__main__":
    main()

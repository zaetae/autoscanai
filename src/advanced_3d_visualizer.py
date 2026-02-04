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

CHANGES (Phase 1, Commit 2):
- Added adaptive smoothing to prevent over-smoothing small tumors
- Mesh caching in rotation GIF (marching cubes runs once, not per frame)
- Fixed lighting that doesn't rotate with camera
- Deterministic camera orbit (no floating-point accumulation drift)

Author: AutoScanAI Team
"""

import numpy as np
import nibabel as nib
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any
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


# =============================================================================
# ADAPTIVE SMOOTHING UTILITIES (Phase 1, Commit 2)
# =============================================================================

def get_adaptive_smoothing_params(volume_voxels: int) -> Dict[str, Any]:
    """
    Get smoothing parameters based on volume size.

    Prevents over-smoothing of small tumors which can erase clinically
    relevant features or reduce volume significantly.

    Policy:
    - < 500 voxels (very small): light smoothing (n_iter=20, relax=0.05)
    - 500-2000 voxels (small): moderate smoothing (n_iter=50, relax=0.08)
    - > 2000 voxels (normal): full smoothing (n_iter=100, relax=0.1)

    Args:
        volume_voxels: Number of voxels in the 3D mask

    Returns:
        dict with 'n_iter' and 'relaxation_factor' keys
    """
    if volume_voxels < 500:
        return {'n_iter': 20, 'relaxation_factor': 0.05}
    elif volume_voxels < 2000:
        return {'n_iter': 50, 'relaxation_factor': 0.08}
    else:
        return {'n_iter': 100, 'relaxation_factor': 0.1}


def adaptive_smooth(mesh: 'pv.PolyData', volume_voxels: int) -> 'pv.PolyData':
    """
    Apply adaptive smoothing to mesh based on volume size.

    Small meshes receive lighter smoothing to preserve features.
    Large meshes receive full smoothing for visual quality.

    Args:
        mesh: PyVista PolyData mesh to smooth
        volume_voxels: Number of voxels in the original 3D mask

    Returns:
        Smoothed mesh (new object, original unchanged)
    """
    if not PYVISTA_AVAILABLE:
        return mesh

    # Handle empty or very small meshes gracefully
    if mesh.n_points < 4 or mesh.n_cells < 1:
        return mesh

    params = get_adaptive_smoothing_params(volume_voxels)
    try:
        smoothed = mesh.smooth(
            n_iter=params['n_iter'],
            relaxation_factor=params['relaxation_factor']
        )
        return smoothed
    except Exception as e:
        print(f"[WARN] Smoothing failed: {e}, returning original mesh")
        return mesh


def create_mesh_from_mask(
    mask_3d: np.ndarray,
    level: float = 0.5,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> Optional['pv.PolyData']:
    """
    Create PyVista mesh from 3D binary mask using marching cubes.

    This is a helper to ensure mesh creation is done consistently
    and only once (for caching purposes).

    Args:
        mask_3d: Binary 3D mask (H, W, D)
        level: Isosurface level for marching cubes
        spacing: Voxel spacing (sx, sy, sz)

    Returns:
        PyVista PolyData mesh, or None if creation fails
    """
    if not PYVISTA_AVAILABLE:
        return None

    if not mask_3d.any():
        return None

    try:
        vertices, faces, normals, values = marching_cubes(
            mask_3d.astype(np.float32),
            level=level,
            spacing=spacing
        )
    except Exception as e:
        print(f"[ERROR] Marching cubes failed: {e}")
        return None

    # Convert to PyVista format
    faces_pv = np.hstack([
        np.full((faces.shape[0], 1), 3),
        faces
    ]).astype(np.int64).ravel()

    mesh = pv.PolyData(vertices, faces_pv)
    return mesh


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
            output_dir = (Path(__file__).resolve().parents[1] / "results" / "3d_visualizations")
        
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

        CHANGES (Phase 1, Commit 2):
        - Uses adaptive smoothing based on volume size
        - Added fixed positional lighting for consistent appearance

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

        # Generate mesh using helper function
        mesh = create_mesh_from_mask(mask_3d, level=0.5)
        if mesh is None:
            return

        # Apply adaptive smoothing based on volume size
        # CHANGE: Previously used fixed n_iter=100, which over-smoothed small tumors
        if smooth:
            volume_voxels = int(mask_3d.sum())
            mesh = adaptive_smooth(mesh, volume_voxels)
            params = get_adaptive_smoothing_params(volume_voxels)
            print(f"[INFO] Adaptive smoothing: {volume_voxels} voxels → n_iter={params['n_iter']}")

        # Compute normals for better lighting
        mesh.compute_normals(inplace=True)

        # Create plotter
        plotter = pv.Plotter(off_screen=not show_interactive)

        # Add mesh with improved lighting parameters
        # CHANGE: Reduced specular for more tissue-like appearance
        plotter.add_mesh(
            mesh,
            color=color,
            opacity=opacity,
            smooth_shading=True,
            specular=0.3,
            specular_power=10,
            diffuse=0.8,
            ambient=0.1
        )

        # Add fixed positional light (doesn't rotate with camera)
        # CHANGE: Light at fixed world position for consistent illumination
        mesh_center = mesh.center
        mesh_bounds = mesh.bounds
        mesh_size = max(
            mesh_bounds[1] - mesh_bounds[0],
            mesh_bounds[3] - mesh_bounds[2],
            mesh_bounds[5] - mesh_bounds[4]
        )
        light_pos = (
            mesh_center[0] + mesh_size,
            mesh_center[1] + mesh_size,
            mesh_center[2] + mesh_size * 0.5
        )
        light = pv.Light(position=light_pos, focal_point=mesh_center, intensity=0.8)
        plotter.add_light(light)

        plotter.add_axes()
        plotter.set_background('white')

        # Save screenshot
        if output_path is None:
            output_path = self.output_dir / "3d_mesh.png"

        plotter.show(screenshot=str(output_path), auto_close=not show_interactive)

        print(f"[INFO] Saved 3D mesh rendering: {output_path}")

        if show_interactive:
            plotter.show()

    def render_2d_overlay_plane(
        self,
        brain_volume: np.ndarray,
        mask_2d: np.ndarray,
        output_path: Optional[Path] = None,
        brain_iso_threshold: float = 0.3,
        brain_opacity: float = 0.3,
        plane_opacity: float = 0.85,
        brain_color: str = 'beige',
        mask_color: str = 'red',
        background_color: str = 'lightgray',
        z_position: Optional[float] = None,
        plane_thickness: float = 1.0,
        smooth: bool = True,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        show_interactive: bool = False,
        show_label: bool = True
    ):
        """
        Render a 2D mask as a thin textured plane in the 3D brain scene.

        This mode renders the 2D segmentation mask as a flat plane positioned
        within the 3D brain context. This is explicitly NOT volumetric - it
        shows where a 2D slice would intersect the brain.

        IMPORTANT: This disables volume rendering and z-extent controls since
        the mask is 2D only.

        Args:
            brain_volume: 3D brain volume (H, W, D) for context
            mask_2d: 2D binary mask (H, W) to display as overlay plane
            output_path: Path to save screenshot
            brain_iso_threshold: Threshold for brain surface extraction
            brain_opacity: Brain mesh opacity (default: 0.3 for transparency)
            plane_opacity: Overlay plane opacity (default: 0.85)
            brain_color: Brain mesh color
            mask_color: Color for masked (positive) regions
            background_color: Color for non-masked regions on the plane
            z_position: Z position for the plane (default: center of brain)
            plane_thickness: Thickness of the plane in voxels (default: 1.0)
            smooth: Apply smoothing to brain mesh
            spacing: Voxel spacing (sx, sy, sz)
            show_interactive: Open interactive window
            show_label: Show "2D overlay plane (not volumetric)" label
        """
        if not PYVISTA_AVAILABLE:
            print("[WARN] PyVista not available. Skipping 2D overlay plane rendering.")
            return

        print("[2D OVERLAY] Rendering 2D mask as overlay plane in 3D scene...")
        print("  NOTE: This is a 2D overlay plane, NOT volumetric data.")

        # Validate inputs
        if mask_2d.ndim != 2:
            raise ValueError(f"mask_2d must be 2D, got shape {mask_2d.shape}")

        H, W = mask_2d.shape
        D = brain_volume.shape[2] if brain_volume.ndim == 3 else 1

        # Determine z position (center of brain by default)
        if z_position is None:
            z_position = D * spacing[2] / 2.0

        # Create brain mask for context
        brain_mask = brain_volume > brain_iso_threshold

        if not brain_mask.any():
            print("[WARN] Brain mask is empty. Rendering plane without brain context.")

        # Create plotter
        plotter = pv.Plotter(off_screen=not show_interactive)

        # Track bounds for camera positioning
        combined_center = np.array([H * spacing[0] / 2, W * spacing[1] / 2, z_position])
        combined_size = max(H * spacing[0], W * spacing[1], D * spacing[2])

        # === BRAIN MESH (semi-transparent context) ===
        if brain_mask.any():
            brain_mesh = create_mesh_from_mask(brain_mask, level=0.5, spacing=spacing)
            if brain_mesh is not None:
                if smooth:
                    brain_mesh = brain_mesh.smooth(n_iter=100, relaxation_factor=0.1)

                brain_mesh.compute_normals(inplace=True)

                plotter.add_mesh(
                    brain_mesh,
                    color=brain_color,
                    opacity=brain_opacity,
                    smooth_shading=True,
                    specular=0.1,
                    specular_power=5,
                    diffuse=0.6,
                    ambient=0.2
                )

                # Update bounds from brain mesh
                brain_bounds = brain_mesh.bounds
                combined_center = np.array(brain_mesh.center)
                combined_center[2] = z_position  # Keep plane at specified z
                combined_size = max(
                    brain_bounds[1] - brain_bounds[0],
                    brain_bounds[3] - brain_bounds[2],
                    brain_bounds[5] - brain_bounds[4]
                )
                print(f"  [BRAIN] {brain_mesh.n_points} vertices, {brain_mesh.n_cells} faces")

        # === 2D OVERLAY PLANE ===
        # Create a structured grid for the plane
        x = np.arange(0, H + 1) * spacing[0]
        y = np.arange(0, W + 1) * spacing[1]
        xx, yy = np.meshgrid(x, y, indexing='ij')
        zz = np.full_like(xx, z_position)

        # Create the plane mesh
        plane_grid = pv.StructuredGrid(xx, yy, zz)

        # Create color array based on mask
        # Each cell in the grid corresponds to a pixel in the mask
        n_cells = H * W
        colors = np.zeros((n_cells, 4), dtype=np.uint8)  # RGBA

        # Flatten mask for cell coloring
        mask_flat = mask_2d.flatten()

        # Set colors: masked regions get mask_color, others get background
        import matplotlib.colors as mcolors
        mask_rgb = np.array(mcolors.to_rgb(mask_color)) * 255
        bg_rgb = np.array(mcolors.to_rgb(background_color)) * 255

        for i in range(n_cells):
            if mask_flat[i] > 0.5:
                colors[i, :3] = mask_rgb.astype(np.uint8)
                colors[i, 3] = int(plane_opacity * 255)
            else:
                colors[i, :3] = bg_rgb.astype(np.uint8)
                colors[i, 3] = int(plane_opacity * 0.3 * 255)  # More transparent background

        # Add colors to mesh
        plane_grid.cell_data["colors"] = colors

        # Add the plane to the plotter
        plotter.add_mesh(
            plane_grid,
            scalars="colors",
            rgb=True,
            opacity=plane_opacity,
            show_edges=False,
            lighting=False  # No lighting for flat plane
        )

        print(f"  [PLANE] 2D overlay at z={z_position:.1f}, size={H}x{W}")

        # === LABEL: "2D overlay plane (not volumetric)" ===
        if show_label:
            # Add prominent label
            plotter.add_text(
                "2D OVERLAY PLANE\n(not volumetric)",
                position='upper_right',
                font_size=14,
                color='darkred',
                font='arial',
                shadow=True
            )

            # Add info text
            info_text = (
                f"Z-position: {z_position:.1f}\n"
                f"Plane size: {H}x{W}\n"
                f"Volume disabled\n"
                f"Z-extent disabled"
            )
            plotter.add_text(
                info_text,
                position='lower_right',
                font_size=10,
                color='gray'
            )

        # Add fixed positional lighting
        light_pos = (
            combined_center[0] + combined_size * 1.2,
            combined_center[1] + combined_size * 1.2,
            combined_center[2] + combined_size * 0.6
        )
        light = pv.Light(position=light_pos, focal_point=tuple(combined_center), intensity=0.9)
        plotter.add_light(light)

        # Add secondary fill light
        fill_light_pos = (
            combined_center[0] - combined_size * 0.8,
            combined_center[1] - combined_size * 0.8,
            combined_center[2] + combined_size * 0.3
        )
        fill_light = pv.Light(position=fill_light_pos, focal_point=tuple(combined_center), intensity=0.4)
        plotter.add_light(fill_light)

        plotter.add_axes()
        plotter.set_background('white')

        # Position camera for good viewing angle (looking at the plane)
        cam_distance = combined_size * 2.5
        plotter.camera.position = (
            combined_center[0] + cam_distance * 0.5,
            combined_center[1] + cam_distance * 0.5,
            combined_center[2] + cam_distance * 0.8
        )
        plotter.camera.focal_point = tuple(combined_center)
        plotter.camera.up = (0.0, 0.0, 1.0)

        # Save screenshot
        if output_path is None:
            output_path = self.output_dir / "2d_overlay_plane.png"

        plotter.show(screenshot=str(output_path), auto_close=not show_interactive)

        print(f"[INFO] Saved 2D overlay plane rendering: {output_path}")

        if show_interactive:
            plotter.show()

    def render_brain_and_tumor(
        self,
        brain_volume: np.ndarray,
        tumor_mask: np.ndarray,
        output_path: Optional[Path] = None,
        brain_iso_threshold: float = 0.3,
        brain_opacity: float = 0.2,
        tumor_opacity: float = 0.9,
        brain_color: str = 'beige',
        tumor_color: str = 'darkred',
        smooth: bool = True,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        show_interactive: bool = False,
        overlay_2d_mode: bool = False,
        mask_2d: Optional[np.ndarray] = None
    ):
        """
        Render composite 3D visualization with brain as transparent context
        and tumor as solid foreground.

        This provides clinical context by showing where the tumor sits
        within the brain anatomy.

        ADDED (Phase 1, Commit 3): New composite visualization method.
        UPDATED: Added overlay_2d_mode to render 2D mask as flat plane instead of volume.

        Args:
            brain_volume: 3D brain volume (H, W, D), float values
            tumor_mask: Binary 3D tumor mask (H, W, D)
            output_path: Path to save screenshot
            brain_iso_threshold: Threshold for brain surface extraction (default: 0.3)
            brain_opacity: Brain mesh opacity (default: 0.2 for transparency)
            tumor_opacity: Tumor mesh opacity (default: 0.9 for solid)
            brain_color: Brain mesh color (default: 'beige')
            tumor_color: Tumor mesh color (default: 'darkred')
            smooth: Apply smoothing to meshes
            spacing: Voxel spacing (sx, sy, sz)
            show_interactive: Open interactive window
            overlay_2d_mode: If True, render mask_2d as a 2D overlay plane instead of
                            volumetric tumor mesh. Disables volume rendering and z-extent.
            mask_2d: 2D mask to use when overlay_2d_mode=True. If None and overlay_2d_mode
                    is True, will use center slice of tumor_mask.
        """
        if not PYVISTA_AVAILABLE:
            print("[WARN] PyVista not available. Skipping composite rendering.")
            return

        # === 2D OVERLAY PLANE MODE ===
        # When enabled, render 2D mask as flat plane instead of volumetric
        if overlay_2d_mode:
            print("[COMPOSITE] 2D overlay plane mode enabled - disabling volume + z-extent")

            # Get 2D mask: use provided mask_2d or extract center slice from tumor_mask
            if mask_2d is None:
                if tumor_mask.ndim == 3 and tumor_mask.shape[2] > 0:
                    center_z = tumor_mask.shape[2] // 2
                    mask_2d = tumor_mask[:, :, center_z].astype(bool)
                    print(f"  Using center slice (z={center_z}) of tumor_mask as 2D overlay")
                else:
                    print("[WARN] No 2D mask provided and tumor_mask is not 3D. Skipping overlay.")
                    return

            # Delegate to render_2d_overlay_plane
            self.render_2d_overlay_plane(
                brain_volume=brain_volume,
                mask_2d=mask_2d,
                output_path=output_path,
                brain_iso_threshold=brain_iso_threshold,
                brain_opacity=brain_opacity * 1.5,  # Slightly more visible in 2D mode
                plane_opacity=tumor_opacity,
                brain_color=brain_color,
                mask_color=tumor_color,
                smooth=smooth,
                spacing=spacing,
                show_interactive=show_interactive,
                show_label=True
            )
            return

        print("[COMPOSITE] Rendering brain + tumor composite...")

        # Create brain mask from volume
        brain_mask = brain_volume > brain_iso_threshold

        if not brain_mask.any() and not tumor_mask.any():
            print("[WARN] Both brain and tumor masks empty. Skipping composite render.")
            return

        # Create plotter
        plotter = pv.Plotter(off_screen=not show_interactive)

        # Track combined bounds for lighting
        combined_center = np.array([0.0, 0.0, 0.0])
        combined_size = 1.0
        mesh_count = 0

        # === BRAIN MESH (semi-transparent context) ===
        if brain_mask.any():
            brain_mesh = create_mesh_from_mask(brain_mask, level=0.5, spacing=spacing)
            if brain_mesh is not None:
                # Brain is large, use full smoothing
                if smooth:
                    brain_mesh = brain_mesh.smooth(n_iter=100, relaxation_factor=0.1)

                brain_mesh.compute_normals(inplace=True)

                plotter.add_mesh(
                    brain_mesh,
                    color=brain_color,
                    opacity=brain_opacity,
                    smooth_shading=True,
                    specular=0.1,
                    specular_power=5,
                    diffuse=0.6,
                    ambient=0.2
                )

                # Update combined bounds
                combined_center += np.array(brain_mesh.center)
                brain_bounds = brain_mesh.bounds
                combined_size = max(combined_size, max(
                    brain_bounds[1] - brain_bounds[0],
                    brain_bounds[3] - brain_bounds[2],
                    brain_bounds[5] - brain_bounds[4]
                ))
                mesh_count += 1
                print(f"  [BRAIN] {brain_mesh.n_points} vertices, {brain_mesh.n_cells} faces")

        # === TUMOR MESH (solid foreground) ===
        if tumor_mask.any():
            tumor_mesh = create_mesh_from_mask(tumor_mask, level=0.5, spacing=spacing)
            if tumor_mesh is not None:
                # Tumor uses adaptive smoothing to preserve features
                if smooth:
                    tumor_voxels = int(tumor_mask.sum())
                    tumor_mesh = adaptive_smooth(tumor_mesh, tumor_voxels)
                    params = get_adaptive_smoothing_params(tumor_voxels)
                    print(f"  [TUMOR] Adaptive smoothing: {tumor_voxels} vox → n_iter={params['n_iter']}")

                tumor_mesh.compute_normals(inplace=True)

                plotter.add_mesh(
                    tumor_mesh,
                    color=tumor_color,
                    opacity=tumor_opacity,
                    smooth_shading=True,
                    specular=0.3,
                    specular_power=10,
                    diffuse=0.8,
                    ambient=0.1
                )

                # Update combined bounds
                combined_center += np.array(tumor_mesh.center)
                tumor_bounds = tumor_mesh.bounds
                combined_size = max(combined_size, max(
                    tumor_bounds[1] - tumor_bounds[0],
                    tumor_bounds[3] - tumor_bounds[2],
                    tumor_bounds[5] - tumor_bounds[4]
                ))
                mesh_count += 1
                print(f"  [TUMOR] {tumor_mesh.n_points} vertices, {tumor_mesh.n_cells} faces")

        if mesh_count == 0:
            print("[WARN] No valid meshes created. Skipping composite render.")
            return

        # Compute average center for lighting
        combined_center = combined_center / mesh_count

        # Add fixed positional lighting
        light_pos = (
            combined_center[0] + combined_size * 1.2,
            combined_center[1] + combined_size * 1.2,
            combined_center[2] + combined_size * 0.6
        )
        light = pv.Light(position=light_pos, focal_point=tuple(combined_center), intensity=0.9)
        plotter.add_light(light)

        # Add secondary fill light from opposite side
        fill_light_pos = (
            combined_center[0] - combined_size * 0.8,
            combined_center[1] - combined_size * 0.8,
            combined_center[2] + combined_size * 0.3
        )
        fill_light = pv.Light(position=fill_light_pos, focal_point=tuple(combined_center), intensity=0.4)
        plotter.add_light(fill_light)

        plotter.add_axes()
        plotter.set_background('white')

        # Position camera for good viewing angle
        cam_distance = combined_size * 2.5
        plotter.camera.position = (
            combined_center[0] + cam_distance * 0.7,
            combined_center[1] + cam_distance * 0.7,
            combined_center[2] + cam_distance * 0.4
        )
        plotter.camera.focal_point = tuple(combined_center)
        plotter.camera.up = (0.0, 0.0, 1.0)

        # Save screenshot
        if output_path is None:
            output_path = self.output_dir / "brain_tumor_composite.png"

        plotter.show(screenshot=str(output_path), auto_close=not show_interactive)

        print(f"[INFO] Saved brain+tumor composite: {output_path}")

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

        CHANGES (Phase 1, Commit 2):
        - Mesh is computed ONCE (no marching cubes per frame)
        - Camera position computed from scratch each frame (no accumulation drift)
        - Fixed positional lighting (doesn't rotate with camera)
        - Adaptive smoothing based on volume size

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

        # Generate mesh ONCE using helper function
        # CHANGE: Previously called marching_cubes, now uses cached helper
        mesh = create_mesh_from_mask(mask_3d, level=0.5)
        if mesh is None:
            return

        # Apply adaptive smoothing ONCE
        # CHANGE: Previously used fixed n_iter=100 regardless of size
        if smooth:
            volume_voxels = int(mask_3d.sum())
            mesh = adaptive_smooth(mesh, volume_voxels)

        mesh.compute_normals(inplace=True)

        # Compute mesh center and camera orbit parameters
        mesh_center = np.array(mesh.center)
        mesh_bounds = mesh.bounds
        mesh_size = max(
            mesh_bounds[1] - mesh_bounds[0],
            mesh_bounds[3] - mesh_bounds[2],
            mesh_bounds[5] - mesh_bounds[4]
        )
        # Camera distance: 2.5x mesh size for good framing
        camera_radius = mesh_size * 2.5
        camera_elevation = mesh_size * 0.3  # Slight elevation angle

        # Create plotter
        plotter = pv.Plotter(off_screen=True)
        plotter.add_mesh(
            mesh,
            color=color,
            opacity=opacity,
            smooth_shading=True,
            specular=0.3,
            specular_power=10,
            diffuse=0.8,
            ambient=0.1
        )

        # Add FIXED positional light (doesn't rotate with camera)
        # CHANGE: Previously light rotated with camera causing flickering
        light_pos = (
            mesh_center[0] + mesh_size * 1.5,
            mesh_center[1] + mesh_size * 1.5,
            mesh_center[2] + mesh_size
        )
        light = pv.Light(position=light_pos, focal_point=tuple(mesh_center), intensity=0.8)
        plotter.add_light(light)

        plotter.set_background('white')

        if output_path is None:
            output_path = self.output_dir / "3d_rotation.gif"

        # Record rotation with DETERMINISTIC camera positions
        # CHANGE: Previously used plotter.camera.azimuth += angle_step
        # which caused floating-point accumulation drift
        plotter.open_gif(str(output_path))

        for i in range(n_frames):
            # Compute angle from scratch each frame (no accumulation)
            angle = 2.0 * np.pi * i / n_frames

            # Compute camera position on orbit circle
            cam_x = mesh_center[0] + camera_radius * np.cos(angle)
            cam_y = mesh_center[1] + camera_radius * np.sin(angle)
            cam_z = mesh_center[2] + camera_elevation

            # Set camera position explicitly
            plotter.camera.position = (cam_x, cam_y, cam_z)
            plotter.camera.focal_point = tuple(mesh_center)
            plotter.camera.up = (0.0, 0.0, 1.0)

            plotter.write_frame()

        plotter.close()

        print(f"[INFO] Saved rotating GIF: {output_path}")
    
    def export_mesh(
        self,
        mask_3d: np.ndarray,
        output_path: Path,
        format: str = 'obj',
        smooth: bool = True,
        smooth_iters: Optional[int] = None,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        decimate_target: Optional[float] = None
    ):
        """
        Export 3D mesh to file (OBJ, STL, PLY) with spacing and decimation support.

        CHANGES (Phase 1, Commit 2):
        - Uses adaptive smoothing when smooth_iters is None
        - smooth_iters parameter now optional (None = adaptive)

        Args:
            mask_3d: Binary 3D mask (H, W, D)
            output_path: Output file path
            format: File format ('obj', 'stl', 'ply')
            smooth: Apply smoothing
            smooth_iters: Number of smoothing iterations (None = adaptive based on volume)
            spacing: Voxel spacing (sx, sy, sz) in mm (default: 1.0, 1.0, 1.0)
            decimate_target: Target reduction fraction for decimation (0.0-1.0), None to skip
        """
        if not mask_3d.any():
            print("[WARN] Empty mask. Skipping mesh export.")
            return

        # Generate mesh with spacing
        mesh = create_mesh_from_mask(mask_3d, level=0.5, spacing=spacing)
        if mesh is None:
            # Fallback to direct marching cubes for non-PyVista path
            try:
                vertices, faces, normals, values = marching_cubes(
                    mask_3d.astype(np.float32),
                    level=0.5,
                    spacing=spacing
                )
            except Exception as e:
                print(f"[ERROR] Marching cubes failed: {e}")
                return

            # Manual export for OBJ format (no smoothing without PyVista)
            if format.lower() == 'obj':
                self._export_obj(vertices, faces, output_path)
            else:
                print(f"[WARN] Format {format} not supported without PyVista")
            return

        # Apply smoothing if requested
        if smooth and PYVISTA_AVAILABLE:
            volume_voxels = int(mask_3d.sum())

            if smooth_iters is not None:
                # Use explicit iteration count (backward compatibility)
                mesh = mesh.smooth(n_iter=smooth_iters, relaxation_factor=0.1)
            else:
                # Use adaptive smoothing (new behavior)
                mesh = adaptive_smooth(mesh, volume_voxels)
                params = get_adaptive_smoothing_params(volume_voxels)
                print(f"[INFO] Adaptive smoothing: {volume_voxels} voxels → n_iter={params['n_iter']}")

        # Decimate if requested
        if decimate_target is not None and 0.0 < decimate_target < 1.0 and PYVISTA_AVAILABLE:
            original_faces = mesh.n_cells
            mesh = mesh.decimate(decimate_target)
            print(f"[INFO] Decimated mesh: {original_faces} → {mesh.n_cells} faces ({decimate_target*100:.1f}% reduction)")

        mesh.save(str(output_path))

        print(f"[INFO] Exported mesh: {output_path} ({mesh.n_points} vertices, {mesh.n_cells} faces)")
    
    def export_brain_and_tumor_meshes(
        self,
        brain_volume: np.ndarray,
        tumor_mask: np.ndarray,
        output_dir: Path,
        stem: str,
        brain_iso_threshold: float = 0.3,
        smooth_iters: Optional[int] = None,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        decimate_target: Optional[float] = None,
        skip_tumor: bool = False
    ):
        """
        Export both brain and tumor meshes separately.

        CHANGES (Phase 1, Commit 2):
        - smooth_iters defaults to None (adaptive smoothing)
        - Tumor mesh uses adaptive smoothing to preserve small tumor features

        Args:
            brain_volume: 3D brain volume (H, W, D)
            tumor_mask: Binary tumor mask (H, W, D)
            output_dir: Output directory
            stem: File stem for naming
            brain_iso_threshold: Iso-surface threshold for brain mesh (default: 0.3)
            smooth_iters: Smoothing iterations (None = adaptive based on volume size)
            spacing: Voxel spacing (sx, sy, sz)
            decimate_target: Decimation target (0.0-1.0), None to skip
            skip_tumor: If True, skip tumor mesh export (for 2D inputs where extrusion is unreliable)
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        # Export brain mesh (brain is always large, so use more smoothing)
        print("\n[MESH] Exporting brain mesh...")
        brain_mask = brain_volume > brain_iso_threshold
        if brain_mask.any():
            brain_mesh_path = output_dir / f"{stem}_brain.obj"
            # Brain mesh: use explicit 100 iters (large volume, needs smoothing)
            self.export_mesh(
                mask_3d=brain_mask,
                output_path=brain_mesh_path,
                format='obj',
                smooth=True,
                smooth_iters=smooth_iters if smooth_iters is not None else 100,
                spacing=spacing,
                decimate_target=decimate_target
            )
        else:
            print("[WARN] Brain mask is empty, skipping brain mesh export")

        # Export tumor mesh (may be small, use adaptive smoothing)
        # Skip if requested (e.g., 2D input where extrusion would be unreliable)
        if skip_tumor:
            print("\n[MESH] Skipping tumor mesh (2D input - extrusion blocked)")
        elif tumor_mask.any():
            print("\n[MESH] Exporting tumor mesh...")
            tumor_mesh_path = output_dir / f"{stem}_tumor.obj"
            # Tumor mesh: use adaptive smoothing (None) to preserve small features
            self.export_mesh(
                mask_3d=tumor_mask,
                output_path=tumor_mesh_path,
                format='obj',
                smooth=True,
                smooth_iters=None,  # Adaptive based on tumor size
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
        default=str(Path(__file__).resolve().parents[1] / "results" / "3d_visualizations"),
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

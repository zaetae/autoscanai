#!/usr/bin/env python3
"""
Ultra-Realistic 3D Brain Reconstruction

Creates photorealistic brain visualizations with:
- Anatomically accurate brain shape (cerebrum, cerebellum, brainstem)
- Realistic sulci and gyri (brain folds)
- Proper tissue textures and colors
- Smooth, organic surfaces
- Accurate tumor placement and appearance
- Medical-grade visualization quality
"""

import numpy as np
import nibabel as nib
from pathlib import Path
from scipy.ndimage import gaussian_filter, binary_erosion, binary_dilation, zoom
from skimage import morphology, measure
import matplotlib.pyplot as plt
from matplotlib import cm
import plotly.graph_objects as go
from PIL import Image


class UltraRealisticBrain3D:
    """Creates photorealistic 3D brain visualizations."""
    
    def __init__(self, resolution=(256, 256, 256)):
        """
        Initialize with high resolution for quality.
        
        Args:
            resolution: (H, W, D) voxel resolution
        """
        self.resolution = resolution
        self.H, self.W, self.D = resolution
        
    def create_anatomical_brain_shape(self):
        """
        Create anatomically accurate brain shape with:
        - Cerebrum (main brain)
        - Cerebellum (back lower part)
        - Brainstem (bottom center)
        - Realistic proportions
        """
        print("[Creating anatomical brain shape...]")
        
        H, W, D = self.resolution
        brain_volume = np.zeros((H, W, D), dtype=np.float32)
        
        # Create coordinate grids
        z, y, x = np.ogrid[:H, :W, :D]
        
        # Center coordinates
        center_x, center_y, center_z = W // 2, H // 2, D // 2
        
        # ===== CEREBRUM (main brain) =====
        # Ellipsoid shape - larger, occupies most of the brain
        cerebrum_a = W * 0.38  # Width
        cerebrum_b = H * 0.42  # Height
        cerebrum_c = D * 0.35  # Depth
        
        # Shift cerebrum slightly up and forward
        cerebrum_center_y = center_y - H * 0.05
        cerebrum_center_z = center_z + D * 0.05
        
        cerebrum_dist = (
            ((x - center_x) / cerebrum_a) ** 2 +
            ((y - cerebrum_center_y) / cerebrum_b) ** 2 +
            ((z - cerebrum_center_z) / cerebrum_c) ** 2
        )
        
        cerebrum = (cerebrum_dist < 1.0).astype(np.float32)
        
        # Add longitudinal fissure (split between hemispheres)
        fissure_width = int(W * 0.02)
        fissure_depth = int(H * 0.3)
        cerebrum[
            :fissure_depth,
            center_x - fissure_width:center_x + fissure_width,
            :
        ] = 0
        
        # ===== CEREBELLUM (back lower part) =====
        cerebellum_a = W * 0.25
        cerebellum_b = H * 0.15
        cerebellum_c = D * 0.18
        
        cerebellum_center_y = center_y + H * 0.25
        cerebellum_center_z = center_z - D * 0.25
        
        cerebellum_dist = (
            ((x - center_x) / cerebellum_a) ** 2 +
            ((y - cerebellum_center_y) / cerebellum_b) ** 2 +
            ((z - cerebellum_center_z) / cerebellum_c) ** 2
        )
        
        cerebellum = (cerebellum_dist < 1.0).astype(np.float32)
        
        # ===== BRAINSTEM (bottom center) =====
        brainstem_radius = W * 0.08
        brainstem_height = H * 0.15
        
        brainstem_center_y = center_y + H * 0.35
        
        brainstem_dist = (
            ((x - center_x) / brainstem_radius) ** 2 +
            ((z - center_z) / brainstem_radius) ** 2
        )
        
        brainstem = (
            (brainstem_dist < 1.0) &
            (y > cerebrum_center_y + cerebrum_b * 0.7) &
            (y < brainstem_center_y + brainstem_height)
        ).astype(np.float32)
        
        # Combine all parts
        brain_volume = np.maximum(cerebrum, cerebellum)
        brain_volume = np.maximum(brain_volume, brainstem)
        
        # Smooth the overall shape
        brain_volume = gaussian_filter(brain_volume, sigma=2.0)
        brain_volume = (brain_volume > 0.3).astype(np.float32)
        
        print(f"  Brain volume: {brain_volume.sum():,} voxels")
        
        return brain_volume
    
    def add_cortical_folds(self, brain_volume, num_folds=8, fold_depth=0.15):
        """
        Add realistic sulci and gyri (brain folds) to the surface.
        
        Args:
            brain_volume: Base brain shape
            num_folds: Number of major fold patterns
            fold_depth: How deep the folds go (0-1)
        """
        print("[Adding cortical folds (sulci/gyri)...]")
        
        H, W, D = brain_volume.shape
        folded_brain = brain_volume.copy()
        
        # Create Perlin-like noise for organic folds
        from scipy.ndimage import map_coordinates
        
        # Generate multiple scales of noise for realistic folds
        for scale in [8, 16, 32]:
            noise = np.random.randn(H // scale, W // scale, D // scale)
            noise = gaussian_filter(noise, sigma=1.5)
            
            # Upsample to full resolution
            noise_full = zoom(noise, scale, order=3)
            
            # Ensure same shape
            if noise_full.shape != brain_volume.shape:
                noise_full = zoom(noise_full, np.array(brain_volume.shape) / np.array(noise_full.shape), order=1)
            
            # Normalize
            noise_full = (noise_full - noise_full.min()) / (noise_full.max() - noise_full.min() + 1e-8)
            
            # Apply folds only to surface regions
            # Erode to find surface
            eroded = binary_erosion(brain_volume > 0.5, iterations=3)
            surface = (brain_volume > 0.5) & ~eroded
            
            # Apply noise-based folds
            fold_mask = (noise_full < (0.5 - fold_depth / (scale / 8))) & surface
            folded_brain[fold_mask] *= 0.3  # Deepen folds
        
        # Smooth to make folds organic
        folded_brain = gaussian_filter(folded_brain, sigma=1.0)
        
        print(f"  Added cortical folds")
        
        return folded_brain
    
    def add_realistic_texture(self, brain_volume):
        """
        Add realistic tissue texture variation.
        
        Simulates:
        - Gray matter (cortex)
        - White matter (interior)
        - Subtle intensity variations
        """
        print("[Adding tissue texture...]")
        
        H, W, D = brain_volume.shape
        
        # Create gray matter (outer layer)
        gray_matter = brain_volume.copy()
        eroded = binary_erosion(brain_volume > 0.5, iterations=5)
        gray_matter_mask = (brain_volume > 0.5) & ~eroded
        
        # Create white matter (inner)
        white_matter_mask = eroded
        
        # Assign intensities
        textured = np.zeros_like(brain_volume)
        textured[gray_matter_mask] = 0.7  # Gray matter
        textured[white_matter_mask] = 0.9  # White matter (brighter)
        
        # Add subtle random variation for realism
        noise = np.random.randn(*brain_volume.shape) * 0.05
        noise = gaussian_filter(noise, sigma=2.0)
        textured += noise
        textured = np.clip(textured, 0, 1)
        
        # Only keep brain regions
        textured *= (brain_volume > 0.3)
        
        print(f"  Added gray/white matter texture")
        
        return textured
    
    def create_realistic_tumor(self, tumor_type, size_mm=30, position=None):
        """
        Create anatomically accurate tumor with type-specific characteristics.
        
        Args:
            tumor_type: 'glioma', 'meningioma', or 'pituitary'
            size_mm: Tumor diameter in mm
            position: (x, y, z) position or None for automatic
        """
        print(f"[Creating {tumor_type} tumor ({size_mm}mm)...]")
        
        H, W, D = self.resolution
        tumor_volume = np.zeros((H, W, D), dtype=np.float32)
        
        # Tumor characteristics
        tumor_props = {
            'glioma': {
                'shape': 'irregular',
                'edge': 'diffuse',
                'sigma': 4.0,
                'threshold': 0.4,
                'aspect': (1.0, 1.2, 0.9),  # Slightly elongated
            },
            'meningioma': {
                'shape': 'round',
                'edge': 'sharp',
                'sigma': 2.0,
                'threshold': 0.6,
                'aspect': (1.0, 0.8, 1.0),  # Slightly flattened
            },
            'pituitary': {
                'shape': 'round',
                'edge': 'sharp',
                'sigma': 1.5,
                'threshold': 0.7,
                'aspect': (0.9, 1.0, 0.9),  # Compact
            },
        }
        
        props = tumor_props.get(tumor_type, tumor_props['glioma'])
        
        # Default position (center-right hemisphere, typical for tumors)
        if position is None:
            position = (
                W // 2 + W // 6,  # Right hemisphere
                H // 2 - H // 8,  # Slightly superior
                D // 2,           # Center depth
            )
        
        cx, cy, cz = position
        
        # Convert size from mm to voxels (assume 1mm = 1 voxel for simplicity)
        radius = size_mm / 2
        
        # Create coordinate grid
        z, y, x = np.ogrid[:H, :W, :D]
        
        # Apply aspect ratio for realistic shape
        aspect_x, aspect_y, aspect_z = props['aspect']
        
        # Ellipsoid distance
        dist = (
            ((x - cx) / (radius * aspect_x)) ** 2 +
            ((y - cy) / (radius * aspect_y)) ** 2 +
            ((z - cz) / (radius * aspect_z)) ** 2
        )
        
        # Create base tumor
        tumor_volume = (dist < 1.0).astype(np.float32)
        
        # Add irregularity for glioma (infiltrative)
        if tumor_type == 'glioma':
            # Add noise for irregular borders
            noise = np.random.randn(H, W, D) * 0.3
            noise = gaussian_filter(noise, sigma=3.0)
            tumor_volume += noise
            tumor_volume = np.clip(tumor_volume, 0, 1)
        
        # Smooth edges based on tumor type
        tumor_volume = gaussian_filter(tumor_volume, sigma=props['sigma'])
        
        # Threshold to create final tumor
        tumor_volume = (tumor_volume > props['threshold']).astype(np.float32)
        
        # Add intensity variation (necrotic core for glioma)
        if tumor_type == 'glioma':
            core_dist = dist * 0.5
            core = (core_dist < 0.3).astype(np.float32)
            tumor_volume = tumor_volume * 0.8 + core * 0.2
        
        print(f"  Tumor volume: {tumor_volume.sum():,} voxels")
        print(f"  Tumor position: ({cx}, {cy}, {cz})")
        
        return tumor_volume, position
    
    def render_with_plotly(self, brain_volume, tumor_volume, output_path, 
                          brain_color='#E8B4A8', tumor_color='#FF4444',
                          show_slices=True):
        """
        Create photorealistic 3D rendering with Plotly.
        
        Args:
            brain_volume: 3D brain array
            tumor_volume: 3D tumor array
            output_path: Where to save HTML
            brain_color: Brain tissue color (realistic pink-gray)
            tumor_color: Tumor color (red)
            show_slices: Whether to show cross-sectional slices
        """
        print("[Rendering 3D visualization...]")
        
        fig = go.Figure()
        
        # ===== BRAIN SURFACE =====
        print("  Extracting brain surface...")
        
        # Use marching cubes for smooth surface
        try:
            verts_brain, faces_brain, normals_brain, values_brain = measure.marching_cubes(
                brain_volume, level=0.3, step_size=2
            )
            
            # Create mesh
            fig.add_trace(go.Mesh3d(
                x=verts_brain[:, 0],
                y=verts_brain[:, 1],
                z=verts_brain[:, 2],
                i=faces_brain[:, 0],
                j=faces_brain[:, 1],
                k=faces_brain[:, 2],
                color=brain_color,
                opacity=0.85,
                name='Brain',
                lighting=dict(
                    ambient=0.5,
                    diffuse=0.8,
                    specular=0.3,
                    roughness=0.7,
                    fresnel=0.2
                ),
                lightposition=dict(x=100, y=200, z=300),
                hoverinfo='skip'
            ))
            print(f"    Brain surface: {len(verts_brain):,} vertices, {len(faces_brain):,} faces")
        except Exception as e:
            print(f"    Warning: Could not extract brain surface: {e}")
        
        # ===== TUMOR SURFACE =====
        if tumor_volume is not None and tumor_volume.sum() > 0:
            print("  Extracting tumor surface...")
            
            try:
                verts_tumor, faces_tumor, normals_tumor, values_tumor = measure.marching_cubes(
                    tumor_volume, level=0.5, step_size=1
                )
                
                # Create tumor mesh
                fig.add_trace(go.Mesh3d(
                    x=verts_tumor[:, 0],
                    y=verts_tumor[:, 1],
                    z=verts_tumor[:, 2],
                    i=faces_tumor[:, 0],
                    j=faces_tumor[:, 1],
                    k=faces_tumor[:, 2],
                    color=tumor_color,
                    opacity=0.95,
                    name='Tumor',
                    lighting=dict(
                        ambient=0.6,
                        diffuse=0.9,
                        specular=0.5,
                        roughness=0.5,
                        fresnel=0.3
                    ),
                    lightposition=dict(x=100, y=200, z=300),
                    hoverinfo='name'
                ))
                print(f"    Tumor surface: {len(verts_tumor):,} vertices, {len(faces_tumor):,} faces")
            except Exception as e:
                print(f"    Warning: Could not extract tumor surface: {e}")
        
        # ===== CROSS-SECTIONAL SLICES (optional) =====
        if show_slices:
            print("  Adding cross-sectional slices...")
            
            H, W, D = brain_volume.shape
            
            # Axial slice (horizontal)
            slice_z = D // 2
            combined_slice = brain_volume[:, :, slice_z] * 0.5
            if tumor_volume is not None:
                combined_slice += tumor_volume[:, :, slice_z] * 0.5
            
            y_grid, x_grid = np.mgrid[0:H, 0:W]
            z_grid = np.ones_like(x_grid) * slice_z
            
            fig.add_trace(go.Surface(
                x=x_grid,
                y=y_grid,
                z=z_grid,
                surfacecolor=combined_slice,
                colorscale='Gray',
                showscale=False,
                opacity=0.3,
                name='Axial Slice',
                hoverinfo='skip'
            ))
        
        # ===== LAYOUT =====
        fig.update_layout(
            title=dict(
                text='3D Brain Reconstruction with Tumor',
                font=dict(size=20, color='#333', family='Arial, sans-serif'),
                x=0.5,
                xanchor='center'
            ),
            scene=dict(
                xaxis=dict(
                    title='',
                    showticklabels=False,
                    showgrid=False,
                    zeroline=False,
                    showbackground=False
                ),
                yaxis=dict(
                    title='',
                    showticklabels=False,
                    showgrid=False,
                    zeroline=False,
                    showbackground=False
                ),
                zaxis=dict(
                    title='',
                    showticklabels=False,
                    showgrid=False,
                    zeroline=False,
                    showbackground=False
                ),
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.2),
                    center=dict(x=0, y=0, z=0),
                    up=dict(x=0, y=0, z=1)
                ),
                aspectmode='data',
                bgcolor='#F5F5F5'
            ),
            paper_bgcolor='white',
            width=1200,
            height=900,
            showlegend=True,
            legend=dict(
                x=0.02,
                y=0.98,
                bgcolor='rgba(255,255,255,0.8)',
                bordercolor='#CCC',
                borderwidth=1
            )
        )
        
        # Save
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        print(f"  Saving to {output_path}...")
        fig.write_html(str(output_path))
        
        print(f"[✓] Saved interactive 3D visualization: {output_path}")
        
        return fig
    
    def render_static_views(self, brain_volume, tumor_volume, output_dir):
        """
        Create static PNG renders from multiple angles.
        """
        print("[Creating static renders...]")
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create figure with multiple views
        fig = plt.figure(figsize=(20, 15))
        
        # Get middle slices
        H, W, D = brain_volume.shape
        
        views = [
            ('Axial (Top)', brain_volume[:, :, D//2], tumor_volume[:, :, D//2] if tumor_volume is not None else None),
            ('Coronal (Front)', brain_volume[:, W//2, :], tumor_volume[:, W//2, :] if tumor_volume is not None else None),
            ('Sagittal (Side)', brain_volume[H//2, :, :], tumor_volume[H//2, :, :] if tumor_volume is not None else None),
        ]
        
        for idx, (title, brain_slice, tumor_slice) in enumerate(views, 1):
            ax = plt.subplot(2, 3, idx)
            
            # Show brain
            ax.imshow(brain_slice.T, cmap='gray', origin='lower', alpha=0.8)
            
            # Overlay tumor
            if tumor_slice is not None and tumor_slice.sum() > 0:
                tumor_mask = tumor_slice.T > 0.5
                ax.imshow(np.ma.masked_where(~tumor_mask, tumor_slice.T), 
                         cmap='Reds', origin='lower', alpha=0.7, vmin=0, vmax=1)
            
            ax.set_title(title, fontsize=14, fontweight='bold')
            ax.axis('off')
        
        # Add 3D projection views
        for idx, angle in enumerate([(45, 45), (135, 45), (225, 45)], 4):
            ax = plt.subplot(2, 3, idx, projection='3d')
            
            # Sample points for visualization
            brain_points = np.argwhere(brain_volume > 0.3)
            if len(brain_points) > 10000:
                indices = np.random.choice(len(brain_points), 10000, replace=False)
                brain_points = brain_points[indices]
            
            ax.scatter(brain_points[:, 0], brain_points[:, 1], brain_points[:, 2],
                      c='lightcoral', alpha=0.1, s=1)
            
            if tumor_volume is not None:
                tumor_points = np.argwhere(tumor_volume > 0.5)
                if len(tumor_points) > 0:
                    ax.scatter(tumor_points[:, 0], tumor_points[:, 1], tumor_points[:, 2],
                              c='red', alpha=0.8, s=5)
            
            ax.view_init(elev=angle[1], azim=angle[0])
            ax.set_title(f'3D View {idx-3}', fontsize=14, fontweight='bold')
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.grid(False)
        
        plt.suptitle('Ultra-Realistic 3D Brain Reconstruction', fontsize=18, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        output_file = output_dir / 'brain_tumor_multiview.png'
        plt.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"[✓] Saved static renders: {output_file}")
        
        return output_file


def create_ultra_realistic_brain(
    tumor_type='glioma',
    tumor_size_mm=35,
    output_dir='results/ultra_realistic_3d',
    resolution=(256, 256, 256)
):
    """
    Main function to create ultra-realistic 3D brain with tumor.
    
    Args:
        tumor_type: 'glioma', 'meningioma', 'pituitary', or 'notumor'
        tumor_size_mm: Tumor diameter in mm
        output_dir: Where to save outputs
        resolution: Volume resolution (higher = better quality, slower)
    
    Returns:
        dict with paths to generated files
    """
    print("="*70)
    print("ULTRA-REALISTIC 3D BRAIN RECONSTRUCTION")
    print("="*70)
    
    brain_gen = UltraRealisticBrain3D(resolution=resolution)
    
    # Step 1: Create anatomical brain shape
    brain_volume = brain_gen.create_anatomical_brain_shape()
    
    # Step 2: Add cortical folds (sulci/gyri)
    brain_volume = brain_gen.add_cortical_folds(brain_volume, num_folds=8, fold_depth=0.15)
    
    # Step 3: Add realistic texture
    brain_volume = brain_gen.add_realistic_texture(brain_volume)
    
    # Step 4: Create tumor (if not 'notumor')
    tumor_volume = None
    if tumor_type != 'notumor':
        tumor_volume, tumor_pos = brain_gen.create_realistic_tumor(
            tumor_type=tumor_type,
            size_mm=tumor_size_mm
        )
    
    # Step 5: Render interactive 3D
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    html_path = output_dir / 'brain_3d_interactive.html'
    brain_gen.render_with_plotly(brain_volume, tumor_volume, html_path)
    
    # Step 6: Create static views
    static_path = brain_gen.render_static_views(brain_volume, tumor_volume, output_dir)
    
    print("="*70)
    print("✓ RECONSTRUCTION COMPLETE")
    print("="*70)
    print(f"Interactive 3D: {html_path}")
    print(f"Static views: {static_path}")
    print("="*70)
    
    return {
        'brain_volume': brain_volume,
        'tumor_volume': tumor_volume,
        'html_path': html_path,
        'static_path': static_path
    }


if __name__ == '__main__':
    # Example usage
    results = create_ultra_realistic_brain(
        tumor_type='glioma',
        tumor_size_mm=40,
        output_dir='results/ultra_realistic_3d',
        resolution=(200, 200, 200)  # Balanced quality/speed
    )

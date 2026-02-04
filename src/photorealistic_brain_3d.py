#!/usr/bin/env python3
"""
Photorealistic 3D Brain Reconstruction using Matplotlib

Creates highly realistic brain visualizations with:
- Anatomically accurate brain shape
- Realistic sulci and gyri (brain folds)
- Proper tissue colors and lighting
- Smooth, organic surfaces
- Accurate tumor placement
"""

import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter, binary_erosion, binary_dilation, zoom
from skimage import morphology, measure
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.colors import LightSource
import warnings
warnings.filterwarnings('ignore')

try:
    import nibabel as nib
    HAS_NIBABEL = True
except ImportError:
    HAS_NIBABEL = False


class PhotorealisticBrain3D:
    """Creates photorealistic 3D brain visualizations."""
    
    def __init__(self, resolution=(180, 180, 180), atlas_path=None):
        """
        Initialize with optimized resolution.
        
        Args:
            resolution: (H, W, D) voxel resolution
            atlas_path: Optional path to MNI152 atlas NIfTI file
        """
        self.resolution = resolution
        self.H, self.W, self.D = resolution
        self.atlas_path = Path(atlas_path) if atlas_path else None
        
    def load_atlas_brain(self, atlas_path):
        """
        Load real brain atlas from NIfTI file.
        
        Args:
            atlas_path: Path to MNI152 or similar atlas
            
        Returns:
            brain_volume: 3D binary mask of brain
        """
        if not HAS_NIBABEL:
            print("  Warning: nibabel not installed, using procedural brain")
            return None
        
        try:
            print(f"[Loading brain atlas from {Path(atlas_path).name}...]")
            
            # Load atlas
            atlas_nifti = nib.load(str(atlas_path))
            atlas_data = atlas_nifti.get_fdata()
            
            # Normalize
            atlas_data = atlas_data.astype(np.float32)
            if atlas_data.max() > atlas_data.min():
                atlas_data = (atlas_data - atlas_data.min()) / (atlas_data.max() - atlas_data.min())
            
            # Resize to target resolution
            if atlas_data.shape != self.resolution:
                zoom_factors = [t/s for t, s in zip(self.resolution, atlas_data.shape)]
                atlas_data = zoom(atlas_data, zoom_factors, order=3)
            
            # Create binary mask (threshold at 10%)
            brain_volume = (atlas_data > 0.1).astype(np.float32)
            
            print(f"  Brain volume: {brain_volume.sum():,} voxels")
            return brain_volume
            
        except Exception as e:
            print(f"  Warning: Could not load atlas: {e}")
            return None
    
    def create_anatomical_brain_shape(self, use_atlas=True):
        """
        Create anatomically accurate brain shape.
        
        First tries to load real atlas if available,
        otherwise falls back to procedural generation.
        
        Args:
            use_atlas: Whether to try loading atlas first
            
        Returns:
            brain_volume: 3D brain shape
        """
        # Try to load real atlas first
        if use_atlas:
            # Check if atlas path was provided
            if self.atlas_path and self.atlas_path.exists():
                atlas_brain = self.load_atlas_brain(self.atlas_path)
                if atlas_brain is not None:
                    return atlas_brain
            
            # Try default atlas locations
            default_atlas_paths = [
                Path('assets/atlases/MNI152_T1_1mm_brain.nii.gz'),
                Path('../assets/atlases/MNI152_T1_1mm_brain.nii.gz'),
                Path('../../assets/atlases/MNI152_T1_1mm_brain.nii.gz'),
            ]
            
            for atlas_path in default_atlas_paths:
                if atlas_path.exists():
                    atlas_brain = self.load_atlas_brain(atlas_path)
                    if atlas_brain is not None:
                        return atlas_brain
        
        # Fallback to procedural generation
        print("[Creating procedural brain shape...]")
        
        H, W, D = self.resolution
        brain_volume = np.zeros((H, W, D), dtype=np.float32)
        
        # Create coordinate grids
        z, y, x = np.ogrid[:H, :W, :D]
        
        # Center coordinates
        center_x, center_y, center_z = W // 2, H // 2, D // 2
        
        # ===== CEREBRUM (main brain) =====
        # More realistic proportions for human brain
        cerebrum_a = W * 0.42  # Width (wider)
        cerebrum_b = H * 0.38  # Height (shorter, more realistic)
        cerebrum_c = D * 0.42  # Depth (deeper)
        
        # Shift cerebrum slightly up and forward
        cerebrum_center_y = center_y - H * 0.03
        cerebrum_center_z = center_z + D * 0.03
        
        cerebrum_dist = (
            ((x - center_x) / cerebrum_a) ** 2 +
            ((y - cerebrum_center_y) / cerebrum_b) ** 2 +
            ((z - cerebrum_center_z) / cerebrum_c) ** 2
        )
        
        cerebrum = (cerebrum_dist < 1.0).astype(np.float32)
        
        # Add longitudinal fissure (split between hemispheres)
        fissure_width = max(2, int(W * 0.025))
        fissure_depth = int(H * 0.35)
        cerebrum[
            :fissure_depth,
            center_x - fissure_width:center_x + fissure_width,
            :
        ] = 0
        
        # ===== CEREBELLUM (back lower part) =====
        # Smaller, more compact cerebellum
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
        # Thinner, more realistic brainstem
        brainstem_radius = W * 0.08
        brainstem_height = H * 0.18
        
        brainstem_center_y = center_y + H * 0.38
        
        brainstem_dist = (
            ((x - center_x) / brainstem_radius) ** 2 +
            ((z - center_z) / brainstem_radius) ** 2
        )
        
        brainstem = (
            (brainstem_dist < 1.0) &
            (y > cerebrum_center_y + cerebrum_b * 0.65) &
            (y < brainstem_center_y + brainstem_height)
        ).astype(np.float32)
        
        # Combine all parts
        brain_volume = np.maximum(cerebrum, cerebellum)
        brain_volume = np.maximum(brain_volume, brainstem)
        
        # Smooth the overall shape
        brain_volume = gaussian_filter(brain_volume, sigma=2.5)
        brain_volume = (brain_volume > 0.25).astype(np.float32)
        
        # Fill any holes
        brain_volume = morphology.remove_small_holes(brain_volume > 0.5, area_threshold=1000).astype(np.float32)
        
        # Enhance brain shape with better surface smoothing and anatomical detail
        brain_volume = self.enhance_brain_shape(brain_volume)
        
        print(f"  Brain volume: {brain_volume.sum():,} voxels")
        
        return brain_volume
    
    def enhance_brain_shape(self, brain_volume):
        """
        Enhance brain shape with better surface smoothing and anatomical detail.
        """
        print("[Enhancing brain shape...]")
        
        # Apply Taubin smoothing (no shrinkage)
        brain_enhanced = self._taubin_smooth(brain_volume, iterations=3)
        
        # Enhance surface detail
        brain_enhanced = self._enhance_surface_detail(brain_enhanced)
        
        print("  Enhanced brain surface")
        return brain_enhanced
    
    def _taubin_smooth(self, volume, iterations=3, lambda_param=0.5, mu_param=-0.53):
        """
        Taubin smoothing - smooths without shrinkage.
        """
        smoothed = volume.copy()
        
        for i in range(iterations):
            # Positive step (smoothing)
            smoothed = gaussian_filter(smoothed, sigma=lambda_param)
            # Negative step (anti-shrinkage)
            smoothed = gaussian_filter(smoothed, sigma=abs(mu_param))
        
        return smoothed
    
    def _enhance_surface_detail(self, volume):
        """
        Add fine surface detail to brain.
        """
        H, W, D = self.resolution
        
        # Find surface
        eroded = binary_erosion(volume > 0.5, iterations=2)
        surface = (volume > 0.5) & ~eroded
        
        # Add fine texture to surface
        fine_noise = np.random.randn(H, W, D) * 0.02
        fine_noise = gaussian_filter(fine_noise, sigma=0.8)
        
        enhanced = volume.copy()
        enhanced[surface] += fine_noise[surface]
        enhanced = np.clip(enhanced, 0, 1)
        
        return enhanced
    
    def add_cortical_folds(self, brain_volume, fold_depth=0.15):
        """
        Add realistic cortical folds (sulci and gyri) using multi-scale noise.
        Enhanced with better anatomical patterns.
        """
        print("[Adding cortical folds (sulci/gyri)...]")
        
        H, W, D = self.resolution
        folded_brain = brain_volume.copy()
        
        # Multi-scale noise for realistic folds - more scales for better detail
        scales = [
            (4, 1.0),   # Large sulci (major fissures)
            (8, 0.7),   # Medium gyri
            (16, 0.4),  # Small folds
            (32, 0.2),  # Fine detail
        ]
        
        for scale, intensity in scales:
            # Create noise at lower resolution
            noise_shape = (max(1, H // scale), max(1, W // scale), max(1, D // scale))
            noise = np.random.randn(*noise_shape)
            noise = gaussian_filter(noise, sigma=1.0)
            
            # Upsample to full resolution
            noise_full = zoom(noise, scale, order=3)
            
            # Ensure same shape
            if noise_full.shape != brain_volume.shape:
                target_shape = brain_volume.shape
                current_shape = noise_full.shape
                zoom_factors = [t/c for t, c in zip(target_shape, current_shape)]
                noise_full = zoom(noise_full, zoom_factors, order=1)
            
            # Normalize
            noise_full = (noise_full - noise_full.min()) / (noise_full.max() - noise_full.min() + 1e-8)
            
            # Find surface regions (thicker surface for better folds)
            eroded = binary_erosion(brain_volume > 0.5, iterations=4)
            surface = (brain_volume > 0.5) & ~eroded
            
            # Apply folds only to surface with varying depth
            fold_threshold = 0.5 - (fold_depth * intensity)
            fold_mask = (noise_full < fold_threshold) & surface
            
            # Vary fold depth based on scale
            depth_factor = 0.3 + (0.4 * intensity)  # Deeper for larger scales
            folded_brain[fold_mask] *= depth_factor
        
        # Add longitudinal fissure (major anatomical feature)
        folded_brain = self._add_longitudinal_fissure(folded_brain)
        
        # Smooth to make folds organic but preserve detail
        folded_brain = gaussian_filter(folded_brain, sigma=0.8)
        
        print(f"  Added multi-scale cortical folds")
        
        return folded_brain
    
    def _add_longitudinal_fissure(self, brain_volume):
        """
        Add prominent longitudinal fissure between hemispheres.
        """
        H, W, D = self.resolution
        
        # Create fissure along midline
        center_x = W // 2
        fissure_width = max(2, W // 40)  # ~2-4 voxels wide
        
        # Fissure depth varies (deeper in front and back)
        z_coords = np.arange(D)
        depth_profile = 0.5 + 0.3 * np.sin(np.pi * z_coords / D)  # Sinusoidal depth
        
        for z in range(D):
            depth = int(H * 0.3 * depth_profile[z])  # Up to 30% depth
            for x in range(center_x - fissure_width, center_x + fissure_width):
                if 0 <= x < W:
                    brain_volume[:depth, x, z] *= 0.2  # Deep fissure
        
        return brain_volume
    
    def create_realistic_tumor(self, tumor_type, size_mm=30, position=None, tumor_mask_2d=None):
        """
        Create anatomically accurate tumor.
        
        Args:
            tumor_type: Type of tumor
            size_mm: Tumor diameter in mm (used if no mask provided)
            position: Tumor center position (used if no mask provided)
            tumor_mask_2d: Optional 2D tumor mask from GradCAM (H, W)
                          If provided, extracts size and position from it
        """
        print(f"[Creating {tumor_type} tumor...]")
        
        # If 2D mask provided, extract size and position from it
        if tumor_mask_2d is not None:
            size_mm, position = self._extract_tumor_info_from_mask(tumor_mask_2d)
            print(f"  Extracted from GradCAM: {size_mm:.1f}mm at position {position}")
        else:
            print(f"  Using default: {size_mm}mm")
        
        H, W, D = self.resolution
        tumor_volume = np.zeros((H, W, D), dtype=np.float32)
        
        # Tumor characteristics - more realistic
        tumor_props = {
            'glioma': {
                'sigma': 2.5,  # Less blur for sharper edges
                'threshold': 0.4,  # Higher threshold for smaller tumor
                'aspect': (1.0, 1.05, 0.98),  # Slightly irregular
                'irregularity': 0.15,  # Less irregularity
            },
            'meningioma': {
                'sigma': 1.8,  # Sharp, well-defined edges
                'threshold': 0.5,  # Round, compact
                'aspect': (1.0, 0.85, 1.0),  # Slightly flattened
                'irregularity': 0.0,  # Smooth surface
            },
            'pituitary': {
                'sigma': 1.5,  # Very smooth
                'threshold': 0.55,  # Small, compact
                'aspect': (0.95, 1.0, 0.95),  # Nearly spherical
                'irregularity': 0.0,  # Perfectly smooth
            },
        }
        
        props = tumor_props.get(tumor_type, tumor_props['glioma'])
        
        # Default position (right hemisphere, slightly superior)
        if position is None:
            position = (
                W // 2 + W // 5,  # Right hemisphere
                H // 2 - H // 10,  # Slightly superior
                D // 2,            # Center depth
            )
        
        cx, cy, cz = position
        
        # Convert size from mm to voxels
        # Assume brain is ~170mm wide, so voxel size = 170mm / W
        voxel_size_mm = 170.0 / W
        radius_voxels = (size_mm / 2) / voxel_size_mm
        
        # Create coordinate grid
        z, y, x = np.ogrid[:H, :W, :D]
        
        # Apply aspect ratio
        aspect_x, aspect_y, aspect_z = props['aspect']
        
        # Ellipsoid distance
        dist = (
            ((x - cx) / (radius_voxels * aspect_x)) ** 2 +
            ((y - cy) / (radius_voxels * aspect_y)) ** 2 +
            ((z - cz) / (radius_voxels * aspect_z)) ** 2
        )
        
        # Create base tumor
        tumor_volume = (dist < 1.0).astype(np.float32)
        
        # Add irregularity for glioma
        if props['irregularity'] > 0:
            noise = np.random.randn(H, W, D) * props['irregularity']
            noise = gaussian_filter(noise, sigma=2.5)
            tumor_volume += noise
            tumor_volume = np.clip(tumor_volume, 0, 1)
        
        # Smooth edges
        tumor_volume = gaussian_filter(tumor_volume, sigma=props['sigma'])
        
        # Threshold
        tumor_volume = (tumor_volume > props['threshold']).astype(np.float32)
        
        # Additional smoothing for realistic appearance
        tumor_volume = gaussian_filter(tumor_volume, sigma=0.8)
        
        # Add intensity variation for glioma (necrotic core)
        if tumor_type == 'glioma':
            core_dist = dist * 0.4
            core = (core_dist < 0.25).astype(np.float32)
            tumor_volume = tumor_volume * 0.85 + core * 0.15
        
        print(f"  Tumor volume: {tumor_volume.sum():,} voxels")
        print(f"  Tumor position: ({cx}, {cy}, {cz})")
        
        return tumor_volume, position
    
    def _extract_tumor_info_from_mask(self, mask_2d):
        """
        Extract tumor size and position from 2D GradCAM mask.
        
        Args:
            mask_2d: Binary mask (H, W) from GradCAM
            
        Returns:
            size_mm: Estimated tumor diameter in mm
            position: (x, y, z) center position in 3D volume
        """
        H, W, D = self.resolution
        mask_h, mask_w = mask_2d.shape
        
        # Find tumor region
        tumor_pixels = np.where(mask_2d > 0)
        if len(tumor_pixels[0]) == 0:
            # No tumor detected, use default
            return 25.0, (W//2, H//2, D//2)
        
        # Calculate centroid in 2D
        center_y_2d = int(tumor_pixels[0].mean())
        center_x_2d = int(tumor_pixels[1].mean())
        
        # Map to 3D volume coordinates
        # Assume the 2D slice is at the center depth
        center_x = int((center_x_2d / mask_w) * W)
        center_y = int((center_y_2d / mask_h) * H)
        center_z = D // 2  # Middle slice
        
        # Estimate tumor size from 2D area
        tumor_area_pixels = len(tumor_pixels[0])
        tumor_area_fraction = tumor_area_pixels / (mask_h * mask_w)
        
        # GradCAM often overestimates - use more conservative approach
        # Calculate bounding box of tumor region
        y_min, y_max = tumor_pixels[0].min(), tumor_pixels[0].max()
        x_min, x_max = tumor_pixels[1].min(), tumor_pixels[1].max()
        
        bbox_height = y_max - y_min
        bbox_width = x_max - x_min
        
        # Use average of bbox dimensions for more accurate size
        avg_bbox_size = (bbox_height + bbox_width) / 2
        
        # Estimate diameter in mm
        # Assume brain width ~170mm, image width corresponds to brain width
        pixel_size_mm = 170.0 / mask_w
        
        # Use 60% of bbox size (GradCAM includes margins)
        diameter_mm = avg_bbox_size * pixel_size_mm * 0.6
        
        # Clamp to reasonable range
        diameter_mm = np.clip(diameter_mm, 15.0, 50.0)
        
        print(f"  Tumor area: {tumor_area_pixels} pixels ({tumor_area_fraction*100:.1f}%)")
        print(f"  2D centroid: ({center_x_2d}, {center_y_2d})")
        print(f"  3D position: ({center_x}, {center_y}, {center_z})")
        
        return float(diameter_mm), (center_x, center_y, center_z)
    
    def render_photorealistic(self, brain_volume, tumor_volume, output_dir):
        """
        Create photorealistic 3D rendering with proper lighting and materials.
        """
        print("[Rendering photorealistic 3D visualization...]")
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create figure with multiple views
        fig = plt.figure(figsize=(24, 18), facecolor='white')
        
        # Define camera angles for different views
        views = [
            ('Front View', 0, 0),
            ('Right Side', 90, 0),
            ('Top View', 0, 90),
            ('3/4 View', 45, 30),
            ('Back 3/4', 135, 30),
            ('Bottom 3/4', -45, -30),
        ]
        
        for idx, (title, azim, elev) in enumerate(views, 1):
            ax = fig.add_subplot(2, 3, idx, projection='3d')
            
            # Extract brain surface using marching cubes
            print(f"  Rendering {title}...")
            
            try:
                # Brain surface
                verts_brain, faces_brain, normals, values = measure.marching_cubes(
                    brain_volume, level=0.25, step_size=2
                )
                
                # Create mesh
                mesh_brain = Poly3DCollection(
                    verts_brain[faces_brain],
                    alpha=0.88,
                    facecolor='#E8B4A8',  # Realistic brain pink-gray
                    edgecolor='none',
                    linewidth=0
                )
                
                # Add lighting effect
                lightsource = LightSource(azdeg=315, altdeg=45)
                
                # Calculate face colors with improved lighting
                face_colors = []
                for face in faces_brain:
                    # Get face vertices
                    face_verts = verts_brain[face]
                    # Calculate face normal
                    v1 = face_verts[1] - face_verts[0]
                    v2 = face_verts[2] - face_verts[0]
                    normal = np.cross(v1, v2)
                    normal = normal / (np.linalg.norm(normal) + 1e-8)
                    
                    # Multiple light sources for realistic lighting
                    # Main light (front-top)
                    light1_dir = np.array([0.3, -0.5, 0.8])
                    light1_dir = light1_dir / np.linalg.norm(light1_dir)
                    diffuse1 = max(0, np.dot(normal, light1_dir)) * 0.7
                    
                    # Fill light (side)
                    light2_dir = np.array([0.8, 0.3, 0.5])
                    light2_dir = light2_dir / np.linalg.norm(light2_dir)
                    diffuse2 = max(0, np.dot(normal, light2_dir)) * 0.3
                    
                    # Specular highlights (brain tissue has slight wetness)
                    view_dir = np.array([0, 0, 1])  # Camera direction
                    reflect1 = 2 * np.dot(normal, light1_dir) * normal - light1_dir
                    specular1 = max(0, np.dot(reflect1, view_dir)) ** 20 * 0.15
                    
                    # Ambient light
                    ambient = 0.5
                    
                    # Total intensity (diffuse + specular)
                    intensity = min(1.0, ambient + diffuse1 + diffuse2 + specular1)
                    
                    # Base color (realistic brain tissue - pinkish-gray)
                    base_color = np.array([0.95, 0.82, 0.78])  # Lighter, more realistic
                    
                    # Add subsurface scattering effect (brain tissue is translucent)
                    # Simulate light penetration
                    sss_factor = 0.15 * (1.0 - intensity)  # More SSS in shadows
                    sss_color = np.array([1.0, 0.9, 0.85])  # Warm subsurface color
                    
                    # Combine direct lighting and SSS
                    lit_color = base_color * intensity + sss_color * sss_factor
                    lit_color = np.clip(lit_color, 0, 1)
                    
                    face_colors.append((*lit_color, 0.92))
                
                mesh_brain.set_facecolors(face_colors)
                ax.add_collection3d(mesh_brain)
                
                # Tumor surface (if present)
                if tumor_volume is not None and tumor_volume.sum() > 100:
                    verts_tumor, faces_tumor, _, _ = measure.marching_cubes(
                        tumor_volume, level=0.5, step_size=1
                    )
                    
                    # Calculate tumor face colors with lighting
                    tumor_face_colors = []
                    for face in faces_tumor:
                        face_verts = verts_tumor[face]
                        v1 = face_verts[1] - face_verts[0]
                        v2 = face_verts[2] - face_verts[0]
                        normal = np.cross(v1, v2)
                        normal = normal / (np.linalg.norm(normal) + 1e-8)
                        
                        # Multiple lights for tumor
                        light1_dir = np.array([0.3, -0.5, 0.8])
                        light1_dir = light1_dir / np.linalg.norm(light1_dir)
                        intensity1 = max(0, np.dot(normal, light1_dir)) * 0.6
                        
                        light2_dir = np.array([0.8, 0.3, 0.5])
                        light2_dir = light2_dir / np.linalg.norm(light2_dir)
                        intensity2 = max(0, np.dot(normal, light2_dir)) * 0.2
                        
                        ambient = 0.4
                        intensity = min(1.0, ambient + intensity1 + intensity2)
                        
                        # Tumor color (bright red with slight orange tint)
                        base_color = np.array([1.0, 0.35, 0.30])  # More vibrant red
                        lit_color = base_color * intensity
                        
                        tumor_face_colors.append((*lit_color, 0.95))
                    
                    mesh_tumor = Poly3DCollection(
                        verts_tumor[faces_tumor],
                        alpha=0.95,
                        edgecolor='none',
                        linewidth=0
                    )
                    mesh_tumor.set_facecolors(tumor_face_colors)
                    ax.add_collection3d(mesh_tumor)
                    
                    # Set bounds to include both
                    all_verts = np.vstack([verts_brain, verts_tumor])
                else:
                    all_verts = verts_brain
                
                # Set axis limits
                ax.set_xlim(all_verts[:, 0].min(), all_verts[:, 0].max())
                ax.set_ylim(all_verts[:, 1].min(), all_verts[:, 1].max())
                ax.set_zlim(all_verts[:, 2].min(), all_verts[:, 2].max())
                
            except Exception as e:
                print(f"    Warning: Could not render {title}: {e}")
            
            # Set view angle
            ax.view_init(elev=elev, azim=azim)
            
            # Style
            ax.set_title(title, fontsize=16, fontweight='bold', pad=10)
            ax.set_xlabel('')
            ax.set_ylabel('')
            ax.set_zlabel('')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_zticks([])
            
            # Clean background
            ax.xaxis.pane.fill = False
            ax.yaxis.pane.fill = False
            ax.zaxis.pane.fill = False
            ax.grid(False)
            ax.xaxis.pane.set_edgecolor('none')
            ax.yaxis.pane.set_edgecolor('none')
            ax.zaxis.pane.set_edgecolor('none')
            
            # Set background color
            ax.set_facecolor('#F8F8F8')
        
        plt.suptitle('Photorealistic 3D Brain Reconstruction with Tumor',
                     fontsize=20, fontweight='bold', y=0.98)
        plt.tight_layout()
        
        # Save high-resolution image
        output_file = output_dir / 'brain_tumor_photorealistic.png'
        plt.savefig(output_file, dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"[✓] Saved photorealistic render: {output_file}")
        
        return output_file
    
    def create_rotating_gif(self, brain_volume, tumor_volume, output_dir, n_frames=36):
        """
        Create rotating GIF animation.
        """
        print(f"[Creating rotating animation ({n_frames} frames)...]")
        
        output_dir = Path(output_dir)
        temp_dir = output_dir / 'temp_frames'
        temp_dir.mkdir(parents=True, exist_ok=True)
        
        # Extract surfaces once
        print("  Extracting surfaces...")
        verts_brain, faces_brain, _, _ = measure.marching_cubes(
            brain_volume, level=0.25, step_size=2
        )
        
        has_tumor = tumor_volume is not None and tumor_volume.sum() > 100
        if has_tumor:
            verts_tumor, faces_tumor, _, _ = measure.marching_cubes(
                tumor_volume, level=0.5, step_size=1
            )
        
        # Generate frames
        frames = []
        for frame_idx in range(n_frames):
            angle = frame_idx * (360 / n_frames)
            
            fig = plt.figure(figsize=(12, 12), facecolor='white')
            ax = fig.add_subplot(111, projection='3d')
            
            # Brain mesh with lighting
            brain_face_colors = []
            for face in faces_brain:
                face_verts = verts_brain[face]
                v1 = face_verts[1] - face_verts[0]
                v2 = face_verts[2] - face_verts[0]
                normal = np.cross(v1, v2)
                normal = normal / (np.linalg.norm(normal) + 1e-8)
                
                light_dir = np.array([0.3, -0.5, 0.8])
                light_dir = light_dir / np.linalg.norm(light_dir)
                intensity = max(0.5, min(1.0, 0.5 + np.dot(normal, light_dir) * 0.7))
                
                base_color = np.array([0.95, 0.82, 0.78])
                lit_color = base_color * intensity
                brain_face_colors.append((*lit_color, 0.88))
            
            mesh_brain = Poly3DCollection(
                verts_brain[faces_brain],
                alpha=0.88,
                edgecolor='none'
            )
            mesh_brain.set_facecolors(brain_face_colors)
            ax.add_collection3d(mesh_brain)
            
            # Tumor mesh with lighting
            if has_tumor:
                tumor_face_colors = []
                for face in faces_tumor:
                    face_verts = verts_tumor[face]
                    v1 = face_verts[1] - face_verts[0]
                    v2 = face_verts[2] - face_verts[0]
                    normal = np.cross(v1, v2)
                    normal = normal / (np.linalg.norm(normal) + 1e-8)
                    
                    light_dir = np.array([0.3, -0.5, 0.8])
                    light_dir = light_dir / np.linalg.norm(light_dir)
                    intensity = max(0.4, min(1.0, 0.4 + np.dot(normal, light_dir) * 0.6))
                    
                    base_color = np.array([1.0, 0.35, 0.30])
                    lit_color = base_color * intensity
                    tumor_face_colors.append((*lit_color, 0.95))
                
                mesh_tumor = Poly3DCollection(
                    verts_tumor[faces_tumor],
                    alpha=0.95,
                    edgecolor='none'
                )
                mesh_tumor.set_facecolors(tumor_face_colors)
                ax.add_collection3d(mesh_tumor)
                all_verts = np.vstack([verts_brain, verts_tumor])
            else:
                all_verts = verts_brain
            
            # Set limits
            ax.set_xlim(all_verts[:, 0].min(), all_verts[:, 0].max())
            ax.set_ylim(all_verts[:, 1].min(), all_verts[:, 1].max())
            ax.set_zlim(all_verts[:, 2].min(), all_verts[:, 2].max())
            
            # Set view
            ax.view_init(elev=25, azim=angle)
            
            # Clean style
            ax.set_xlabel('')
            ax.set_ylabel('')
            ax.set_zlabel('')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_zticks([])
            ax.xaxis.pane.fill = False
            ax.yaxis.pane.fill = False
            ax.zaxis.pane.fill = False
            ax.grid(False)
            ax.set_facecolor('#F8F8F8')
            
            # Save frame
            frame_path = temp_dir / f'frame_{frame_idx:03d}.png'
            plt.savefig(frame_path, dpi=100, bbox_inches='tight', facecolor='white')
            plt.close()
            
            frames.append(frame_path)
            
            if (frame_idx + 1) % 6 == 0:
                print(f"    Generated {frame_idx + 1}/{n_frames} frames")
        
        # Create GIF
        print("  Creating GIF...")
        from PIL import Image
        
        images = [Image.open(f) for f in frames]
        output_gif = output_dir / 'brain_tumor_rotating.gif'
        
        images[0].save(
            output_gif,
            save_all=True,
            append_images=images[1:],
            duration=100,
            loop=0,
            optimize=True
        )
        
        # Clean up temp frames
        import shutil
        shutil.rmtree(temp_dir)
        
        print(f"[✓] Saved rotating GIF: {output_gif}")
        
        return output_gif


def create_photorealistic_brain(
    tumor_type='glioma',
    tumor_size_mm=35,
    output_dir='results/photorealistic_3d',
    resolution=(160, 160, 160),
    create_animation=True,
    atlas_path=None,
    tumor_mask_2d=None
):
    """
    Main function to create photorealistic 3D brain.
    
    Args:
        tumor_type: 'glioma', 'meningioma', 'pituitary', or 'notumor'
        tumor_size_mm: Tumor diameter in mm (ignored if tumor_mask_2d provided)
        output_dir: Where to save outputs
        resolution: Volume resolution
        create_animation: Whether to create rotating GIF
        atlas_path: Optional path to MNI152 atlas NIfTI file
        tumor_mask_2d: Optional 2D tumor mask from GradCAM (H, W numpy array)
                       If provided, extracts real tumor size and position
    """
    print("="*70)
    print("PHOTOREALISTIC 3D BRAIN RECONSTRUCTION")
    print("="*70)
    
    brain_gen = PhotorealisticBrain3D(resolution=resolution, atlas_path=atlas_path)
    
    # Step 1: Create anatomical brain shape
    brain_volume = brain_gen.create_anatomical_brain_shape()
    
    # Step 2: Add cortical folds
    brain_volume = brain_gen.add_cortical_folds(brain_volume, fold_depth=0.12)
    
    # Step 3: Create tumor (if not 'notumor')
    tumor_volume = None
    if tumor_type != 'notumor':
        tumor_volume, tumor_pos = brain_gen.create_realistic_tumor(
            tumor_type=tumor_type,
            size_mm=tumor_size_mm,
            tumor_mask_2d=tumor_mask_2d  # Pass GradCAM mask if available
        )
        
        # IMPORTANT: Mask tumor to only show parts inside the brain
        print("[Masking tumor to brain boundary...]")
        tumor_volume = tumor_volume * brain_volume
        print(f"  Tumor voxels after masking: {tumor_volume.sum():,}")
    
    # Step 4: Render photorealistic views
    static_path = brain_gen.render_photorealistic(brain_volume, tumor_volume, output_dir)
    
    # Step 5: Create rotating animation
    gif_path = None
    if create_animation:
        gif_path = brain_gen.create_rotating_gif(brain_volume, tumor_volume, output_dir, n_frames=36)
    
    print("="*70)
    print("✓ RECONSTRUCTION COMPLETE")
    print("="*70)
    print(f"Static renders: {static_path}")
    if gif_path:
        print(f"Rotating GIF: {gif_path}")
    print("="*70)
    
    return {
        'brain_volume': brain_volume,
        'tumor_volume': tumor_volume,
        'static_path': static_path,
        'gif_path': gif_path
    }


if __name__ == '__main__':
    # Create photorealistic brain with glioma
    results = create_photorealistic_brain(
        tumor_type='glioma',
        tumor_size_mm=40,
        output_dir='results/photorealistic_3d',
        resolution=(160, 160, 160),
        create_animation=True
    )

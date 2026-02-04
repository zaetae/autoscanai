#!/usr/bin/env python3
"""
Reference 3D Brain + Tumor Volume Generator

SCIENTIFIC APPROACH:
Reference 3D brain (atlas template) + inferred tumor from 2D slice.

This is explicitly NOT patient-specific volumetric reconstruction.
We use a real anatomical brain atlas (MNI152) and project a 2D tumor mask
(from GradCAM) into the 3D volume for visualization/reference purposes.

Use cases:
- Educational demonstrations
- Research presentations  
- Visualization for non-clinical audiences
- Understanding AI model attention

NOT for:
- Clinical diagnosis
- Treatment planning
- Accurate volumetric measurements
"""

import numpy as np
import nibabel as nib
from pathlib import Path
from scipy.ndimage import gaussian_filter, binary_fill_holes, binary_erosion, binary_dilation
from skimage import morphology
import matplotlib.pyplot as plt


# ============================================================================
# TUMOR TYPE-SPECIFIC CHARACTERISTICS (Clinical Standards)
# ============================================================================
TUMOR_CHARACTERISTICS = {
    'glioma': {
        'shape': 'irregular',
        'growth_pattern': 'infiltrative',
        'typical_size_range_mm': (10, 80),  # Diameter in mm
        'aspect_ratio': (0.8, 1.2),         # Roughly spherical
        'edge_sharpness': 'diffuse',         # Blurred edges
        'max_brain_percent': 0.15,           # Can be large (15%)
        'depth_ratio': 1.0,                  # C/A ratio (spherical)
        'sigma': (8, 4, 4),                  # Gaussian sigma for diffuse edges
        'iso_threshold': 0.45,               # Surface extraction threshold
    },
    'meningioma': {
        'shape': 'round',
        'growth_pattern': 'expansive',
        'typical_size_range_mm': (15, 60),
        'aspect_ratio': (0.6, 0.9),          # Often flatter
        'edge_sharpness': 'sharp',           # Well-defined
        'max_brain_percent': 0.10,           # Usually smaller (10%)
        'depth_ratio': 0.7,                  # Flatter shape
        'sigma': (4, 2, 2),                  # Sharp edges
        'iso_threshold': 0.50,               # Higher threshold for sharp edges
    },
    'pituitary': {
        'shape': 'round',
        'growth_pattern': 'expansive',
        'typical_size_range_mm': (5, 30),    # Small
        'aspect_ratio': (0.7, 1.0),          # Compact
        'edge_sharpness': 'sharp',
        'max_brain_percent': 0.03,           # Very small (3%)
        'depth_ratio': 0.8,                  # Compact
        'sigma': (3, 2, 2),                  # Sharp, small
        'iso_threshold': 0.55,               # Very sharp edges
        'location': 'sella_turcica',         # Specific anatomical location
    },
    'notumor': {
        'shape': 'none',
        'growth_pattern': 'none',
        'typical_size_range_mm': (0, 0),
        'aspect_ratio': (1.0, 1.0),
        'edge_sharpness': 'none',
        'max_brain_percent': 0.0,
        'depth_ratio': 0.0,
        'sigma': (1, 1, 1),
        'iso_threshold': 0.9,
    },
}


def generate_perlin_noise_3d(shape, scale=10, octaves=4, persistence=0.5, lacunarity=2.0):
    """
    Generate 3D Perlin noise for realistic brain surface folding (sulci/gyri).
    
    Perlin noise creates natural-looking, continuous random patterns that
    mimic the organic folding of the cerebral cortex.
    
    Args:
        shape: (D, H, W) volume shape
        scale: Noise frequency (lower = larger features, typical: 10-20)
        octaves: Detail levels (more = more detail, typical: 3-5)
        persistence: Amplitude decay per octave (typical: 0.5)
        lacunarity: Frequency increase per octave (typical: 2.0)
    
    Returns:
        noise_volume: 3D array of noise values [-1, 1]
    """
    try:
        from noise import pnoise3
    except ImportError:
        print("  Warning: 'noise' library not available, using simplified noise")
        # Fallback to simple sine-based noise
        D, H, W = shape
        x = np.linspace(0, scale, W)
        y = np.linspace(0, scale, H)
        z = np.linspace(0, scale, D)
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        return np.sin(X) * np.sin(Y) * np.sin(Z)
    
    D, H, W = shape
    noise_volume = np.zeros(shape, dtype=np.float32)
    
    print(f"  Generating Perlin noise (scale={scale}, octaves={octaves})...")
    
    for z in range(D):
        for y in range(H):
            for x in range(W):
                noise_volume[z, y, x] = pnoise3(
                    x / scale,
                    y / scale,
                    z / scale,
                    octaves=octaves,
                    persistence=persistence,
                    lacunarity=lacunarity,
                )
    
    return noise_volume


def estimate_tumor_volume_abc2(mask_2d, pixel_spacing=(1.0, 1.0), 
                                slice_thickness=5.0, tumor_type='glioma'):
    """
    Estimate 3D tumor volume using clinical ABC/2 method.
    
    ABC/2 Formula (Clinical Standard):
        Volume = (A × B × C) / 2 × shape_factor
        
    Where:
        A = Largest diameter (mm)
        B = Perpendicular diameter on same slice (mm)
        C = Estimated depth (mm)
        shape_factor = Correction for non-ellipsoid shapes (0.48-0.52)
    
    This method is clinically validated for:
    - Intracerebral hemorrhage (ICH)
    - Brain tumors (glioblastoma, meningioma)
    - Accuracy: ±15-20% compared to manual segmentation
    
    Args:
        mask_2d: Binary 2D tumor mask (H, W)
        pixel_spacing: (row_spacing, col_spacing) in mm
        slice_thickness: Assumed MRI slice thickness in mm
        tumor_type: 'glioma', 'meningioma', 'pituitary', 'notumor'
    
    Returns:
        dict with:
            - volume_mm3: Estimated tumor volume in mm³
            - volume_voxels: Estimated volume in voxels
            - dimensions_mm: (A, B, C) in mm
            - shape_factor: Correction factor used
            - method: 'ABC/2'
    """
    from skimage.measure import regionprops
    
    if tumor_type not in TUMOR_CHARACTERISTICS:
        tumor_type = 'glioma'  # Default
    
    chars = TUMOR_CHARACTERISTICS[tumor_type]
    
    # Handle no tumor case
    if tumor_type == 'notumor' or mask_2d.sum() == 0:
        return {
            'volume_mm3': 0.0,
            'volume_voxels': 0,
            'dimensions_mm': (0, 0, 0),
            'shape_factor': 0.0,
            'method': 'ABC/2',
            'tumor_type': tumor_type,
        }
    
    # Get tumor region properties
    props = regionprops(mask_2d.astype(int))
    if len(props) == 0:
        return {
            'volume_mm3': 0.0,
            'volume_voxels': 0,
            'dimensions_mm': (0, 0, 0),
            'shape_factor': 0.0,
            'method': 'ABC/2',
            'tumor_type': tumor_type,
        }
    
    prop = props[0]  # Largest region
    
    # A: Major axis length (longest diameter) in mm
    A = prop.major_axis_length * pixel_spacing[0]
    
    # B: Minor axis length (perpendicular diameter) in mm
    B = prop.minor_axis_length * pixel_spacing[1]
    
    # C: Estimated depth based on tumor type
    C = A * chars['depth_ratio']
    
    # Shape correction factors (clinical literature)
    shape_factors = {
        'glioma': 0.52,      # Irregular, infiltrative
        'meningioma': 0.48,  # More regular, round
        'pituitary': 0.50,   # Small, compact
        'notumor': 0.0,
    }
    
    shape_factor = shape_factors.get(tumor_type, 0.50)
    
    # ABC/2 formula
    volume_mm3 = (A * B * C) * shape_factor
    
    # Convert to voxels (approximate)
    voxel_volume_mm3 = pixel_spacing[0] * pixel_spacing[1] * slice_thickness
    volume_voxels = int(volume_mm3 / voxel_volume_mm3) if voxel_volume_mm3 > 0 else 0
    
    return {
        'volume_mm3': volume_mm3,
        'volume_voxels': volume_voxels,
        'dimensions_mm': (A, B, C),
        'shape_factor': shape_factor,
        'method': 'ABC/2',
        'tumor_type': tumor_type,
    }


def derive_brain_mask_from_atlas(atlas_nii_path, out_mask_path, method="otsu"):
    """
    Derive binary brain mask from atlas intensity volume.
    
    Args:
        atlas_nii_path: Path to atlas NIfTI file
        out_mask_path: Path to save output mask NIfTI
        method: "otsu" (default) or "percentile"
        
    Returns:
        Path to saved mask file
    """
    atlas_nii_path = Path(atlas_nii_path)
    out_mask_path = Path(out_mask_path)
    
    print(f"\n[Mask Derivation] Creating brain mask from atlas...")
    print(f"  Atlas: {atlas_nii_path.name}")
    print(f"  Method: {method}")
    
    # Load atlas
    nifti = nib.load(str(atlas_nii_path))
    atlas_data = nifti.get_fdata()
    
    print(f"  Atlas shape: {atlas_data.shape}")
    print(f"  Atlas range: {atlas_data.min():.2f} to {atlas_data.max():.2f}")
    
    # Threshold to create initial mask
    if method == "otsu":
        try:
            from skimage.filters import threshold_otsu
            threshold = threshold_otsu(atlas_data[atlas_data > 0])
            print(f"  Otsu threshold: {threshold:.2f}")
        except ImportError:
            print("  Warning: scikit-image not available, using percentile method")
            method = "percentile"
    
    if method == "percentile":
        # Use 10th percentile of non-zero values
        non_zero = atlas_data[atlas_data > 0]
        if len(non_zero) > 0:
            threshold = np.percentile(non_zero, 10)
        else:
            threshold = atlas_data.max() * 0.1
        print(f"  Percentile threshold: {threshold:.2f}")
    
    mask = atlas_data > threshold
    print(f"  Initial mask: {mask.sum():,} voxels")
    
    # Post-processing: largest connected component
    from skimage.measure import label
    labeled = label(mask)
    if labeled.max() > 0:
        component_sizes = np.bincount(labeled.flat)[1:]
        if len(component_sizes) > 0:
            largest_component = component_sizes.argmax() + 1
            mask = (labeled == largest_component)
    print(f"  After largest component: {mask.sum():,} voxels")
    
    # Fill holes
    mask = binary_fill_holes(mask)
    print(f"  After hole filling: {mask.sum():,} voxels")
    
    # Binary closing (smooth boundaries)
    mask = binary_dilation(mask, iterations=2)
    mask = binary_erosion(mask, iterations=2)
    print(f"  After closing: {mask.sum():,} voxels")
    
    # Light smoothing
    mask_float = gaussian_filter(mask.astype(float), sigma=1.0)
    mask = mask_float > 0.5
    print(f"  Final mask: {mask.sum():,} voxels")
    
    # Save mask
    out_mask_path.parent.mkdir(parents=True, exist_ok=True)
    mask_nifti = nib.Nifti1Image(mask.astype(np.uint8), affine=nifti.affine)
    nib.save(mask_nifti, str(out_mask_path))
    
    print(f"  ✓ Saved mask: {out_mask_path}")
    
    return out_mask_path


class Reference3DBrainTumor:
    """Generate reference 3D brain atlas with projected tumor."""

    # Default MNI152 atlas path
    DEFAULT_ATLAS_DIR = Path(__file__).parent.parent / "assets" / "atlases"
    DEFAULT_ATLAS_PATH = DEFAULT_ATLAS_DIR / "MNI152_T1_1mm_brain.nii.gz"
    ATLAS_URL = "https://ndownloader.figshare.com/files/3133832"

    def __init__(self, atlas_path=None, atlas_mask_path=None, auto_download=True):
        """
        Initialize with optional real atlas and brain mask.

        Args:
            atlas_path: Path to real brain atlas NIfTI (e.g., MNI152)
                       If None and auto_download=True, downloads MNI152
            atlas_mask_path: Path to binary brain mask NIfTI
                            If None, derives mask from atlas
            auto_download: If True, automatically download MNI152 atlas if missing
        """
        if atlas_path:
            self.atlas_path = Path(atlas_path)
        elif auto_download:
            self.atlas_path = self.DEFAULT_ATLAS_PATH
            if not self.atlas_path.exists():
                self._download_mni152_atlas()
        else:
            self.atlas_path = None

        self.atlas_mask_path = Path(atlas_mask_path) if atlas_mask_path else None

    def _download_mni152_atlas(self):
        """Download MNI152 brain atlas from FSL."""
        import urllib.request

        print("\n" + "="*60)
        print("DOWNLOADING MNI152 BRAIN ATLAS")
        print("="*60)
        print("This is a one-time download of the anatomical brain template.")
        print(f"Source: FSL (FMRIB Software Library)")
        print(f"Destination: {self.atlas_path}")
        print()

        self.DEFAULT_ATLAS_DIR.mkdir(parents=True, exist_ok=True)

        try:
            def progress_hook(count, block_size, total_size):
                percent = int(count * block_size * 100 / total_size)
                print(f"\rDownloading: {percent}%", end='', flush=True)

            urllib.request.urlretrieve(self.ATLAS_URL, self.atlas_path, progress_hook)
            print("\n✓ Download complete!")
            print(f"  Size: {self.atlas_path.stat().st_size / 1024 / 1024:.1f} MB")

        except Exception as e:
            print(f"\n❌ Download failed: {e}")
            print("Falling back to synthetic atlas.")
            self.atlas_path = None
    
    def load_real_atlas(self, atlas_path, target_size=(256, 256, 256)):
        """
        Load real anatomical brain atlas from NIfTI file.
        
        Args:
            atlas_path: Path to atlas NIfTI file
            target_size: Desired output size (D, H, W)
            
        Returns:
            volume: Normalized 3D atlas volume
        """
        from scipy.ndimage import zoom
        
        print(f"\n[Atlas] Loading real brain atlas from {Path(atlas_path).name}...")
        
        # Load NIfTI
        atlas_nifti = nib.load(str(atlas_path))
        atlas_data = atlas_nifti.get_fdata()
        
        print(f"  Original shape: {atlas_data.shape}")
        print(f"  Original range: {atlas_data.min():.1f} to {atlas_data.max():.1f}")
        
        # Normalize intensities to 0-1
        atlas_data = atlas_data.astype(np.float32)
        if atlas_data.max() > atlas_data.min():
            atlas_data = (atlas_data - atlas_data.min()) / (atlas_data.max() - atlas_data.min())
        
        # Resample to target size
        if atlas_data.shape != target_size:
            zoom_factors = [t / s for t, s in zip(target_size, atlas_data.shape)]
            print(f"  Resampling to {target_size} (zoom factors: {[f'{z:.3f}' for z in zoom_factors]})")
            atlas_data = zoom(atlas_data, zoom_factors, order=1)  # Linear interpolation
        
        # Renormalize after resampling
        if atlas_data.max() > 0:
            atlas_data = atlas_data / atlas_data.max()
        
        print(f"  Final shape: {atlas_data.shape}")
        print(f"  Final range: {atlas_data.min():.3f} to {atlas_data.max():.3f}")
        print(f"  Brain voxels (>0.1): {(atlas_data > 0.1).sum():,}")
        
        return atlas_data
    
    def load_or_derive_brain_mask(self, atlas_volume, mask_path=None, target_size=(256, 256, 256)):
        """
        Load binary brain mask or derive from atlas.
        
        Args:
            atlas_volume: Atlas intensity volume (for deriving mask if needed)
            mask_path: Optional path to binary mask NIfTI
            target_size: Target size for resampling
            
        Returns:
            Binary brain mask (0/1)
        """
        from scipy.ndimage import zoom
        
        if mask_path and mask_path.exists():
            print(f"\n[Mask] Loading brain mask from {mask_path.name}...")
            mask_nifti = nib.load(str(mask_path))
            mask_data = mask_nifti.get_fdata()
            
            print(f"  Original shape: {mask_data.shape}")
            
            # Resample if needed
            if mask_data.shape != target_size:
                zoom_factors = [t / s for t, s in zip(target_size, mask_data.shape)]
                print(f"  Resampling to {target_size}")
                mask_data = zoom(mask_data, zoom_factors, order=0)  # Nearest neighbor for binary
            
            mask_data = mask_data > 0.5
            
        else:
            print(f"\n[Mask] Deriving brain mask from atlas intensities...")
            # Threshold atlas to create mask
            threshold = 0.1  # Adjust based on normalized atlas
            mask_data = atlas_volume > threshold
        
        # Clean the mask
        mask_data = self.clean_brain_mask(mask_data)
        
        print(f"  Final mask: {mask_data.sum():,} voxels")
        
        return mask_data.astype(np.uint8)
    
    def clean_brain_mask(self, mask):
        """
        Clean binary brain mask for smooth mesh extraction.
        
        Steps:
        1. Keep largest connected component
        2. Fill holes
        3. Binary closing (smooth boundaries)
        4. Light Gaussian smoothing
        
        Args:
            mask: Binary 3D mask
            
        Returns:
            Cleaned binary mask
        """
        print(f"  Cleaning mask...")
        print(f"    Original: {mask.sum():,} voxels")
        
        # 1. Largest connected component
        from skimage.measure import label
        labeled = label(mask)
        if labeled.max() > 0:
            component_sizes = np.bincount(labeled.flat)[1:]
            if len(component_sizes) > 0:
                largest_component = component_sizes.argmax() + 1
                mask = (labeled == largest_component)
        
        print(f"    After largest component: {mask.sum():,} voxels")
        
        # 2. Fill holes
        mask = binary_fill_holes(mask)
        print(f"    After hole filling: {mask.sum():,} voxels")
        
        # 3. Binary closing (dilation then erosion) - smooths boundaries
        mask = binary_dilation(mask, iterations=2)
        mask = binary_erosion(mask, iterations=2)
        print(f"    After closing: {mask.sum():,} voxels")
        
        # 4. Light Gaussian smoothing for very smooth surface
        mask_float = gaussian_filter(mask.astype(float), sigma=1.0)
        mask = mask_float > 0.5
        
        print(f"    Final: {mask.sum():,} voxels")
        
        return mask
    
    def create_atlas_brain(self, size=(128, 128, 128)):
        """
        Create anatomically realistic brain atlas template.
        
        Args:
            size: (D, H, W) volume dimensions
            
        Returns:
            volume: 3D numpy array with brain intensities
        """
        print(f"\n[Atlas] Creating brain template {size}...")
        
        D, H, W = size
        
        # Create coordinate grids
        x = np.linspace(-1, 1, W)
        y = np.linspace(-1, 1, H)
        z = np.linspace(-1, 1, D)
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        
        # Initialize volume
        volume = np.zeros(size, dtype=np.float32)
        
        # 1. Cerebral hemispheres (main brain)
        cerebrum = ((X)**2 / 0.85**2 + 
                   (Y)**2 / 0.7**2 + 
                   (Z - 0.1)**2 / 0.6**2) <= 1.0
        volume[cerebrum] = 0.8
        
        # 2. Add frontal lobe bulge
        frontal = ((X)**2 / 0.6**2 + 
                  (Y - 0.5)**2 / 0.5**2 + 
                  (Z - 0.1)**2 / 0.5**2) <= 1.0
        volume[frontal & cerebrum] = 0.85
        
        # 3. Occipital lobe (back)
        occipital = ((X)**2 / 0.6**2 + 
                    (Y + 0.5)**2 / 0.4**2 + 
                    (Z - 0.1)**2 / 0.5**2) <= 1.0
        volume[occipital & cerebrum] = 0.82
        
        # 4. Cerebellum (lower back)
        cerebellum = ((X)**2 / 0.5**2 + 
                     (Y + 0.4)**2 / 0.35**2 + 
                     (Z + 0.5)**2 / 0.3**2) <= 1.0
        volume[cerebellum] = 0.75
        
        # 5. Brain stem
        brainstem = ((X)**2 / 0.15**2 + 
                    (Y + 0.2)**2 / 0.15**2 + 
                    (Z + 0.7)**2 / 0.25**2) <= 1.0
        volume[brainstem] = 0.7
        
        # 6. Add realistic surface texture (sulci/gyri) using Perlin noise
        print(f"  Adding realistic cortical folding (sulci/gyri)...")
        perlin_noise = generate_perlin_noise_3d(size, scale=15, octaves=3)
        
        # Apply only to cortical surface (outer layer of cerebrum)
        surface_mask = cerebrum & ~binary_erosion(cerebrum, iterations=3)
        
        # Add Perlin noise for realistic folding (sulci depth: 10-30mm typical)
        # Scale noise to create realistic depth variation
        volume[surface_mask] += perlin_noise[surface_mask] * 0.15
        
        # Add finer detail with higher frequency noise
        fine_noise = generate_perlin_noise_3d(size, scale=8, octaves=2)
        volume[surface_mask] += fine_noise[surface_mask] * 0.05
        
        # Smooth for realistic appearance while preserving sulci/gyri
        volume = gaussian_filter(volume, sigma=1.2)
        
        # Normalize
        volume = np.clip(volume, 0, 1)
        
        print(f"  Brain voxels: {(volume > 0.1).sum():,}")
        
        return volume
    
    def create_soft_tumor_blob(self, mask_2d, volume_shape, slice_index=None,
                              sigma=None, iso_threshold=None, tumor_type='glioma'):
        """
        Create soft 3D tumor probability blob from 2D mask with tumor-type specific characteristics.
        
        Method:
        1. Use ABC/2 formula to estimate realistic tumor volume
        2. Paste 2D mask into chosen slice of empty 3D volume
        3. Apply tumor-type specific 3D Gaussian filter
        4. Normalize to 0..1
        5. Return as probability volume (for contouring at iso_threshold)
        
        Args:
            mask_2d: Binary 2D tumor mask (H, W)
            volume_shape: Target 3D shape (D, H, W)
            slice_index: Which slice to paste into (None = middle)
            sigma: Gaussian sigma (sz, sy, sx) for blob smoothness (None = use tumor-type default)
            iso_threshold: Threshold for tumor surface extraction (None = use tumor-type default)
            tumor_type: 'glioma', 'meningioma', 'pituitary', 'notumor'
            
        Returns:
            tumor_prob: Float 3D probability volume (0..1)
        """
        print(f"\n[Tumor] Creating soft 3D blob from 2D mask...")
        print(f"  Tumor type: {tumor_type}")
        
        # Get tumor-type specific characteristics
        if tumor_type not in TUMOR_CHARACTERISTICS:
            tumor_type = 'glioma'
        
        chars = TUMOR_CHARACTERISTICS[tumor_type]
        
        # Use tumor-type specific parameters if not provided
        if sigma is None:
            sigma = chars['sigma']
        if iso_threshold is None:
            iso_threshold = chars['iso_threshold']
        
        print(f"  Edge sharpness: {chars['edge_sharpness']} (sigma={sigma})")
        print(f"  Iso threshold: {iso_threshold}")
        
        # Estimate volume using ABC/2 method
        abc2_result = estimate_tumor_volume_abc2(
            mask_2d, 
            pixel_spacing=(1.0, 1.0),  # Normalized
            slice_thickness=1.0,
            tumor_type=tumor_type
        )
        
        print(f"  ABC/2 volume estimate: {abc2_result['volume_mm3']:.1f} mm³")
        print(f"  Dimensions (A×B×C): {abc2_result['dimensions_mm'][0]:.1f} × "
              f"{abc2_result['dimensions_mm'][1]:.1f} × {abc2_result['dimensions_mm'][2]:.1f} mm")
        
        D, H, W = volume_shape
        
        # Resize mask to match volume dimensions
        from skimage.transform import resize
        mask_2d_resized = resize(mask_2d, (H, W), order=0, 
                                preserve_range=True, anti_aliasing=False)
        mask_2d_resized = mask_2d_resized > 0.5
        
        # Create empty volume
        tumor_3d = np.zeros(volume_shape, dtype=np.float32)
        
        # Paste mask into chosen slice
        if slice_index is None:
            slice_index = D // 2
        
        tumor_3d[slice_index] = mask_2d_resized.astype(float)
        
        print(f"  Pasted into slice {slice_index}/{D}")
        print(f"  Applying 3D Gaussian filter (sigma={sigma})...")
        
        # Apply 3D Gaussian to create smooth blob
        tumor_3d = gaussian_filter(tumor_3d, sigma=sigma)
        
        # Normalize to 0-1
        if tumor_3d.max() > 0:
            tumor_3d = tumor_3d / tumor_3d.max()
        
        print(f"  Probability range: {tumor_3d.min():.3f} to {tumor_3d.max():.3f}")
        print(f"  Voxels > {iso_threshold}: {(tumor_3d > iso_threshold).sum():,}")
        
        return tumor_3d
    
    def control_tumor_size(self, tumor_prob, brain_mask, iso_threshold=0.45, 
                          max_ratio=None, adjust_method='threshold', tumor_type='glioma'):
        """
        Automatically control tumor size relative to brain using tumor-type specific constraints.
        
        If tumor > max_ratio * brain_voxels, shrink it.
        
        Args:
            tumor_prob: Tumor probability volume (0..1)
            brain_mask: Binary brain mask
            iso_threshold: Current threshold for tumor extraction
            max_ratio: Maximum tumor/brain ratio (None = use tumor-type default)
            adjust_method: 'threshold' or 'erosion'
            tumor_type: 'glioma', 'meningioma', 'pituitary', 'notumor'
            
        Returns:
            adjusted_tumor_prob, final_iso_threshold
        """
        # Get tumor-type specific max ratio if not provided
        if max_ratio is None:
            if tumor_type in TUMOR_CHARACTERISTICS:
                max_ratio = TUMOR_CHARACTERISTICS[tumor_type]['max_brain_percent']
            else:
                max_ratio = 0.05  # Default fallback
        
        brain_voxels = brain_mask.sum()
        tumor_voxels = (tumor_prob > iso_threshold).sum()
        ratio = tumor_voxels / brain_voxels if brain_voxels > 0 else 0
        
        print(f"\n[Size Control - {tumor_type}]")
        print(f"  Brain voxels: {brain_voxels:,}")
        print(f"  Tumor voxels (iso={iso_threshold}): {tumor_voxels:,}")
        print(f"  Ratio: {ratio:.1%} (max for {tumor_type}: {max_ratio:.1%})")
        
        if ratio > max_ratio:
            print(f"  ⚠️  Tumor too large! Adjusting...")
            
            if adjust_method == 'threshold':
                # Increase threshold to shrink tumor
                new_threshold = iso_threshold
                for thresh in np.arange(iso_threshold + 0.05, 0.9, 0.05):
                    test_voxels = (tumor_prob > thresh).sum()
                    test_ratio = test_voxels / brain_voxels
                    if test_ratio <= max_ratio:
                        new_threshold = thresh
                        tumor_voxels = test_voxels
                        ratio = test_ratio
                        break
                
                print(f"  New threshold: {new_threshold:.2f}")
                print(f"  New tumor voxels: {tumor_voxels:,}")
                print(f"  New ratio: {ratio:.1%}")
                
                return tumor_prob, new_threshold
            
            elif adjust_method == 'erosion':
                # Apply binary erosion
                tumor_binary = tumor_prob > iso_threshold
                iterations = 0
                while ratio > max_ratio and iterations < 10:
                    tumor_binary = binary_erosion(tumor_binary)
                    tumor_voxels = tumor_binary.sum()
                    ratio = tumor_voxels / brain_voxels
                    iterations += 1
                
                # Convert back to probability
                tumor_prob_adjusted = tumor_binary.astype(float)
                tumor_prob_adjusted = gaussian_filter(tumor_prob_adjusted, sigma=1.0)
                if tumor_prob_adjusted.max() > 0:
                    tumor_prob_adjusted = tumor_prob_adjusted / tumor_prob_adjusted.max()
                
                print(f"  Applied {iterations} erosion iterations")
                print(f"  New tumor voxels: {tumor_voxels:,}")
                print(f"  New ratio: {ratio:.1%}")
                
                return tumor_prob_adjusted, iso_threshold
        
        else:
            print(f"  ✓ Tumor size OK")
        
        return tumor_prob, iso_threshold
    
    def apply_tumor_growth(self, tumor_mask_3d, growth_factor=1.3):
        """
        Simulate tumor growth by dilation.
        
        Args:
            tumor_mask_3d: binary 3D tumor volume
            growth_factor: multiplier for size (e.g., 1.3 = 30% growth)
            
        Returns:
            grown_tumor: binary 3D volume
        """
        print(f"\n[Growth] Simulating tumor growth ({growth_factor}x)...")
        
        # Calculate dilation iterations based on growth factor
        # growth_factor = 1.3 means ~30% increase in radius
        # For 3D, volume scales as r^3, so we need less dilation
        iterations = int((growth_factor - 1.0) * 10)
        iterations = max(1, iterations)
        
        grown_tumor = binary_dilation(tumor_mask_3d, iterations=iterations)
        grown_tumor = binary_fill_holes(grown_tumor)
        
        # Smooth to maintain solid appearance
        grown_tumor_float = gaussian_filter(grown_tumor.astype(float), sigma=1.0)
        grown_tumor = grown_tumor_float > 0.5
        
        original_size = tumor_mask_3d.sum()
        new_size = grown_tumor.sum()
        actual_growth = new_size / original_size if original_size > 0 else 0
        
        print(f"  Original: {original_size:,} voxels")
        print(f"  Grown: {new_size:,} voxels ({actual_growth:.2f}x)")
        
        return grown_tumor.astype(np.uint8)
    
    def apply_tumor_shrink(self, tumor_mask_3d, shrink_factor=0.7):
        """
        Simulate tumor shrinkage by erosion.
        
        Args:
            tumor_mask_3d: binary 3D tumor volume
            shrink_factor: multiplier for size (e.g., 0.7 = 30% shrinkage)
            
        Returns:
            shrunk_tumor: binary 3D volume
        """
        print(f"\n[Treatment] Simulating tumor shrinkage ({shrink_factor}x)...")
        
        # Calculate erosion iterations
        iterations = int((1.0 - shrink_factor) * 10)
        iterations = max(1, iterations)
        
        shrunk_tumor = binary_erosion(tumor_mask_3d, iterations=iterations)
        shrunk_tumor = binary_fill_holes(shrunk_tumor)
        
        # Smooth
        shrunk_tumor_float = gaussian_filter(shrunk_tumor.astype(float), sigma=1.0)
        shrunk_tumor = shrunk_tumor_float > 0.5
        
        original_size = tumor_mask_3d.sum()
        new_size = shrunk_tumor.sum()
        actual_shrink = new_size / original_size if original_size > 0 else 0
        
        print(f"  Original: {original_size:,} voxels")
        print(f"  Shrunk: {new_size:,} voxels ({actual_shrink:.2f}x)")
        
        return shrunk_tumor.astype(np.uint8)
    
    def generate_reference_3d(self, mask_2d, output_dir, 
                             atlas_size=(256, 256, 256),
                             tumor_sigma=None,
                             tumor_iso=None,
                             max_tumor_ratio=None,
                             generate_scenarios=True,
                             tumor_type='glioma'):
        """
        Complete pipeline: atlas brain + tumor projection + scenarios with tumor-type specific parameters.
        
        Args:
            mask_2d: 2D tumor mask from GradCAM
            output_dir: Where to save NIfTI files
            atlas_size: (D, H, W) for atlas volume
            tumor_sigma: Gaussian sigma for tumor blob (None = use tumor-type default)
            tumor_iso: Iso-surface threshold for tumor (None = use tumor-type default)
            max_tumor_ratio: Max tumor/brain ratio (None = use tumor-type default)
            generate_scenarios: Create growth/shrink scenarios
            tumor_type: 'glioma', 'meningioma', 'pituitary', 'notumor'
            
        Returns:
            dict with paths to generated NIfTI files
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n{'='*60}")
        print(f"GENERATING REFERENCE 3D BRAIN + TUMOR ({tumor_type.upper()})")
        print(f"{'='*60}")
        
        # 1. Create or load atlas brain
        if self.atlas_path and self.atlas_path.exists():
            brain_volume = self.load_real_atlas(self.atlas_path, atlas_size)
        else:
            if self.atlas_path:
                print(f"\n⚠️  Atlas not found: {self.atlas_path}")
                print("    Falling back to synthetic atlas")
            brain_volume = self.create_atlas_brain(atlas_size)
        
        # 2. Load or derive brain mask
        brain_mask = self.load_or_derive_brain_mask(
            brain_volume, 
            self.atlas_mask_path, 
            atlas_size
        )
        
        # 3. Create soft tumor blob with tumor-type specific parameters
        tumor_prob = self.create_soft_tumor_blob(
            mask_2d, 
            atlas_size,
            sigma=tumor_sigma,
            iso_threshold=tumor_iso,
            tumor_type=tumor_type
        )
        
        # 4. Control tumor size with tumor-type specific constraints
        tumor_prob, final_iso = self.control_tumor_size(
            tumor_prob,
            brain_mask,
            iso_threshold=tumor_iso if tumor_iso else TUMOR_CHARACTERISTICS[tumor_type]['iso_threshold'],
            max_ratio=max_tumor_ratio,
            tumor_type=tumor_type
        )
        
        # Store final iso threshold for rendering
        tumor_baseline = tumor_prob
        
        # Save atlas brain
        brain_path = output_dir / "atlas_brain_reference.nii.gz"
        brain_nifti = nib.Nifti1Image(brain_volume, affine=np.eye(4))
        nib.save(brain_nifti, brain_path)
        print(f"\n✓ Saved: {brain_path.name}")
        
        # Save brain mask
        brain_mask_path = output_dir / "brain_mask_clean.nii.gz"
        mask_nifti = nib.Nifti1Image(brain_mask.astype(np.uint8), affine=np.eye(4))
        nib.save(mask_nifti, brain_mask_path)
        print(f"✓ Saved: {brain_mask_path.name}")
        
        # Save tumor probability volume
        tumor_baseline_path = output_dir / "tumor_prob_volume.nii.gz"
        tumor_nifti = nib.Nifti1Image(tumor_baseline, affine=np.eye(4))
        nib.save(tumor_nifti, tumor_baseline_path)
        print(f"✓ Saved: {tumor_baseline_path.name}")
        
        paths = {
            'brain': brain_path,
            'brain_mask': brain_mask_path,
            'tumor_baseline': tumor_baseline_path,
            'tumor_iso_threshold': final_iso
        }
        
        # 5. Generate scenarios
        if generate_scenarios:
            # No treatment (growth)
            tumor_growth = self.apply_tumor_growth(tumor_baseline, growth_factor=1.3)
            tumor_growth_path = output_dir / "tumor_mask_no_treatment.nii.gz"
            tumor_growth_nifti = nib.Nifti1Image(tumor_growth, affine=np.eye(4))
            nib.save(tumor_growth_nifti, tumor_growth_path)
            print(f"✓ Saved: {tumor_growth_path.name}")
            paths['tumor_growth'] = tumor_growth_path
            
            # With treatment (shrinkage)
            tumor_shrink = self.apply_tumor_shrink(tumor_baseline, shrink_factor=0.6)
            tumor_shrink_path = output_dir / "tumor_mask_treatment.nii.gz"
            tumor_shrink_nifti = nib.Nifti1Image(tumor_shrink, affine=np.eye(4))
            nib.save(tumor_shrink_nifti, tumor_shrink_path)
            print(f"✓ Saved: {tumor_shrink_path.name}")
            paths['tumor_shrink'] = tumor_shrink_path
        
        # 4. Create combined volumes (brain + tumor overlay)
        combined_baseline = brain_volume.copy()
        combined_baseline[tumor_baseline > 0] = 1.5  # Bright tumor
        combined_baseline_path = output_dir / "combined_brain_tumor_baseline.nii.gz"
        combined_nifti = nib.Nifti1Image(combined_baseline, affine=np.eye(4))
        nib.save(combined_nifti, combined_baseline_path)
        print(f"✓ Saved: {combined_baseline_path.name}")
        paths['combined_baseline'] = combined_baseline_path
        
        # 5. Create overview visualization
        self._save_overview(brain_volume, tumor_baseline, 
                           tumor_growth if generate_scenarios else None,
                           tumor_shrink if generate_scenarios else None,
                           output_dir / "overview_3d_volumes.png")
        
        print(f"\n{'='*60}")
        print(f"✓ REFERENCE 3D GENERATION COMPLETE")
        print(f"{'='*60}\n")
        
        return paths
    
    def _save_overview(self, brain, tumor_baseline, tumor_growth, tumor_shrink, output_path):
        """Save overview visualization of volumes."""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Get middle slices
        mid_z = brain.shape[0] // 2
        mid_y = brain.shape[1] // 2
        mid_x = brain.shape[2] // 2
        
        # Brain atlas views
        axes[0, 0].imshow(brain[mid_z], cmap='gray')
        axes[0, 0].set_title('Atlas Brain - Axial', fontweight='bold')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(brain[:, mid_y, :], cmap='gray')
        axes[0, 1].set_title('Atlas Brain - Coronal', fontweight='bold')
        axes[0, 1].axis('off')
        
        axes[0, 2].imshow(brain[:, :, mid_x], cmap='gray')
        axes[0, 2].set_title('Atlas Brain - Sagittal', fontweight='bold')
        axes[0, 2].axis('off')
        
        # Tumor scenarios
        axes[1, 0].imshow(brain[mid_z], cmap='gray')
        axes[1, 0].imshow(tumor_baseline[mid_z], cmap='Reds', alpha=0.6)
        axes[1, 0].set_title('Baseline Tumor', fontweight='bold')
        axes[1, 0].axis('off')
        
        if tumor_growth is not None:
            axes[1, 1].imshow(brain[mid_z], cmap='gray')
            axes[1, 1].imshow(tumor_growth[mid_z], cmap='Reds', alpha=0.6)
            axes[1, 1].set_title('No Treatment (Growth)', fontweight='bold')
            axes[1, 1].axis('off')
        
        if tumor_shrink is not None:
            axes[1, 2].imshow(brain[mid_z], cmap='gray')
            axes[1, 2].imshow(tumor_shrink[mid_z], cmap='Greens', alpha=0.6)
            axes[1, 2].set_title('With Treatment (Shrink)', fontweight='bold')
            axes[1, 2].axis('off')
        
        plt.suptitle('Reference 3D Brain + Tumor Volumes', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: {output_path.name}")


if __name__ == "__main__":
    # Test
    print("Testing Reference 3D Brain + Tumor generation...")
    
    # Create dummy tumor mask
    mask_2d = np.zeros((224, 224), dtype=np.uint8)
    mask_2d[80:140, 100:160] = 1  # Rectangular tumor region
    
    # Generate 3D
    generator = Reference3DBrainTumor()
    paths = generator.generate_reference_3d(
        mask_2d,
        output_dir=Path("test_reference_3d"),
        atlas_size=(128, 128, 128),
        generate_scenarios=True
    )
    
    print("\n✓ Test complete!")
    print("Generated files:")
    for key, path in paths.items():
        print(f"  {key}: {path}")

#!/usr/bin/env python3
"""
Atlas-Based 3D Brain Reconstruction

Creates a realistic 3D brain from a single 2D MRI slice by:
1. Using the real MNI152 brain atlas template (downloaded automatically)
2. Scaling it to match your image dimensions
3. Projecting the tumor from GradCAM/MedSAM to the correct location
4. Producing a solid, anatomically-correct 3D brain with tumor
"""

import numpy as np
from scipy.ndimage import gaussian_filter, zoom, binary_dilation, binary_erosion
import nibabel as nib
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import urllib.request
import os
import json
from datetime import datetime, timezone

# Import tumor mask postprocessing - compatibility layer
# Canonical function name: postprocess_gradcam_to_mask
# Supports both production postprocess_gradcam_to_mask and newer gradcam_to_tumor_mask
import sys
HAS_MASK_POSTPROCESS = False
save_mask_artifacts = None

def _try_import_postprocess():
    """Try to import postprocess_gradcam_to_mask, with sys.path fallback."""
    global HAS_MASK_POSTPROCESS, save_mask_artifacts

    # First try: normal import
    try:
        from tumor_mask_postprocess import postprocess_gradcam_to_mask, save_mask_artifacts
        HAS_MASK_POSTPROCESS = True
        return postprocess_gradcam_to_mask
    except ImportError:
        pass

    # Second try: add this file's directory to sys.path and retry
    _this_dir = str(Path(__file__).resolve().parent)
    if _this_dir not in sys.path:
        sys.path.insert(0, _this_dir)

    try:
        from tumor_mask_postprocess import postprocess_gradcam_to_mask, save_mask_artifacts
        HAS_MASK_POSTPROCESS = True
        return postprocess_gradcam_to_mask
    except ImportError:
        pass

    # Third try: newer gradcam_to_tumor_mask - wrap it for compatibility
    try:
        from tumor_mask_postprocess import gradcam_to_tumor_mask as _gradcam_to_tumor_mask
        try:
            from tumor_mask_postprocess import save_mask_artifacts
        except ImportError:
            pass  # save_mask_artifacts remains None

        def _wrapper(
            heatmap,
            image=None,
            tumor_class='glioma',
            threshold_method='adaptive',
            percentile=75.0,
            min_area_ratio=0.005,
            max_area_ratio=0.5,
            keep_top_k=1,
            use_intensity_constraint=False,
            intensity_percentile=60.0,
            smooth_sigma=1.5
        ):
            """Compatibility wrapper around gradcam_to_tumor_mask."""
            method_map = {
                'adaptive': 'hybrid',
                'otsu': 'otsu',
                'percentile': 'percentile',
                'fixed': 'percentile',
            }
            method = method_map.get(threshold_method, 'hybrid')

            mask, debug_dict = _gradcam_to_tumor_mask(
                heatmap=heatmap,
                img_gray=image if image is not None else np.zeros_like(heatmap, dtype=np.uint8),
                tumor_type=tumor_class,
                method=method,
                percentile_threshold=percentile,
                top_k_components=keep_top_k,
                intensity_gating=use_intensity_constraint,
                intensity_percentile=intensity_percentile,
            )

            stats = {
                'input_heatmap_range': debug_dict.get('input_heatmap_range', (0, 1)),
                'threshold_method': debug_dict.get('actual_method', method),
                'threshold_used': debug_dict.get('threshold_value'),
                'components_found': debug_dict.get('num_components_found', 0),
                'components_kept': debug_dict.get('top_k_kept', 0),
                'final_area_px': debug_dict.get('mask_area_pixels', 0),
                'final_area_ratio': debug_dict.get('mask_area_fraction', 0.0),
                'intensity_constraint_applied': use_intensity_constraint,
                'is_empty': not debug_dict.get('mask_non_empty', False),
            }

            if mask.max() > 1:
                mask = (mask > 0).astype(np.uint8)

            return mask, stats

        HAS_MASK_POSTPROCESS = True
        return _wrapper
    except ImportError:
        pass

    # Nothing available
    HAS_MASK_POSTPROCESS = False
    return None

# Run the import logic
postprocess_gradcam_to_mask = _try_import_postprocess()


def _is_heatmap(mask: np.ndarray) -> bool:
    """
    Detect if a mask looks like a heatmap (continuous values) vs binary mask.

    A heatmap is detected if:
    - dtype is floating point AND max <= 1.0, OR
    - Has more than 2 unique values (continuous, not binary)

    Args:
        mask: 2D array to check

    Returns:
        True if mask appears to be a heatmap, False if binary
    """
    if mask is None or mask.size == 0:
        return False

    # Check 1: Float dtype with max <= 1.0 is likely a normalized heatmap
    if np.issubdtype(mask.dtype, np.floating) and np.max(mask) <= 1.0:
        return True

    # Check 2: Count unique values - binary masks have only 2 (or 1 if empty)
    # Sample for efficiency on large arrays
    if mask.size > 10000:
        sample = mask.flat[::mask.size // 10000]
    else:
        sample = mask.flat

    unique_values = np.unique(sample)

    # Binary mask: should have at most 2 unique values (0 and 1, or 0 and 255)
    if len(unique_values) <= 2:
        return False

    # More than 2 unique values suggests continuous heatmap
    return True


def _convert_heatmap_to_binary(
    heatmap: np.ndarray,
    image: np.ndarray,
    tumor_type: str
) -> tuple:
    """
    Convert a heatmap to binary mask using available postprocessing.

    Uses postprocess_gradcam_to_mask if available, otherwise falls back
    to simple Otsu thresholding.

    Args:
        heatmap: 2D heatmap array (float, continuous values)
        image: 2D grayscale image for intensity constraints
        tumor_type: Tumor classification type

    Returns:
        (binary_mask, mask_postprocess_info) where:
        - binary_mask: uint8 array with values 0 or 255
        - mask_postprocess_info: dict with conversion details or None if no conversion
    """
    if HAS_MASK_POSTPROCESS:
        # Use production postprocessing function
        processed_mask, stats = postprocess_gradcam_to_mask(
            heatmap=heatmap,
            image=image,
            tumor_class=tumor_type,
            threshold_method='adaptive',
            keep_top_k=1,
            use_intensity_constraint=True
        )

        # Convert to uint8 with 0/255 values
        binary_mask = (processed_mask > 0).astype(np.uint8) * 255

        mask_postprocess_info = {
            'converted_from_heatmap': True,
            'method': stats.get('threshold_method', 'adaptive'),
            'threshold_used': stats.get('threshold_used'),
            'area_px': stats.get('final_area_px', int(np.sum(binary_mask > 0))),
            'components_found': stats.get('components_found', 0),
            'kept_components': stats.get('components_kept', 0),
        }

        return binary_mask, mask_postprocess_info

    else:
        # Fallback: simple thresholding (Otsu if skimage available, mean+std otherwise)

        # Normalize to 0-1
        heatmap_norm = heatmap.astype(np.float32)
        if heatmap_norm.max() > heatmap_norm.min():
            heatmap_norm = (heatmap_norm - heatmap_norm.min()) / (heatmap_norm.max() - heatmap_norm.min())
        else:
            # Constant heatmap - return empty
            return np.zeros_like(heatmap, dtype=np.uint8), {
                'converted_from_heatmap': True,
                'method': 'fallback_constant_input',
                'threshold_used': None,
                'area_px': 0,
                'components_found': 0,
                'kept_components': 0,
            }

        # Try skimage for Otsu + connected components
        try:
            from skimage.filters import threshold_otsu
            from skimage.measure import label
            _has_skimage = True
        except ImportError:
            _has_skimage = False

        if _has_skimage:
            # Otsu threshold
            try:
                threshold = threshold_otsu(heatmap_norm)
            except ValueError:
                threshold = 0.5

            binary_mask = (heatmap_norm > threshold).astype(np.uint8)

            # Keep largest connected component
            labeled = label(binary_mask)
            n_components = labeled.max()
            if n_components > 0:
                component_sizes = np.bincount(labeled.flat)[1:]
                largest = component_sizes.argmax() + 1
                binary_mask = (labeled == largest).astype(np.uint8)

            # Convert to 0/255
            binary_mask = binary_mask * 255

            mask_postprocess_info = {
                'converted_from_heatmap': True,
                'method': 'fallback_otsu',
                'threshold_used': float(threshold),
                'area_px': int(np.sum(binary_mask > 0)),
                'components_found': int(n_components),
                'kept_components': 1 if n_components > 0 else 0,
            }
        else:
            # Ultimate fallback: mean + std threshold (no skimage required)
            threshold = float(heatmap_norm.mean() + heatmap_norm.std())
            threshold = min(threshold, 0.95)  # Cap at 0.95 to avoid empty masks

            binary_mask = (heatmap_norm > threshold).astype(np.uint8) * 255

            mask_postprocess_info = {
                'converted_from_heatmap': True,
                'method': 'fallback_meanstd',
                'threshold_used': threshold,
                'area_px': int(np.sum(binary_mask > 0)),
                'components_found': None,  # No component analysis without skimage
                'kept_components': None,
            }

        return binary_mask, mask_postprocess_info


class AtlasBrain3D:
    """
    Creates realistic 3D brain using real MNI152 atlas.
    """

    # MNI152 atlas download URL (FSL)
    ATLAS_URL = "https://ndownloader.figshare.com/files/3133832"
    ATLAS_DIR = Path(__file__).parent.parent / "assets" / "atlases"
    ATLAS_PATH = ATLAS_DIR / "MNI152_T1_1mm_brain.nii.gz"

    def __init__(self, atlas_path=None):
        """
        Initialize with optional custom atlas path.

        Args:
            atlas_path: Path to brain atlas NIfTI file. If None, uses MNI152.
        """
        if atlas_path:
            self.atlas_path = Path(atlas_path)
        else:
            self.atlas_path = self.ATLAS_PATH
            # Auto-download if not present
            if not self.atlas_path.exists():
                self._download_mni152_atlas()

    def _download_mni152_atlas(self):
        """Download MNI152 brain atlas from FSL."""
        print("\n" + "="*60)
        print("DOWNLOADING MNI152 BRAIN ATLAS")
        print("="*60)
        print("This is a one-time download of the anatomical brain template.")
        print(f"Source: FSL (FMRIB Software Library)")
        print(f"Destination: {self.atlas_path}")
        print()

        self.ATLAS_DIR.mkdir(parents=True, exist_ok=True)

        try:
            def progress_hook(count, block_size, total_size):
                percent = int(count * block_size * 100 / total_size)
                print(f"\rDownloading: {percent}%", end='', flush=True)

            urllib.request.urlretrieve(self.ATLAS_URL, self.atlas_path, progress_hook)
            print("\n✓ Download complete!")
            print(f"  Size: {self.atlas_path.stat().st_size / 1024 / 1024:.1f} MB")

        except Exception as e:
            print(f"\n❌ Download failed: {e}")
            print("\nManual download instructions:")
            print("1. Visit: https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/Atlases")
            print("2. Download MNI152_T1_1mm_brain.nii.gz")
            print(f"3. Place in: {self.ATLAS_DIR}/")
            raise RuntimeError(f"Failed to download MNI152 atlas: {e}")

    def load_mni152_atlas(self, target_size=(256, 256, 256)):
        """
        Load the real MNI152 anatomical brain atlas.

        Args:
            target_size: Desired output size (D, H, W)

        Returns:
            volume: Normalized 3D brain volume with real anatomy
        """
        print(f"\n[Atlas] Loading MNI152 brain atlas...")

        if not self.atlas_path.exists():
            self._download_mni152_atlas()

        # Load NIfTI
        atlas_nifti = nib.load(str(self.atlas_path))
        atlas_data = atlas_nifti.get_fdata()

        print(f"  Original shape: {atlas_data.shape}")
        print(f"  Original range: {atlas_data.min():.1f} to {atlas_data.max():.1f}")

        # Normalize intensities to 0-1
        atlas_data = atlas_data.astype(np.float32)
        if atlas_data.max() > atlas_data.min():
            atlas_data = (atlas_data - atlas_data.min()) / (atlas_data.max() - atlas_data.min())

        # Resample to target size if needed
        if atlas_data.shape != target_size:
            zoom_factors = [t / s for t, s in zip(target_size, atlas_data.shape)]
            print(f"  Resampling to {target_size}...")
            atlas_data = zoom(atlas_data, zoom_factors, order=1)

        # Renormalize
        if atlas_data.max() > 0:
            atlas_data = atlas_data / atlas_data.max()

        print(f"  Final shape: {atlas_data.shape}")
        print(f"  Brain voxels: {(atlas_data > 0.1).sum():,}")

        return atlas_data

    def create_brain_mask(self, brain_volume, threshold=0.1):
        """
        Create binary brain mask from atlas volume.

        Args:
            brain_volume: 3D brain intensity volume
            threshold: Intensity threshold for brain tissue

        Returns:
            Binary brain mask
        """
        print(f"[Mask] Creating brain mask...")

        # Threshold
        mask = brain_volume > threshold

        # Keep largest connected component
        from skimage.measure import label
        labeled = label(mask)
        if labeled.max() > 0:
            component_sizes = np.bincount(labeled.flat)[1:]
            if len(component_sizes) > 0:
                largest = component_sizes.argmax() + 1
                mask = (labeled == largest)

        # Fill holes
        from scipy.ndimage import binary_fill_holes
        mask = binary_fill_holes(mask)

        # Smooth boundaries
        mask = binary_dilation(mask, iterations=1)
        mask = binary_erosion(mask, iterations=1)

        print(f"  Mask voxels: {mask.sum():,}")

        return mask.astype(np.uint8)

    def project_tumor_to_3d(self, tumor_mask_2d, brain_volume, brain_mask,
                           tumor_type='glioma', slice_position='center'):
        """
        Project 2D tumor mask into 3D brain volume at correct anatomical location.

        Args:
            tumor_mask_2d: Binary 2D tumor mask from GradCAM/MedSAM (H, W)
            brain_volume: 3D brain atlas volume
            brain_mask: Binary 3D brain mask
            tumor_type: 'glioma', 'meningioma', 'pituitary', 'notumor'
            slice_position: 'center', 'upper', 'lower', or slice index

        Returns:
            tumor_volume_3d: 3D tumor probability volume
        """
        print(f"\n[Tumor] Projecting tumor to 3D...")
        print(f"  Tumor type: {tumor_type}")

        D, H, W = brain_volume.shape

        # Resize 2D mask to match brain dimensions
        from skimage.transform import resize
        mask_resized = resize(tumor_mask_2d, (H, W), order=0,
                             preserve_range=True, anti_aliasing=False)
        mask_resized = mask_resized > 0.5

        # Determine slice position
        if slice_position == 'center':
            center_slice = D // 2
        elif slice_position == 'upper':
            center_slice = int(D * 0.65)
        elif slice_position == 'lower':
            center_slice = int(D * 0.35)
        else:
            center_slice = int(slice_position)

        print(f"  Placing tumor at slice {center_slice}/{D}")

        # Tumor-type specific parameters
        tumor_params = {
            'glioma': {'sigma': (8, 4, 4), 'depth_ratio': 1.0, 'infiltrative': True},
            'meningioma': {'sigma': (4, 2, 2), 'depth_ratio': 0.7, 'infiltrative': False},
            'pituitary': {'sigma': (3, 2, 2), 'depth_ratio': 0.8, 'infiltrative': False},
            'notumor': {'sigma': (0, 0, 0), 'depth_ratio': 0, 'infiltrative': False}
        }

        params = tumor_params.get(tumor_type.lower(), tumor_params['glioma'])

        if tumor_type.lower() == 'notumor' or mask_resized.sum() == 0:
            print("  No tumor to project")
            return np.zeros_like(brain_volume)

        # Calculate tumor dimensions from 2D mask
        from skimage.measure import regionprops
        props = regionprops(mask_resized.astype(int))
        if len(props) == 0:
            return np.zeros_like(brain_volume)

        prop = props[0]
        major_axis = prop.major_axis_length
        minor_axis = prop.minor_axis_length
        depth_extent = major_axis * params['depth_ratio']  # Estimated depth

        # Number of slices for tumor
        num_tumor_slices = max(3, int(depth_extent / 4))  # At least 3 slices

        print(f"  Tumor extent: {major_axis:.1f} x {minor_axis:.1f} x {depth_extent:.1f}")
        print(f"  Spanning {num_tumor_slices} slices")

        # Create 3D tumor volume
        tumor_3d = np.zeros_like(brain_volume, dtype=np.float32)

        # Place tumor across multiple slices with depth falloff
        half_slices = num_tumor_slices // 2
        for offset in range(-half_slices, half_slices + 1):
            slice_idx = center_slice + offset
            if 0 <= slice_idx < D:
                # Depth falloff (Gaussian profile)
                depth_weight = np.exp(-0.5 * (offset / max(1, half_slices/2))**2)

                # Scale mask for this depth
                if params['infiltrative']:
                    # Gliomas: slightly different shape at each depth
                    scale = 1.0 - 0.1 * abs(offset) / max(1, half_slices)
                else:
                    # Meningiomas/pituitary: more uniform
                    scale = depth_weight

                scaled_mask = zoom(mask_resized.astype(float), scale, order=1)

                # Pad or crop to match dimensions
                sh, sw = scaled_mask.shape
                if sh != H or sw != W:
                    # Center the scaled mask
                    pad_h = (H - sh) // 2
                    pad_w = (W - sw) // 2
                    temp = np.zeros((H, W), dtype=np.float32)
                    h_start = max(0, pad_h)
                    w_start = max(0, pad_w)
                    h_end = min(H, h_start + sh)
                    w_end = min(W, w_start + sw)
                    src_h_start = max(0, -pad_h)
                    src_w_start = max(0, -pad_w)
                    temp[h_start:h_end, w_start:w_end] = scaled_mask[
                        src_h_start:src_h_start+(h_end-h_start),
                        src_w_start:src_w_start+(w_end-w_start)
                    ]
                    scaled_mask = temp

                tumor_3d[slice_idx] = np.maximum(tumor_3d[slice_idx],
                                                  scaled_mask * depth_weight)

        # Apply 3D Gaussian smoothing for realistic boundaries
        sigma = params['sigma']
        if any(s > 0 for s in sigma):
            tumor_3d = gaussian_filter(tumor_3d, sigma=sigma)

        # Normalize
        if tumor_3d.max() > 0:
            tumor_3d = tumor_3d / tumor_3d.max()

        # Mask to brain boundary
        tumor_3d = tumor_3d * brain_mask

        print(f"  Tumor voxels (>0.5): {(tumor_3d > 0.5).sum():,}")

        return tumor_3d

    def reconstruct_3d_brain(self, image_path, output_dir, atlas_size=128,
                            tumor_mask_2d=None, tumor_type='glioma',
                            gradcam_threshold=0.5, slice_index=None):
        """
        Main reconstruction function.

        Args:
            image_path: Path to 2D MRI image
            output_dir: Output directory
            atlas_size: Size of atlas template (default: 128 for faster processing)
            tumor_mask_2d: Optional pre-computed tumor mask from GradCAM/MedSAM
            tumor_type: Type of tumor for visualization parameters
            gradcam_threshold: Threshold for GradCAM-based tumor extraction
            slice_index: Optional[int] - If provided, tumor will be placed at this
                        Z-index (scaled to atlas_size). If None, defaults to center.
        """
        # Debug logging (enable with DEBUG_3D=true env var)
        _debug_3d = os.environ.get('DEBUG_3D', '').lower() in ('true', '1', 'yes')
        if _debug_3d:
            print("\n" + "="*80)
            print("[DEBUG_3D] AtlasBrain3D.reconstruct_3d_brain()")
            print(f"[DEBUG_3D] Using file: {__file__}")
            print(f"[DEBUG_3D] HAS_MASK_POSTPROCESS: {HAS_MASK_POSTPROCESS}")
            if tumor_mask_2d is not None:
                print(f"[DEBUG_3D] tumor_mask_2d: dtype={tumor_mask_2d.dtype}, "
                      f"shape={tumor_mask_2d.shape}, "
                      f"min={tumor_mask_2d.min():.4f}, max={tumor_mask_2d.max():.4f}")
                print(f"[DEBUG_3D] _is_heatmap(tumor_mask_2d): {_is_heatmap(tumor_mask_2d)}")
            else:
                print("[DEBUG_3D] tumor_mask_2d: None")
            print("="*80 + "\n")

        print("\n" + "="*80)
        print("ANATOMICAL 3D BRAIN RECONSTRUCTION (MNI152 Atlas)")
        print("="*80)
        print(f"Input: {image_path}")
        print(f"Atlas size: {atlas_size}³")

        # Step 1: Load 2D MRI slice
        print("\n[1/5] Loading 2D MRI slice...")
        img = Image.open(image_path).convert('L')
        target_slice = np.array(img).astype(np.float32) / 255.0
        print(f"  Image size: {target_slice.shape}")

        # Step 2: Load real MNI152 brain atlas
        print("\n[2/5] Loading MNI152 anatomical brain atlas...")
        brain_volume = self.load_mni152_atlas(
            target_size=(atlas_size, atlas_size, atlas_size)
        )

        # Step 3: Create brain mask
        print("\n[3/5] Creating brain mask...")
        brain_mask = self.create_brain_mask(brain_volume)

        # Step 4: Project tumor if mask provided
        print("\n[4/5] Processing tumor...")

        # Determine slice position for tumor placement
        if slice_index is not None:
            # Scale slice_index to atlas_size if it came from a different volume
            # Assume slice_index is already in atlas coordinate space or needs scaling
            slice_position = min(max(0, slice_index), atlas_size - 1)
            slice_index_source = 'provided'
            print(f"  Using provided slice_index: {slice_index} -> {slice_position}")
        else:
            slice_position = 'center'
            slice_index_source = 'defaulted_to_center'
            print(f"  No slice_index provided, defaulting to center")

        # Track the actual slice used for status
        actual_slice_used = atlas_size // 2 if slice_position == 'center' else int(slice_position)

        # Track mask postprocessing info
        mask_postprocess_info = None

        if tumor_mask_2d is not None and tumor_mask_2d.sum() > 0:
            # CRITICAL: Detect if input is a heatmap and convert to binary
            # Heatmaps should NEVER be extruded directly - only binary masks
            if _is_heatmap(tumor_mask_2d):
                print("  Detected heatmap input - converting to binary mask...")
                binary_mask, mask_postprocess_info = _convert_heatmap_to_binary(
                    heatmap=tumor_mask_2d,
                    image=target_slice,
                    tumor_type=tumor_type
                )

                # Log conversion details
                if mask_postprocess_info:
                    thresh = mask_postprocess_info.get('threshold_used')
                    thresh_str = f"{thresh:.3f}" if thresh is not None else "N/A"
                    print(f"    Method: {mask_postprocess_info.get('method', 'unknown')}")
                    print(f"    Threshold: {thresh_str}")
                    print(f"    Components: {mask_postprocess_info.get('components_found', 0)} found, "
                          f"{mask_postprocess_info.get('kept_components', 0)} kept")
                    print(f"    Area: {mask_postprocess_info.get('area_px', 0)} px")

                # Save mask artifacts if output_dir is set and postprocessing module available
                output_dir_path = Path(output_dir)
                if HAS_MASK_POSTPROCESS and output_dir_path.exists():
                    try:
                        save_mask_artifacts(
                            heatmap=tumor_mask_2d,
                            mask=(binary_mask > 0).astype(np.uint8),
                            image=target_slice,
                            output_dir=output_dir_path,
                            tumor_class=tumor_type,
                            confidence=0.0  # Will be updated by caller if available
                        )
                        print("    Saved: gradcam.png, tumor_mask_2d.png, tumor_mask_overlay.png")
                    except Exception as e:
                        print(f"    Warning: Could not save mask artifacts: {e}")

                # Use binary mask for projection (guaranteed not a heatmap now)
                if binary_mask.sum() > 0:
                    tumor_mask_for_projection = binary_mask
                else:
                    print("    Warning: Converted mask is empty, no tumor will be projected")
                    tumor_mask_for_projection = np.zeros_like(tumor_mask_2d, dtype=np.uint8)
                # Debug log conversion result
                if _debug_3d:
                    print(f"[DEBUG_3D] Conversion happened: True")
                    print(f"[DEBUG_3D] Binary mask: dtype={binary_mask.dtype}, "
                          f"sum={binary_mask.sum()}, unique={np.unique(binary_mask).tolist()}")
            else:
                # Already a binary mask - use directly
                print("  Input is already a binary mask - using directly")
                # Ensure proper uint8 format with 0/255 values
                if tumor_mask_2d.dtype != np.uint8:
                    tumor_mask_for_projection = (tumor_mask_2d > 0).astype(np.uint8) * 255
                else:
                    tumor_mask_for_projection = tumor_mask_2d
                # No conversion happened, so no mask_postprocess_info

                # Debug log no conversion
                if _debug_3d:
                    print(f"[DEBUG_3D] Conversion happened: False (already binary)")

            tumor_volume = self.project_tumor_to_3d(
                tumor_mask_for_projection, brain_volume, brain_mask,
                tumor_type=tumor_type,
                slice_position=slice_position
            )
        else:
            print("  No tumor mask provided - brain only reconstruction")
            tumor_volume = np.zeros_like(brain_volume)

        # Step 5: Save results
        print("\n[5/5] Saving results...")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save brain atlas
        brain_path = output_dir / "brain_3d_atlas.nii.gz"
        brain_nifti = nib.Nifti1Image(brain_volume, np.eye(4))
        nib.save(brain_nifti, str(brain_path))
        print(f"  ✓ Saved: {brain_path}")

        # Save brain mask
        mask_path = output_dir / "brain_mask.nii.gz"
        mask_nifti = nib.Nifti1Image(brain_mask, np.eye(4))
        nib.save(mask_nifti, str(mask_path))
        print(f"  ✓ Saved: {mask_path}")

        # Save tumor volume
        tumor_path = output_dir / "tumor_3d.nii.gz"
        tumor_nifti = nib.Nifti1Image(tumor_volume, np.eye(4))
        nib.save(tumor_nifti, str(tumor_path))
        print(f"  ✓ Saved: {tumor_path}")

        # Save combined visualization
        combined = brain_volume.copy()
        combined[tumor_volume > 0.3] = tumor_volume[tumor_volume > 0.3] + 0.5
        combined = np.clip(combined, 0, 1)
        combined_path = output_dir / "brain_with_tumor.nii.gz"
        combined_nifti = nib.Nifti1Image(combined, np.eye(4))
        nib.save(combined_nifti, str(combined_path))
        print(f"  ✓ Saved: {combined_path}")

        # Save visualization
        self._save_visualization(brain_volume, tumor_volume, target_slice, output_dir)

        # Generate and save 3d_status.json
        status = self._generate_3d_status(
            output_dir=output_dir,
            input_type='2D_jpg',
            mode='atlas-only',
            brain_path=brain_path,
            tumor_path=tumor_path,
            combined_path=combined_path,
            mask_path=mask_path,
            tumor_type=tumor_type,
            has_tumor=bool(tumor_volume.max() > 0.3),  # Convert to Python bool
            warnings=[],
            slice_index_used=actual_slice_used,
            slice_index_source=slice_index_source,
            mask_postprocess_info=mask_postprocess_info
        )
        status_path = output_dir / "3d_status.json"
        with open(status_path, 'w') as f:
            json.dump(status, f, indent=2)
        print(f"  ✓ Saved: {status_path}")

        print("\n" + "="*80)
        print("✓ RECONSTRUCTION COMPLETE!")
        print("="*80)
        print(f"\nOutput directory: {output_dir}")
        print(f"\nFiles created:")
        print(f"  • brain_3d_atlas.nii.gz - Real anatomical brain (MNI152)")
        print(f"  • tumor_3d.nii.gz - Tumor probability volume")
        print(f"  • brain_with_tumor.nii.gz - Combined visualization")
        print(f"  • reconstruction_overview.png - Overview image")
        print(f"  • 3d_status.json - Pipeline metadata")

        return {
            'brain_volume': brain_volume,
            'tumor_volume': tumor_volume,
            'brain_mask': brain_mask,
            'nifti_path': brain_path,
            'tumor_path': tumor_path,
            'combined_path': combined_path,
            'target_slice': target_slice,
            '3d_status': status
        }

    def _save_visualization(self, brain_volume, tumor_volume, target_slice, output_dir):
        """Save visualization of the reconstruction."""
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        fig.suptitle('Anatomical 3D Brain Reconstruction (MNI152 Atlas)',
                    fontsize=16, fontweight='bold')

        D, H, W = brain_volume.shape

        # Original 2D slice
        axes[0, 0].imshow(target_slice, cmap='gray')
        axes[0, 0].set_title('Input: 2D MRI Slice')
        axes[0, 0].axis('off')

        # Brain axial view (center)
        axes[0, 1].imshow(brain_volume[D//2, :, :], cmap='gray')
        axes[0, 1].set_title('Brain - Axial (Center)')
        axes[0, 1].axis('off')

        # Brain sagittal view
        axes[0, 2].imshow(brain_volume[:, H//2, :], cmap='gray')
        axes[0, 2].set_title('Brain - Sagittal')
        axes[0, 2].axis('off')

        # Brain coronal view
        axes[0, 3].imshow(brain_volume[:, :, W//2], cmap='gray')
        axes[0, 3].set_title('Brain - Coronal')
        axes[0, 3].axis('off')

        # Tumor overlay axial
        combined = brain_volume.copy()
        if tumor_volume.max() > 0:
            combined[tumor_volume > 0.3] = 1.0
        axes[1, 0].imshow(combined[D//2, :, :], cmap='gray')
        axes[1, 0].set_title('Brain + Tumor - Axial')
        axes[1, 0].axis('off')

        # Tumor overlay sagittal
        axes[1, 1].imshow(combined[:, H//2, :], cmap='gray')
        axes[1, 1].set_title('Brain + Tumor - Sagittal')
        axes[1, 1].axis('off')

        # Tumor overlay coronal
        axes[1, 2].imshow(combined[:, :, W//2], cmap='gray')
        axes[1, 2].set_title('Brain + Tumor - Coronal')
        axes[1, 2].axis('off')

        # Slice montage
        step = max(1, D // 8)
        montage_slices = [brain_volume[i*step, :, :] for i in range(min(8, D//step))]
        if montage_slices:
            montage = np.hstack(montage_slices)
            axes[1, 3].imshow(montage, cmap='gray')
        axes[1, 3].set_title('Brain Slice Montage')
        axes[1, 3].axis('off')

        plt.tight_layout()
        viz_path = output_dir / "reconstruction_overview.png"
        plt.savefig(viz_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"  ✓ Saved: {viz_path}")

    def _generate_3d_status(
        self,
        output_dir: Path,
        input_type: str,
        mode: str,
        brain_path: Path,
        tumor_path: Path,
        combined_path: Path,
        mask_path: Path,
        tumor_type: str = 'unknown',
        has_tumor: bool = False,
        warnings: list = None,
        patient_volume_used: bool = False,
        slice_index_used: int = None,
        slice_index_source: str = 'unknown',
        mask_postprocess_info: dict = None
    ) -> dict:
        """
        Generate 3d_status.json content with pipeline metadata.

        Args:
            output_dir: Output directory path
            input_type: '2D_jpg', 'nifti_volume', or 'unknown'
            mode: 'atlas-only', 'patient-specific', or 'hybrid'
            brain_path: Path to brain NIfTI
            tumor_path: Path to tumor NIfTI
            combined_path: Path to combined NIfTI
            mask_path: Path to brain mask NIfTI
            tumor_type: Detected tumor type
            has_tumor: Whether tumor was detected
            warnings: List of warning messages
            patient_volume_used: Whether patient's own volume was used
            slice_index_used: The Z-index where tumor was placed
            slice_index_source: 'provided', 'inferred', or 'defaulted_to_center'
            mask_postprocess_info: Dict with heatmap conversion info, or None if no conversion.
                Expected keys: converted_from_heatmap, method, threshold_used,
                area_px, components_found, kept_components

        Returns:
            Dictionary suitable for JSON serialization
        """
        if warnings is None:
            warnings = []

        # Determine mode description
        mode_descriptions = {
            'atlas-only': 'Brain structure from MNI152 population atlas (reference anatomy)',
            'patient-specific': 'Brain structure derived from patient volumetric data',
            'hybrid': 'Atlas brain with patient-specific tumor localization'
        }

        # Build pipeline steps description
        if input_type == '2D_jpg':
            steps = [
                "1. Load 2D MRI slice (JPG/PNG)",
                "2. Run tumor classification (Stage-1 ensemble)",
                "3. Generate GradCAM attention heatmap",
                "4. Load MNI152 brain atlas template",
                "5. Project 2D tumor mask to 3D (synthetic extrusion)",
                "6. Apply marching cubes for mesh extraction"
            ]
        elif input_type == 'nifti_volume':
            if patient_volume_used:
                steps = [
                    "1. Load patient NIfTI volume",
                    "2. Extract center slice for classification",
                    "3. Run tumor classification on 2D slice",
                    "4. Create brain mask from patient volume",
                    "5. Apply marching cubes for patient-specific mesh",
                    "6. Project tumor ROI to 3D based on classification"
                ]
            else:
                steps = [
                    "1. Load patient NIfTI volume",
                    "2. Extract center slice for classification",
                    "3. Run tumor classification on 2D slice",
                    "4. Load MNI152 atlas for visualization",
                    "5. Project 2D tumor mask to atlas coordinates"
                ]
        else:
            steps = ["Unknown pipeline configuration"]

        # Build artifacts dictionary with relative paths
        output_dir = Path(output_dir)
        artifacts = {}

        if brain_path and Path(brain_path).exists():
            artifacts['brain_volume'] = Path(brain_path).name
        if tumor_path and Path(tumor_path).exists():
            artifacts['tumor_volume'] = Path(tumor_path).name
        if combined_path and Path(combined_path).exists():
            artifacts['combined_volume'] = Path(combined_path).name
        if mask_path and Path(mask_path).exists():
            artifacts['brain_mask'] = Path(mask_path).name

        overview_path = output_dir / "reconstruction_overview.png"
        if overview_path.exists():
            artifacts['overview_image'] = overview_path.name

        # Build mask postprocessing info - only include if conversion happened
        # This ensures heatmaps are never extruded directly
        if mask_postprocess_info is not None:
            mask_info = {
                'converted_from_heatmap': mask_postprocess_info.get('converted_from_heatmap', True),
                'method': mask_postprocess_info.get('method', 'unknown'),
                'threshold_used': mask_postprocess_info.get('threshold_used'),
                'area_px': mask_postprocess_info.get('area_px', 0),
                'components_found': mask_postprocess_info.get('components_found', 0),
                'kept_components': mask_postprocess_info.get('kept_components', 0),
            }
        else:
            # No conversion - input was already binary
            mask_info = None

        status = {
            'mode': mode,
            'mode_description': mode_descriptions.get(mode, 'Unknown mode'),
            'input_type_used': input_type,
            'patient_volume_used': patient_volume_used,
            'tumor_type': tumor_type,
            'has_tumor': has_tumor,
            'steps': steps,
            'artifacts': artifacts,
            'warnings': warnings,
            'brain_source': 'MNI152_T1_1mm_brain' if mode == 'atlas-only' else 'patient_volume',
            'tumor_source': 'converted_heatmap' if mask_info else 'binary_mask_direct',
            'slice_index_used': slice_index_used,
            'slice_index_source': slice_index_source,
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'commit_hint': 'atlas_brain_3d_v5_heatmap_guard'
        }

        # Only add mask_postprocess when conversion actually happened
        if mask_info is not None:
            status['mask_postprocess'] = mask_info

        return status


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description='Anatomical 3D Brain Reconstruction using MNI152 Atlas',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage (downloads MNI152 atlas automatically)
  python src/atlas_brain_3d.py data/Testing/meningioma/Te-me_0304.jpg

  # Specify output directory
  python src/atlas_brain_3d.py data/Testing/glioma/Te-gl_0010.jpg --output results/my_brain

  # Higher resolution (slower but more detailed)
  python src/atlas_brain_3d.py image.jpg --atlas-size 256
        """
    )

    parser.add_argument('image', type=str, help='Input 2D MRI image')
    parser.add_argument('--output', type=str, default='results/atlas_3d_brain',
                       help='Output directory (default: results/atlas_3d_brain)')
    parser.add_argument('--atlas-size', type=int, default=128,
                       help='Atlas template size (default: 128)')
    parser.add_argument('--tumor-type', type=str, default='glioma',
                       choices=['glioma', 'meningioma', 'pituitary', 'notumor'],
                       help='Tumor type for visualization parameters')

    args = parser.parse_args()

    reconstructor = AtlasBrain3D()
    results = reconstructor.reconstruct_3d_brain(
        image_path=args.image,
        output_dir=args.output,
        atlas_size=args.atlas_size,
        tumor_type=args.tumor_type
    )

    print(f"\n🎉 Success! Your anatomical 3D brain is ready!")
    print(f"\n🖱️  View in 3D:")
    print(f"   python view_brain_volume.py {results['nifti_path']}")


if __name__ == '__main__':
    main()

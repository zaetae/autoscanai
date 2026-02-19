#!/usr/bin/env python3
"""
Tumor Overlay Audit Script (DEBUG-SAFE VERSION)

Audits the full tumor 2D->3D pipeline to identify where mismatches
between GradCAM localization and 3D tumor placement occur.

Captures all intermediate artifacts:
- input.png
- gradcam.png
- tumor_mask_2d.png (at various thresholds)
- tumor_mask_overlay.png
- tumor_3d_mid_slices.png (axial montage)
- tumor_stats.json (area_px, centroid_px, bbox_px)
- reconstruction_overview.png
- response.json
- STAGES.md (diagnosis)

Run with --debug to enable:
  - Full traceback on errors
  - Partial output saving when stages fail
  - Stage-by-stage logging

Author: AutoScanAI Team
"""

import sys
import os
import json
import argparse
import random
import traceback
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Tuple

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Global debug flag
DEBUG_MODE = False
STAGE_LOG = []


def log_stage(stage_name: str, status: str, details: str = "", error: Exception = None):
    """Log pipeline stage status for debugging."""
    entry = {
        'stage': stage_name,
        'status': status,  # 'started', 'completed', 'failed'
        'details': details,
        'timestamp': datetime.now().isoformat(),
        'error': str(error) if error else None,
        'traceback': traceback.format_exc() if error else None
    }
    STAGE_LOG.append(entry)

    if DEBUG_MODE:
        status_icon = {'started': '🔄', 'completed': '✅', 'failed': '❌'}.get(status, '❓')
        print(f"  {status_icon} [{stage_name}] {status}: {details}")
        if error:
            print(f"      ERROR: {error}")
            if DEBUG_MODE:
                traceback.print_exc()


def save_stage_log(output_dir: Path):
    """Save the stage log to a JSON file."""
    log_path = output_dir / "pipeline_stage_log.json"
    with open(log_path, 'w') as f:
        json.dump(STAGE_LOG, f, indent=2)
    print(f"  Stage log saved to: {log_path}")


def find_test_images(n: int = 3, seed: int = None) -> list:
    """Find n random test images from the Testing folders."""
    test_dirs = [
        PROJECT_ROOT / "data" / "Testing",
        PROJECT_ROOT / "data" / "kaggle_external" / "Testing",
        PROJECT_ROOT / "data" / "kaggle_external" / "nickparvar" / "Testing",
        PROJECT_ROOT / "data" / "kaggle_sartaj" / "Testing",
    ]

    # Collect all images (only tumor cases for meaningful audit)
    images = []
    tumor_classes = ['glioma', 'meningioma', 'pituitary']

    for test_dir in test_dirs:
        if not test_dir.exists():
            continue
        for tumor_class in tumor_classes:
            class_dir = test_dir / tumor_class
            if class_dir.exists():
                for img_path in class_dir.glob("*.jpg"):
                    images.append((img_path, tumor_class))

    if not images:
        raise RuntimeError("No test images found!")

    if seed is not None:
        random.seed(seed)

    selected = random.sample(images, min(n, len(images)))
    return selected


def load_models():
    """
    Load models for GradCAM and classification.

    Returns tuple of (model, gradcam_function, temperature)
    Falls back gracefully if components are missing.
    """
    log_stage('model_loading', 'started', 'Loading Maxwell model for GradCAM')

    try:
        # Try to load the Maxwell model directly (the actual available model)
        from explainability_maxwell import load_maxwell_model, build_resnet18_gray4
        model, T_cal = load_maxwell_model()
        log_stage('model_loading', 'completed', f'Loaded Maxwell model (T={T_cal:.4f})')
        return model, T_cal
    except Exception as e:
        log_stage('model_loading', 'failed', 'Could not load Maxwell model', e)

        # Fallback: try to load any available checkpoint
        try:
            import torch
            import torch.nn as nn
            from torchvision.models import resnet18

            models_dir = PROJECT_ROOT / "models"
            checkpoints = list(models_dir.glob("*.pth"))

            if not checkpoints:
                raise RuntimeError("No model checkpoints found in models/")

            # Prefer calibrated model
            ckpt_path = None
            for cp in checkpoints:
                if 'calibrated' in cp.name.lower():
                    ckpt_path = cp
                    break
            if ckpt_path is None:
                ckpt_path = checkpoints[0]

            log_stage('model_loading', 'started', f'Fallback: loading {ckpt_path.name}')

            # Build model
            model = resnet18(weights=None)
            model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 4))

            ckpt = torch.load(ckpt_path, map_location='cpu')
            state = ckpt.get('state_dict', ckpt.get('model_state_dict', ckpt))

            # Strip 'model.' prefix if present
            if any(k.startswith('model.') for k in state.keys()):
                state = {k.replace('model.', ''): v for k, v in state.items()}

            model.load_state_dict(state, strict=False)
            model.eval()

            T_cal = float(ckpt.get('temperature', 1.0))
            log_stage('model_loading', 'completed', f'Loaded fallback model from {ckpt_path.name}')
            return model, T_cal

        except Exception as e2:
            log_stage('model_loading', 'failed', 'All model loading attempts failed', e2)
            raise RuntimeError(f"Failed to load any model: {e2}")


def run_inference(img_path: Path, model, T_cal: float):
    """
    Run inference and get prediction + GradCAM heatmap.

    This uses the actual GradCAM implementation from pytorch-grad-cam.
    """
    import torch
    import torchvision.transforms as transforms
    from pytorch_grad_cam import GradCAM

    log_stage('inference', 'started', f'Processing {img_path.name}')

    class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
    IMG_SIZE = 224

    # Preprocessing transform
    preprocess = transforms.Compose([
        transforms.Grayscale(1),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229]),
    ])

    # Load image
    img = Image.open(img_path).convert('RGB')
    img_L = img.convert('L')
    original_size = img.size  # (W, H)

    # Preprocess
    x = preprocess(img_L).unsqueeze(0)  # [1, 1, 224, 224]

    log_stage('classification', 'started', 'Running forward pass')

    # Forward pass for prediction
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits / T_cal, dim=1)[0].numpy()

    pred_idx = int(probs.argmax())
    predicted_class = class_names[pred_idx]
    confidence = float(probs[pred_idx])

    log_stage('classification', 'completed', f'Predicted: {predicted_class} ({confidence*100:.1f}%)')

    # Generate GradCAM
    log_stage('gradcam_generation', 'started', 'Computing GradCAM heatmap')

    try:
        # Enable gradients for GradCAM
        for p in model.parameters():
            p.requires_grad_(True)

        target_layers = [model.layer4[-1]]
        x_for_cam = x.detach().clone().requires_grad_(True)

        cam = GradCAM(model=model, target_layers=target_layers)

        try:
            grayscale_cam = cam(input_tensor=x_for_cam)[0]  # (H, W) at 224x224
        finally:
            cam.activations_and_grads.release()

        # Resize heatmap to original image size
        from skimage.transform import resize
        heatmap = resize(grayscale_cam, (original_size[1], original_size[0]),
                        order=1, mode='constant', anti_aliasing=True)

        log_stage('gradcam_generation', 'completed',
                  f'Heatmap shape: {heatmap.shape}, range: [{heatmap.min():.3f}, {heatmap.max():.3f}]')

    except Exception as e:
        log_stage('gradcam_generation', 'failed', 'GradCAM computation failed', e)
        # Return zero heatmap as fallback
        heatmap = np.zeros((original_size[1], original_size[0]), dtype=np.float32)

    return {
        'prediction': predicted_class,
        'confidence': confidence,
        'probabilities': {class_names[i]: float(probs[i]) for i in range(4)},
        'gradcam_heatmap': heatmap,
        'image_size': original_size
    }


def analyze_gradcam_thresholds(heatmap: np.ndarray, img: np.ndarray) -> dict:
    """Analyze GradCAM at multiple thresholds to find optimal mask."""
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]
    results = {}

    for thresh in thresholds:
        mask = heatmap > thresh
        pixel_count = mask.sum()
        total_pixels = mask.size
        coverage = pixel_count / total_pixels * 100

        # Find centroid if mask exists
        if pixel_count > 0:
            coords = np.where(mask)
            centroid_y = coords[0].mean()
            centroid_x = coords[1].mean()

            # Bounding box
            y_min, y_max = coords[0].min(), coords[0].max()
            x_min, x_max = coords[1].min(), coords[1].max()
            bbox = (x_min, y_min, x_max, y_max)
        else:
            centroid_y, centroid_x = None, None
            bbox = None

        results[thresh] = {
            'pixel_count': int(pixel_count),
            'coverage_pct': coverage,
            'centroid': (centroid_x, centroid_y) if centroid_x else None,
            'bbox': bbox
        }

    return results


def compute_2d_to_3d_comparison(heatmap: np.ndarray, tumor_analysis: dict,
                                 threshold: float = 0.4) -> dict:
    """
    Compute comparison metrics between 2D mask area and 3D tumor volume.

    This helps identify whether the extrusion is producing reasonable
    3D volumes relative to the 2D input.

    Args:
        heatmap: GradCAM heatmap (H, W)
        tumor_analysis: Dict with voxel_count, z_extent, centroid_3d
        threshold: Threshold for 2D mask binarization

    Returns:
        Dict with comparison metrics
    """
    mask_2d = heatmap > threshold
    area_2d = int(mask_2d.sum())
    H, W = heatmap.shape
    total_2d = H * W
    area_ratio_2d = area_2d / total_2d if total_2d > 0 else 0

    voxel_count_3d = tumor_analysis.get('voxel_count', 0)
    z_extent = tumor_analysis.get('z_extent_slices', 0)
    centroid_3d = tumor_analysis.get('centroid_3d')
    volume_shape = tumor_analysis.get('volume_shape', [128, 128, 128])

    # Expected voxel count if area were uniformly extruded
    # Scale 2D area to 3D dimensions (assuming 128x128 atlas)
    atlas_h, atlas_w = volume_shape[1], volume_shape[2] if len(volume_shape) > 2 else 128
    scale_factor = (atlas_h * atlas_w) / total_2d if total_2d > 0 else 1
    scaled_area = area_2d * scale_factor

    # Expected volume = scaled_area * z_extent (uniform extrusion)
    expected_volume_uniform = scaled_area * z_extent if z_extent > 0 else 0

    # Ratio of actual to expected (1.0 = uniform, <1 = tapered/Gaussian)
    volume_efficiency = voxel_count_3d / expected_volume_uniform if expected_volume_uniform > 0 else 0

    # 2D centroid
    if area_2d > 0:
        coords_2d = np.where(mask_2d)
        centroid_2d = (float(coords_2d[0].mean()), float(coords_2d[1].mean()))
    else:
        centroid_2d = None

    return {
        'area_2d_px': area_2d,
        'area_2d_ratio': float(area_ratio_2d),
        'voxel_count_3d': voxel_count_3d,
        'z_extent_slices': z_extent,
        'centroid_2d': centroid_2d,
        'centroid_3d': centroid_3d,
        'expected_volume_uniform': int(expected_volume_uniform),
        'volume_efficiency': float(volume_efficiency),
        'volume_shape': volume_shape,
        'threshold_used': threshold
    }


def run_3d_reconstruction(img_path: Path, output_dir: Path, heatmap: np.ndarray,
                          tumor_type: str) -> dict:
    """Run 3D reconstruction and capture intermediates."""
    log_stage('3d_reconstruction', 'started', f'Building 3D volume for {tumor_type}')

    results = {'status': 'pending', 'tumor_analysis': {}, 'comparison_2d_3d': {}}

    try:
        from atlas_brain_3d import AtlasBrain3D
        import nibabel as nib

        reconstructor = AtlasBrain3D()

        log_stage('atlas_brain_3d', 'started', 'Calling reconstruct_3d_brain()')

        # Run reconstruction
        results = reconstructor.reconstruct_3d_brain(
            image_path=str(img_path),
            output_dir=output_dir,
            atlas_size=128,
            tumor_mask_2d=heatmap,  # Pass raw heatmap (this is what app_flask does)
            tumor_type=tumor_type,
            gradcam_threshold=0.4
        )

        log_stage('atlas_brain_3d', 'completed', 'Reconstruction finished')

        # Load tumor volume for analysis
        log_stage('tumor_analysis', 'started', 'Analyzing 3D tumor volume')

        tumor_path = output_dir / "tumor_3d.nii.gz"
        if tumor_path.exists():
            tumor_nifti = nib.load(str(tumor_path))
            tumor_vol = tumor_nifti.get_fdata()

            # Analyze 3D tumor
            tumor_voxels = (tumor_vol > 0.3).sum()

            if tumor_voxels > 0:
                # Find tumor centroid in 3D
                coords = np.where(tumor_vol > 0.3)
                centroid_3d = (
                    float(coords[0].mean()),  # D
                    float(coords[1].mean()),  # H
                    float(coords[2].mean())   # W
                )

                # Z-extent
                z_min, z_max = coords[0].min(), coords[0].max()
                z_extent = z_max - z_min + 1

                # Z bounds
                z_bounds = (int(z_min), int(z_max))
            else:
                centroid_3d = None
                z_extent = 0
                z_bounds = None

            results['tumor_analysis'] = {
                'voxel_count': int(tumor_voxels),
                'centroid_3d': centroid_3d,
                'z_extent_slices': int(z_extent),
                'z_bounds': z_bounds,
                'volume_shape': list(tumor_vol.shape)
            }

            log_stage('tumor_analysis', 'completed',
                      f'Found {tumor_voxels:,} tumor voxels spanning {z_extent} slices')

            # V2: Compute 2D vs 3D comparison metrics
            log_stage('comparison_2d_3d', 'started', 'Computing 2D to 3D comparison')
            comparison = compute_2d_to_3d_comparison(heatmap, results['tumor_analysis'])
            results['comparison_2d_3d'] = comparison
            log_stage('comparison_2d_3d', 'completed',
                      f'Volume efficiency: {comparison["volume_efficiency"]:.2f}')
        else:
            log_stage('tumor_analysis', 'failed', 'tumor_3d.nii.gz not found')
            results['tumor_analysis'] = {'error': 'Tumor volume not created'}

        results['status'] = 'success'
        log_stage('3d_reconstruction', 'completed', 'All 3D reconstruction stages done')

    except Exception as e:
        log_stage('3d_reconstruction', 'failed', 'Reconstruction failed', e)
        results['status'] = 'failed'
        results['error'] = str(e)
        results['traceback'] = traceback.format_exc() if DEBUG_MODE else None

    return results


def save_tumor_stats(heatmap: np.ndarray, threshold: float, output_path: Path) -> dict:
    """
    Save tumor statistics from 2D mask to JSON.

    Returns dict with area_px, centroid_px, bbox_px.
    """
    log_stage('tumor_stats', 'started', f'Computing tumor stats at threshold {threshold}')

    mask = heatmap > threshold
    stats = {
        'threshold_used': threshold,
        'area_px': int(mask.sum()),
        'total_pixels': int(mask.size),
        'coverage_pct': float(mask.sum() / mask.size * 100),
        'centroid_px': None,
        'bbox_px': None,  # [x_min, y_min, x_max, y_max]
        'heatmap_min': float(heatmap.min()),
        'heatmap_max': float(heatmap.max()),
        'heatmap_mean': float(heatmap.mean()),
    }

    if mask.sum() > 0:
        coords = np.where(mask)
        stats['centroid_px'] = [int(coords[1].mean()), int(coords[0].mean())]  # (x, y)
        stats['bbox_px'] = [
            int(coords[1].min()),  # x_min
            int(coords[0].min()),  # y_min
            int(coords[1].max()),  # x_max
            int(coords[0].max())   # y_max
        ]

    try:
        with open(output_path, 'w') as f:
            json.dump(stats, f, indent=2)
        log_stage('tumor_stats', 'completed', f'Saved to {output_path.name}')
    except Exception as e:
        log_stage('tumor_stats', 'failed', 'Could not save stats', e)

    return stats


def save_tumor_mask_overlay(img_path: Path, heatmap: np.ndarray, output_path: Path):
    """Save tumor mask overlaid on original image."""
    log_stage('mask_overlay', 'started', 'Creating tumor mask overlay visualization')

    try:
        img = Image.open(img_path).convert('L')
        img_gray = np.array(img)

        # Resize heatmap if needed
        if heatmap.shape != img_gray.shape:
            from skimage.transform import resize
            heatmap_resized = resize(heatmap, img_gray.shape, order=1)
        else:
            heatmap_resized = heatmap

        # Create figure
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(img_gray, cmap='gray')

        # Overlay mask contours at multiple thresholds
        thresholds = [0.3, 0.5, 0.7]
        colors = ['green', 'yellow', 'red']
        for thresh, color in zip(thresholds, colors):
            mask = heatmap_resized > thresh
            if mask.sum() > 0:
                ax.contour(mask, colors=color, linewidths=2, alpha=0.8)

        patches = [mpatches.Patch(color=c, label=f't={t}') for t, c in zip(thresholds, colors)]
        ax.legend(handles=patches, loc='upper right')
        ax.set_title('Tumor Mask Overlay (multi-threshold)')
        ax.axis('off')

        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        log_stage('mask_overlay', 'completed', f'Saved to {output_path.name}')
    except Exception as e:
        log_stage('mask_overlay', 'failed', 'Could not save overlay', e)


def save_tumor_mask_2d(heatmap: np.ndarray, threshold: float, output_path: Path):
    """Save binary tumor mask as PNG."""
    log_stage('mask_2d_save', 'started', f'Saving 2D tumor mask at threshold {threshold}')

    try:
        mask = (heatmap > threshold).astype(np.uint8) * 255
        Image.fromarray(mask).save(output_path)
        log_stage('mask_2d_save', 'completed', f'Saved to {output_path.name}')
    except Exception as e:
        log_stage('mask_2d_save', 'failed', 'Could not save mask', e)


def create_tumor_3d_montage(tumor_path: Path, output_path: Path):
    """Create axial slice montage of 3D tumor volume."""
    import nibabel as nib

    tumor_nifti = nib.load(str(tumor_path))
    tumor_vol = tumor_nifti.get_fdata()

    D, H, W = tumor_vol.shape

    # Select 8 representative slices
    step = max(1, D // 8)
    slice_indices = [i * step for i in range(min(8, D // step))]

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    for idx, (ax, slice_idx) in enumerate(zip(axes, slice_indices)):
        if slice_idx < D:
            slice_data = tumor_vol[slice_idx, :, :]
            ax.imshow(slice_data, cmap='hot', vmin=0, vmax=1)
            ax.set_title(f'Z={slice_idx} (max={slice_data.max():.2f})')
            ax.axis('off')

            # Mark if tumor present
            if slice_data.max() > 0.3:
                ax.set_title(f'Z={slice_idx} (max={slice_data.max():.2f}) TUMOR',
                           color='red', fontweight='bold')

    plt.suptitle('Tumor 3D Volume - Axial Slices', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def create_comparison_figure(img_path: Path, heatmap: np.ndarray,
                            tumor_3d_path: Path, output_path: Path,
                            threshold_analysis: dict):
    """Create side-by-side comparison of 2D vs 3D tumor location."""
    import nibabel as nib

    img = np.array(Image.open(img_path).convert('L'))

    tumor_nifti = nib.load(str(tumor_3d_path))
    tumor_vol = tumor_nifti.get_fdata()
    D, H, W = tumor_vol.shape

    # Find center slice with max tumor
    tumor_sums = [tumor_vol[z, :, :].sum() for z in range(D)]
    center_z = np.argmax(tumor_sums)
    tumor_center_slice = tumor_vol[center_z, :, :]

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Row 1: 2D analysis
    # Original image
    axes[0, 0].imshow(img, cmap='gray')
    axes[0, 0].set_title('Input MRI (2D)')
    axes[0, 0].axis('off')

    # GradCAM overlay
    axes[0, 1].imshow(img, cmap='gray')
    axes[0, 1].imshow(heatmap, cmap='jet', alpha=0.5)
    axes[0, 1].set_title('GradCAM Heatmap')
    axes[0, 1].axis('off')

    # Thresholded masks comparison
    thresholds_to_show = [0.3, 0.5, 0.7]
    colors = ['green', 'yellow', 'red']
    axes[0, 2].imshow(img, cmap='gray')
    for thresh, color in zip(thresholds_to_show, colors):
        mask = heatmap > thresh
        if mask.sum() > 0:
            axes[0, 2].contour(mask, colors=color, linewidths=1, alpha=0.8)

    patches = [mpatches.Patch(color=c, label=f't={t}') for t, c in zip(thresholds_to_show, colors)]
    axes[0, 2].legend(handles=patches, loc='upper right')
    axes[0, 2].set_title('Threshold Comparison')
    axes[0, 2].axis('off')

    # Row 2: 3D analysis
    # Center slice of 3D tumor
    axes[1, 0].imshow(tumor_center_slice, cmap='hot')
    axes[1, 0].set_title(f'3D Tumor - Center (Z={center_z})')
    axes[1, 0].axis('off')

    # 3D tumor projection (max intensity projection along Z)
    tumor_mip = tumor_vol.max(axis=0)
    axes[1, 1].imshow(tumor_mip, cmap='hot')
    axes[1, 1].set_title('3D Tumor - Max Intensity Projection')
    axes[1, 1].axis('off')

    # Overlay comparison: resize 2D heatmap to 3D dims and compare
    from skimage.transform import resize
    heatmap_resized = resize(heatmap, (H, W), order=1)

    # Show difference
    diff = np.abs(heatmap_resized - tumor_mip)
    axes[1, 2].imshow(diff, cmap='RdYlGn_r', vmin=0, vmax=1)
    axes[1, 2].set_title('|GradCAM - 3D MIP| Difference')
    axes[1, 2].axis('off')

    plt.suptitle('2D GradCAM vs 3D Tumor Placement', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def generate_stages_md(case_dir: Path, inference_results: dict,
                       threshold_analysis: dict, recon_results: dict,
                       diagnosis: dict) -> str:
    """Generate STAGES.md with full pipeline breakdown and diagnosis."""

    pred = inference_results['prediction']
    conf = inference_results['confidence']
    probs = inference_results['probabilities']

    tumor_analysis = recon_results.get('tumor_analysis', {})
    comparison_2d_3d = recon_results.get('comparison_2d_3d', {})

    content = f"""# Tumor Overlay Audit - Pipeline Stages

## Input
- **Image**: `{case_dir.name}`
- **Ground Truth**: (from folder path)
- **Predicted**: {pred.upper()} ({conf*100:.1f}% confidence)

---

## Stage 1: Classification
- **Prediction**: {pred}
- **Confidence**: {conf*100:.1f}%
- **Probabilities**:
"""

    for cls, prob in sorted(probs.items(), key=lambda x: -x[1]):
        bar = '█' * int(prob * 20)
        content += f"  - {cls}: {prob*100:.1f}% {bar}\n"

    content += """
---

## Stage 2: GradCAM Heatmap Generation
- **Method**: Layer 4 attention from classifier
- **Output Range**: 0.0 - 1.0

### Threshold Analysis
| Threshold | Pixel Count | Coverage % | Centroid (x,y) |
|-----------|-------------|------------|----------------|
"""

    for thresh, data in sorted(threshold_analysis.items()):
        centroid = data['centroid']
        centroid_str = f"({centroid[0]:.0f}, {centroid[1]:.0f})" if centroid else "N/A"
        content += f"| {thresh:.1f} | {data['pixel_count']:,} | {data['coverage_pct']:.2f}% | {centroid_str} |\n"

    content += """
---

## Stage 3: 2D → 3D Tumor Projection

### Method Used: `atlas_brain_3d.py::project_tumor_to_3d()`
This method does **NOT** use the SDF extruder. Instead it:
1. Resizes 2D mask to atlas dimensions (128x128)
2. Thresholds at 0.5 (hardcoded)
3. Places tumor at center slice (D//2 = 64)
4. Applies Gaussian depth falloff over ±N slices
5. Applies 3D Gaussian smoothing

### Critical Observations:
"""

    if tumor_analysis:
        content += f"""- **3D Tumor Voxels (>0.3)**: {tumor_analysis.get('voxel_count', 0):,}
- **3D Centroid**: {tumor_analysis.get('centroid_3d', 'N/A')}
- **Z-Extent**: {tumor_analysis.get('z_extent_slices', 0)} slices
- **Z-Bounds**: {tumor_analysis.get('z_bounds', 'N/A')}
- **Volume Shape**: {tumor_analysis.get('volume_shape', 'N/A')}
"""
    else:
        content += "- **No tumor detected in 3D volume**\n"

    # V2: Add 2D vs 3D comparison section
    content += """
---

## Stage 3.5: 2D vs 3D Comparison Metrics

This section compares the 2D input mask to the resulting 3D tumor volume.
"""

    if comparison_2d_3d:
        area_2d = comparison_2d_3d.get('area_2d_px', 0)
        area_ratio = comparison_2d_3d.get('area_2d_ratio', 0)
        voxel_count = comparison_2d_3d.get('voxel_count_3d', 0)
        z_extent = comparison_2d_3d.get('z_extent_slices', 0)
        expected_vol = comparison_2d_3d.get('expected_volume_uniform', 0)
        efficiency = comparison_2d_3d.get('volume_efficiency', 0)
        centroid_2d = comparison_2d_3d.get('centroid_2d')
        centroid_3d = comparison_2d_3d.get('centroid_3d')

        content += f"""
| Metric | 2D | 3D | Notes |
|--------|----|----|-------|
| Area/Voxels | {area_2d:,} px | {voxel_count:,} voxels | |
| Area Ratio | {area_ratio*100:.2f}% | - | Fraction of image |
| Z-Extent | 1 slice | {z_extent} slices | Depth |
| Centroid (Y,X) | {centroid_2d if centroid_2d else 'N/A'} | {centroid_3d if centroid_3d else 'N/A'} | Position |

### Volume Analysis
- **Expected volume (uniform extrusion)**: {expected_vol:,} voxels
- **Actual volume**: {voxel_count:,} voxels
- **Volume efficiency**: {efficiency:.2f} (1.0 = uniform, <1 = Gaussian/tapered)

"""
        if efficiency < 0.5:
            content += "> **Note**: Low volume efficiency indicates strong Gaussian tapering in Z.\n\n"
        elif efficiency > 0.8:
            content += "> **Note**: High volume efficiency indicates near-uniform extrusion.\n\n"
    else:
        content += "- **Comparison metrics not available**\n"

    content += f"""
---

## Stage 4: Mesh Extraction

### Method: `extract_brain_and_tumor_meshes()`
- Brain: marching_cubes at 20th percentile threshold
- Tumor: marching_cubes at threshold=0.15
- **Both meshes normalized using brain centroid/scale**

---

## Diagnosis: Mismatch Root Cause

### Identified Issues:

"""

    for issue_num, (issue, explanation) in enumerate(diagnosis['issues'].items(), 1):
        content += f"**{issue_num}. {issue}**\n{explanation}\n\n"

    content += f"""
### Primary Root Cause:
**{diagnosis['primary_cause']}**

{diagnosis['primary_explanation']}

---

## Artifacts in This Folder
- `input.png` - Original MRI image
- `gradcam.png` - GradCAM heatmap overlay
- `tumor_mask_thresholds.png` - Mask at different thresholds
- `tumor_3d_mid_slices.png` - Axial montage of 3D tumor
- `comparison_2d_vs_3d.png` - Side-by-side comparison
- `response.json` - Full inference response
- `STAGES.md` - This file

---
*Generated: {datetime.now().isoformat()}*
"""

    return content


def diagnose_mismatch(inference_results: dict, threshold_analysis: dict,
                      recon_results: dict) -> dict:
    """Analyze the pipeline to diagnose mismatch causes."""

    issues = {}

    # Issue 1: GradCAM is attention, not segmentation
    issues['GradCAM is Attention, Not Segmentation'] = """
GradCAM shows where the model "looks" to make its prediction. This is NOT the same
as the actual tumor boundary. The heatmap highlights discriminative features, which
may be a subset of the tumor or include surrounding tissue that helps classification.
"""

    # Issue 2: Threshold mismatch
    t05_coverage = threshold_analysis.get(0.5, {}).get('coverage_pct', 0)
    t04_coverage = threshold_analysis.get(0.4, {}).get('coverage_pct', 0)

    issues['Threshold Inconsistency Across Pipeline'] = f"""
Different thresholds are used at different stages:
- GradCAM visualization: typically uses colormap (no threshold)
- `project_tumor_to_3d()`: hardcoded threshold 0.5 → {t05_coverage:.2f}% coverage
- `extract_tumor_mesh()`: threshold 0.15 for mesh extraction
- Pipeline input uses threshold 0.4 → {t04_coverage:.2f}% coverage

This causes the 3D tumor to be smaller/different from what GradCAM shows.
"""

    # Issue 3: Fixed Z placement
    tumor_analysis = recon_results.get('tumor_analysis', {})
    centroid_3d = tumor_analysis.get('centroid_3d')

    if centroid_3d:
        z_center = centroid_3d[0]
        volume_shape = tumor_analysis.get('volume_shape', (128, 128, 128))
        expected_center = volume_shape[0] // 2

        issues['Fixed Z-Placement at Volume Center'] = f"""
The tumor is ALWAYS placed at the volume center (Z={expected_center}) regardless of
where the GradCAM attention actually is in the 2D slice. The 2D MRI could be from
any axial level, but the 3D projection assumes it's from the center.

Actual 3D tumor Z-centroid: {z_center:.1f}
Expected if truly centered: {expected_center}
"""
    else:
        issues['Fixed Z-Placement at Volume Center'] = """
The tumor is always placed at volume center (D//2) regardless of actual slice position.
"""

    # Issue 4: SDF extruder not used
    issues['SDF Extruder Not Used'] = """
The sophisticated SDF-based tumor extrusion (`sdf_tumor_extruder.py`) is NOT used
in the actual Flask pipeline. Instead, `atlas_brain_3d.py::project_tumor_to_3d()`
uses a naive approach:
- Simple Gaussian Z-falloff
- No shape preservation
- No depth map utilization

The SDF extruder would preserve tumor boundary shape during extrusion.
"""

    # Issue 5: Orientation/coordinate mismatch
    issues['Potential Orientation Mismatch'] = """
The 2D GradCAM is in image coordinates (origin top-left, Y down).
The 3D atlas is in NIfTI coordinates (origin varies, typically LAS/RAS).
The mesh normalization centers on brain centroid.

Without explicit coordinate transformation, the tumor XY position may be
flipped or offset relative to the brain anatomy.
"""

    # Determine primary cause
    primary_cause = "Fixed Z-Placement + GradCAM ≠ Segmentation"
    primary_explanation = """
The most significant mismatch comes from two factors:

1. **GradCAM is not a tumor segmentation** - It's a class activation map that shows
   discriminative regions. Using it directly as a tumor mask is fundamentally flawed.

2. **Z-position is hardcoded** - Regardless of which axial slice the input is from,
   the tumor is always placed at the center of the 128³ volume. This means the
   tumor's depth position is completely arbitrary.

To fix this properly, you would need:
- A dedicated tumor segmentation model (not GradCAM)
- Slice position estimation or registration to atlas
- Use of the SDF extruder for shape-preserving 3D projection
"""

    return {
        'issues': issues,
        'primary_cause': primary_cause,
        'primary_explanation': primary_explanation
    }


def audit_single_case(img_path: Path, tumor_class: str, output_dir: Path,
                      model, T_cal: float) -> dict:
    """
    Audit a single case through the full pipeline.

    Saves partial outputs even if later stages fail (debug-safe).
    """
    global STAGE_LOG
    STAGE_LOG = []  # Reset stage log for this case

    case_name = img_path.stem
    case_dir = output_dir / f"case_{case_name}"
    case_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Auditing: {case_name}")
    print(f"Ground truth: {tumor_class}")
    print(f"{'='*60}")

    inference_results = None
    heatmap = None
    threshold_analysis = {}
    recon_results = {'status': 'not_run'}
    diagnosis = None
    overall_status = 'success'

    # Step 1: Save input image (always succeeds)
    log_stage('input_save', 'started', 'Saving input image')
    try:
        img = Image.open(img_path)
        img.save(case_dir / "input.png")
        log_stage('input_save', 'completed', f'Saved to {case_dir.name}/input.png')
    except Exception as e:
        log_stage('input_save', 'failed', 'Could not save input', e)
        overall_status = 'partial'

    # Step 2: Run inference
    print("[2/7] Running inference...")
    try:
        inference_results = run_inference(img_path, model, T_cal)
        heatmap = inference_results['gradcam_heatmap']
    except Exception as e:
        log_stage('inference', 'failed', 'Inference failed completely', e)
        overall_status = 'failed'
        # Create dummy results to continue
        inference_results = {
            'prediction': 'unknown',
            'confidence': 0.0,
            'probabilities': {},
            'gradcam_heatmap': np.zeros((224, 224), dtype=np.float32),
            'image_size': (224, 224)
        }
        heatmap = inference_results['gradcam_heatmap']

    # Step 3: Save GradCAM
    print("[3/7] Saving GradCAM...")
    try:
        img_gray = np.array(img.convert('L')) if 'img' in dir() else np.zeros((224, 224))

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(img_gray, cmap='gray')
        ax.imshow(heatmap, cmap='jet', alpha=0.5)
        ax.set_title(f"GradCAM: {inference_results['prediction']} ({inference_results['confidence']*100:.1f}%)")
        ax.axis('off')
        plt.savefig(case_dir / "gradcam.png", dpi=150, bbox_inches='tight')
        plt.close()
        log_stage('gradcam_save', 'completed', 'Saved gradcam.png')
    except Exception as e:
        log_stage('gradcam_save', 'failed', 'Could not save gradcam', e)
        overall_status = 'partial'

    # Step 4: Save tumor mask artifacts (NEW)
    print("[4/7] Saving tumor mask artifacts...")
    try:
        save_tumor_mask_2d(heatmap, 0.5, case_dir / "tumor_mask_2d.png")
        save_tumor_mask_overlay(img_path, heatmap, case_dir / "tumor_mask_overlay.png")
        save_tumor_stats(heatmap, 0.5, case_dir / "tumor_stats.json")
    except Exception as e:
        log_stage('mask_artifacts', 'failed', 'Could not save mask artifacts', e)
        overall_status = 'partial'

    # Step 5: Analyze thresholds
    print("[5/7] Analyzing GradCAM thresholds...")
    try:
        threshold_analysis = analyze_gradcam_thresholds(heatmap, img_gray)

        # Save threshold comparison
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]

        axes[0, 0].imshow(img_gray, cmap='gray')
        axes[0, 0].set_title('Original')
        axes[0, 0].axis('off')

        for idx, thresh in enumerate(thresholds):
            row, col = (idx + 1) // 3, (idx + 1) % 3
            mask = heatmap > thresh
            axes[row, col].imshow(img_gray, cmap='gray')
            if mask.sum() > 0:
                axes[row, col].contour(mask, colors='red', linewidths=2)
            data = threshold_analysis.get(thresh, {'coverage_pct': 0})
            axes[row, col].set_title(f't={thresh}: {data["coverage_pct"]:.1f}%')
            axes[row, col].axis('off')

        plt.suptitle('Tumor Mask at Different Thresholds', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(case_dir / "tumor_mask_thresholds.png", dpi=150, bbox_inches='tight')
        plt.close()
        log_stage('threshold_analysis', 'completed', 'Saved tumor_mask_thresholds.png')
    except Exception as e:
        log_stage('threshold_analysis', 'failed', 'Threshold analysis failed', e)
        overall_status = 'partial'

    # Step 6: Run 3D reconstruction
    print("[6/7] Running 3D reconstruction...")
    try:
        recon_results = run_3d_reconstruction(
            img_path, case_dir, heatmap, inference_results['prediction']
        )

        # Save tumor 3D montage (only if 3D reconstruction succeeded)
        tumor_path = case_dir / "tumor_3d.nii.gz"
        if tumor_path.exists():
            try:
                create_tumor_3d_montage(tumor_path, case_dir / "tumor_3d_mid_slices.png")
                log_stage('montage', 'completed', 'Saved tumor_3d_mid_slices.png')
            except Exception as e:
                log_stage('montage', 'failed', 'Could not create montage', e)

            try:
                create_comparison_figure(img_path, heatmap, tumor_path,
                                        case_dir / "comparison_2d_vs_3d.png",
                                        threshold_analysis)
                log_stage('comparison_figure', 'completed', 'Saved comparison_2d_vs_3d.png')
            except Exception as e:
                log_stage('comparison_figure', 'failed', 'Could not create comparison', e)
    except Exception as e:
        log_stage('3d_reconstruction', 'failed', 'Full 3D reconstruction failed', e)
        overall_status = 'partial'

    # Step 7: Generate diagnosis
    print("[7/7] Generating diagnosis...")
    try:
        diagnosis = diagnose_mismatch(inference_results, threshold_analysis, recon_results)

        # Save STAGES.md
        stages_content = generate_stages_md(
            case_dir, inference_results, threshold_analysis, recon_results, diagnosis
        )
        with open(case_dir / "STAGES.md", 'w') as f:
            f.write(stages_content)
        log_stage('diagnosis', 'completed', 'Saved STAGES.md')
    except Exception as e:
        log_stage('diagnosis', 'failed', 'Diagnosis generation failed', e)
        overall_status = 'partial'
        diagnosis = {'primary_cause': 'Diagnosis failed', 'issues': {}, 'primary_explanation': str(e)}

    # Save response.json (always attempt)
    try:
        # Helper to convert numpy types to Python types for JSON serialization
        def make_json_safe(obj):
            if isinstance(obj, dict):
                return {k: make_json_safe(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [make_json_safe(v) for v in obj]
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        response_data = make_json_safe({
            'case_name': case_name,
            'ground_truth_class': tumor_class,
            'overall_status': overall_status,
            'inference': {
                'prediction': inference_results.get('prediction', 'unknown'),
                'confidence': inference_results.get('confidence', 0),
                'probabilities': inference_results.get('probabilities', {})
            },
            'threshold_analysis': {str(k): v for k, v in threshold_analysis.items()},
            'tumor_3d_analysis': recon_results.get('tumor_analysis', {}),
            'comparison_2d_3d': recon_results.get('comparison_2d_3d', {}),
            'diagnosis_summary': diagnosis.get('primary_cause', 'Unknown') if diagnosis else 'Unknown'
        })
        with open(case_dir / "response.json", 'w') as f:
            json.dump(response_data, f, indent=2)
        log_stage('response_json', 'completed', 'Saved response.json')
    except Exception as e:
        log_stage('response_json', 'failed', 'Could not save response.json', e)

    # Save stage log (always)
    save_stage_log(case_dir)

    print(f"\n  {'✓' if overall_status == 'success' else '⚠️'} Artifacts saved to: {case_dir}")
    print(f"  Overall status: {overall_status}")

    return {
        'case_name': case_name,
        'case_dir': case_dir,
        'diagnosis': diagnosis,
        'status': overall_status
    }


def main():
    global DEBUG_MODE

    parser = argparse.ArgumentParser(
        description='Audit tumor 2D→3D pipeline for localization mismatches',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run audit on 1 case with debug mode
  python scripts/audit_tumor_overlay.py --debug -n 1

  # Audit a specific image
  python scripts/audit_tumor_overlay.py --debug --paths data/Testing/glioma/Te-gl_0010.jpg

  # Run with hardcoded test image (for reproducible debugging)
  python scripts/audit_tumor_overlay.py --debug --hardcoded
"""
    )
    parser.add_argument('--paths', nargs='+', type=str, default=None,
                       help='Specific image paths to audit')
    parser.add_argument('-n', type=int, default=3,
                       help='Number of random images to audit (default: 3)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    parser.add_argument('--output', type=str, default=None,
                       help='Output directory (default: outputs/tumor_debug_audit/<timestamp>)')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode: full tracebacks, partial outputs, stage logging')
    parser.add_argument('--hardcoded', action='store_true',
                       help='Use hardcoded test image for reproducible debugging')

    args = parser.parse_args()

    # Set debug mode globally
    DEBUG_MODE = args.debug

    # Setup output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output:
        output_dir = Path(args.output)
    else:
        output_dir = PROJECT_ROOT / "outputs" / "tumor_debug_audit" / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    print("="*70)
    print("TUMOR OVERLAY AUDIT" + (" (DEBUG MODE)" if DEBUG_MODE else ""))
    print("="*70)
    print(f"Output directory: {output_dir}")
    if DEBUG_MODE:
        print("Debug mode: ENABLED - full tracebacks and stage logging active")

    # Get images to audit
    if args.hardcoded:
        # Use a known test image for reproducible debugging
        hardcoded_path = PROJECT_ROOT / "data" / "Testing" / "glioma" / "Te-gl_0010.jpg"
        if not hardcoded_path.exists():
            # Fallback to first available glioma image
            glioma_dir = PROJECT_ROOT / "data" / "Testing" / "glioma"
            if glioma_dir.exists():
                available = list(glioma_dir.glob("*.jpg"))
                if available:
                    hardcoded_path = available[0]
        images = [(hardcoded_path, 'glioma')]
        print(f"\n[HARDCODED MODE] Using known test image: {hardcoded_path.name}")
    elif args.paths:
        images = [(Path(p), Path(p).parent.name) for p in args.paths]
    else:
        print(f"\nFinding {args.n} random tumor images (seed={args.seed})...")
        images = find_test_images(args.n, args.seed)

    print(f"Selected {len(images)} images for audit:")
    for img_path, tumor_class in images:
        print(f"  - {img_path.name} ({tumor_class})")

    # Load models
    print("\nLoading models...")
    try:
        model, T_cal = load_models()
    except Exception as e:
        print(f"\n❌ FATAL: Failed to load models: {e}")
        if DEBUG_MODE:
            traceback.print_exc()
        sys.exit(1)

    # Audit each case
    results = []
    for img_path, tumor_class in images:
        try:
            result = audit_single_case(
                img_path, tumor_class, output_dir, model, T_cal
            )
            results.append(result)
        except Exception as e:
            print(f"\n❌ Case {img_path.name} failed completely: {e}")
            if DEBUG_MODE:
                traceback.print_exc()
            results.append({
                'case_name': img_path.stem,
                'case_dir': output_dir / f"case_{img_path.stem}",
                'diagnosis': {'primary_cause': f'Complete failure: {e}', 'issues': {}, 'primary_explanation': str(e)},
                'status': 'failed'
            })

    # Generate summary
    print("\n" + "="*70)
    print("AUDIT COMPLETE")
    print("="*70)

    # Count statuses
    status_counts = {}
    for r in results:
        status = r.get('status', 'unknown')
        status_counts[status] = status_counts.get(status, 0) + 1

    summary = {
        'timestamp': timestamp,
        'debug_mode': DEBUG_MODE,
        'cases_audited': len(results),
        'status_summary': status_counts,
        'output_directory': str(output_dir),
        'cases': [{'name': r['case_name'], 'status': r.get('status', 'unknown')} for r in results],
        'common_diagnosis': results[0]['diagnosis']['primary_cause'] if results and results[0].get('diagnosis') else None
    }

    with open(output_dir / "SUMMARY.json", 'w') as f:
        json.dump(summary, f, indent=2)

    # Print diagnosis summary
    print(f"\n{'='*70}")
    print("ROOT CAUSE SUMMARY")
    print("="*70)
    print(f"\nStatus breakdown: {status_counts}")

    if results and results[0].get('diagnosis'):
        diag = results[0]['diagnosis']
        print(f"\nPrimary Cause: {diag.get('primary_cause', 'Unknown')}")
        if diag.get('primary_explanation'):
            print(f"\n{diag['primary_explanation']}")

    print(f"\nFull results saved to: {output_dir}")
    print("\nTo view a case:")
    for r in results:
        case_dir = r.get('case_dir', output_dir / f"case_{r['case_name']}")
        print(f"  cat {case_dir}/STAGES.md")


if __name__ == '__main__':
    main()

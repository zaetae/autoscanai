#!/usr/bin/env python3
"""
GradCAM Improvement Pipeline
=============================

Comprehensive pipeline that runs all GradCAM analysis and improvement steps
for a given case, generating debug visualizations, comparisons, and final
optimized outputs.

Pipeline Steps:
1. Mapping debug - visualize CAM alignment and transform bookkeeping
2. Method comparison - compare gradcam, gradcampp, layercam
3. Layer sweep - compare different target layers
4. Threshold sweep - compare fixed, percentile, target_coverage modes
5. Post-processing comparison - compare mask refinement options
6. Final export - generate panel with best settings

Usage:
    python scripts/run_gradcam_improvement_pipeline.py --case Te-no_0010
    python scripts/run_gradcam_improvement_pipeline.py --case Te-gl_0001 --outdir demo_artifacts/gradcam_improved

Output:
    - Multiple subdirectories with analysis results
    - summary.json with all metrics and file paths
    - summary_table.txt with human-readable summary

Author: AutoScanAI Team
"""

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime
from dataclasses import dataclass, field

import numpy as np

# Project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@dataclass
class StepResult:
    """Result of a pipeline step."""
    name: str
    success: bool
    duration_seconds: float = 0.0
    output_files: List[Path] = field(default_factory=list)
    error_message: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            'name': self.name,
            'success': self.success,
            'duration_seconds': self.duration_seconds,
            'output_files': [str(p) for p in self.output_files],
            'error_message': self.error_message,
            'metrics': self.metrics,
        }


def find_case_image(case_id: str) -> Optional[Path]:
    """Find image path from case ID."""
    test_dir = ROOT / "data" / "Testing"
    if not test_dir.exists():
        return None

    for class_name in ['notumor', 'glioma', 'meningioma', 'pituitary']:
        class_dir = test_dir / class_name
        if not class_dir.exists():
            continue

        for ext in ['.jpg', '.png', '.jpeg']:
            candidate = class_dir / f"{case_id}{ext}"
            if candidate.exists():
                return candidate

        matches = list(class_dir.glob(f"{case_id}*"))
        if matches:
            return matches[0]

    return None


def run_step(name: str, func, *args, **kwargs) -> StepResult:
    """Run a pipeline step with error handling and timing."""
    import time
    start_time = time.time()

    try:
        output_files, metrics = func(*args, **kwargs)
        duration = time.time() - start_time
        return StepResult(
            name=name,
            success=True,
            duration_seconds=duration,
            output_files=output_files,
            metrics=metrics,
        )
    except Exception as e:
        duration = time.time() - start_time
        return StepResult(
            name=name,
            success=False,
            duration_seconds=duration,
            error_message=f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}",
        )


# =============================================================================
# PIPELINE STEPS
# =============================================================================

def step_mapping_debug(
    image_path: Path,
    outdir: Path,
    device: str = 'cpu',
) -> Tuple[List[Path], Dict]:
    """Step 1: Run mapping/alignment debug visualization."""
    import torch
    from PIL import Image
    import torchvision.transforms as transforms
    import matplotlib.pyplot as plt

    from model_factory import load_model, get_checkpoint_path, BACKBONE
    from cam_methods import compute_cam, compute_cam_metrics

    output_files = []
    metrics = {}

    # Load image
    img_pil = Image.open(image_path).convert('RGB')
    original_size = (img_pil.height, img_pil.width)
    original_array = np.array(img_pil)

    # Transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229])
    ])

    img_tensor = transform(img_pil).unsqueeze(0).to(device)

    # Load model
    ckpt_path = get_checkpoint_path(purpose='tumor_4class', backbone=BACKBONE)
    model, temperature, backbone = load_model(ckpt_path, num_classes=4, device=device)
    model.eval()

    # Setup hooks
    layer_module = model.layer4[-1]
    activations, gradients = [], []

    def fwd_hook(m, i, o): activations.append(o)
    def bwd_hook(m, gi, go): gradients.append(go[0])

    fh = layer_module.register_forward_hook(fwd_hook)
    bh = layer_module.register_full_backward_hook(bwd_hook)

    # Forward + backward
    output = model(img_tensor)
    pred_class = output.argmax(dim=1).item()
    model.zero_grad()
    output[0, pred_class].backward()

    fh.remove()
    bh.remove()

    # Compute CAM
    activation = activations[0].detach().cpu().numpy()[0]
    gradient = gradients[0].detach().cpu().numpy()[0]
    cam, cam_info = compute_cam(activation, gradient, method='gradcam')

    # Upsample
    from skimage.transform import resize as sk_resize
    cam_upsampled = sk_resize(cam, original_size, order=3, preserve_range=True)
    cam_upsampled = np.clip(cam_upsampled / cam_upsampled.max(), 0, 1)

    # Compute metrics
    cam_metrics = compute_cam_metrics(cam_upsampled, threshold=0.3)
    metrics['cam_metrics'] = cam_metrics
    metrics['original_size'] = original_size
    metrics['cam_raw_shape'] = cam.shape
    metrics['prediction'] = {
        'class_idx': pred_class,
        'class_names': ['glioma', 'meningioma', 'pituitary', 'notumor'],
    }

    # Create debug visualization
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    axes[0, 0].imshow(original_array)
    axes[0, 0].set_title(f'Original ({original_size[1]}x{original_size[0]})', fontweight='bold')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(cam, cmap='jet')
    axes[0, 1].set_title(f'Raw CAM ({cam.shape[1]}x{cam.shape[0]})', fontweight='bold')
    axes[0, 1].axis('off')

    axes[0, 2].imshow(cam_upsampled, cmap='jet', vmin=0, vmax=1)
    axes[0, 2].set_title('Upsampled CAM', fontweight='bold')
    axes[0, 2].axis('off')

    # Overlay
    overlay = original_array.copy().astype(np.float32) / 255
    heatmap_colored = plt.cm.jet(cam_upsampled)[:, :, :3]
    blended = overlay * 0.6 + heatmap_colored * 0.4
    axes[1, 0].imshow(blended)
    axes[1, 0].set_title('Overlay', fontweight='bold')
    axes[1, 0].axis('off')

    # Threshold mask
    mask = (cam_upsampled >= 0.3).astype(np.uint8)
    axes[1, 1].imshow(mask, cmap='gray')
    axes[1, 1].set_title(f'Mask (t=0.3)\nCoverage: {cam_metrics["coverage"]:.1%}', fontweight='bold')
    axes[1, 1].axis('off')

    # Metrics text
    axes[1, 2].axis('off')
    metrics_text = f"""Mapping Debug Results:

Original: {original_size[1]}x{original_size[0]}
CAM raw: {cam.shape[1]}x{cam.shape[0]}
Scale factor: {original_size[0]/cam.shape[0]:.1f}x

CAM Metrics:
  Coverage: {cam_metrics['coverage']:.2%}
  Peakiness: {cam_metrics['peakiness']:.2f}
  Entropy: {cam_metrics['entropy']:.2f}
  Center mass: ({cam_metrics['center_mass'][0]:.0f}, {cam_metrics['center_mass'][1]:.0f})

Prediction: {metrics['prediction']['class_names'][pred_class]}
"""
    axes[1, 2].text(0.1, 0.9, metrics_text, transform=axes[1, 2].transAxes,
                   fontsize=11, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    fig.suptitle('Step 1: Mapping Debug', fontsize=14, fontweight='bold')
    plt.tight_layout()

    output_path = outdir / 'mapping_debug.png'
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    output_files.append(output_path)

    return output_files, metrics


def step_method_compare(
    image_path: Path,
    outdir: Path,
    device: str = 'cpu',
) -> Tuple[List[Path], Dict]:
    """Step 2: Compare CAM methods (gradcam, gradcampp, layercam)."""
    import torch
    from PIL import Image
    import torchvision.transforms as transforms
    import matplotlib.pyplot as plt

    from model_factory import load_model, get_checkpoint_path, BACKBONE
    from cam_methods import compute_cam, compute_cam_metrics, CAM_METHODS

    output_files = []
    metrics = {'methods': {}}

    # Load image
    img_pil = Image.open(image_path).convert('RGB')
    original_size = (img_pil.height, img_pil.width)
    original_array = np.array(img_pil)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229])
    ])

    img_tensor = transform(img_pil).unsqueeze(0).to(device)

    # Load model
    ckpt_path = get_checkpoint_path(purpose='tumor_4class', backbone=BACKBONE)
    model, _, _ = load_model(ckpt_path, num_classes=4, device=device)
    model.eval()
    layer_module = model.layer4[-1]

    from skimage.transform import resize as sk_resize

    fig, axes = plt.subplots(2, len(CAM_METHODS) + 1, figsize=(5 * (len(CAM_METHODS) + 1), 10))

    # Original
    axes[0, 0].imshow(original_array)
    axes[0, 0].set_title('Original', fontweight='bold')
    axes[0, 0].axis('off')
    axes[1, 0].axis('off')

    for i, method in enumerate(CAM_METHODS):
        activations, gradients = [], []

        def fwd_hook(m, inp, o): activations.clear(); activations.append(o)
        def bwd_hook(m, gi, go): gradients.clear(); gradients.append(go[0])

        fh = layer_module.register_forward_hook(fwd_hook)
        bh = layer_module.register_full_backward_hook(bwd_hook)

        output = model(img_tensor)
        pred_class = output.argmax(dim=1).item()
        model.zero_grad()
        output[0, pred_class].backward()

        fh.remove()
        bh.remove()

        activation = activations[0].detach().cpu().numpy()[0]
        gradient = gradients[0].detach().cpu().numpy()[0]
        cam, _ = compute_cam(activation, gradient, method=method)

        cam_up = sk_resize(cam, original_size, order=3, preserve_range=True)
        cam_up = np.clip(cam_up / max(cam_up.max(), 1e-8), 0, 1)

        cam_metrics = compute_cam_metrics(cam_up, threshold=0.3)
        metrics['methods'][method] = cam_metrics

        # Heatmap
        im = axes[0, i + 1].imshow(cam_up, cmap='jet', vmin=0, vmax=1)
        axes[0, i + 1].set_title(f'{method}\npeak={cam_metrics["peakiness"]:.2f}', fontweight='bold')
        axes[0, i + 1].axis('off')

        # Overlay
        overlay = original_array.copy().astype(np.float32) / 255
        heatmap_colored = plt.cm.jet(cam_up)[:, :, :3]
        blended = overlay * 0.6 + heatmap_colored * 0.4
        axes[1, i + 1].imshow(blended)
        axes[1, i + 1].set_title(f'cov={cam_metrics["coverage"]:.1%}', fontweight='bold')
        axes[1, i + 1].axis('off')

    fig.suptitle('Step 2: CAM Method Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()

    output_path = outdir / 'method_compare.png'
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    output_files.append(output_path)

    # Find best method by peakiness
    best_method = max(metrics['methods'].items(), key=lambda x: x[1]['peakiness'])
    metrics['best_method'] = best_method[0]
    metrics['best_peakiness'] = best_method[1]['peakiness']

    return output_files, metrics


def step_layer_sweep(
    image_path: Path,
    outdir: Path,
    device: str = 'cpu',
) -> Tuple[List[Path], Dict]:
    """Step 3: Sweep target layers."""
    import torch
    from PIL import Image
    import torchvision.transforms as transforms
    import matplotlib.pyplot as plt

    from model_factory import load_model, get_checkpoint_path, BACKBONE
    from cam_methods import compute_cam, compute_cam_metrics
    from cam_layer_utils import get_layer_by_name

    output_files = []
    metrics = {'layers': {}}

    layers_to_test = ['layer3.1.conv2', 'layer4.0.conv2', 'layer4.1.conv2']

    img_pil = Image.open(image_path).convert('RGB')
    original_size = (img_pil.height, img_pil.width)
    original_array = np.array(img_pil)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229])
    ])

    img_tensor = transform(img_pil).unsqueeze(0).to(device)

    ckpt_path = get_checkpoint_path(purpose='tumor_4class', backbone=BACKBONE)
    model, _, _ = load_model(ckpt_path, num_classes=4, device=device)
    model.eval()

    from skimage.transform import resize as sk_resize

    fig, axes = plt.subplots(2, len(layers_to_test) + 1, figsize=(5 * (len(layers_to_test) + 1), 10))

    axes[0, 0].imshow(original_array)
    axes[0, 0].set_title('Original', fontweight='bold')
    axes[0, 0].axis('off')
    axes[1, 0].axis('off')

    for i, layer_name in enumerate(layers_to_test):
        try:
            layer_module = get_layer_by_name(model, layer_name)
        except Exception:
            layer_module = model.layer4[-1]
            layer_name = 'layer4[-1] (fallback)'

        activations, gradients = [], []

        def fwd_hook(m, inp, o): activations.clear(); activations.append(o)
        def bwd_hook(m, gi, go): gradients.clear(); gradients.append(go[0])

        fh = layer_module.register_forward_hook(fwd_hook)
        bh = layer_module.register_full_backward_hook(bwd_hook)

        output = model(img_tensor)
        pred_class = output.argmax(dim=1).item()
        model.zero_grad()
        output[0, pred_class].backward()

        fh.remove()
        bh.remove()

        activation = activations[0].detach().cpu().numpy()[0]
        gradient = gradients[0].detach().cpu().numpy()[0]
        cam, _ = compute_cam(activation, gradient, method='gradcam')

        cam_up = sk_resize(cam, original_size, order=3, preserve_range=True)
        cam_up = np.clip(cam_up / max(cam_up.max(), 1e-8), 0, 1)

        cam_metrics = compute_cam_metrics(cam_up, threshold=0.3)
        metrics['layers'][layer_name] = cam_metrics

        im = axes[0, i + 1].imshow(cam_up, cmap='jet', vmin=0, vmax=1)
        short_name = layer_name.split('.')[-1] if '.' in layer_name else layer_name
        axes[0, i + 1].set_title(f'{short_name}\npeak={cam_metrics["peakiness"]:.2f}', fontweight='bold')
        axes[0, i + 1].axis('off')

        overlay = original_array.copy().astype(np.float32) / 255
        heatmap_colored = plt.cm.jet(cam_up)[:, :, :3]
        blended = overlay * 0.6 + heatmap_colored * 0.4
        axes[1, i + 1].imshow(blended)
        axes[1, i + 1].set_title(f'cov={cam_metrics["coverage"]:.1%}', fontweight='bold')
        axes[1, i + 1].axis('off')

    fig.suptitle('Step 3: Layer Sweep', fontsize=14, fontweight='bold')
    plt.tight_layout()

    output_path = outdir / 'layer_sweep.png'
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    output_files.append(output_path)

    if metrics['layers']:
        best_layer = max(metrics['layers'].items(), key=lambda x: x[1]['peakiness'])
        metrics['best_layer'] = best_layer[0]
        metrics['best_layer_peakiness'] = best_layer[1]['peakiness']

    return output_files, metrics


def step_threshold_sweep(
    image_path: Path,
    outdir: Path,
    device: str = 'cpu',
) -> Tuple[List[Path], Dict]:
    """Step 4: Sweep threshold modes."""
    import torch
    from PIL import Image
    import torchvision.transforms as transforms
    import matplotlib.pyplot as plt

    from model_factory import load_model, get_checkpoint_path, BACKBONE
    from cam_methods import compute_cam, compute_cam_metrics
    from cam_postprocess import postprocess_cam_mask, PostprocessConfig

    output_files = []
    metrics = {'thresholds': {}}

    threshold_configs = [
        ('fixed:0.3', 'fixed', 0.3, 90, 0.10),
        ('fixed:0.4', 'fixed', 0.4, 90, 0.10),
        ('percentile:85', 'percentile', 0.3, 85, 0.10),
        ('percentile:90', 'percentile', 0.3, 90, 0.10),
        ('target_cov:10%', 'target_coverage', 0.3, 90, 0.10),
        ('target_cov:15%', 'target_coverage', 0.3, 90, 0.15),
    ]

    img_pil = Image.open(image_path).convert('RGB')
    original_size = (img_pil.height, img_pil.width)
    original_array = np.array(img_pil)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229])
    ])

    img_tensor = transform(img_pil).unsqueeze(0).to(device)

    ckpt_path = get_checkpoint_path(purpose='tumor_4class', backbone=BACKBONE)
    model, _, _ = load_model(ckpt_path, num_classes=4, device=device)
    model.eval()
    layer_module = model.layer4[-1]

    activations, gradients = [], []

    def fwd_hook(m, inp, o): activations.append(o)
    def bwd_hook(m, gi, go): gradients.append(go[0])

    fh = layer_module.register_forward_hook(fwd_hook)
    bh = layer_module.register_full_backward_hook(bwd_hook)

    output = model(img_tensor)
    pred_class = output.argmax(dim=1).item()
    model.zero_grad()
    output[0, pred_class].backward()

    fh.remove()
    bh.remove()

    activation = activations[0].detach().cpu().numpy()[0]
    gradient = gradients[0].detach().cpu().numpy()[0]
    cam, _ = compute_cam(activation, gradient, method='gradcam')

    from skimage.transform import resize as sk_resize
    cam_up = sk_resize(cam, original_size, order=3, preserve_range=True)
    cam_up = np.clip(cam_up / max(cam_up.max(), 1e-8), 0, 1).astype(np.float32)

    n_configs = len(threshold_configs)
    fig, axes = plt.subplots(2, n_configs + 1, figsize=(4 * (n_configs + 1), 8))

    axes[0, 0].imshow(original_array)
    axes[0, 0].set_title('Original', fontweight='bold')
    axes[0, 0].axis('off')

    axes[1, 0].imshow(cam_up, cmap='jet', vmin=0, vmax=1)
    axes[1, 0].set_title('CAM', fontweight='bold')
    axes[1, 0].axis('off')

    postprocess_config = PostprocessConfig(keep_largest_cc=True, morph_kernel=0)

    for i, (label, method, thresh, pct, tgt_cov) in enumerate(threshold_configs):
        mask, info = postprocess_cam_mask(
            cam_up,
            threshold=thresh,
            threshold_method=method,
            percentile=pct,
            target_coverage=tgt_cov,
            config=postprocess_config,
        )

        thresh_used = info.get('threshold_used', thresh)
        coverage = mask.sum() / mask.size

        metrics['thresholds'][label] = {
            'threshold_used': thresh_used,
            'coverage': float(coverage),
            'pixels': int(mask.sum()),
        }

        axes[0, i + 1].imshow(mask, cmap='gray')
        axes[0, i + 1].set_title(f'{label}\nt={thresh_used:.3f}', fontweight='bold', fontsize=9)
        axes[0, i + 1].axis('off')

        overlay = original_array.copy().astype(np.float32) / 255
        overlay[mask > 0] = [1, 0.3, 0.3]
        axes[1, i + 1].imshow(overlay)
        axes[1, i + 1].set_title(f'cov={coverage:.1%}', fontweight='bold')
        axes[1, i + 1].axis('off')

    fig.suptitle('Step 4: Threshold Sweep', fontsize=14, fontweight='bold')
    plt.tight_layout()

    output_path = outdir / 'threshold_sweep.png'
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    output_files.append(output_path)

    # Find config closest to 10% coverage
    target = 0.10
    best_config = min(metrics['thresholds'].items(),
                      key=lambda x: abs(x[1]['coverage'] - target))
    metrics['best_threshold_config'] = best_config[0]
    metrics['best_threshold_coverage'] = best_config[1]['coverage']

    return output_files, metrics


def step_postprocess_compare(
    image_path: Path,
    outdir: Path,
    device: str = 'cpu',
) -> Tuple[List[Path], Dict]:
    """Step 5: Compare post-processing options."""
    import torch
    from PIL import Image
    import torchvision.transforms as transforms
    import matplotlib.pyplot as plt

    from model_factory import load_model, get_checkpoint_path, BACKBONE
    from cam_methods import compute_cam
    from cam_postprocess import postprocess_cam_mask, PostprocessConfig

    output_files = []
    metrics = {'postprocess': {}}

    configs = [
        ('raw', PostprocessConfig(keep_largest_cc=False, morph_kernel=0, fill_holes=False, min_size=0)),
        ('min_size', PostprocessConfig(keep_largest_cc=False, morph_kernel=0, fill_holes=False, min_size=50)),
        ('LCC', PostprocessConfig(keep_largest_cc=True, morph_kernel=0, fill_holes=False, min_size=50)),
        ('LCC+fill', PostprocessConfig(keep_largest_cc=True, morph_kernel=0, fill_holes=True, min_size=50)),
        ('LCC+morph3', PostprocessConfig(keep_largest_cc=True, morph_kernel=3, fill_holes=True, min_size=50)),
        ('LCC+morph5', PostprocessConfig(keep_largest_cc=True, morph_kernel=5, fill_holes=True, min_size=50)),
    ]

    img_pil = Image.open(image_path).convert('RGB')
    original_size = (img_pil.height, img_pil.width)
    original_array = np.array(img_pil)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229])
    ])

    img_tensor = transform(img_pil).unsqueeze(0).to(device)

    ckpt_path = get_checkpoint_path(purpose='tumor_4class', backbone=BACKBONE)
    model, _, _ = load_model(ckpt_path, num_classes=4, device=device)
    model.eval()
    layer_module = model.layer4[-1]

    activations, gradients = [], []

    def fwd_hook(m, inp, o): activations.append(o)
    def bwd_hook(m, gi, go): gradients.append(go[0])

    fh = layer_module.register_forward_hook(fwd_hook)
    bh = layer_module.register_full_backward_hook(bwd_hook)

    output = model(img_tensor)
    pred_class = output.argmax(dim=1).item()
    model.zero_grad()
    output[0, pred_class].backward()

    fh.remove()
    bh.remove()

    activation = activations[0].detach().cpu().numpy()[0]
    gradient = gradients[0].detach().cpu().numpy()[0]
    cam, _ = compute_cam(activation, gradient, method='gradcam')

    from skimage.transform import resize as sk_resize
    cam_up = sk_resize(cam, original_size, order=3, preserve_range=True)
    cam_up = np.clip(cam_up / max(cam_up.max(), 1e-8), 0, 1).astype(np.float32)

    fig, axes = plt.subplots(2, len(configs), figsize=(4 * len(configs), 8))

    for i, (label, config) in enumerate(configs):
        mask, info = postprocess_cam_mask(cam_up, threshold=0.3, config=config)

        coverage = mask.sum() / mask.size
        metrics['postprocess'][label] = {
            'coverage': float(coverage),
            'pixels': int(mask.sum()),
        }

        axes[0, i].imshow(mask, cmap='gray')
        axes[0, i].set_title(f'{label}', fontweight='bold', fontsize=10)
        axes[0, i].axis('off')

        overlay = original_array.copy().astype(np.float32) / 255
        overlay[mask > 0] = [1, 0.3, 0.3]
        axes[1, i].imshow(overlay)
        axes[1, i].set_title(f'{mask.sum():,}px | {coverage:.1%}', fontsize=9)
        axes[1, i].axis('off')

    fig.suptitle('Step 5: Post-Processing Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()

    output_path = outdir / 'postprocess_compare.png'
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    output_files.append(output_path)

    metrics['recommended'] = 'LCC+morph3'

    return output_files, metrics


def step_final_export(
    image_path: Path,
    outdir: Path,
    device: str = 'cpu',
    best_settings: Dict = None,
) -> Tuple[List[Path], Dict]:
    """Step 6: Export final panel with best settings."""
    import torch
    from PIL import Image
    import torchvision.transforms as transforms
    import matplotlib.pyplot as plt

    from model_factory import load_model, get_checkpoint_path, BACKBONE
    from cam_methods import compute_cam, compute_cam_metrics
    from cam_postprocess import postprocess_cam_mask, PostprocessConfig

    output_files = []
    metrics = {}

    # Use best settings or defaults
    cam_method = best_settings.get('cam_method', 'gradcam') if best_settings else 'gradcam'
    threshold = 0.3
    postprocess = PostprocessConfig(keep_largest_cc=True, morph_kernel=3, fill_holes=True, min_size=50)

    img_pil = Image.open(image_path).convert('RGB')
    original_size = (img_pil.height, img_pil.width)
    original_array = np.array(img_pil)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229])
    ])

    img_tensor = transform(img_pil).unsqueeze(0).to(device)

    ckpt_path = get_checkpoint_path(purpose='tumor_4class', backbone=BACKBONE)
    model, temperature, _ = load_model(ckpt_path, num_classes=4, device=device)
    model.eval()
    temperature = temperature or 1.0
    layer_module = model.layer4[-1]

    activations, gradients = [], []

    def fwd_hook(m, inp, o): activations.append(o)
    def bwd_hook(m, gi, go): gradients.append(go[0])

    fh = layer_module.register_forward_hook(fwd_hook)
    bh = layer_module.register_full_backward_hook(bwd_hook)

    output = model(img_tensor)
    probs = torch.softmax(output / temperature, dim=1)
    confidence, pred_class = probs.max(dim=1)
    pred_class = pred_class.item()
    confidence = confidence.item()

    model.zero_grad()
    output[0, pred_class].backward()

    fh.remove()
    bh.remove()

    activation = activations[0].detach().cpu().numpy()[0]
    gradient = gradients[0].detach().cpu().numpy()[0]
    cam, _ = compute_cam(activation, gradient, method=cam_method)

    from skimage.transform import resize as sk_resize
    cam_up = sk_resize(cam, original_size, order=3, preserve_range=True)
    cam_up = np.clip(cam_up / max(cam_up.max(), 1e-8), 0, 1).astype(np.float32)

    mask, info = postprocess_cam_mask(cam_up, threshold=threshold, config=postprocess)
    cam_metrics = compute_cam_metrics(cam_up, threshold=threshold)

    class_names = ['glioma', 'meningioma', 'pituitary', 'notumor']

    metrics['final_settings'] = {
        'cam_method': cam_method,
        'threshold': threshold,
        'postprocess': 'LCC+morph3+fill',
    }
    metrics['prediction'] = {
        'class': class_names[pred_class],
        'confidence': confidence,
    }
    metrics['cam_metrics'] = cam_metrics
    metrics['mask_pixels'] = int(mask.sum())
    metrics['coverage'] = float(mask.sum() / mask.size)

    # Create final 4-panel figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))

    # Panel 1: Original
    axes[0, 0].imshow(original_array)
    axes[0, 0].set_title('Original MRI', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')

    # Panel 2: CAM overlay
    overlay = original_array.copy().astype(np.float32) / 255
    heatmap_colored = plt.cm.jet(cam_up)[:, :, :3]
    blended = overlay * 0.5 + heatmap_colored * 0.5
    axes[0, 1].imshow(blended)
    axes[0, 1].set_title('GradCAM Overlay', fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')

    # Panel 3: Mask
    mask_viz = original_array.copy().astype(np.float32) * 0.3
    mask_colored = np.zeros_like(original_array, dtype=np.float32)
    mask_colored[:, :, 0] = mask * 255
    mask_colored[:, :, 1] = mask * 100
    combined = np.clip(mask_viz + mask_colored * 0.7, 0, 255).astype(np.uint8)
    axes[1, 0].imshow(combined)
    axes[1, 0].set_title(f'Tumor Mask | {metrics["coverage"]:.1%} coverage', fontsize=14, fontweight='bold')
    axes[1, 0].axis('off')

    # Panel 4: Info
    axes[1, 1].axis('off')
    info_text = f"""FINAL EXPORT SUMMARY

Prediction: {class_names[pred_class].upper()}
Confidence: {confidence*100:.1f}%

Settings:
  CAM Method: {cam_method}
  Threshold: {threshold}
  Post-processing: LCC + morph3 + fill

Metrics:
  Coverage: {metrics['coverage']:.2%}
  Peakiness: {cam_metrics['peakiness']:.2f}
  Entropy: {cam_metrics['entropy']:.2f}
  Mask pixels: {metrics['mask_pixels']:,}

Image size: {original_size[1]}x{original_size[0]}
"""
    axes[1, 1].text(0.1, 0.9, info_text, transform=axes[1, 1].transAxes,
                   fontsize=12, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3))

    case_name = image_path.stem
    fig.suptitle(f'Final Export: {case_name}', fontsize=16, fontweight='bold')
    plt.tight_layout()

    output_path = outdir / 'final_panel.png'
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    output_files.append(output_path)

    # Save mask
    mask_path = outdir / 'final_mask.npy'
    np.save(mask_path, mask)
    output_files.append(mask_path)

    # Save CAM
    cam_path = outdir / 'final_cam.npy'
    np.save(cam_path, cam_up)
    output_files.append(cam_path)

    return output_files, metrics


# =============================================================================
# MAIN
# =============================================================================

def print_summary_table(results: List[StepResult], outdir: Path) -> str:
    """Generate and print summary table."""
    lines = []
    lines.append("=" * 80)
    lines.append("PIPELINE SUMMARY")
    lines.append("=" * 80)
    lines.append("")
    lines.append(f"{'Step':<30} {'Status':<10} {'Time':<10} {'Files':<8}")
    lines.append("-" * 80)

    total_files = 0
    for r in results:
        status = "OK" if r.success else "FAILED"
        time_str = f"{r.duration_seconds:.1f}s"
        num_files = len(r.output_files)
        total_files += num_files
        lines.append(f"{r.name:<30} {status:<10} {time_str:<10} {num_files:<8}")

    lines.append("-" * 80)
    success_count = sum(1 for r in results if r.success)
    lines.append(f"Total: {success_count}/{len(results)} steps succeeded, {total_files} files generated")
    lines.append("")

    # List all generated files
    lines.append("Generated Files:")
    for r in results:
        if r.output_files:
            for f in r.output_files:
                lines.append(f"  - {f.relative_to(outdir) if f.is_relative_to(outdir) else f}")

    # List errors
    errors = [r for r in results if not r.success]
    if errors:
        lines.append("")
        lines.append("Errors:")
        for r in errors:
            lines.append(f"  {r.name}: {r.error_message.split(chr(10))[0]}")

    lines.append("=" * 80)

    table_str = "\n".join(lines)
    print(table_str)

    # Save to file
    table_path = outdir / "summary_table.txt"
    with open(table_path, 'w') as f:
        f.write(table_str)

    return table_str


def main():
    parser = argparse.ArgumentParser(
        description='Run complete GradCAM improvement pipeline'
    )
    parser.add_argument(
        '--case',
        type=str,
        required=True,
        help='Case ID (e.g., Te-no_0010, Te-gl_0001)'
    )
    parser.add_argument(
        '--outdir',
        type=Path,
        default=None,
        help='Output directory (default: demo_artifacts/gradcam_improved)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda'],
        help='Device to use'
    )

    args = parser.parse_args()

    # Find image
    image_path = find_case_image(args.case)
    if image_path is None:
        print(f"Error: Could not find image for case '{args.case}'")
        return 1

    # Setup output directory
    if args.outdir:
        outdir = args.outdir
    else:
        outdir = ROOT / "demo_artifacts" / "gradcam_improved"
    outdir = outdir / args.case
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("GRADCAM IMPROVEMENT PIPELINE")
    print("=" * 80)
    print(f"Case: {args.case}")
    print(f"Image: {image_path}")
    print(f"Output: {outdir}")
    print(f"Device: {args.device}")
    print("=" * 80)
    print()

    results = []

    # Step 1: Mapping debug
    print("\n[1/6] Running mapping debug...")
    r1 = run_step("1. Mapping Debug", step_mapping_debug, image_path, outdir, args.device)
    results.append(r1)
    print(f"  -> {'OK' if r1.success else 'FAILED'} ({r1.duration_seconds:.1f}s)")

    # Step 2: Method comparison
    print("\n[2/6] Running method comparison...")
    r2 = run_step("2. Method Comparison", step_method_compare, image_path, outdir, args.device)
    results.append(r2)
    print(f"  -> {'OK' if r2.success else 'FAILED'} ({r2.duration_seconds:.1f}s)")
    if r2.success and r2.metrics.get('best_method'):
        print(f"     Best method: {r2.metrics['best_method']} (peakiness={r2.metrics['best_peakiness']:.2f})")

    # Step 3: Layer sweep
    print("\n[3/6] Running layer sweep...")
    r3 = run_step("3. Layer Sweep", step_layer_sweep, image_path, outdir, args.device)
    results.append(r3)
    print(f"  -> {'OK' if r3.success else 'FAILED'} ({r3.duration_seconds:.1f}s)")
    if r3.success and r3.metrics.get('best_layer'):
        print(f"     Best layer: {r3.metrics['best_layer']}")

    # Step 4: Threshold sweep
    print("\n[4/6] Running threshold sweep...")
    r4 = run_step("4. Threshold Sweep", step_threshold_sweep, image_path, outdir, args.device)
    results.append(r4)
    print(f"  -> {'OK' if r4.success else 'FAILED'} ({r4.duration_seconds:.1f}s)")
    if r4.success and r4.metrics.get('best_threshold_config'):
        print(f"     Best threshold: {r4.metrics['best_threshold_config']} (cov={r4.metrics['best_threshold_coverage']:.1%})")

    # Step 5: Post-process comparison
    print("\n[5/6] Running post-processing comparison...")
    r5 = run_step("5. Post-Processing Compare", step_postprocess_compare, image_path, outdir, args.device)
    results.append(r5)
    print(f"  -> {'OK' if r5.success else 'FAILED'} ({r5.duration_seconds:.1f}s)")

    # Collect best settings
    best_settings = {}
    if r2.success and r2.metrics.get('best_method'):
        best_settings['cam_method'] = r2.metrics['best_method']

    # Step 6: Final export
    print("\n[6/6] Exporting final panel...")
    r6 = run_step("6. Final Export", step_final_export, image_path, outdir, args.device, best_settings)
    results.append(r6)
    print(f"  -> {'OK' if r6.success else 'FAILED'} ({r6.duration_seconds:.1f}s)")

    # Print summary
    print()
    print_summary_table(results, outdir)

    # Save full summary JSON
    summary_data = {
        'timestamp': datetime.now().isoformat(),
        'case_id': args.case,
        'image_path': str(image_path),
        'output_dir': str(outdir),
        'device': args.device,
        'steps': [r.to_dict() for r in results],
        'success_count': sum(1 for r in results if r.success),
        'total_steps': len(results),
    }

    summary_path = outdir / "summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary_data, f, indent=2)
    print(f"\nFull summary saved to: {summary_path}")

    return 0


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""
GradCAM Debug Script
====================

Runs GradCAM on a single sample with detailed logging and statistics.
Uses the same code path as the main application for accurate debugging.

Outputs:
    logs/gradcam_debug.log  - Full debug logs
    logs/tensor_stats.json  - min/max/mean/std of input, activations, gradients
    logs/cam_stats.json     - coverage%, entropy, peakiness, component count

Usage:
    python scripts/run_gradcam_debug.py <image_path>
    python scripts/run_gradcam_debug.py data/Testing/glioma/Te-gl_0001.jpg
    python scripts/run_gradcam_debug.py --sample-from-test

Author: AutoScanAI Team
Date: February 2026
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Import CAM methods module
from cam_methods import compute_cam, compute_cam_metrics, CAM_METHODS
from cam_layer_utils import get_layer_by_name, list_conv_layers

# Import CAM quality gate
try:
    from cam_quality_gate import (
        evaluate_quality_gate,
        QUALITY_GATE_THRESHOLDS,
        QualityGateStatus,
    )
    HAS_QUALITY_GATE = True
except ImportError:
    HAS_QUALITY_GATE = False
    logger.warning("cam_quality_gate module not available")

# Create logs directory
LOGS_DIR = ROOT / "logs"
LOGS_DIR.mkdir(exist_ok=True)

# Setup logging
log_file = LOGS_DIR / "gradcam_debug.log"
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s | %(levelname)s | %(name)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.FileHandler(log_file, mode='w'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger('gradcam_debug')


def compute_tensor_stats(tensor, name: str) -> Dict:
    """Compute statistics for a tensor."""
    import torch

    if isinstance(tensor, torch.Tensor):
        t = tensor.detach().cpu().float()
        stats = {
            'name': name,
            'shape': list(t.shape),
            'dtype': str(t.dtype),
            'min': float(t.min()),
            'max': float(t.max()),
            'mean': float(t.mean()),
            'std': float(t.std()),
            'abs_mean': float(t.abs().mean()),
            'num_zeros': int((t == 0).sum()),
            'num_nans': int(torch.isnan(t).sum()),
            'num_infs': int(torch.isinf(t).sum()),
        }

        # Percentiles
        flat = t.flatten()
        if flat.numel() > 0:
            sorted_vals = torch.sort(flat)[0]
            n = sorted_vals.numel()
            stats['percentile_1'] = float(sorted_vals[int(n * 0.01)])
            stats['percentile_25'] = float(sorted_vals[int(n * 0.25)])
            stats['percentile_50'] = float(sorted_vals[int(n * 0.50)])
            stats['percentile_75'] = float(sorted_vals[int(n * 0.75)])
            stats['percentile_99'] = float(sorted_vals[int(n * 0.99)])

    elif isinstance(tensor, np.ndarray):
        stats = {
            'name': name,
            'shape': list(tensor.shape),
            'dtype': str(tensor.dtype),
            'min': float(np.min(tensor)),
            'max': float(np.max(tensor)),
            'mean': float(np.mean(tensor)),
            'std': float(np.std(tensor)),
            'abs_mean': float(np.mean(np.abs(tensor))),
            'num_zeros': int(np.sum(tensor == 0)),
            'num_nans': int(np.sum(np.isnan(tensor))),
            'num_infs': int(np.sum(np.isinf(tensor))),
        }

        # Percentiles
        flat = tensor.flatten()
        if flat.size > 0:
            stats['percentile_1'] = float(np.percentile(flat, 1))
            stats['percentile_25'] = float(np.percentile(flat, 25))
            stats['percentile_50'] = float(np.percentile(flat, 50))
            stats['percentile_75'] = float(np.percentile(flat, 75))
            stats['percentile_99'] = float(np.percentile(flat, 99))

    else:
        stats = {'name': name, 'error': f'Unknown type: {type(tensor)}'}

    return stats


def compute_cam_stats(
    heatmap: np.ndarray,
    threshold: float = 0.3,
    edge_margin: float = 0.15,
) -> Dict:
    """
    Compute GradCAM statistics matching the app's metrics.

    Uses the same computations as pick_gradcam_cases.py
    """
    from scipy import ndimage

    h, w = heatmap.shape

    # Binary mask
    binary = heatmap >= threshold

    # 1. Coverage percentage
    coverage_percent = (binary.sum() / binary.size) * 100

    # 2. Peakiness (max / mean ratio)
    mean_val = heatmap.mean() if heatmap.mean() > 0 else 1e-6
    peakiness = heatmap.max() / mean_val

    # 3. Edge activation ratio
    edge_h = int(h * edge_margin)
    edge_w = int(w * edge_margin)
    edge_mask = np.zeros((h, w), dtype=bool)
    edge_mask[:edge_h, :] = True  # Top
    edge_mask[-edge_h:, :] = True  # Bottom
    edge_mask[:, :edge_w] = True  # Left
    edge_mask[:, -edge_w:] = True  # Right

    edge_activation = heatmap[edge_mask].sum()
    total_activation = heatmap.sum() if heatmap.sum() > 0 else 1e-6
    edge_activation_ratio = edge_activation / total_activation

    # 4. Entropy
    # Flatten and normalize to probability distribution
    flat = heatmap.flatten()
    flat_pos = flat[flat > 0]
    if len(flat_pos) > 0:
        probs = flat_pos / flat_pos.sum()
        entropy = -np.sum(probs * np.log2(probs + 1e-10))
    else:
        entropy = 0.0

    # 5. Center activation ratio
    center_mask = np.zeros((h, w), dtype=bool)
    center_mask[int(h*edge_margin):int(h*(1-edge_margin)),
                int(w*edge_margin):int(w*(1-edge_margin))] = True
    center_activation = heatmap[center_mask].sum()
    center_activation_ratio = center_activation / total_activation

    # 6. Connected components
    labeled, num_components = ndimage.label(binary)

    # 7. Component sizes
    component_sizes = []
    for i in range(1, num_components + 1):
        component_sizes.append(int((labeled == i).sum()))
    component_sizes.sort(reverse=True)

    # 8. Largest component ratio
    largest_component_ratio = component_sizes[0] / binary.sum() if binary.sum() > 0 and component_sizes else 0

    return {
        'coverage_percent': float(coverage_percent),
        'peakiness': float(peakiness),
        'edge_activation_ratio': float(edge_activation_ratio),
        'center_activation_ratio': float(center_activation_ratio),
        'entropy': float(entropy),
        'num_components': int(num_components),
        'component_sizes': component_sizes[:10],  # Top 10
        'largest_component_ratio': float(largest_component_ratio),
        'max_activation': float(heatmap.max()),
        'min_activation': float(heatmap.min()),
        'mean_activation': float(heatmap.mean()),
        'std_activation': float(heatmap.std()),
        'threshold_used': float(threshold),
        'binary_mask_pixels': int(binary.sum()),
        'total_pixels': int(binary.size),
    }


def run_gradcam_debug(
    image_path: Path,
    device: str = 'cpu',
    target_class: Optional[int] = None,
    cam_method: str = 'gradcam',
    target_layer: Optional[str] = None,
) -> Tuple[Dict, Dict, np.ndarray]:
    """
    Run CAM with detailed debugging.

    Uses the same code path as the main application (model_factory + transforms).
    Supports multiple CAM methods: gradcam, gradcampp, layercam.

    Args:
        image_path: Path to input image
        device: Device to use ('cpu' or 'cuda')
        target_class: Target class for CAM (default: predicted class)
        cam_method: CAM method - 'gradcam', 'gradcampp', or 'layercam'
        target_layer: Target layer path (e.g., 'layer4.1.conv2'). Default: layer4[-1]

    Returns:
        tensor_stats: Dict of tensor statistics
        cam_stats: Dict of CAM statistics
        heatmap: The CAM heatmap
    """
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import torchvision.transforms as transforms
    from skimage.transform import resize

    # Import model_factory (same as app)
    from model_factory import load_model, get_checkpoint_path, BACKBONE

    logger.info("=" * 70)
    logger.info(f"CAM Debug Session (method={cam_method})")
    logger.info("=" * 70)
    logger.info(f"Image: {image_path}")
    logger.info(f"Device: {device}")
    logger.info(f"Backbone: {BACKBONE}")
    logger.info(f"CAM method: {cam_method}")

    tensor_stats = {
        'timestamp': datetime.now().isoformat(),
        'image_path': str(image_path),
        'device': device,
        'backbone': BACKBONE,
        'cam_method': cam_method,
        'tensors': []
    }

    # Load model (same as app)
    logger.info("\n--- Loading Model ---")
    ckpt_path = get_checkpoint_path(purpose='tumor_4class', backbone=BACKBONE)
    logger.info(f"Checkpoint: {ckpt_path}")

    model, temperature, backbone = load_model(
        checkpoint_path=ckpt_path,
        num_classes=4,
        device=device,
    )
    model.eval()

    temperature = temperature if temperature is not None else 1.0
    logger.info(f"Temperature: {temperature}")
    logger.info(f"Model type: {type(model).__name__}")

    # Log model architecture summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")

    tensor_stats['model'] = {
        'checkpoint': str(ckpt_path),
        'temperature': temperature,
        'total_params': total_params,
        'trainable_params': trainable_params,
    }

    # Load and preprocess image (same transforms as app)
    logger.info("\n--- Loading Image ---")
    img = Image.open(image_path).convert('RGB')
    original_size = img.size
    logger.info(f"Original size: {original_size}")

    # Same transform pipeline as app
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229])
    ])

    img_tensor = transform(img).unsqueeze(0).to(device)
    logger.info(f"Input tensor shape: {img_tensor.shape}")
    logger.info(f"Input tensor dtype: {img_tensor.dtype}")

    # Log input tensor stats
    input_stats = compute_tensor_stats(img_tensor, 'input_tensor')
    tensor_stats['tensors'].append(input_stats)
    logger.info(f"Input tensor - min: {input_stats['min']:.4f}, max: {input_stats['max']:.4f}, "
                f"mean: {input_stats['mean']:.4f}, std: {input_stats['std']:.4f}")

    # Forward pass for prediction
    logger.info("\n--- Forward Pass (Prediction) ---")
    with torch.no_grad():
        output = model(img_tensor)
        logits_stats = compute_tensor_stats(output, 'logits')
        tensor_stats['tensors'].append(logits_stats)
        logger.info(f"Logits shape: {output.shape}")
        logger.info(f"Logits - min: {logits_stats['min']:.4f}, max: {logits_stats['max']:.4f}")

        # Apply temperature scaling
        scaled_logits = output / temperature
        probs = torch.softmax(scaled_logits, dim=1)

        probs_stats = compute_tensor_stats(probs, 'probabilities')
        tensor_stats['tensors'].append(probs_stats)

        confidence, predicted = torch.max(probs, 1)
        pred_class = predicted.item()
        conf_value = confidence.item()

    class_names = ['glioma', 'meningioma', 'pituitary', 'notumor']
    logger.info(f"Predicted class: {pred_class} ({class_names[pred_class]})")
    logger.info(f"Confidence: {conf_value:.4f}")
    logger.info(f"All probabilities: {[f'{p:.4f}' for p in probs[0].tolist()]}")

    tensor_stats['prediction'] = {
        'class_idx': pred_class,
        'class_name': class_names[pred_class],
        'confidence': conf_value,
        'all_probs': {name: float(probs[0, i]) for i, name in enumerate(class_names)},
    }

    # Determine target class for GradCAM
    if target_class is None:
        target_class = pred_class
    logger.info(f"GradCAM target class: {target_class} ({class_names[target_class]})")

    # GradCAM computation
    logger.info("\n--- GradCAM Computation ---")

    # Get target layer
    if target_layer is not None:
        # Use specified layer path
        try:
            layer_module = get_layer_by_name(model, target_layer)
            layer_name = target_layer
            logger.info(f"Target layer (specified): {target_layer}")
        except ValueError as e:
            logger.error(f"Invalid target layer '{target_layer}': {e}")
            logger.info("Available conv layers:")
            for layer_info in list_conv_layers(model):
                logger.info(f"  - {layer_info['name']}")
            raise
    else:
        # Default: layer4[-1] (last block)
        layer_module = model.layer4[-1]
        layer_name = "layer4[-1]"
        logger.info(f"Target layer (default): {layer_name}")

    logger.info(f"Target layer type: {type(layer_module).__name__}")
    tensor_stats['target_layer'] = layer_name

    activations = []
    gradients = []

    def forward_hook(module, input, output):
        activations.append(output)
        logger.debug(f"Forward hook - activation shape: {output.shape}")

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])
        logger.debug(f"Backward hook - gradient shape: {grad_output[0].shape}")

    fh = layer_module.register_forward_hook(forward_hook)
    bh = layer_module.register_full_backward_hook(backward_hook)

    # Forward + backward pass
    logger.info("Running forward pass for GradCAM...")
    output = model(img_tensor)

    logger.info("Running backward pass...")
    model.zero_grad()
    output[0, target_class].backward()

    # Remove hooks
    fh.remove()
    bh.remove()

    # Log activation and gradient stats
    activation = activations[0]
    gradient = gradients[0]

    activation_stats = compute_tensor_stats(activation, 'activation')
    tensor_stats['tensors'].append(activation_stats)
    logger.info(f"Activation shape: {activation.shape}")
    logger.info(f"Activation - min: {activation_stats['min']:.4f}, max: {activation_stats['max']:.4f}, "
                f"mean: {activation_stats['mean']:.4f}, std: {activation_stats['std']:.4f}")

    gradient_stats = compute_tensor_stats(gradient, 'gradient')
    tensor_stats['tensors'].append(gradient_stats)
    logger.info(f"Gradient shape: {gradient.shape}")
    logger.info(f"Gradient - min: {gradient_stats['min']:.4f}, max: {gradient_stats['max']:.4f}, "
                f"mean: {gradient_stats['mean']:.4f}, std: {gradient_stats['std']:.4f}")

    # Compute CAM using selected method
    logger.info(f"\n--- Computing CAM (method={cam_method}) ---")
    activation_np = activation.detach().cpu().numpy()[0]
    gradient_np = gradient.detach().cpu().numpy()[0]

    # Use cam_methods module for consistent computation across methods
    cam, cam_info = compute_cam(
        activation=activation_np,
        gradient=gradient_np,
        method=cam_method,
        debug=True
    )

    # Log method-specific stats
    if 'weights_stats' in cam_info:
        ws = cam_info['weights_stats']
        logger.info(f"CAM weights - min: {ws['min']:.6f}, max: {ws['max']:.6f}, "
                    f"mean: {ws['mean']:.6f}, std: {ws['std']:.6f}")
        weights_stats = {
            'name': 'cam_weights',
            'min': ws['min'], 'max': ws['max'],
            'mean': ws['mean'], 'std': ws['std']
        }
        tensor_stats['tensors'].append(weights_stats)

    cam_raw_stats = compute_tensor_stats(cam, 'cam_normalized')
    tensor_stats['tensors'].append(cam_raw_stats)
    logger.info(f"CAM shape: {cam.shape}")
    logger.info(f"CAM normalized - min: {cam.min():.4f}, max: {cam.max():.4f}, "
                f"mean: {cam.mean():.4f}")

    cam_norm_stats = compute_tensor_stats(cam, 'cam_normalized')
    tensor_stats['tensors'].append(cam_norm_stats)

    # Resize to original image size
    logger.info(f"\n--- Resizing CAM ---")
    logger.info(f"CAM size: {cam.shape} -> Target size: {(original_size[1], original_size[0])}")
    heatmap = resize(cam, (original_size[1], original_size[0]), order=1)

    heatmap_stats = compute_tensor_stats(heatmap, 'heatmap_final')
    tensor_stats['tensors'].append(heatmap_stats)
    logger.info(f"Final heatmap shape: {heatmap.shape}")
    logger.info(f"Final heatmap - min: {heatmap.min():.4f}, max: {heatmap.max():.4f}")

    # Compute CAM statistics
    logger.info("\n--- Computing CAM Statistics ---")
    cam_stats = compute_cam_stats(heatmap, threshold=0.3)
    cam_stats['timestamp'] = datetime.now().isoformat()
    cam_stats['image_path'] = str(image_path)
    cam_stats['cam_method'] = cam_method
    cam_stats['prediction'] = tensor_stats['prediction']

    logger.info(f"Coverage: {cam_stats['coverage_percent']:.2f}%")
    logger.info(f"Peakiness: {cam_stats['peakiness']:.4f}")
    logger.info(f"Edge activation ratio: {cam_stats['edge_activation_ratio']:.4f}")
    logger.info(f"Center activation ratio: {cam_stats['center_activation_ratio']:.4f}")
    logger.info(f"Entropy: {cam_stats['entropy']:.4f}")
    logger.info(f"Connected components: {cam_stats['num_components']}")

    # Classification based on metrics
    classification = classify_cam(cam_stats)
    cam_stats['classification'] = classification
    logger.info(f"CAM Classification: {classification}")

    # === QUALITY GATE EVALUATION ===
    if HAS_QUALITY_GATE:
        logger.info("\n" + "-" * 70)
        logger.info("CAM QUALITY GATE EVALUATION")
        logger.info("-" * 70)

        # Get confidence from prediction (use 0.9 as default if not available)
        confidence = tensor_stats.get('confidence', 0.9)

        # Run quality gate
        gate_result = evaluate_quality_gate(
            cam=heatmap,
            confidence=confidence,
            threshold=0.3,
        )

        # Log quality gate thresholds
        logger.info("Thresholds:")
        for k, v in QUALITY_GATE_THRESHOLDS.items():
            logger.info(f"  {k}: {v}")

        # Log gate status
        logger.info(f"\nGate Status: {gate_result.status.value.upper()}")
        logger.info(f"Classification: {gate_result.classification}")
        logger.info(f"Localization Reliable: {gate_result.localization_reliable}")

        # Log metric values vs thresholds
        logger.info("\nMetric Values vs Thresholds:")
        metrics = gate_result.metrics

        # Entropy check
        max_entropy = QUALITY_GATE_THRESHOLDS.get('max_entropy', 12.0)
        entropy_status = "FAIL" if metrics['entropy'] > max_entropy else "PASS"
        logger.info(f"  [ENTROPY]     {metrics['entropy']:.2f} vs max={max_entropy}  -> {entropy_status}")

        # Coverage check
        max_coverage = QUALITY_GATE_THRESHOLDS.get('max_coverage_percent', 40.0)
        coverage_status = "FAIL" if metrics['coverage_percent'] > max_coverage else "PASS"
        logger.info(f"  [COVERAGE]    {metrics['coverage_percent']:.2f}% vs max={max_coverage}%  -> {coverage_status}")

        # Peakiness check
        min_peakiness = QUALITY_GATE_THRESHOLDS.get('min_peakiness', 1.8)
        peakiness_status = "FAIL" if metrics['peakiness'] < min_peakiness else "PASS"
        logger.info(f"  [PEAKINESS]   {metrics['peakiness']:.2f} vs min={min_peakiness}  -> {peakiness_status}")

        # Component count check
        max_components = QUALITY_GATE_THRESHOLDS.get('max_component_count', 5)
        components_status = "FAIL" if metrics['component_count'] > max_components else "PASS"
        logger.info(f"  [COMPONENTS]  {metrics['component_count']} vs max={max_components}  -> {components_status}")

        # Edge ratio check
        max_edge = QUALITY_GATE_THRESHOLDS.get('max_edge_activation_ratio', 0.35)
        edge_status = "FAIL" if metrics['edge_activation_ratio'] > max_edge else "PASS"
        logger.info(f"  [EDGE_RATIO]  {metrics['edge_activation_ratio']:.3f} vs max={max_edge}  -> {edge_status}")

        # Center ratio check
        min_center = QUALITY_GATE_THRESHOLDS.get('min_center_activation_ratio', 0.5)
        center_status = "FAIL" if metrics['center_activation_ratio'] < min_center else "PASS"
        logger.info(f"  [CENTER_RATIO] {metrics['center_activation_ratio']:.3f} vs min={min_center}  -> {center_status}")

        # Classification check
        reject_classes = QUALITY_GATE_THRESHOLDS.get('reject_classifications', [])
        class_status = "FAIL" if gate_result.classification in reject_classes else "PASS"
        logger.info(f"  [CLASSIFICATION] '{gate_result.classification}' in reject_list={reject_classes}  -> {class_status}")

        # Log failure reasons if gate failed
        if not gate_result.passed:
            logger.warning("\n*** QUALITY GATE FAILED ***")
            logger.warning("Failure Reasons:")
            for reason in gate_result.reasons:
                logger.warning(f"  - {reason}")
            logger.warning(f"\nRecommendation: {gate_result.recommendation}")
        else:
            logger.info("\n*** QUALITY GATE PASSED ***")
            logger.info("Tumor mask is reliable for measurements and 3D reconstruction.")

        # Store gate result in cam_stats
        cam_stats['quality_gate'] = gate_result.to_dict()

    logger.info("\n" + "=" * 70)
    logger.info(f"CAM Debug Complete (method={cam_method})")
    logger.info("=" * 70)

    return tensor_stats, cam_stats, heatmap


def classify_cam(stats: Dict) -> str:
    """Classify CAM quality based on metrics."""
    coverage = stats['coverage_percent']
    peakiness = stats['peakiness']
    edge_ratio = stats['edge_activation_ratio']
    center_ratio = stats['center_activation_ratio']

    # Skull/background: high edge activation
    if edge_ratio > 0.4 and center_ratio < 0.6:
        return 'skull_background'

    # Diffuse: high coverage, low peakiness
    if coverage > 40 and peakiness < 2.0:
        return 'problematic_diffuse'

    # Good: moderate coverage, reasonable focus, centered
    if 5 <= coverage <= 40 and peakiness > 1.8 and center_ratio > 0.55:
        return 'looks_ok'

    # Also good if very focused
    if peakiness > 2.0 and coverage < 30 and edge_ratio < 0.25:
        return 'looks_ok'

    return 'unknown'


def save_debug_visualization(
    image_path: Path,
    heatmap: np.ndarray,
    tensor_stats: Dict,
    cam_stats: Dict,
    output_path: Path,
):
    """Save debug visualization panel."""
    import matplotlib.pyplot as plt
    from PIL import Image

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Load original image
    original = np.array(Image.open(image_path).convert('RGB'))

    # 1. Original image
    axes[0, 0].imshow(original)
    axes[0, 0].set_title('Original Image', fontweight='bold')
    axes[0, 0].axis('off')

    # 2. Heatmap
    im = axes[0, 1].imshow(heatmap, cmap='jet', vmin=0, vmax=1)
    axes[0, 1].set_title('GradCAM Heatmap', fontweight='bold')
    axes[0, 1].axis('off')
    plt.colorbar(im, ax=axes[0, 1], fraction=0.046)

    # 3. Overlay
    from skimage.transform import resize as sk_resize
    heatmap_resized = sk_resize(heatmap, original.shape[:2], order=1)
    cmap = plt.colormaps.get_cmap('jet')
    heatmap_colored = (cmap(heatmap_resized)[:, :, :3] * 255).astype(np.float32)
    alpha = 0.5
    overlay = original.astype(np.float32) * (1 - alpha * heatmap_resized[:, :, np.newaxis]) + \
              heatmap_colored * alpha * heatmap_resized[:, :, np.newaxis]
    axes[0, 2].imshow(np.clip(overlay, 0, 255).astype(np.uint8))
    axes[0, 2].set_title('Overlay', fontweight='bold')
    axes[0, 2].axis('off')

    # 4. Binary mask
    binary = (heatmap >= 0.3).astype(np.uint8)
    axes[1, 0].imshow(binary, cmap='gray')
    axes[1, 0].set_title(f'Binary Mask (t=0.3)', fontweight='bold')
    axes[1, 0].axis('off')

    # 5. Tensor stats summary
    axes[1, 1].axis('off')
    pred = tensor_stats.get('prediction', {})
    text = f"Prediction: {pred.get('class_name', 'N/A')}\n"
    text += f"Confidence: {pred.get('confidence', 0)*100:.1f}%\n\n"
    text += "Tensor Statistics:\n"
    for t in tensor_stats.get('tensors', [])[:5]:
        text += f"  {t['name']}: [{t.get('min', 0):.3f}, {t.get('max', 0):.3f}]\n"
    axes[1, 1].text(0.1, 0.9, text, transform=axes[1, 1].transAxes,
                    fontsize=10, verticalalignment='top', family='monospace')
    axes[1, 1].set_title('Tensor Stats', fontweight='bold')

    # 6. CAM stats summary
    axes[1, 2].axis('off')
    text = f"CAM Classification: {cam_stats.get('classification', 'N/A')}\n\n"
    text += f"Coverage: {cam_stats.get('coverage_percent', 0):.1f}%\n"
    text += f"Peakiness: {cam_stats.get('peakiness', 0):.2f}\n"
    text += f"Edge ratio: {cam_stats.get('edge_activation_ratio', 0):.3f}\n"
    text += f"Center ratio: {cam_stats.get('center_activation_ratio', 0):.3f}\n"
    text += f"Entropy: {cam_stats.get('entropy', 0):.2f}\n"
    text += f"Components: {cam_stats.get('num_components', 0)}\n"
    axes[1, 2].text(0.1, 0.9, text, transform=axes[1, 2].transAxes,
                    fontsize=10, verticalalignment='top', family='monospace')
    axes[1, 2].set_title('CAM Stats', fontweight='bold')

    # Title
    fig.suptitle(f"GradCAM Debug: {image_path.name}", fontsize=14, fontweight='bold')

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    logger.info(f"Saved visualization: {output_path}")


def find_sample_image() -> Optional[Path]:
    """Find a sample image from test data."""
    test_dirs = [
        ROOT / "data" / "Testing",
        ROOT / "data" / "test",
    ]

    for test_dir in test_dirs:
        if test_dir.exists():
            # Find first image
            for class_dir in test_dir.iterdir():
                if class_dir.is_dir():
                    for img_file in class_dir.glob("*.jpg"):
                        return img_file
                    for img_file in class_dir.glob("*.png"):
                        return img_file

    return None


def main():
    parser = argparse.ArgumentParser(
        description='Run GradCAM with detailed debugging'
    )
    parser.add_argument(
        'image_path',
        type=Path,
        nargs='?',
        default=None,
        help='Path to input image'
    )
    parser.add_argument(
        '--sample-from-test',
        action='store_true',
        help='Use a sample image from test data'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda'],
        help='Device to use'
    )
    parser.add_argument(
        '--target-class',
        type=int,
        default=None,
        help='Target class for CAM (default: predicted class)'
    )
    parser.add_argument(
        '--cam-method',
        type=str,
        default='gradcam',
        choices=['gradcam', 'gradcampp', 'layercam'],
        help='CAM method to use (default: gradcam)'
    )
    parser.add_argument(
        '--target-layer',
        type=str,
        default=None,
        help='Target layer path (e.g., layer4.1.conv2, layer3.1.conv2). Default: layer4[-1]'
    )
    parser.add_argument(
        '--save-viz',
        action='store_true',
        default=True,
        help='Save visualization panel'
    )

    args = parser.parse_args()

    # Determine image path
    if args.image_path:
        image_path = args.image_path
    elif args.sample_from_test:
        image_path = find_sample_image()
        if image_path is None:
            print("No sample image found in test data")
            return 1
    else:
        # Try to find a sample
        image_path = find_sample_image()
        if image_path is None:
            print("Usage: python scripts/run_gradcam_debug.py <image_path>")
            print("       python scripts/run_gradcam_debug.py --sample-from-test")
            return 1

    if not image_path.exists():
        print(f"Image not found: {image_path}")
        return 1

    print(f"Running CAM debug on: {image_path}")
    print(f"CAM method: {args.cam_method}")
    if args.target_layer:
        print(f"Target layer: {args.target_layer}")
    print(f"Logs will be saved to: {LOGS_DIR}")

    # Run debug
    try:
        tensor_stats, cam_stats, heatmap = run_gradcam_debug(
            image_path=image_path,
            device=args.device,
            target_class=args.target_class,
            cam_method=args.cam_method,
            target_layer=args.target_layer,
        )

        # Save tensor stats
        tensor_stats_path = LOGS_DIR / "tensor_stats.json"
        with open(tensor_stats_path, 'w') as f:
            json.dump(tensor_stats, f, indent=2)
        print(f"Saved tensor stats: {tensor_stats_path}")

        # Save CAM stats
        cam_stats_path = LOGS_DIR / "cam_stats.json"
        with open(cam_stats_path, 'w') as f:
            json.dump(cam_stats, f, indent=2)
        print(f"Saved CAM stats: {cam_stats_path}")

        # Save visualization
        if args.save_viz:
            viz_path = LOGS_DIR / "gradcam_debug_viz.png"
            save_debug_visualization(
                image_path=image_path,
                heatmap=heatmap,
                tensor_stats=tensor_stats,
                cam_stats=cam_stats,
                output_path=viz_path,
            )

        print(f"\nDebug log: {log_file}")
        print("\n--- Summary ---")
        pred = tensor_stats.get('prediction', {})
        print(f"Prediction: {pred.get('class_name', 'N/A')} ({pred.get('confidence', 0)*100:.1f}%)")
        print(f"CAM Classification: {cam_stats.get('classification', 'N/A')}")
        print(f"Coverage: {cam_stats.get('coverage_percent', 0):.1f}%")
        print(f"Peakiness: {cam_stats.get('peakiness', 0):.2f}")

        return 0

    except Exception as e:
        logger.exception(f"Error during GradCAM debug: {e}")
        return 1


if __name__ == '__main__':
    sys.exit(main())

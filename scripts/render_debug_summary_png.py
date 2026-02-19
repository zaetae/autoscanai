#!/usr/bin/env python3
"""
Render Debug Summary PNG
========================

Reads JSON stats from logs/ and creates a clean infographic-style
summary image showing:
- Model info (backbone, checkpoint, temperature)
- Input tensor stats
- Logits and probabilities
- CAM stats (coverage, peakiness, entropy, etc.)
- Target layer info
- Final prediction and confidence

Output: logs/debug_summary.png

Usage:
    python scripts/render_debug_summary_png.py
    python scripts/render_debug_summary_png.py --tensor-stats logs/tensor_stats.json
    python scripts/render_debug_summary_png.py --output logs/custom_summary.png

Author: AutoScanAI Team
Date: February 2026
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

# Project root
ROOT = Path(__file__).resolve().parents[1]
LOGS_DIR = ROOT / "logs"


def load_json(path: Path) -> Dict:
    """Load JSON file."""
    with open(path) as f:
        return json.load(f)


def get_color_for_value(value: float, low: float, high: float, reverse: bool = False) -> str:
    """Get color gradient from green (good) to red (bad)."""
    if high == low:
        norm = 0.5
    else:
        norm = (value - low) / (high - low)

    if reverse:
        norm = 1 - norm

    # Green to yellow to red
    if norm < 0.5:
        r = int(255 * norm * 2)
        g = 200
    else:
        r = 255
        g = int(200 * (1 - (norm - 0.5) * 2))

    return f'#{r:02x}{g:02x}50'


def draw_card(ax, x: float, y: float, width: float, height: float,
              title: str, content: List[Tuple[str, str, Optional[str]]],
              title_color: str = '#1e40af'):
    """
    Draw an infographic card with title and content.

    Args:
        ax: Matplotlib axes
        x, y: Bottom-left position
        width, height: Card dimensions
        title: Card title
        content: List of (label, value, optional_color) tuples
        title_color: Title background color
    """
    # Card background
    card = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor='white',
        edgecolor='#e5e7eb',
        linewidth=2,
        transform=ax.transAxes
    )
    ax.add_patch(card)

    # Title bar
    title_height = 0.06
    title_bar = FancyBboxPatch(
        (x, y + height - title_height), width, title_height,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor=title_color,
        edgecolor='none',
        transform=ax.transAxes
    )
    ax.add_patch(title_bar)

    # Title text
    ax.text(x + width/2, y + height - title_height/2, title,
            transform=ax.transAxes, fontsize=11, fontweight='bold',
            ha='center', va='center', color='white')

    # Content
    content_start = y + height - title_height - 0.03
    line_height = (height - title_height - 0.04) / max(len(content), 1)

    for i, item in enumerate(content):
        label = item[0]
        value = item[1]
        color = item[2] if len(item) > 2 and item[2] else '#374151'

        line_y = content_start - i * line_height

        # Label
        ax.text(x + 0.015, line_y, label,
                transform=ax.transAxes, fontsize=9,
                ha='left', va='top', color='#6b7280')

        # Value
        ax.text(x + width - 0.015, line_y, str(value),
                transform=ax.transAxes, fontsize=9, fontweight='bold',
                ha='right', va='top', color=color, family='monospace')


def draw_probability_bars(ax, x: float, y: float, width: float, height: float,
                          probs: Dict[str, float], predicted: str):
    """Draw probability distribution as horizontal bars."""
    # Card background
    card = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor='white',
        edgecolor='#e5e7eb',
        linewidth=2,
        transform=ax.transAxes
    )
    ax.add_patch(card)

    # Title
    title_height = 0.05
    ax.text(x + width/2, y + height - title_height/2, 'Class Probabilities',
            transform=ax.transAxes, fontsize=11, fontweight='bold',
            ha='center', va='center', color='#1e40af')

    # Sort by probability
    sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)

    bar_area_start = y + 0.02
    bar_area_height = height - title_height - 0.04
    bar_height = bar_area_height / len(sorted_probs) * 0.7
    bar_spacing = bar_area_height / len(sorted_probs)

    max_bar_width = width - 0.15

    colors = {
        'glioma': '#ef4444',
        'meningioma': '#f59e0b',
        'pituitary': '#10b981',
        'notumor': '#3b82f6'
    }

    for i, (class_name, prob) in enumerate(sorted_probs):
        bar_y = bar_area_start + bar_area_height - (i + 1) * bar_spacing + bar_spacing * 0.15

        # Bar background
        bg_bar = Rectangle(
            (x + 0.1, bar_y), max_bar_width, bar_height,
            facecolor='#f3f4f6',
            edgecolor='none',
            transform=ax.transAxes
        )
        ax.add_patch(bg_bar)

        # Probability bar
        bar_width = max_bar_width * prob
        color = colors.get(class_name, '#6b7280')
        if class_name == predicted:
            edgecolor = '#000000'
            linewidth = 2
        else:
            edgecolor = 'none'
            linewidth = 0

        prob_bar = Rectangle(
            (x + 0.1, bar_y), bar_width, bar_height,
            facecolor=color,
            edgecolor=edgecolor,
            linewidth=linewidth,
            transform=ax.transAxes
        )
        ax.add_patch(prob_bar)

        # Class label
        ax.text(x + 0.095, bar_y + bar_height/2, class_name,
                transform=ax.transAxes, fontsize=8,
                ha='right', va='center', color='#374151')

        # Probability value
        ax.text(x + 0.1 + max_bar_width + 0.01, bar_y + bar_height/2, f'{prob*100:.1f}%',
                transform=ax.transAxes, fontsize=8, fontweight='bold',
                ha='left', va='center', color=color, family='monospace')


def draw_tensor_flow(ax, x: float, y: float, width: float, height: float,
                     tensors: List[Dict]):
    """Draw tensor flow diagram showing shapes through the network."""
    # Card background
    card = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor='white',
        edgecolor='#e5e7eb',
        linewidth=2,
        transform=ax.transAxes
    )
    ax.add_patch(card)

    # Title
    ax.text(x + width/2, y + height - 0.025, 'Tensor Flow',
            transform=ax.transAxes, fontsize=11, fontweight='bold',
            ha='center', va='center', color='#1e40af')

    # Key tensors to show
    key_tensors = ['input_tensor', 'activation', 'gradient', 'cam_normalized', 'heatmap_final']
    tensor_map = {t['name']: t for t in tensors}

    box_width = 0.08
    box_height = 0.06
    spacing = (width - 0.04) / len(key_tensors)

    for i, name in enumerate(key_tensors):
        if name not in tensor_map:
            continue

        t = tensor_map[name]
        box_x = x + 0.02 + i * spacing
        box_y = y + height/2 - box_height/2

        # Tensor box
        color = '#dbeafe' if i % 2 == 0 else '#fef3c7'
        box = FancyBboxPatch(
            (box_x, box_y), box_width, box_height,
            boxstyle="round,pad=0.005,rounding_size=0.01",
            facecolor=color,
            edgecolor='#9ca3af',
            linewidth=1,
            transform=ax.transAxes
        )
        ax.add_patch(box)

        # Tensor name (shortened)
        short_name = name.replace('_tensor', '').replace('_normalized', '').replace('heatmap_final', 'heatmap')[:8]
        ax.text(box_x + box_width/2, box_y + box_height + 0.01, short_name,
                transform=ax.transAxes, fontsize=7,
                ha='center', va='bottom', color='#374151')

        # Shape
        shape = t.get('shape', [])
        shape_str = 'x'.join(str(s) for s in shape[-2:]) if len(shape) >= 2 else str(shape)
        ax.text(box_x + box_width/2, box_y + box_height/2, shape_str,
                transform=ax.transAxes, fontsize=8, fontweight='bold',
                ha='center', va='center', color='#1f2937', family='monospace')

        # Arrow to next
        if i < len(key_tensors) - 1:
            ax.annotate('', xy=(box_x + box_width + spacing * 0.3, box_y + box_height/2),
                       xytext=(box_x + box_width + 0.005, box_y + box_height/2),
                       transform=ax.transAxes,
                       arrowprops=dict(arrowstyle='->', color='#9ca3af', lw=1.5))


def draw_header(ax, prediction: Dict, model_info: Dict, image_path: str):
    """Draw header with prediction and model info."""
    # Main prediction banner
    pred_class = prediction.get('class_name', 'unknown').upper()
    confidence = prediction.get('confidence', 0) * 100

    # Confidence color
    if confidence >= 90:
        conf_color = '#16a34a'  # Green
    elif confidence >= 70:
        conf_color = '#ca8a04'  # Yellow
    else:
        conf_color = '#dc2626'  # Red

    # Prediction text
    ax.text(0.5, 0.95, f'Prediction: {pred_class}',
            transform=ax.transAxes, fontsize=20, fontweight='bold',
            ha='center', va='center', color='#1f2937')

    ax.text(0.5, 0.89, f'Confidence: {confidence:.1f}%',
            transform=ax.transAxes, fontsize=16, fontweight='bold',
            ha='center', va='center', color=conf_color)

    # Model info line
    backbone = model_info.get('checkpoint', 'unknown').split('/')[-1][:40]
    temperature = model_info.get('temperature', 1.0)

    ax.text(0.5, 0.83, f'Model: {backbone}  |  Temperature: {temperature:.4f}',
            transform=ax.transAxes, fontsize=9,
            ha='center', va='center', color='#6b7280', family='monospace')

    # Image path
    img_name = Path(image_path).name if image_path else 'unknown'
    ax.text(0.5, 0.79, f'Image: {img_name}',
            transform=ax.transAxes, fontsize=9,
            ha='center', va='center', color='#6b7280')


def render_debug_summary(
    tensor_stats: Dict,
    cam_stats: Dict,
    output_path: Path,
    figsize: Tuple[int, int] = (14, 10),
):
    """
    Render debug summary as infographic PNG.
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Background
    ax.set_facecolor('#f8fafc')

    # Extract data
    prediction = tensor_stats.get('prediction', {})
    model_info = tensor_stats.get('model', {})
    tensors = tensor_stats.get('tensors', [])
    image_path = tensor_stats.get('image_path', '')

    # Header
    draw_header(ax, prediction, model_info, image_path)

    # === Row 1: Input Stats + Logits/Probs + CAM Classification ===

    # Input tensor stats
    input_tensor = next((t for t in tensors if t['name'] == 'input_tensor'), {})
    input_content = [
        ('Shape', f"{input_tensor.get('shape', 'N/A')}"),
        ('Min', f"{input_tensor.get('min', 0):.4f}"),
        ('Max', f"{input_tensor.get('max', 0):.4f}"),
        ('Mean', f"{input_tensor.get('mean', 0):.4f}"),
        ('Std', f"{input_tensor.get('std', 0):.4f}"),
    ]
    draw_card(ax, 0.02, 0.52, 0.22, 0.24, 'Input Tensor', input_content, '#4f46e5')

    # Probability bars
    all_probs = prediction.get('all_probs', {})
    pred_class = prediction.get('class_name', '')
    if all_probs:
        draw_probability_bars(ax, 0.26, 0.52, 0.26, 0.24, all_probs, pred_class)

    # CAM Classification
    classification = cam_stats.get('classification', 'unknown')
    class_colors = {
        'looks_ok': ('#16a34a', 'Good - Focused'),
        'problematic_diffuse': ('#dc2626', 'Problem - Diffuse'),
        'skull_background': ('#ca8a04', 'Problem - Edge/Skull'),
        'unknown': ('#6b7280', 'Unknown'),
    }
    class_color, class_desc = class_colors.get(classification, ('#6b7280', 'Unknown'))

    cam_class_content = [
        ('Classification', classification, class_color),
        ('Description', class_desc),
        ('Coverage', f"{cam_stats.get('coverage_percent', 0):.1f}%"),
        ('Threshold', f"{cam_stats.get('threshold_used', 0.3)}"),
    ]
    draw_card(ax, 0.54, 0.52, 0.22, 0.24, 'CAM Quality', cam_class_content, '#059669')

    # Activation stats
    activation = next((t for t in tensors if t['name'] == 'activation'), {})
    act_content = [
        ('Shape', f"{activation.get('shape', 'N/A')}"),
        ('Max', f"{activation.get('max', 0):.4f}"),
        ('Mean', f"{activation.get('mean', 0):.4f}"),
        ('Zeros', f"{activation.get('num_zeros', 0):,}"),
    ]
    draw_card(ax, 0.78, 0.52, 0.20, 0.24, 'Activations', act_content, '#7c3aed')

    # === Row 2: CAM Stats + Gradient Stats + Heatmap Stats ===

    # CAM metrics
    coverage = cam_stats.get('coverage_percent', 0)
    peakiness = cam_stats.get('peakiness', 0)
    entropy = cam_stats.get('entropy', 0)

    # Color coding based on quality
    coverage_color = get_color_for_value(coverage, 10, 60)
    peakiness_color = get_color_for_value(peakiness, 1.5, 3.5, reverse=True)

    cam_content = [
        ('Coverage %', f"{coverage:.2f}", coverage_color),
        ('Peakiness', f"{peakiness:.3f}", peakiness_color),
        ('Entropy', f"{entropy:.2f}"),
        ('Edge Ratio', f"{cam_stats.get('edge_activation_ratio', 0):.3f}"),
        ('Center Ratio', f"{cam_stats.get('center_activation_ratio', 0):.3f}"),
        ('Components', f"{cam_stats.get('num_components', 0)}"),
    ]
    draw_card(ax, 0.02, 0.26, 0.30, 0.24, 'CAM Metrics', cam_content, '#0891b2')

    # Gradient stats
    gradient = next((t for t in tensors if t['name'] == 'gradient'), {})
    grad_content = [
        ('Shape', f"{gradient.get('shape', 'N/A')}"),
        ('Min', f"{gradient.get('min', 0):.6f}"),
        ('Max', f"{gradient.get('max', 0):.6f}"),
        ('Mean', f"{gradient.get('mean', 0):.6f}"),
        ('Abs Mean', f"{gradient.get('abs_mean', 0):.6f}"),
    ]
    draw_card(ax, 0.34, 0.26, 0.30, 0.24, 'Gradients', grad_content, '#be185d')

    # Heatmap stats
    heatmap = next((t for t in tensors if t['name'] == 'heatmap_final'), {})
    heatmap_content = [
        ('Shape', f"{heatmap.get('shape', 'N/A')}"),
        ('Max', f"{heatmap.get('max', 0):.4f}"),
        ('Mean', f"{heatmap.get('mean', 0):.4f}"),
        ('Std', f"{heatmap.get('std', 0):.4f}"),
        ('P50', f"{heatmap.get('percentile_50', 0):.4f}"),
    ]
    draw_card(ax, 0.66, 0.26, 0.32, 0.24, 'Final Heatmap', heatmap_content, '#ea580c')

    # === Row 3: Tensor Flow Diagram ===
    draw_tensor_flow(ax, 0.02, 0.02, 0.96, 0.22, tensors)

    # Footer
    timestamp = tensor_stats.get('timestamp', '')
    ax.text(0.99, 0.005, f'Generated: {timestamp}',
            transform=ax.transAxes, fontsize=7,
            ha='right', va='bottom', color='#9ca3af')

    ax.text(0.01, 0.005, 'AutoScanAI GradCAM Debug Summary',
            transform=ax.transAxes, fontsize=7,
            ha='left', va='bottom', color='#9ca3af')

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='#f8fafc')
    plt.close(fig)

    print(f"Saved debug summary: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Render debug summary PNG from JSON stats'
    )
    parser.add_argument(
        '--tensor-stats',
        type=Path,
        default=LOGS_DIR / 'tensor_stats.json',
        help='Path to tensor_stats.json'
    )
    parser.add_argument(
        '--cam-stats',
        type=Path,
        default=LOGS_DIR / 'cam_stats.json',
        help='Path to cam_stats.json'
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=LOGS_DIR / 'debug_summary.png',
        help='Output PNG path'
    )

    args = parser.parse_args()

    # Check input files exist
    if not args.tensor_stats.exists():
        print(f"Tensor stats not found: {args.tensor_stats}")
        print("Run 'python scripts/run_gradcam_debug.py' first to generate stats.")
        return 1

    if not args.cam_stats.exists():
        print(f"CAM stats not found: {args.cam_stats}")
        print("Run 'python scripts/run_gradcam_debug.py' first to generate stats.")
        return 1

    # Load data
    print(f"Loading tensor stats: {args.tensor_stats}")
    tensor_stats = load_json(args.tensor_stats)

    print(f"Loading CAM stats: {args.cam_stats}")
    cam_stats = load_json(args.cam_stats)

    # Render
    print("Rendering summary...")
    render_debug_summary(
        tensor_stats=tensor_stats,
        cam_stats=cam_stats,
        output_path=args.output,
    )

    print("Done!")
    return 0


if __name__ == '__main__':
    sys.exit(main())

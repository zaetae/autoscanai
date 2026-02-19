#!/usr/bin/env python3
"""
Generate Uncertainty Cards
==========================

Creates example uncertainty cards showing different confidence levels:
- High confidence (>90%)
- Medium confidence (70-90%)
- Low confidence (<70%)

Each card displays:
- MRI thumbnail
- Predicted class
- Confidence percentage
- Entropy value
- Reliability badge
- 1-line interpretation

Output:
    perf/uncertainty_card_high.png
    perf/uncertainty_card_medium.png
    perf/uncertainty_card_low.png

Usage:
    python scripts/generate_uncertainty_cards.py
    python scripts/generate_uncertainty_cards.py --output-dir demo_artifacts

Author: AutoScanAI Team
Date: February 2026
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image

# Project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def find_test_images() -> Dict[str, Path]:
    """Find sample test images for each class."""
    test_dir = ROOT / "data" / "Testing"
    images = {}

    if test_dir.exists():
        for class_dir in test_dir.iterdir():
            if class_dir.is_dir():
                for img_file in class_dir.glob("*.jpg"):
                    images[class_dir.name] = img_file
                    break

    return images


def get_prediction_for_image(image_path: Path, device: str = 'cpu') -> Dict:
    """Get model prediction for an image."""
    try:
        import torch
        from PIL import Image
        import torchvision.transforms as transforms
        from model_factory import load_model, get_checkpoint_path, BACKBONE

        # Load model
        ckpt_path = get_checkpoint_path(purpose='tumor_4class', backbone=BACKBONE)
        model, temperature, _ = load_model(
            checkpoint_path=ckpt_path,
            num_classes=4,
            device=device,
        )
        model.eval()
        temperature = temperature if temperature is not None else 1.0

        # Transform
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485], std=[0.229])
        ])

        img = Image.open(image_path).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(device)

        # Forward pass
        with torch.no_grad():
            output = model(img_tensor)
            scaled_output = output / temperature
            probs = torch.softmax(scaled_output, dim=1)

            confidence, predicted = torch.max(probs, 1)
            pred_class = predicted.item()
            conf_value = confidence.item()

            # Entropy
            entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=1).item()

        class_names = ['glioma', 'meningioma', 'pituitary', 'notumor']

        return {
            'class_idx': pred_class,
            'class_name': class_names[pred_class],
            'confidence': conf_value,
            'entropy': entropy,
            'all_probs': {name: float(probs[0, i]) for i, name in enumerate(class_names)},
        }

    except Exception as e:
        print(f"Error getting prediction: {e}")
        return None


def get_reliability_badge(confidence: float, entropy: float) -> Tuple[str, str, str]:
    """
    Determine reliability badge based on confidence and entropy.

    Returns:
        (badge_text, badge_color, description)
    """
    # High confidence, low entropy = reliable
    if confidence >= 0.90 and entropy < 0.5:
        return ("RELIABLE", "#16a34a", "High confidence, focused prediction")
    elif confidence >= 0.90 and entropy < 1.0:
        return ("RELIABLE", "#16a34a", "High confidence prediction")
    elif confidence >= 0.80 and entropy < 0.8:
        return ("LIKELY", "#65a30d", "Good confidence, verify if critical")
    elif confidence >= 0.70:
        return ("REVIEW", "#ca8a04", "Moderate confidence, expert review suggested")
    elif confidence >= 0.50:
        return ("UNCERTAIN", "#ea580c", "Low confidence, requires verification")
    else:
        return ("UNRELIABLE", "#dc2626", "Very low confidence, do not trust")


def get_interpretation(confidence: float, class_name: str, entropy: float) -> str:
    """Generate 1-line interpretation."""
    if confidence >= 0.90:
        return f"Model is highly confident this is {class_name}."
    elif confidence >= 0.80:
        return f"Model suggests {class_name} with good confidence."
    elif confidence >= 0.70:
        return f"Likely {class_name}, but consider differential diagnosis."
    elif confidence >= 0.50:
        return f"Uncertain - {class_name} is best guess, verify with expert."
    else:
        return f"Very uncertain - model cannot reliably classify this image."


def create_uncertainty_card(
    image_path: Optional[Path],
    prediction: Dict,
    output_path: Path,
    card_type: str = "high",  # high, medium, low
    figsize: Tuple[float, float] = (6, 4),
):
    """
    Create a single uncertainty card.

    Args:
        image_path: Path to MRI image (or None to use placeholder)
        prediction: Dict with class_name, confidence, entropy, all_probs
        output_path: Where to save the card
        card_type: 'high', 'medium', or 'low' confidence
        figsize: Figure size
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    # Extract prediction data
    class_name = prediction.get('class_name', 'unknown')
    confidence = prediction.get('confidence', 0)
    entropy = prediction.get('entropy', 0)
    all_probs = prediction.get('all_probs', {})

    # Get badge info
    badge_text, badge_color, badge_desc = get_reliability_badge(confidence, entropy)
    interpretation = get_interpretation(confidence, class_name, entropy)

    # Card background color based on confidence level
    if card_type == "high":
        bg_color = '#ecfdf5'  # Green tint
        border_color = '#16a34a'
        header_color = '#16a34a'
    elif card_type == "medium":
        bg_color = '#fefce8'  # Yellow tint
        border_color = '#ca8a04'
        header_color = '#ca8a04'
    else:  # low
        bg_color = '#fef2f2'  # Red tint
        border_color = '#dc2626'
        header_color = '#dc2626'

    # Main card background
    card = FancyBboxPatch(
        (0.02, 0.02), 0.96, 0.96,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=bg_color,
        edgecolor=border_color,
        linewidth=3,
        transform=ax.transAxes
    )
    ax.add_patch(card)

    # Header bar
    header = FancyBboxPatch(
        (0.02, 0.82), 0.96, 0.16,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor=header_color,
        edgecolor='none',
        transform=ax.transAxes
    )
    ax.add_patch(header)

    # Header text - Prediction
    ax.text(0.5, 0.92, f'Prediction: {class_name.upper()}',
            transform=ax.transAxes, fontsize=14, fontweight='bold',
            ha='center', va='center', color='white')

    ax.text(0.5, 0.85, f'{card_type.upper()} CONFIDENCE',
            transform=ax.transAxes, fontsize=9,
            ha='center', va='center', color='white', alpha=0.9)

    # === Left side: MRI thumbnail ===
    if image_path and image_path.exists():
        img = Image.open(image_path).convert('RGB')
        img_array = np.array(img)

        # Create thumbnail area
        thumb_size = 0.35
        thumb_x = 0.08
        thumb_y = 0.35

        # Draw border for thumbnail
        thumb_border = FancyBboxPatch(
            (thumb_x - 0.01, thumb_y - 0.01), thumb_size + 0.02, thumb_size + 0.02,
            boxstyle="round,pad=0.005,rounding_size=0.01",
            facecolor='white',
            edgecolor='#d1d5db',
            linewidth=1,
            transform=ax.transAxes
        )
        ax.add_patch(thumb_border)

        # Add image
        ax_img = fig.add_axes([thumb_x + 0.02, thumb_y + 0.02, thumb_size - 0.02, thumb_size - 0.02])
        ax_img.imshow(img_array, cmap='gray')
        ax_img.axis('off')
    else:
        # Placeholder
        thumb_x = 0.08
        thumb_y = 0.35
        thumb_size = 0.35
        placeholder = FancyBboxPatch(
            (thumb_x, thumb_y), thumb_size, thumb_size,
            boxstyle="round,pad=0.005,rounding_size=0.01",
            facecolor='#e5e7eb',
            edgecolor='#9ca3af',
            linewidth=1,
            transform=ax.transAxes
        )
        ax.add_patch(placeholder)
        ax.text(thumb_x + thumb_size/2, thumb_y + thumb_size/2, 'MRI\nImage',
                transform=ax.transAxes, fontsize=10, ha='center', va='center', color='#6b7280')

    # === Right side: Metrics ===
    metrics_x = 0.48

    # Confidence
    ax.text(metrics_x, 0.72, 'Confidence',
            transform=ax.transAxes, fontsize=9, color='#6b7280')

    # Confidence bar background
    bar_width = 0.42
    bar_height = 0.06
    bar_y = 0.64

    bar_bg = Rectangle(
        (metrics_x, bar_y), bar_width, bar_height,
        facecolor='#e5e7eb',
        edgecolor='none',
        transform=ax.transAxes
    )
    ax.add_patch(bar_bg)

    # Confidence bar fill
    conf_width = bar_width * confidence
    conf_color = header_color
    bar_fill = Rectangle(
        (metrics_x, bar_y), conf_width, bar_height,
        facecolor=conf_color,
        edgecolor='none',
        transform=ax.transAxes
    )
    ax.add_patch(bar_fill)

    # Confidence percentage
    ax.text(metrics_x + bar_width + 0.02, bar_y + bar_height/2, f'{confidence*100:.1f}%',
            transform=ax.transAxes, fontsize=11, fontweight='bold',
            ha='left', va='center', color=conf_color, family='monospace')

    # Entropy
    ax.text(metrics_x, 0.56, 'Entropy',
            transform=ax.transAxes, fontsize=9, color='#6b7280')

    entropy_color = '#16a34a' if entropy < 0.5 else '#ca8a04' if entropy < 1.0 else '#dc2626'
    ax.text(metrics_x + 0.12, 0.56, f'{entropy:.3f}',
            transform=ax.transAxes, fontsize=11, fontweight='bold',
            ha='left', va='center', color=entropy_color, family='monospace')

    # Reliability badge
    badge_y = 0.42
    badge_width = 0.28
    badge_height = 0.08

    badge_box = FancyBboxPatch(
        (metrics_x, badge_y), badge_width, badge_height,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor=badge_color,
        edgecolor='none',
        transform=ax.transAxes
    )
    ax.add_patch(badge_box)

    ax.text(metrics_x + badge_width/2, badge_y + badge_height/2, badge_text,
            transform=ax.transAxes, fontsize=10, fontweight='bold',
            ha='center', va='center', color='white')

    # === Bottom: Interpretation ===
    interp_box = FancyBboxPatch(
        (0.06, 0.08), 0.88, 0.18,
        boxstyle="round,pad=0.01,rounding_size=0.01",
        facecolor='white',
        edgecolor='#d1d5db',
        linewidth=1,
        transform=ax.transAxes
    )
    ax.add_patch(interp_box)

    ax.text(0.08, 0.22, 'Interpretation:',
            transform=ax.transAxes, fontsize=8, fontweight='bold', color='#374151')

    ax.text(0.08, 0.13, interpretation,
            transform=ax.transAxes, fontsize=9, color='#4b5563',
            wrap=True)

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    print(f"Saved: {output_path}")


def generate_sample_predictions() -> Dict[str, Dict]:
    """
    Generate or find sample predictions for each confidence level.
    """
    # Try to get real predictions from test images
    test_images = find_test_images()

    samples = {
        'high': {
            'class_name': 'glioma',
            'confidence': 0.967,
            'entropy': 0.142,
            'all_probs': {'glioma': 0.967, 'meningioma': 0.018, 'pituitary': 0.010, 'notumor': 0.005},
            'image_path': test_images.get('glioma'),
        },
        'medium': {
            'class_name': 'meningioma',
            'confidence': 0.743,
            'entropy': 0.687,
            'all_probs': {'glioma': 0.156, 'meningioma': 0.743, 'pituitary': 0.078, 'notumor': 0.023},
            'image_path': test_images.get('meningioma'),
        },
        'low': {
            'class_name': 'pituitary',
            'confidence': 0.412,
            'entropy': 1.284,
            'all_probs': {'glioma': 0.287, 'meningioma': 0.189, 'pituitary': 0.412, 'notumor': 0.112},
            'image_path': test_images.get('pituitary'),
        },
    }

    # Try to get real predictions if model is available
    try:
        for level, sample in samples.items():
            if sample['image_path'] and sample['image_path'].exists():
                pred = get_prediction_for_image(sample['image_path'])
                if pred:
                    # For demo, we want specific confidence levels
                    # So we'll use real image but keep the demo values
                    # unless the real prediction fits the category
                    if level == 'high' and pred['confidence'] >= 0.90:
                        sample.update(pred)
                    elif level == 'medium' and 0.70 <= pred['confidence'] < 0.90:
                        sample.update(pred)
                    elif level == 'low' and pred['confidence'] < 0.70:
                        sample.update(pred)
    except Exception as e:
        print(f"Using demo values (model not available): {e}")

    return samples


def main():
    parser = argparse.ArgumentParser(
        description='Generate uncertainty card PNGs'
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=ROOT / 'perf',
        help='Output directory for cards'
    )

    args = parser.parse_args()

    print("=" * 60)
    print("Generating Uncertainty Cards")
    print("=" * 60)

    # Get sample predictions
    samples = generate_sample_predictions()

    # Generate cards
    for level, sample in samples.items():
        output_path = args.output_dir / f'uncertainty_card_{level}.png'

        create_uncertainty_card(
            image_path=sample.get('image_path'),
            prediction=sample,
            output_path=output_path,
            card_type=level,
        )

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)
    print(f"\nOutput directory: {args.output_dir}")
    print("Generated cards:")
    print("  - uncertainty_card_high.png")
    print("  - uncertainty_card_medium.png")
    print("  - uncertainty_card_low.png")

    return 0


if __name__ == '__main__':
    sys.exit(main())

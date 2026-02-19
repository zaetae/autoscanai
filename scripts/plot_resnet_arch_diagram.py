#!/usr/bin/env python3
"""
Generate slide-friendly ResNet architecture comparison diagram.

Outputs: demo_artifacts/<timestamp>/arch/resnet18_vs_resnet50_blocks.png

Shows high-level building blocks with block counts and types.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_resnet_architecture(ax, model_name, block_counts, block_type, color_scheme):
    """
    Draw ResNet architecture as high-level blocks.

    Args:
        ax: Matplotlib axis
        model_name: 'ResNet-18' or 'ResNet-50'
        block_counts: List of block counts [layer1, layer2, layer3, layer4]
        block_type: 'BasicBlock' or 'Bottleneck'
        color_scheme: Dict with colors for different components
    """
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis('off')

    # Title
    ax.text(5, 11, model_name, ha='center', va='center',
           fontsize=18, fontweight='bold', color=color_scheme['title'])

    # Architecture blocks (vertical layout)
    y_start = 9.5
    block_height = 0.7
    block_width = 4
    x_center = 5

    # Define all blocks with their properties
    blocks = [
        {
            'name': 'Input',
            'detail': '224×224×1',
            'color': color_scheme['input'],
            'edge_color': '#333'
        },
        {
            'name': 'Stem',
            'detail': '7×7 conv, 64\nMaxPool 3×3',
            'color': color_scheme['stem'],
            'edge_color': '#333'
        },
        {
            'name': f'Layer 1',
            'detail': f'{block_counts[0]} × {block_type}\n64 channels',
            'color': color_scheme['layer1'],
            'edge_color': '#333',
            'count': block_counts[0]
        },
        {
            'name': f'Layer 2',
            'detail': f'{block_counts[1]} × {block_type}\n128 channels',
            'color': color_scheme['layer2'],
            'edge_color': '#333',
            'count': block_counts[1]
        },
        {
            'name': f'Layer 3',
            'detail': f'{block_counts[2]} × {block_type}\n256 channels',
            'color': color_scheme['layer3'],
            'edge_color': '#333',
            'count': block_counts[2]
        },
        {
            'name': f'Layer 4',
            'detail': f'{block_counts[3]} × {block_type}\n512 channels',
            'color': color_scheme['layer4'],
            'edge_color': '#333',
            'count': block_counts[3]
        },
        {
            'name': 'AvgPool',
            'detail': 'Global\n7×7→1×1',
            'color': color_scheme['pool'],
            'edge_color': '#333'
        },
        {
            'name': 'FC',
            'detail': '4 classes\n(Glioma, Meningioma,\nNo Tumor, Pituitary)',
            'color': color_scheme['fc'],
            'edge_color': '#333'
        }
    ]

    current_y = y_start

    for i, block in enumerate(blocks):
        # Draw block
        box = FancyBboxPatch(
            (x_center - block_width/2, current_y - block_height/2),
            block_width, block_height,
            boxstyle=f"round,pad=0.1",
            facecolor=block['color'],
            edgecolor=block['edge_color'],
            linewidth=2.5,
            alpha=0.9
        )
        ax.add_patch(box)

        # Add block name
        ax.text(x_center, current_y + 0.05, block['name'],
               ha='center', va='center',
               fontsize=11, fontweight='bold',
               color='#000')

        # Add block detail
        ax.text(x_center, current_y - 0.15, block['detail'],
               ha='center', va='center',
               fontsize=8, color='#333',
               linespacing=1.3)

        # Draw arrow to next block
        if i < len(blocks) - 1:
            arrow = FancyArrowPatch(
                (x_center, current_y - block_height/2 - 0.05),
                (x_center, current_y - block_height/2 - 0.45),
                arrowstyle='->,head_width=0.3,head_length=0.2',
                color='#555',
                linewidth=2.5,
                zorder=1
            )
            ax.add_patch(arrow)

        current_y -= block_height + 0.5

    # Add block type label at bottom
    total_blocks = sum(block_counts)
    block_label = f'Block Type: {block_type}\nTotal: {total_blocks} residual blocks'
    ax.text(x_center, current_y + 0.3, block_label,
           ha='center', va='center',
           fontsize=9, style='italic',
           color='#555',
           bbox=dict(boxstyle='round,pad=0.5', facecolor='#f0f0f0',
                    edgecolor='#ccc', alpha=0.8))


def create_comparison_diagram(output_path: Path):
    """Create side-by-side ResNet comparison diagram."""

    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 12))

    # Overall title
    fig.suptitle('ResNet Architecture Comparison: High-Level Building Blocks',
                fontsize=20, fontweight='bold', y=0.98)

    # Color schemes (slide-friendly, high contrast)
    colors_resnet18 = {
        'title': '#2563eb',  # Blue
        'input': '#dbeafe',
        'stem': '#bfdbfe',
        'layer1': '#93c5fd',
        'layer2': '#60a5fa',
        'layer3': '#3b82f6',
        'layer4': '#2563eb',
        'pool': '#1e40af',
        'fc': '#1e3a8a'
    }

    colors_resnet50 = {
        'title': '#dc2626',  # Red
        'input': '#fee2e2',
        'stem': '#fecaca',
        'layer1': '#fca5a5',
        'layer2': '#f87171',
        'layer3': '#ef4444',
        'layer4': '#dc2626',
        'pool': '#b91c1c',
        'fc': '#991b1b'
    }

    # ResNet-18
    draw_resnet_architecture(
        ax1,
        'ResNet-18',
        block_counts=[2, 2, 2, 2],
        block_type='BasicBlock',
        color_scheme=colors_resnet18
    )

    # ResNet-50
    draw_resnet_architecture(
        ax2,
        'ResNet-50',
        block_counts=[3, 4, 6, 3],
        block_type='Bottleneck',
        color_scheme=colors_resnet50
    )

    # Add legend explaining block types
    legend_elements = [
        mpatches.Patch(facecolor='#93c5fd', edgecolor='#333',
                      label='BasicBlock: [3×3, 3×3] convolutions'),
        mpatches.Patch(facecolor='#fca5a5', edgecolor='#333',
                      label='Bottleneck: [1×1, 3×3, 1×1] convolutions')
    ]

    fig.legend(handles=legend_elements, loc='lower center',
              ncol=2, fontsize=11, frameon=True,
              bbox_to_anchor=(0.5, 0.01))

    # Add summary text
    summary_text = (
        'ResNet-18: 8 residual blocks, ~11.2M parameters, ~15ms inference\n'
        'ResNet-50: 16 residual blocks, ~23.5M parameters, ~28ms inference'
    )
    fig.text(0.5, 0.05, summary_text,
            ha='center', fontsize=10, style='italic',
            color='#555',
            bbox=dict(boxstyle='round,pad=0.8', facecolor='white',
                     edgecolor='#ddd', alpha=0.9))

    plt.tight_layout(rect=[0, 0.08, 1, 0.96])

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight',
               facecolor='white', edgecolor='none')
    plt.close()

    print(f"✓ Generated: {output_path}")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Generate ResNet architecture comparison diagram',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/plot_resnet_arch_diagram.py
  python scripts/plot_resnet_arch_diagram.py --outdir my_demo
        """
    )
    parser.add_argument(
        '--outdir',
        type=str,
        default=None,
        help='Output directory (default: demo_artifacts/<timestamp>)'
    )

    args = parser.parse_args()

    # Determine output directory
    if args.outdir:
        base_dir = Path(args.outdir)
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        base_dir = Path('demo_artifacts') / timestamp

    # Create arch subdirectory
    arch_dir = base_dir / 'arch'
    arch_dir.mkdir(parents=True, exist_ok=True)

    # Output path
    output_path = arch_dir / 'resnet18_vs_resnet50_blocks.png'

    print("="*70)
    print("ResNet Architecture Diagram Generator")
    print("="*70)
    print(f"\nOutput: {output_path}")
    print("\nGenerating diagram...")

    try:
        create_comparison_diagram(output_path)

        print("\n" + "="*70)
        print("✅ Diagram generated successfully!")
        print("="*70)
        print(f"\nLocation: {output_path.absolute()}")
        print("\nDiagram features:")
        print("  • Side-by-side ResNet-18 vs ResNet-50 comparison")
        print("  • High-level building blocks (Stem → Layers → Pool → FC)")
        print("  • Block counts clearly labeled (2,2,2,2 vs 3,4,6,3)")
        print("  • BasicBlock vs Bottleneck types distinguished")
        print("  • Slide-friendly colors and layout")
        print("  • High resolution (300 DPI)")
        print("="*70)

        return 0

    except Exception as e:
        print(f"\n❌ Error generating diagram: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())

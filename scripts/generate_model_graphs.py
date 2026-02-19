#!/usr/bin/env python3
"""
Generate model computation graphs for ResNet-18 and ResNet-50.

Uses torchviz and/or torchview to create visual representations of the
model architectures. Falls back to block diagram if dependencies unavailable.

Outputs to: demo_artifacts/<timestamp>/arch/
  - resnet18_graph.png (torchviz)
  - resnet50_graph.png (torchviz)
  - resnet18_torchview.png (torchview)
  - resnet50_torchview.png (torchview)
  - resnet18_vs_resnet50_blocks.png (fallback/always generated)
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

# Check for required packages
HAVE_TORCH = False
HAVE_TORCHVIZ = False
HAVE_TORCHVIEW = False
HAVE_GRAPHVIZ = False

try:
    import torch
    import torch.nn as nn
    from torchvision.models import resnet18, resnet50
    HAVE_TORCH = True
except ImportError as e:
    print(f"Warning: PyTorch not available: {e}")

try:
    from torchviz import make_dot
    HAVE_TORCHVIZ = True
except ImportError:
    print("Warning: torchviz not available (pip install torchviz)")

try:
    from torchview import draw_graph
    HAVE_TORCHVIEW = True
except ImportError:
    print("Warning: torchview not available (pip install torchview)")

try:
    import graphviz
    # Check if dot binary is available
    import shutil
    if shutil.which('dot'):
        HAVE_GRAPHVIZ = True
    else:
        print("Warning: graphviz 'dot' binary not found in PATH")
except ImportError:
    print("Warning: graphviz not available (pip install graphviz)")


def create_resnet_grayscale(model_fn, num_classes=4):
    """
    Create a ResNet model modified for grayscale input (1 channel).

    Args:
        model_fn: torchvision model function (resnet18 or resnet50)
        num_classes: Number of output classes

    Returns:
        Modified ResNet model
    """
    model = model_fn(weights=None)

    # Modify first conv layer for grayscale input (1 channel instead of 3)
    original_conv1 = model.conv1
    model.conv1 = nn.Conv2d(
        1, 64, kernel_size=7, stride=2, padding=3, bias=False
    )
    # Initialize by averaging the original weights
    with torch.no_grad():
        model.conv1.weight = nn.Parameter(
            original_conv1.weight.mean(dim=1, keepdim=True)
        )

    # Modify final FC layer for custom number of classes
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model


def generate_torchviz_graph(model, model_name, input_size, output_path):
    """
    Generate computation graph using torchviz.

    Args:
        model: PyTorch model
        model_name: Name for labeling
        input_size: Input tensor size (B, C, H, W)
        output_path: Path to save the graph
    """
    print(f"  Generating torchviz graph for {model_name}...")

    model.eval()
    x = torch.randn(*input_size, requires_grad=True)

    # Forward pass
    y = model(x)

    # Create graph
    dot = make_dot(
        y,
        params=dict(model.named_parameters()),
        show_attrs=False,
        show_saved=False
    )

    # Set graph attributes for better visualization
    dot.attr(rankdir='TB')  # Top to bottom
    dot.attr('node', shape='box', style='filled', fillcolor='lightblue')

    # Add title
    dot.attr(label=f'{model_name} Computation Graph\\nInput: {input_size}')
    dot.attr(fontsize='16')

    # Render to file
    output_stem = str(output_path.with_suffix(''))
    dot.render(output_stem, format='png', cleanup=True)

    print(f"    ✓ Saved: {output_path}")
    return True


def generate_torchview_graph(model, model_name, input_size, output_path):
    """
    Generate model architecture visualization using torchview.

    Args:
        model: PyTorch model
        model_name: Name for labeling
        input_size: Input tensor size (B, C, H, W)
        output_path: Path to save the graph
    """
    print(f"  Generating torchview graph for {model_name}...")

    model.eval()

    # Generate graph using torchview
    model_graph = draw_graph(
        model,
        input_size=input_size,
        expand_nested=True,
        depth=4,  # Show up to 4 levels of nesting
        device='cpu'
    )

    # Save the graph
    model_graph.visual_graph.render(
        str(output_path.with_suffix('')),
        format='png',
        cleanup=True
    )

    print(f"    ✓ Saved: {output_path}")
    return True


def generate_block_diagram_fallback(output_dir):
    """
    Generate block diagram using matplotlib (fallback method).
    """
    print("  Generating block diagram fallback...")

    # Import the existing block diagram generator
    try:
        # Try to import from sibling script
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "plot_resnet_arch_diagram",
            Path(__file__).parent / "plot_resnet_arch_diagram.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        output_path = output_dir / 'resnet18_vs_resnet50_blocks.png'
        module.create_comparison_diagram(output_path)
        return True

    except Exception as e:
        print(f"    Warning: Could not generate block diagram: {e}")

        # Inline fallback
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(12, 8))
            ax.text(0.5, 0.5,
                   'ResNet Architecture Comparison\n\n'
                   'ResNet-18: [2,2,2,2] BasicBlocks (~11.2M params)\n'
                   'ResNet-50: [3,4,6,3] Bottlenecks (~23.5M params)\n\n'
                   'Stem → Layer1 → Layer2 → Layer3 → Layer4 → Pool → FC',
                   ha='center', va='center', fontsize=14,
                   bbox=dict(boxstyle='round', facecolor='wheat'))
            ax.axis('off')
            plt.savefig(output_dir / 'resnet18_vs_resnet50_blocks.png',
                       dpi=150, bbox_inches='tight')
            plt.close()
            print(f"    ✓ Saved: {output_dir / 'resnet18_vs_resnet50_blocks.png'}")
            return True
        except Exception as e2:
            print(f"    Error: {e2}")
            return False


def generate_model_summary(model, model_name, output_path):
    """
    Generate a text summary of model architecture.
    """
    print(f"  Generating model summary for {model_name}...")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Build summary
    summary_lines = [
        f"{'='*60}",
        f"{model_name} Architecture Summary",
        f"{'='*60}",
        f"",
        f"Input Shape: (1, 1, 224, 224) - Grayscale MRI",
        f"Output Shape: (1, 4) - 4 tumor classes",
        f"",
        f"Total Parameters: {total_params:,}",
        f"Trainable Parameters: {trainable_params:,}",
        f"",
        f"Layer Structure:",
        f"{'-'*40}",
    ]

    # Add layer info
    for name, module in model.named_children():
        if hasattr(module, 'weight'):
            shape = tuple(module.weight.shape)
            summary_lines.append(f"  {name}: {module.__class__.__name__} {shape}")
        elif hasattr(module, '__len__'):
            summary_lines.append(f"  {name}: {module.__class__.__name__} ({len(module)} blocks)")
        else:
            summary_lines.append(f"  {name}: {module.__class__.__name__}")

    summary_lines.extend([
        f"",
        f"{'='*60}",
    ])

    # Save summary
    with open(output_path, 'w') as f:
        f.write('\n'.join(summary_lines))

    print(f"    ✓ Saved: {output_path}")
    return True


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Generate ResNet model computation graphs',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/generate_model_graphs.py
  python scripts/generate_model_graphs.py --outdir my_demo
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

    print("="*70)
    print("ResNet Model Graph Generator")
    print("="*70)
    print(f"\nOutput directory: {arch_dir}")
    print(f"\nDependency status:")
    print(f"  PyTorch:   {'✓' if HAVE_TORCH else '✗'}")
    print(f"  torchviz:  {'✓' if HAVE_TORCHVIZ else '✗'}")
    print(f"  torchview: {'✓' if HAVE_TORCHVIEW else '✗'}")
    print(f"  graphviz:  {'✓' if HAVE_GRAPHVIZ else '✗'}")

    if not HAVE_TORCH:
        print("\n❌ PyTorch is required. Install with: pip install torch torchvision")
        return 1

    generated_files = []
    input_size = (1, 1, 224, 224)  # Batch, Channels, Height, Width

    # Create models
    print("\n[1/5] Creating models...")
    resnet18_model = create_resnet_grayscale(resnet18, num_classes=4)
    resnet50_model = create_resnet_grayscale(resnet50, num_classes=4)
    print("  ✓ ResNet-18 (grayscale, 4 classes)")
    print("  ✓ ResNet-50 (grayscale, 4 classes)")

    # Generate torchviz graphs
    print("\n[2/5] Generating torchviz graphs...")
    if HAVE_TORCHVIZ and HAVE_GRAPHVIZ:
        try:
            generate_torchviz_graph(
                resnet18_model, 'ResNet-18',
                input_size, arch_dir / 'resnet18_torchviz.png'
            )
            generated_files.append('resnet18_torchviz.png')
        except Exception as e:
            print(f"    Warning: torchviz failed for ResNet-18: {e}")

        try:
            generate_torchviz_graph(
                resnet50_model, 'ResNet-50',
                input_size, arch_dir / 'resnet50_torchviz.png'
            )
            generated_files.append('resnet50_torchviz.png')
        except Exception as e:
            print(f"    Warning: torchviz failed for ResNet-50: {e}")
    else:
        print("  ⚠ Skipping torchviz (missing dependencies)")

    # Generate torchview graphs
    print("\n[3/5] Generating torchview graphs...")
    if HAVE_TORCHVIEW and HAVE_GRAPHVIZ:
        try:
            generate_torchview_graph(
                resnet18_model, 'ResNet-18',
                input_size, arch_dir / 'resnet18_torchview.png'
            )
            generated_files.append('resnet18_torchview.png')
        except Exception as e:
            print(f"    Warning: torchview failed for ResNet-18: {e}")

        try:
            generate_torchview_graph(
                resnet50_model, 'ResNet-50',
                input_size, arch_dir / 'resnet50_torchview.png'
            )
            generated_files.append('resnet50_torchview.png')
        except Exception as e:
            print(f"    Warning: torchview failed for ResNet-50: {e}")
    else:
        print("  ⚠ Skipping torchview (missing dependencies)")

    # Generate block diagram (always)
    print("\n[4/5] Generating block diagram...")
    if generate_block_diagram_fallback(arch_dir):
        generated_files.append('resnet18_vs_resnet50_blocks.png')

    # Generate text summaries
    print("\n[5/5] Generating model summaries...")
    generate_model_summary(resnet18_model, 'ResNet-18', arch_dir / 'resnet18_summary.txt')
    generate_model_summary(resnet50_model, 'ResNet-50', arch_dir / 'resnet50_summary.txt')
    generated_files.extend(['resnet18_summary.txt', 'resnet50_summary.txt'])

    # Summary
    print("\n" + "="*70)
    print("✅ Generation complete!")
    print("="*70)
    print(f"\nOutput directory: {arch_dir.absolute()}")
    print(f"\nGenerated files ({len(generated_files)}):")
    for f in generated_files:
        fpath = arch_dir / f
        if fpath.exists():
            size = fpath.stat().st_size / 1024
            print(f"  ✓ {f} ({size:.1f} KB)")
        else:
            print(f"  ✗ {f} (not created)")

    if not (HAVE_TORCHVIZ and HAVE_TORCHVIEW and HAVE_GRAPHVIZ):
        print("\n⚠ Some visualizations were skipped due to missing dependencies.")
        print("  To generate all graphs, install:")
        print("    pip install torchviz torchview graphviz")
        print("    conda install graphviz  # For the 'dot' binary")

    print("="*70)
    return 0


if __name__ == '__main__':
    sys.exit(main())

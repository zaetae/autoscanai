#!/usr/bin/env python3
"""
CAM Target Layer Utilities for AutoScanAI
==========================================

Provides utilities for selecting and configuring GradCAM target layers:
- List all conv layers in a model
- Auto-detect the last conv layer (default for GradCAM)
- Configurable CAM_TARGET_LAYER via environment variable
- Get target layer by name or auto-pick

Conv Layers Summary:
--------------------
ResNet18 (20 conv layers):
  - layer4.1.conv2: Last conv, 512 channels, 3x3 kernel (RECOMMENDED)
  - layer4[-1]: Last block in layer4 (default pytorch-grad-cam)

ResNet50 (53 conv layers):
  - layer4.2.conv3: Last conv, 2048 channels, 1x1 kernel
  - layer4.2.conv2: Last 3x3 conv, 512 channels (better spatial resolution)
  - layer4[-1]: Last block in layer4 (default pytorch-grad-cam)

Usage:
    from cam_layer_utils import get_cam_target_layer, auto_pick_last_conv, list_conv_layers

    # Auto-detect last conv
    target_layer = auto_pick_last_conv(model)

    # Get configured or auto-detected layer
    target_layer, layer_name = get_cam_target_layer(model)

    # List all conv layers
    layers = list_conv_layers(model)

Environment Variables:
    AUTOSCANAI_CAM_TARGET_LAYER: Override target layer name (e.g., "layer4.1.conv2")

Author: AutoScanAI Team
Date: January 2025
"""

import os
import logging
from typing import List, Tuple, Optional, Dict, Any, Union

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# =============================================================================
# CONV LAYER LISTING
# =============================================================================

def list_conv_layers(model: nn.Module, include_info: bool = True) -> List[Dict[str, Any]]:
    """
    List all Conv2d layers in a model.

    Args:
        model: PyTorch model
        include_info: Include channel and kernel info

    Returns:
        List of dicts with layer info: name, type, in_channels, out_channels, kernel_size
    """
    layers = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            layer_info = {'name': name, 'type': 'Conv2d'}
            if include_info:
                layer_info.update({
                    'in_channels': module.in_channels,
                    'out_channels': module.out_channels,
                    'kernel_size': module.kernel_size,
                    'stride': module.stride,
                    'padding': module.padding,
                })
            layers.append(layer_info)
    return layers


def print_conv_layers(model: nn.Module, model_name: str = "Model"):
    """Print all conv layers in a formatted table."""
    layers = list_conv_layers(model)
    print(f"\n{'=' * 70}")
    print(f"{model_name} CONV LAYERS ({len(layers)} total)")
    print(f"{'=' * 70}")
    print(f"{'#':<3} {'Layer Name':<35} {'Out Ch':<8} {'Kernel':<12}")
    print(f"{'-' * 70}")
    for i, layer in enumerate(layers):
        kernel = f"{layer['kernel_size'][0]}x{layer['kernel_size'][1]}"
        print(f"{i+1:<3} {layer['name']:<35} {layer['out_channels']:<8} {kernel:<12}")
    print(f"{'=' * 70}\n")


# =============================================================================
# AUTO LAYER DETECTION
# =============================================================================

def auto_pick_last_conv(model: nn.Module) -> Tuple[nn.Module, str]:
    """
    Automatically pick the last Conv2d layer in the model.

    This is typically the best layer for GradCAM as it has:
    - The most semantic information
    - The highest-level features before classification

    Args:
        model: PyTorch model

    Returns:
        Tuple of (layer_module, layer_name)
    """
    last_conv = None
    last_conv_name = None

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
            last_conv_name = name

    if last_conv is None:
        raise ValueError("No Conv2d layers found in model")

    return last_conv, last_conv_name


def auto_pick_last_block(model: nn.Module) -> Tuple[nn.Module, str]:
    """
    Automatically pick the last block in layer4 (ResNet convention).

    This is the default behavior of pytorch-grad-cam for ResNet models.
    Returns the entire block which contains multiple conv layers.

    Args:
        model: PyTorch model (should be ResNet-like)

    Returns:
        Tuple of (layer_module, layer_name)
    """
    if hasattr(model, 'layer4'):
        # ResNet-style model
        last_block = model.layer4[-1]
        # Determine block index
        num_blocks = len(model.layer4)
        layer_name = f"layer4.{num_blocks - 1}"
        return last_block, layer_name
    else:
        # Fall back to last conv
        return auto_pick_last_conv(model)


def get_layer_by_name(model: nn.Module, layer_name: str) -> nn.Module:
    """
    Get a layer from a model by its name.

    Args:
        model: PyTorch model
        layer_name: Dot-separated layer name (e.g., "layer4.1.conv2")

    Returns:
        The requested layer module

    Raises:
        ValueError: If layer not found
    """
    parts = layer_name.split('.')
    module = model

    for part in parts:
        if part.isdigit():
            module = module[int(part)]
        elif hasattr(module, part):
            module = getattr(module, part)
        else:
            raise ValueError(f"Layer '{layer_name}' not found in model (failed at '{part}')")

    return module


# =============================================================================
# CONFIGURABLE TARGET LAYER
# =============================================================================

# Default target layers for known backbones
DEFAULT_TARGET_LAYERS = {
    'resnet18': 'layer4.1.conv2',  # Last 3x3 conv, 512 channels
    'resnet50': 'layer4.2.conv2',  # Last 3x3 conv, 512 channels (better than 1x1)
    'resnet34': 'layer4.2.conv2',
    'resnet101': 'layer4.2.conv2',
    'resnet152': 'layer4.2.conv2',
}

# Environment variable for override
CAM_TARGET_LAYER_ENV = 'AUTOSCANAI_CAM_TARGET_LAYER'


def get_cam_target_layer_config() -> Optional[str]:
    """Get CAM target layer from environment variable."""
    return os.environ.get(CAM_TARGET_LAYER_ENV, None)


def get_cam_target_layer(
    model: nn.Module,
    backbone: Optional[str] = None,
    layer_name: Optional[str] = None,
    use_block: bool = True,
) -> Tuple[nn.Module, str]:
    """
    Get the target layer for GradCAM.

    Priority:
    1. Explicit layer_name parameter
    2. Environment variable AUTOSCANAI_CAM_TARGET_LAYER
    3. Default for known backbone
    4. Auto-detect last block (use_block=True) or last conv

    Args:
        model: PyTorch model
        backbone: Backbone name (e.g., 'resnet18') for default lookup
        layer_name: Explicit layer name to use
        use_block: If True and auto-detecting, use last block; else last conv

    Returns:
        Tuple of (layer_module, layer_name)
    """
    # Priority 1: Explicit parameter
    if layer_name is not None:
        layer = get_layer_by_name(model, layer_name)
        logger.info(f"CAM target layer (explicit): {layer_name}")
        return layer, layer_name

    # Priority 2: Environment variable
    env_layer = get_cam_target_layer_config()
    if env_layer is not None:
        try:
            layer = get_layer_by_name(model, env_layer)
            logger.info(f"CAM target layer (env): {env_layer}")
            return layer, env_layer
        except ValueError as e:
            logger.warning(f"Invalid CAM_TARGET_LAYER env var: {e}, falling back to auto")

    # Priority 3: Default for backbone
    if backbone is not None and backbone.lower() in DEFAULT_TARGET_LAYERS:
        default_name = DEFAULT_TARGET_LAYERS[backbone.lower()]
        try:
            layer = get_layer_by_name(model, default_name)
            logger.info(f"CAM target layer (default for {backbone}): {default_name}")
            return layer, default_name
        except ValueError:
            logger.warning(f"Default layer {default_name} not found, falling back to auto")

    # Priority 4: Auto-detect
    if use_block:
        layer, name = auto_pick_last_block(model)
        logger.info(f"CAM target layer (auto-block): {name}")
    else:
        layer, name = auto_pick_last_conv(model)
        logger.info(f"CAM target layer (auto-conv): {name}")

    return layer, name


# =============================================================================
# LAYER INFO FOR JSON OUTPUT
# =============================================================================

def get_cam_layer_info(
    model: nn.Module,
    layer_name: str,
) -> Dict[str, Any]:
    """
    Get detailed info about a CAM target layer for JSON output.

    Args:
        model: PyTorch model
        layer_name: Name of the target layer

    Returns:
        Dict with layer info for JSON serialization
    """
    try:
        layer = get_layer_by_name(model, layer_name)
    except ValueError:
        return {
            'layer_name': layer_name,
            'error': 'Layer not found',
        }

    info = {
        'layer_name': layer_name,
        'layer_type': layer.__class__.__name__,
    }

    # Add Conv2d specific info
    if isinstance(layer, nn.Conv2d):
        info.update({
            'in_channels': layer.in_channels,
            'out_channels': layer.out_channels,
            'kernel_size': list(layer.kernel_size),
            'stride': list(layer.stride),
        })
    # Add Sequential/Block info
    elif isinstance(layer, nn.Sequential) or hasattr(layer, 'conv1'):
        # Count conv layers in block
        num_convs = sum(1 for m in layer.modules() if isinstance(m, nn.Conv2d))
        info['num_conv_layers'] = num_convs
        # Get output channels from last conv
        for name, m in reversed(list(layer.named_modules())):
            if isinstance(m, nn.Conv2d):
                info['output_channels'] = m.out_channels
                break

    return info


# =============================================================================
# CLI
# =============================================================================

def main():
    """CLI to list conv layers for ResNet backbones."""
    import argparse
    from torchvision import models

    parser = argparse.ArgumentParser(description="List conv layers for CAM target selection")
    parser.add_argument("--backbone", type=str, default="resnet18",
                       choices=["resnet18", "resnet34", "resnet50", "resnet101"],
                       help="Backbone to inspect")
    parser.add_argument("--json", action="store_true",
                       help="Output as JSON")

    args = parser.parse_args()

    # Load model
    model_fn = getattr(models, args.backbone)
    model = model_fn(weights=None)

    if args.json:
        import json
        layers = list_conv_layers(model)
        output = {
            'backbone': args.backbone,
            'num_conv_layers': len(layers),
            'default_target': DEFAULT_TARGET_LAYERS.get(args.backbone, 'auto'),
            'layers': layers,
        }
        print(json.dumps(output, indent=2))
    else:
        print_conv_layers(model, args.backbone.upper())

        # Show recommended
        print(f"Default CAM target layer: {DEFAULT_TARGET_LAYERS.get(args.backbone, 'auto')}")

        # Auto-detect
        layer, name = auto_pick_last_conv(model)
        print(f"Auto-detected last conv: {name}")

        block_layer, block_name = auto_pick_last_block(model)
        print(f"Auto-detected last block: {block_name}")


if __name__ == "__main__":
    main()

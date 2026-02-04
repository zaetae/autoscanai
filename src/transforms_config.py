#!/usr/bin/env python3
"""
Centralized Transforms Configuration for AutoScanAI
=====================================================

Single source of truth for all image transforms used in training and inference.
Ensures consistency between training and inference normalization.

Usage:
    from src.transforms_config import get_transforms, NORMALIZE_MEAN, NORMALIZE_STD

    # Inference transforms
    transform = get_transforms(mode='inference')

    # Training transforms (with augmentation)
    transform = get_transforms(mode='train')

    # Validation transforms (no augmentation)
    transform = get_transforms(mode='val')

    # Custom augmentation config
    transform = get_transforms(
        mode='train',
        augmentation_config={
            'random_crop': True,
            'horizontal_flip': True,
            'rotation_degrees': 15,
            'color_jitter': True,
            'gaussian_noise': True,
        }
    )

Environment Variables:
    AUTOSCANAI_IMG_SIZE: Override default image size (default: 224)

Author: AutoScanAI Team
Date: January 2025
"""

import os
from typing import Dict, Any, Optional, List, Literal, Union
import torch
import torchvision.transforms as T

# =============================================================================
# NORMALIZATION CONSTANTS - SINGLE SOURCE OF TRUTH
# =============================================================================

# ImageNet-style normalization for grayscale (single channel)
# Using ImageNet grayscale approximation: mean of RGB means, mean of RGB stds
NORMALIZE_MEAN_GRAY = [0.485]
NORMALIZE_STD_GRAY = [0.229]

# Full ImageNet normalization for RGB
NORMALIZE_MEAN_RGB = [0.485, 0.456, 0.406]
NORMALIZE_STD_RGB = [0.229, 0.224, 0.225]

# Default for AutoScanAI (grayscale MRI)
NORMALIZE_MEAN = NORMALIZE_MEAN_GRAY
NORMALIZE_STD = NORMALIZE_STD_GRAY

# Default image size
DEFAULT_IMG_SIZE = 224


def get_img_size() -> int:
    """Get configured image size from environment or default."""
    return int(os.environ.get('AUTOSCANAI_IMG_SIZE', DEFAULT_IMG_SIZE))


IMG_SIZE = get_img_size()


# =============================================================================
# CUSTOM AUGMENTATIONS
# =============================================================================

class RandomGaussianNoise:
    """Add random Gaussian noise to tensor."""

    def __init__(self, p: float = 0.5, std: float = 0.05):
        """
        Args:
            p: Probability of applying noise
            std: Standard deviation of Gaussian noise
        """
        self.p = p
        self.std = std

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() < self.p:
            noise = torch.randn_like(x) * self.std
            x = x + noise
            x = torch.clamp(x, 0, 1)
        return x

    def __repr__(self):
        return f"RandomGaussianNoise(p={self.p}, std={self.std})"


class RandomMotionBlur:
    """Simulate motion artifacts in MRI."""

    def __init__(self, p: float = 0.3, kernel_size: int = 7):
        self.p = p
        self.kernel_size = kernel_size

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() < self.p:
            kernel = torch.ones(1, 1, self.kernel_size, 1) / self.kernel_size
            img_padded = torch.nn.functional.pad(
                img.unsqueeze(0),
                (0, 0, self.kernel_size // 2, self.kernel_size // 2),
                mode='reflect'
            )
            img = torch.nn.functional.conv2d(img_padded, kernel, padding=0).squeeze(0)
        return img

    def __repr__(self):
        return f"RandomMotionBlur(p={self.p}, kernel_size={self.kernel_size})"


# =============================================================================
# DEFAULT AUGMENTATION CONFIGS
# =============================================================================

# Minimal augmentation (horizontal flip only)
AUGMENTATION_MINIMAL = {
    'horizontal_flip': True,
    'horizontal_flip_p': 0.5,
}

# Standard augmentation
AUGMENTATION_STANDARD = {
    'horizontal_flip': True,
    'horizontal_flip_p': 0.5,
    'random_crop': True,
    'crop_scale': (0.9, 1.0),
    'crop_ratio': (0.95, 1.05),
}

# Strong augmentation (for better generalization)
AUGMENTATION_STRONG = {
    'horizontal_flip': True,
    'horizontal_flip_p': 0.5,
    'random_crop': True,
    'crop_scale': (0.85, 1.0),
    'crop_ratio': (0.95, 1.05),
    'rotation_degrees': 15,
    'color_jitter': True,
    'brightness': 0.2,
    'contrast': 0.2,
    'gaussian_noise': True,
    'noise_std': 0.05,
    'noise_p': 0.3,
}

# Noise-focused augmentation (for robustness training)
AUGMENTATION_NOISE = {
    'horizontal_flip': True,
    'horizontal_flip_p': 0.5,
    'gaussian_noise': True,
    'noise_std': 0.05,
    'noise_p': 0.7,
}


# =============================================================================
# TRANSFORM FACTORY
# =============================================================================

TransformMode = Literal['train', 'val', 'inference', 'test']


def get_transforms(
    mode: TransformMode = 'inference',
    img_size: Optional[int] = None,
    grayscale: bool = True,
    augmentation_config: Optional[Dict[str, Any]] = None,
) -> T.Compose:
    """
    Get transforms for training or inference.

    This is the SINGLE SOURCE OF TRUTH for all transforms in AutoScanAI.
    Always use this function instead of defining transforms inline.

    Args:
        mode: 'train', 'val', 'inference', or 'test'
            - 'train': Apply augmentations
            - 'val'/'test'/'inference': No augmentations, just resize and normalize

        img_size: Target image size (default: IMG_SIZE from config)

        grayscale: Whether input is grayscale (default: True for MRI)

        augmentation_config: Dict of augmentation options for 'train' mode:
            - horizontal_flip: bool (default: True)
            - horizontal_flip_p: float (default: 0.5)
            - random_crop: bool (default: False)
            - crop_scale: tuple (default: (0.9, 1.0))
            - crop_ratio: tuple (default: (0.95, 1.05))
            - rotation_degrees: int (default: 0, disabled)
            - color_jitter: bool (default: False)
            - brightness: float (default: 0.2)
            - contrast: float (default: 0.2)
            - gaussian_noise: bool (default: False)
            - noise_std: float (default: 0.05)
            - noise_p: float (default: 0.3)
            - motion_blur: bool (default: False)
            - motion_blur_p: float (default: 0.3)

    Returns:
        torchvision.transforms.Compose pipeline
    """
    img_size = img_size or IMG_SIZE
    transforms_list = []

    # Grayscale conversion
    if grayscale:
        transforms_list.append(T.Grayscale(num_output_channels=1))
        mean = NORMALIZE_MEAN_GRAY
        std = NORMALIZE_STD_GRAY
    else:
        mean = NORMALIZE_MEAN_RGB
        std = NORMALIZE_STD_RGB

    # Mode-specific transforms
    if mode == 'train' and augmentation_config is not None:
        cfg = augmentation_config

        # Resize or RandomResizedCrop
        if cfg.get('random_crop', False):
            scale = cfg.get('crop_scale', (0.9, 1.0))
            ratio = cfg.get('crop_ratio', (0.95, 1.05))
            transforms_list.append(T.RandomResizedCrop(img_size, scale=scale, ratio=ratio))
        else:
            transforms_list.append(T.Resize((img_size, img_size)))

        # Random rotation
        if cfg.get('rotation_degrees', 0) > 0:
            transforms_list.append(T.RandomRotation(cfg['rotation_degrees']))

        # Horizontal flip
        if cfg.get('horizontal_flip', True):
            p = cfg.get('horizontal_flip_p', 0.5)
            transforms_list.append(T.RandomHorizontalFlip(p=p))

        # Color jitter (brightness/contrast)
        if cfg.get('color_jitter', False):
            brightness = cfg.get('brightness', 0.2)
            contrast = cfg.get('contrast', 0.2)
            transforms_list.append(T.ColorJitter(brightness=brightness, contrast=contrast))

        # ToTensor
        transforms_list.append(T.ToTensor())

        # Gaussian noise (after ToTensor, before Normalize)
        if cfg.get('gaussian_noise', False):
            noise_std = cfg.get('noise_std', 0.05)
            noise_p = cfg.get('noise_p', 0.3)
            transforms_list.append(RandomGaussianNoise(p=noise_p, std=noise_std))

        # Motion blur (after ToTensor)
        if cfg.get('motion_blur', False):
            motion_p = cfg.get('motion_blur_p', 0.3)
            transforms_list.append(RandomMotionBlur(p=motion_p))

    else:
        # Validation/Inference: just resize
        transforms_list.append(T.Resize((img_size, img_size)))
        transforms_list.append(T.ToTensor())

    # Normalize (ALWAYS at the end, ALWAYS the same values)
    transforms_list.append(T.Normalize(mean=mean, std=std))

    return T.Compose(transforms_list)


def get_train_transforms(
    img_size: Optional[int] = None,
    preset: Literal['minimal', 'standard', 'strong', 'noise'] = 'standard',
    custom_config: Optional[Dict[str, Any]] = None,
) -> T.Compose:
    """
    Convenience function for getting training transforms.

    Args:
        img_size: Target image size
        preset: Augmentation preset ('minimal', 'standard', 'strong', 'noise')
        custom_config: Override preset with custom config

    Returns:
        Training transforms
    """
    presets = {
        'minimal': AUGMENTATION_MINIMAL,
        'standard': AUGMENTATION_STANDARD,
        'strong': AUGMENTATION_STRONG,
        'noise': AUGMENTATION_NOISE,
    }

    config = presets.get(preset, AUGMENTATION_STANDARD).copy()
    if custom_config:
        config.update(custom_config)

    return get_transforms(mode='train', img_size=img_size, augmentation_config=config)


def get_val_transforms(img_size: Optional[int] = None) -> T.Compose:
    """Convenience function for validation/test transforms."""
    return get_transforms(mode='val', img_size=img_size)


def get_inference_transforms(img_size: Optional[int] = None) -> T.Compose:
    """Convenience function for inference transforms."""
    return get_transforms(mode='inference', img_size=img_size)


# =============================================================================
# VALIDATION
# =============================================================================

def validate_normalization_consistency() -> Dict[str, Any]:
    """
    Validate that all transform modes use consistent normalization.

    Returns:
        Dict with validation results
    """
    results = {
        'consistent': True,
        'mean': NORMALIZE_MEAN_GRAY,
        'std': NORMALIZE_STD_GRAY,
        'modes_checked': [],
        'errors': [],
    }

    for mode in ['train', 'val', 'inference', 'test']:
        aug_config = AUGMENTATION_STANDARD if mode == 'train' else None
        transforms = get_transforms(mode=mode, augmentation_config=aug_config)

        # Find Normalize transform
        normalize_found = False
        for t in transforms.transforms:
            if isinstance(t, T.Normalize):
                normalize_found = True
                if list(t.mean) != NORMALIZE_MEAN_GRAY or list(t.std) != NORMALIZE_STD_GRAY:
                    results['consistent'] = False
                    results['errors'].append(
                        f"Mode '{mode}': mean={list(t.mean)}, std={list(t.std)} "
                        f"(expected mean={NORMALIZE_MEAN_GRAY}, std={NORMALIZE_STD_GRAY})"
                    )
                break

        if not normalize_found:
            results['consistent'] = False
            results['errors'].append(f"Mode '{mode}': Normalize transform not found")

        results['modes_checked'].append(mode)

    return results


def print_transform_summary():
    """Print a summary of all transform configurations."""
    print("\n" + "=" * 70)
    print("AUTOSCANAI TRANSFORM CONFIGURATION")
    print("=" * 70)

    print(f"\nNormalization Constants:")
    print(f"  Grayscale: mean={NORMALIZE_MEAN_GRAY}, std={NORMALIZE_STD_GRAY}")
    print(f"  RGB:       mean={NORMALIZE_MEAN_RGB}, std={NORMALIZE_STD_RGB}")
    print(f"  Image size: {IMG_SIZE}")

    print(f"\nInference Transforms:")
    for t in get_inference_transforms().transforms:
        print(f"  - {t}")

    print(f"\nTraining Transforms (standard):")
    for t in get_train_transforms(preset='standard').transforms:
        print(f"  - {t}")

    print(f"\nTraining Transforms (strong):")
    for t in get_train_transforms(preset='strong').transforms:
        print(f"  - {t}")

    # Validate consistency
    validation = validate_normalization_consistency()
    print(f"\nNormalization Consistency: {'PASS' if validation['consistent'] else 'FAIL'}")
    if validation['errors']:
        for err in validation['errors']:
            print(f"  ERROR: {err}")

    print("=" * 70 + "\n")


# =============================================================================
# MODULE EXPORTS
# =============================================================================

__all__ = [
    # Constants
    'NORMALIZE_MEAN',
    'NORMALIZE_STD',
    'NORMALIZE_MEAN_GRAY',
    'NORMALIZE_STD_GRAY',
    'NORMALIZE_MEAN_RGB',
    'NORMALIZE_STD_RGB',
    'IMG_SIZE',
    'DEFAULT_IMG_SIZE',
    # Augmentation presets
    'AUGMENTATION_MINIMAL',
    'AUGMENTATION_STANDARD',
    'AUGMENTATION_STRONG',
    'AUGMENTATION_NOISE',
    # Custom transforms
    'RandomGaussianNoise',
    'RandomMotionBlur',
    # Factory functions
    'get_transforms',
    'get_train_transforms',
    'get_val_transforms',
    'get_inference_transforms',
    # Validation
    'validate_normalization_consistency',
    'print_transform_summary',
]


if __name__ == "__main__":
    print_transform_summary()

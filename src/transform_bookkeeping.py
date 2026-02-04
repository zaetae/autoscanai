#!/usr/bin/env python3
"""
Transform Bookkeeping for CAM Alignment
========================================

Records all spatial operations during preprocessing and provides functions
to invert them for accurate CAM-to-original mapping.

Key Problem:
    When preprocessing an image for the model (e.g., resize 512->224),
    the CAM is computed at feature map resolution (e.g., 7x7) and upsampled
    to model input size (224x224). To overlay on the original image (512x512),
    we need to accurately map the CAM coordinates back.

Solution:
    1. Record all spatial ops during preprocessing
    2. Provide inverse_transform_cam() to map CAM back to original coordinates
    3. Ensure overlay aligns perfectly with original image

Usage:
    from transform_bookkeeping import TransformRecord, preprocess_with_record, inverse_transform_cam

    # Preprocess and record transforms
    tensor, record = preprocess_with_record(pil_image, target_size=224)

    # After GradCAM generation, map CAM to original size
    cam_original = inverse_transform_cam(cam_model_size, record)

Author: AutoScanAI Team
"""

from dataclasses import dataclass, field
from typing import Tuple, Optional, List, Dict, Any
import numpy as np
from PIL import Image


@dataclass
class SpatialOp:
    """
    Record of a single spatial operation.

    Attributes:
        op_type: Type of operation ('resize', 'crop', 'pad', 'flip', 'rotate')
        input_size: (H, W) before operation
        output_size: (H, W) after operation
        params: Operation-specific parameters
    """
    op_type: str
    input_size: Tuple[int, int]  # (H, W)
    output_size: Tuple[int, int]  # (H, W)
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'op_type': self.op_type,
            'input_size': list(self.input_size),
            'output_size': list(self.output_size),
            'params': self.params,
        }


@dataclass
class TransformRecord:
    """
    Complete record of all spatial transformations applied during preprocessing.

    This enables accurate inverse mapping from model space back to original space.
    """
    original_size: Tuple[int, int]  # (H, W) of original image
    model_input_size: Tuple[int, int]  # (H, W) of model input
    ops: List[SpatialOp] = field(default_factory=list)

    def add_op(
        self,
        op_type: str,
        input_size: Tuple[int, int],
        output_size: Tuple[int, int],
        **params
    ):
        """Add a spatial operation to the record."""
        self.ops.append(SpatialOp(
            op_type=op_type,
            input_size=input_size,
            output_size=output_size,
            params=params
        ))

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dict."""
        return {
            'original_size': list(self.original_size),
            'model_input_size': list(self.model_input_size),
            'ops': [op.to_dict() for op in self.ops],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'TransformRecord':
        """Create from dict."""
        record = cls(
            original_size=tuple(d['original_size']),
            model_input_size=tuple(d['model_input_size']),
        )
        for op_dict in d.get('ops', []):
            record.add_op(
                op_type=op_dict['op_type'],
                input_size=tuple(op_dict['input_size']),
                output_size=tuple(op_dict['output_size']),
                **op_dict.get('params', {})
            )
        return record

    def get_scale_factors(self) -> Tuple[float, float]:
        """
        Get overall scale factors (scale_h, scale_w) from original to model input.

        Returns:
            (scale_h, scale_w) where model_size = original_size * scale
        """
        orig_h, orig_w = self.original_size
        model_h, model_w = self.model_input_size

        scale_h = model_h / orig_h
        scale_w = model_w / orig_w

        return scale_h, scale_w

    def get_inverse_scale_factors(self) -> Tuple[float, float]:
        """
        Get inverse scale factors for mapping from model space to original space.

        Returns:
            (inv_scale_h, inv_scale_w) where original_size = model_size * inv_scale
        """
        scale_h, scale_w = self.get_scale_factors()
        return 1.0 / scale_h, 1.0 / scale_w


def preprocess_with_record(
    image: Image.Image,
    target_size: int = 224,
    grayscale: bool = True,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
    pad: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[np.ndarray, TransformRecord]:
    """
    Preprocess image for model and record all spatial operations.

    This function mirrors the standard preprocessing pipeline but records
    all spatial operations for later inverse mapping.

    Args:
        image: PIL Image
        target_size: Target size for model input (default: 224)
        grayscale: Convert to grayscale (default: True)
        crop_box: Optional (left, top, right, bottom) crop box
        pad: Optional (left, top, right, bottom) padding

    Returns:
        (preprocessed_array, transform_record)
    """
    # Get original size (H, W)
    original_size = (image.height, image.width)

    record = TransformRecord(
        original_size=original_size,
        model_input_size=(target_size, target_size),
    )

    current_img = image
    current_size = original_size

    # 1. Grayscale conversion (no spatial change)
    if grayscale:
        current_img = current_img.convert('L')

    # 2. Optional crop
    if crop_box is not None:
        left, top, right, bottom = crop_box
        current_img = current_img.crop(crop_box)
        new_size = (bottom - top, right - left)

        record.add_op(
            op_type='crop',
            input_size=current_size,
            output_size=new_size,
            left=left, top=top, right=right, bottom=bottom
        )
        current_size = new_size

    # 3. Optional pad
    if pad is not None:
        left_pad, top_pad, right_pad, bottom_pad = pad
        new_w = current_img.width + left_pad + right_pad
        new_h = current_img.height + top_pad + bottom_pad

        from PIL import ImageOps
        current_img = ImageOps.expand(current_img, border=(left_pad, top_pad, right_pad, bottom_pad), fill=0)
        new_size = (new_h, new_w)

        record.add_op(
            op_type='pad',
            input_size=current_size,
            output_size=new_size,
            left=left_pad, top=top_pad, right=right_pad, bottom=bottom_pad
        )
        current_size = new_size

    # 4. Resize to target size
    if current_size != (target_size, target_size):
        current_img = current_img.resize((target_size, target_size), Image.BILINEAR)

        record.add_op(
            op_type='resize',
            input_size=current_size,
            output_size=(target_size, target_size),
            interpolation='bilinear'
        )
        current_size = (target_size, target_size)

    # Convert to numpy array
    img_array = np.array(current_img).astype(np.float32)

    # Normalize to [0, 1]
    if img_array.max() > 1.0:
        img_array = img_array / 255.0

    return img_array, record


def inverse_transform_cam(
    cam: np.ndarray,
    record: TransformRecord,
    interpolation: str = 'bicubic'
) -> np.ndarray:
    """
    Inverse transform CAM from model input space to original image space.

    This function reverses all spatial operations recorded during preprocessing
    to accurately map the CAM back to the original image coordinates.

    Args:
        cam: CAM array at model input size (H, W)
        record: TransformRecord from preprocessing
        interpolation: Interpolation method ('nearest', 'bilinear', 'bicubic')

    Returns:
        CAM array at original image size
    """
    from skimage.transform import resize as sk_resize

    interp_order = {'nearest': 0, 'bilinear': 1, 'bicubic': 3}.get(interpolation, 3)

    current_cam = cam.copy()

    # Apply inverse operations in reverse order
    for op in reversed(record.ops):
        if op.op_type == 'resize':
            # Inverse of resize: resize to input_size
            target_size = op.input_size
            current_cam = sk_resize(
                current_cam,
                target_size,
                order=interp_order,
                preserve_range=True,
                anti_aliasing=True
            )

        elif op.op_type == 'crop':
            # Inverse of crop: embed in larger canvas
            full_size = op.input_size
            left = op.params['left']
            top = op.params['top']

            full_cam = np.zeros(full_size, dtype=current_cam.dtype)
            crop_h, crop_w = current_cam.shape[:2]

            # Place cropped CAM back in original position
            full_cam[top:top+crop_h, left:left+crop_w] = current_cam
            current_cam = full_cam

        elif op.op_type == 'pad':
            # Inverse of pad: remove padding
            left_pad = op.params['left']
            top_pad = op.params['top']
            right_pad = op.params['right']
            bottom_pad = op.params['bottom']

            h, w = current_cam.shape[:2]
            current_cam = current_cam[
                top_pad:h-bottom_pad if bottom_pad > 0 else h,
                left_pad:w-right_pad if right_pad > 0 else w
            ]

    # Final size check
    target_h, target_w = record.original_size
    if current_cam.shape != (target_h, target_w):
        current_cam = sk_resize(
            current_cam,
            (target_h, target_w),
            order=interp_order,
            preserve_range=True,
            anti_aliasing=True
        )

    # Normalize to [0, 1]
    current_cam = np.clip(current_cam, 0, None)
    if current_cam.max() > 0:
        current_cam = current_cam / current_cam.max()

    return current_cam.astype(np.float32)


def create_simple_resize_record(
    original_size: Tuple[int, int],
    model_input_size: Tuple[int, int] = (224, 224)
) -> TransformRecord:
    """
    Create a simple TransformRecord for resize-only preprocessing.

    This is the most common case: resize from original to model input size.

    Args:
        original_size: (H, W) of original image
        model_input_size: (H, W) of model input (default: (224, 224))

    Returns:
        TransformRecord with single resize operation
    """
    record = TransformRecord(
        original_size=original_size,
        model_input_size=model_input_size
    )

    record.add_op(
        op_type='resize',
        input_size=original_size,
        output_size=model_input_size,
        interpolation='bilinear'
    )

    return record


def inverse_transform_cam_simple(
    cam: np.ndarray,
    original_size: Tuple[int, int],
    model_input_size: Tuple[int, int] = (224, 224),
    interpolation: str = 'bicubic'
) -> np.ndarray:
    """
    Simple inverse transform for resize-only preprocessing.

    Convenience function for the common case of simple resize.

    Args:
        cam: CAM array (H, W), can be at feature map size or model input size
        original_size: (H, W) of original image
        model_input_size: (H, W) of model input (default: (224, 224))
        interpolation: Interpolation method

    Returns:
        CAM array at original image size
    """
    record = create_simple_resize_record(original_size, model_input_size)

    # If CAM is not at model_input_size, first resize to model_input_size
    if cam.shape != model_input_size:
        from skimage.transform import resize as sk_resize
        interp_order = {'nearest': 0, 'bilinear': 1, 'bicubic': 3}.get(interpolation, 3)
        cam = sk_resize(
            cam,
            model_input_size,
            order=interp_order,
            preserve_range=True,
            anti_aliasing=True
        )

    return inverse_transform_cam(cam, record, interpolation)


def verify_cam_alignment(
    cam_original: np.ndarray,
    original_image: np.ndarray,
    tolerance: float = 0.0
) -> Dict[str, Any]:
    """
    Verify that CAM and original image have matching dimensions.

    Args:
        cam_original: CAM array at original size
        original_image: Original image array
        tolerance: Allowed size mismatch (default: 0, exact match required)

    Returns:
        Dict with verification results
    """
    # Get sizes
    cam_shape = cam_original.shape[:2]  # (H, W)

    if original_image.ndim == 3:
        orig_shape = original_image.shape[:2]  # (H, W)
    else:
        orig_shape = original_image.shape

    # Check alignment
    h_diff = abs(cam_shape[0] - orig_shape[0])
    w_diff = abs(cam_shape[1] - orig_shape[1])

    aligned = (h_diff <= tolerance) and (w_diff <= tolerance)

    return {
        'aligned': aligned,
        'cam_size': list(cam_shape),
        'original_size': list(orig_shape),
        'height_diff': h_diff,
        'width_diff': w_diff,
        'tolerance': tolerance,
    }


# =============================================================================
# MODULE EXPORTS
# =============================================================================

__all__ = [
    'SpatialOp',
    'TransformRecord',
    'preprocess_with_record',
    'inverse_transform_cam',
    'create_simple_resize_record',
    'inverse_transform_cam_simple',
    'verify_cam_alignment',
]


if __name__ == '__main__':
    # Quick test
    import json

    # Simulate preprocessing
    orig_size = (512, 512)
    model_size = (224, 224)

    record = create_simple_resize_record(orig_size, model_size)
    print("Transform Record:")
    print(json.dumps(record.to_dict(), indent=2))

    # Simulate CAM at feature map size (7x7)
    cam_feature = np.random.rand(7, 7).astype(np.float32)

    # First upsample to model size (224x224)
    from skimage.transform import resize as sk_resize
    cam_model = sk_resize(cam_feature, model_size, order=3, preserve_range=True)

    # Then inverse transform to original size
    cam_original = inverse_transform_cam(cam_model, record)

    print(f"\nCAM sizes:")
    print(f"  Feature map: {cam_feature.shape}")
    print(f"  Model input: {cam_model.shape}")
    print(f"  Original:    {cam_original.shape}")

    # Verify alignment
    dummy_original = np.zeros(orig_size)
    result = verify_cam_alignment(cam_original, dummy_original)
    print(f"\nAlignment verification: {'PASS' if result['aligned'] else 'FAIL'}")

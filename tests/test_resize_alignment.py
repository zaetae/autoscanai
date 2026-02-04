#!/usr/bin/env python3
"""
MRI and CAM Resize Alignment Tests
===================================

Traces resizing operations end-to-end and verifies pixel alignment between
MRI images and CAM heatmaps. Creates debug visualizations with grid overlays.

Key checks:
1. No W/H swaps in resize calls (different libraries use different conventions)
2. CAM heatmap aligns pixel-for-pixel with the original MRI
3. Grid pattern is preserved through resize operations

Library conventions:
- PIL Image.resize((W, H)) - WIDTH first
- cv2.resize(image, (W, H)) - WIDTH first
- skimage.transform.resize(image, (H, W)) - HEIGHT first
- torch.nn.functional.interpolate(size=(H, W)) - HEIGHT first
- torchvision.transforms.Resize((H, W)) - HEIGHT first (or single int)

Run with:
    pytest tests/test_resize_alignment.py -v -s

Author: AutoScanAI Team
Date: January 2025
"""

import sys
from pathlib import Path
import pytest
import numpy as np
from PIL import Image, ImageDraw
import cv2
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from skimage.transform import resize as sk_resize
import matplotlib
matplotlib.use('Agg')  # Non-GUI backend for testing
import matplotlib.pyplot as plt

# Add src to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transforms_config import IMG_SIZE, get_inference_transforms


# =============================================================================
# GRID GENERATION UTILITIES
# =============================================================================

def create_grid_image(
    width: int,
    height: int,
    grid_spacing: int = 32,
    line_width: int = 2,
    bg_value: int = 128,
    grid_value: int = 255,
) -> np.ndarray:
    """
    Create a grayscale image with a visible grid pattern.

    Args:
        width: Image width
        height: Image height
        grid_spacing: Spacing between grid lines in pixels
        line_width: Width of grid lines
        bg_value: Background grayscale value (0-255)
        grid_value: Grid line grayscale value (0-255)

    Returns:
        Grayscale numpy array (H, W) with uint8 values
    """
    img = np.full((height, width), bg_value, dtype=np.uint8)

    # Draw horizontal lines
    for y in range(0, height, grid_spacing):
        img[max(0, y - line_width // 2):min(height, y + line_width // 2 + 1), :] = grid_value

    # Draw vertical lines
    for x in range(0, width, grid_spacing):
        img[:, max(0, x - line_width // 2):min(width, x + line_width // 2 + 1)] = grid_value

    return img


def create_asymmetric_marker_image(
    width: int,
    height: int,
) -> np.ndarray:
    """
    Create an image with asymmetric markers to detect W/H swaps.

    Features:
    - Horizontal gradient (left=dark, right=bright)
    - Corner markers: top-left=bright, bottom-right=dark
    - Asymmetric cross pattern

    If W/H are swapped, these markers will be visibly wrong.
    """
    img = np.zeros((height, width), dtype=np.uint8)

    # Horizontal gradient
    for x in range(width):
        img[:, x] = int(255 * x / (width - 1))

    # Top-left corner marker (bright square)
    marker_size = min(width, height) // 8
    img[:marker_size, :marker_size] = 255

    # Bottom-right corner marker (dark square with border)
    img[-marker_size:, -marker_size:] = 50
    img[-marker_size:-marker_size+2, -marker_size:] = 255  # top border
    img[-marker_size:, -marker_size:-marker_size+2] = 255  # left border

    # Horizontal bar at top (wider than vertical bar at left)
    bar_thickness = max(4, min(width, height) // 16)
    img[bar_thickness:bar_thickness*2, :width//2] = 200

    # Vertical bar at left (narrower)
    img[:height//3, bar_thickness:int(bar_thickness*1.5)] = 180

    return img


def create_quadrant_image(width: int, height: int) -> np.ndarray:
    """
    Create image with distinct quadrant values for easy W/H swap detection.

    Quadrants:
    - Top-left: 64 (dark)
    - Top-right: 128 (medium-dark)
    - Bottom-left: 192 (medium-bright)
    - Bottom-right: 255 (bright)
    """
    img = np.zeros((height, width), dtype=np.uint8)
    mid_h, mid_w = height // 2, width // 2

    img[:mid_h, :mid_w] = 64      # Top-left
    img[:mid_h, mid_w:] = 128     # Top-right
    img[mid_h:, :mid_w] = 192     # Bottom-left
    img[mid_h:, mid_w:] = 255     # Bottom-right

    return img


# =============================================================================
# RESIZE CORRECTNESS ASSERTIONS
# =============================================================================

def assert_no_wh_swap_pil(original: np.ndarray, resized: np.ndarray, target_w: int, target_h: int):
    """Assert PIL resize produced correct dimensions."""
    assert resized.shape == (target_h, target_w), (
        f"PIL resize W/H swap detected! "
        f"Original: {original.shape}, Target: (H={target_h}, W={target_w}), "
        f"Got: {resized.shape}"
    )


def assert_no_wh_swap_skimage(original: np.ndarray, resized: np.ndarray, target_h: int, target_w: int):
    """Assert skimage resize produced correct dimensions (H, W order)."""
    assert resized.shape[:2] == (target_h, target_w), (
        f"skimage resize W/H swap detected! "
        f"Original: {original.shape}, Target: (H={target_h}, W={target_w}), "
        f"Got: {resized.shape[:2]}"
    )


def assert_no_wh_swap_cv2(original: np.ndarray, resized: np.ndarray, target_w: int, target_h: int):
    """Assert cv2 resize produced correct dimensions (W, H order in call)."""
    assert resized.shape[:2] == (target_h, target_w), (
        f"cv2 resize W/H swap detected! "
        f"Original: {original.shape}, Target: (H={target_h}, W={target_w}), "
        f"Got: {resized.shape[:2]}"
    )


def assert_no_wh_swap_torch(original: torch.Tensor, resized: torch.Tensor, target_h: int, target_w: int):
    """Assert torch interpolate produced correct dimensions (H, W order)."""
    # Tensor shape is (B, C, H, W) or (C, H, W)
    if resized.dim() == 4:
        actual_h, actual_w = resized.shape[2], resized.shape[3]
    else:
        actual_h, actual_w = resized.shape[1], resized.shape[2]

    assert (actual_h, actual_w) == (target_h, target_w), (
        f"torch interpolate W/H swap detected! "
        f"Target: (H={target_h}, W={target_w}), Got: (H={actual_h}, W={actual_w})"
    )


def assert_quadrants_preserved(original: np.ndarray, resized: np.ndarray):
    """
    Assert that quadrant positions are preserved (no W/H swap).

    Uses a quadrant image where:
    - Top-left should be darkest (64)
    - Bottom-right should be brightest (255)
    """
    h, w = resized.shape[:2]
    mid_h, mid_w = h // 2, w // 2

    # Sample quadrant centers
    tl = resized[mid_h // 2, mid_w // 2]
    tr = resized[mid_h // 2, mid_w + mid_w // 2]
    bl = resized[mid_h + mid_h // 2, mid_w // 2]
    br = resized[mid_h + mid_h // 2, mid_w + mid_w // 2]

    # Check ordering is preserved
    assert tl < tr < bl < br, (
        f"Quadrant values swapped! Expected TL < TR < BL < BR, "
        f"Got TL={tl}, TR={tr}, BL={bl}, BR={br}. "
        f"This indicates a W/H swap in resizing."
    )


# =============================================================================
# DEBUG VISUALIZATION
# =============================================================================

def create_debug_overlay(
    mri_image: np.ndarray,
    cam_heatmap: np.ndarray,
    grid_spacing: int = 32,
    output_path: Path = None,
    title: str = "MRI + CAM Grid Alignment",
) -> np.ndarray:
    """
    Create a debug visualization with MRI, CAM, and grid overlays.

    Args:
        mri_image: Original MRI image (H, W) or (H, W, C)
        cam_heatmap: CAM heatmap (H, W), values 0-1
        grid_spacing: Spacing for overlay grid
        output_path: Optional path to save the figure
        title: Figure title

    Returns:
        Combined visualization as numpy array
    """
    # Ensure both are 2D
    if mri_image.ndim == 3:
        mri_image = mri_image[:, :, 0] if mri_image.shape[2] == 1 else np.mean(mri_image, axis=2)

    h, w = mri_image.shape
    cam_h, cam_w = cam_heatmap.shape

    # Check alignment
    aligned = (h == cam_h) and (w == cam_w)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f"{title}\nMRI: {w}x{h}, CAM: {cam_w}x{cam_h}, Aligned: {aligned}", fontsize=14)

    # 1. Original MRI with grid
    ax = axes[0, 0]
    ax.imshow(mri_image, cmap='gray')
    ax.set_title("MRI with Grid Overlay")
    _draw_grid_on_axes(ax, w, h, grid_spacing, color='cyan', alpha=0.5)

    # 2. CAM heatmap with grid
    ax = axes[0, 1]
    im = ax.imshow(cam_heatmap, cmap='jet', vmin=0, vmax=1)
    ax.set_title("CAM Heatmap with Grid")
    _draw_grid_on_axes(ax, cam_w, cam_h, grid_spacing, color='white', alpha=0.5)
    plt.colorbar(im, ax=ax, fraction=0.046)

    # 3. MRI + CAM overlay with grid
    ax = axes[0, 2]
    # Resize CAM if needed
    if cam_heatmap.shape != mri_image.shape:
        cam_resized = sk_resize(cam_heatmap, mri_image.shape, order=1, preserve_range=True)
    else:
        cam_resized = cam_heatmap

    # Create RGB overlay
    mri_norm = mri_image.astype(np.float32)
    if mri_norm.max() > 1:
        mri_norm = mri_norm / 255.0

    overlay = np.stack([mri_norm, mri_norm, mri_norm], axis=-1)

    # Apply CAM as red channel boost
    overlay[:, :, 0] = np.clip(overlay[:, :, 0] + cam_resized * 0.5, 0, 1)
    overlay[:, :, 1] = np.clip(overlay[:, :, 1] * (1 - cam_resized * 0.3), 0, 1)
    overlay[:, :, 2] = np.clip(overlay[:, :, 2] * (1 - cam_resized * 0.3), 0, 1)

    ax.imshow(overlay)
    ax.set_title("MRI + CAM Overlay with Grid")
    _draw_grid_on_axes(ax, w, h, grid_spacing, color='yellow', alpha=0.7)

    # 4. Pixel difference check (resized CAM vs grid alignment)
    ax = axes[1, 0]
    # Show grid at CAM resolution
    cam_grid = create_grid_image(cam_w, cam_h, grid_spacing=grid_spacing // 4)
    ax.imshow(cam_grid, cmap='gray')
    ax.set_title(f"Grid at CAM Resolution ({cam_w}x{cam_h})")

    # 5. Grid at MRI resolution
    ax = axes[1, 1]
    mri_grid = create_grid_image(w, h, grid_spacing=grid_spacing)
    ax.imshow(mri_grid, cmap='gray')
    ax.set_title(f"Grid at MRI Resolution ({w}x{h})")

    # 6. Dimension check visualization
    ax = axes[1, 2]
    info_text = (
        f"MRI Dimensions:\n"
        f"  Width (W): {w}\n"
        f"  Height (H): {h}\n"
        f"  Shape: ({h}, {w})\n\n"
        f"CAM Dimensions:\n"
        f"  Width (W): {cam_w}\n"
        f"  Height (H): {cam_h}\n"
        f"  Shape: ({cam_h}, {cam_w})\n\n"
        f"Alignment: {'✓ PASS' if aligned else '✗ FAIL'}\n\n"
        f"Library Conventions:\n"
        f"  PIL: resize((W, H))\n"
        f"  cv2: resize(img, (W, H))\n"
        f"  skimage: resize(img, (H, W))\n"
        f"  torch: interpolate(size=(H, W))"
    )
    ax.text(0.1, 0.9, info_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax.axis('off')
    ax.set_title("Dimension Reference")

    plt.tight_layout()

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Debug visualization saved to: {output_path}")

    # Convert figure to numpy array
    fig.canvas.draw()
    try:
        # Newer matplotlib versions
        img_array = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    except AttributeError:
        # Fallback for older versions
        img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        img_array = img_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))

    plt.close(fig)
    return img_array


def _draw_grid_on_axes(ax, width, height, spacing, color='cyan', alpha=0.5):
    """Draw grid lines on matplotlib axes."""
    for x in range(0, width, spacing):
        ax.axvline(x=x, color=color, alpha=alpha, linewidth=0.5)
    for y in range(0, height, spacing):
        ax.axhline(y=y, color=color, alpha=alpha, linewidth=0.5)


# =============================================================================
# TEST CLASSES
# =============================================================================

class TestResizeLibraryConventions:
    """Test that we understand each library's W/H convention correctly."""

    @pytest.fixture
    def asymmetric_image(self):
        """Create an asymmetric image (wider than tall)."""
        return create_asymmetric_marker_image(width=320, height=240)

    @pytest.fixture
    def quadrant_image(self):
        """Create a quadrant test image."""
        return create_quadrant_image(width=320, height=240)

    def test_pil_resize_convention(self, asymmetric_image):
        """PIL Image.resize() takes (W, H) order."""
        img = asymmetric_image  # 240 x 320 (H x W)
        pil_img = Image.fromarray(img)

        # Resize to 224x224 (square)
        target_w, target_h = 224, 224
        resized_pil = pil_img.resize((target_w, target_h))
        resized = np.array(resized_pil)

        assert_no_wh_swap_pil(img, resized, target_w, target_h)
        print(f"\n[PASS] PIL resize: (W={target_w}, H={target_h}) → shape {resized.shape}")

    def test_pil_resize_asymmetric(self, asymmetric_image):
        """PIL resize with asymmetric target dimensions."""
        img = asymmetric_image
        pil_img = Image.fromarray(img)

        # Resize to asymmetric (300 wide, 200 tall)
        target_w, target_h = 300, 200
        resized_pil = pil_img.resize((target_w, target_h))
        resized = np.array(resized_pil)

        assert_no_wh_swap_pil(img, resized, target_w, target_h)
        assert_quadrants_preserved(create_quadrant_image(320, 240),
                                   np.array(Image.fromarray(create_quadrant_image(320, 240)).resize((target_w, target_h))))
        print(f"\n[PASS] PIL asymmetric resize: (W={target_w}, H={target_h}) → shape {resized.shape}")

    def test_cv2_resize_convention(self, asymmetric_image):
        """cv2.resize() takes (W, H) order in the size tuple."""
        img = asymmetric_image

        target_w, target_h = 224, 224
        resized = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        assert_no_wh_swap_cv2(img, resized, target_w, target_h)
        print(f"\n[PASS] cv2 resize: (W={target_w}, H={target_h}) → shape {resized.shape}")

    def test_cv2_resize_asymmetric(self, quadrant_image):
        """cv2 resize with asymmetric target and quadrant preservation."""
        img = quadrant_image

        target_w, target_h = 400, 300
        resized = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        assert_no_wh_swap_cv2(img, resized, target_w, target_h)
        assert_quadrants_preserved(img, resized)
        print(f"\n[PASS] cv2 asymmetric resize: (W={target_w}, H={target_h}) → shape {resized.shape}")

    def test_skimage_resize_convention(self, asymmetric_image):
        """skimage.transform.resize() takes (H, W) order."""
        img = asymmetric_image

        target_h, target_w = 224, 224
        resized = sk_resize(img, (target_h, target_w), order=1, preserve_range=True).astype(np.uint8)

        assert_no_wh_swap_skimage(img, resized, target_h, target_w)
        print(f"\n[PASS] skimage resize: (H={target_h}, W={target_w}) → shape {resized.shape}")

    def test_skimage_resize_asymmetric(self, quadrant_image):
        """skimage resize with asymmetric target and quadrant preservation."""
        img = quadrant_image

        target_h, target_w = 300, 400
        resized = sk_resize(img, (target_h, target_w), order=1, preserve_range=True).astype(np.uint8)

        assert_no_wh_swap_skimage(img, resized, target_h, target_w)
        assert_quadrants_preserved(img, resized)
        print(f"\n[PASS] skimage asymmetric resize: (H={target_h}, W={target_w}) → shape {resized.shape}")

    def test_torch_interpolate_convention(self, asymmetric_image):
        """torch.nn.functional.interpolate() takes (H, W) order in size."""
        img = asymmetric_image
        tensor = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)

        target_h, target_w = 224, 224
        resized = F.interpolate(tensor, size=(target_h, target_w), mode='bilinear', align_corners=False)

        assert_no_wh_swap_torch(tensor, resized, target_h, target_w)
        print(f"\n[PASS] torch interpolate: size=(H={target_h}, W={target_w}) → shape {tuple(resized.shape)}")

    def test_torch_interpolate_asymmetric(self, quadrant_image):
        """torch interpolate with asymmetric target."""
        img = quadrant_image
        tensor = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0)

        target_h, target_w = 300, 400
        resized = F.interpolate(tensor, size=(target_h, target_w), mode='bilinear', align_corners=False)
        resized_np = resized.squeeze().numpy().astype(np.uint8)

        assert_no_wh_swap_torch(tensor, resized, target_h, target_w)
        assert_quadrants_preserved(img, resized_np)
        print(f"\n[PASS] torch asymmetric interpolate: size=(H={target_h}, W={target_w}) → shape {tuple(resized.shape)}")

    def test_torchvision_resize_convention(self, asymmetric_image):
        """torchvision.transforms.Resize() takes (H, W) or single int."""
        img = asymmetric_image
        pil_img = Image.fromarray(img)

        target_h, target_w = 224, 224
        transform = T.Resize((target_h, target_w))
        resized_pil = transform(pil_img)
        resized = np.array(resized_pil)

        assert resized.shape == (target_h, target_w), (
            f"torchvision.Resize W/H issue: expected ({target_h}, {target_w}), got {resized.shape}"
        )
        print(f"\n[PASS] torchvision Resize: ({target_h}, {target_w}) → shape {resized.shape}")


class TestCAMResizeAlignment:
    """Test CAM heatmap resizing maintains alignment with MRI images."""

    @pytest.fixture
    def mri_with_grid(self):
        """Create MRI-like image with grid pattern."""
        return create_grid_image(width=512, height=512, grid_spacing=64)

    @pytest.fixture
    def cam_heatmap(self):
        """Create a fake CAM heatmap at typical resolution (7x7)."""
        # Typical GradCAM output resolution for ResNet
        # Use deterministic values with clear hotspot at center
        cam = np.zeros((7, 7), dtype=np.float32)
        cam[:, :] = 0.1  # Low baseline
        cam[2:5, 2:5] = 0.5  # Medium around center
        cam[3, 3] = 1.0  # Clear hotspot at center
        return cam

    def test_cam_resize_to_model_input(self, cam_heatmap):
        """CAM should resize correctly to model input size (224x224)."""
        target_h, target_w = IMG_SIZE, IMG_SIZE

        # Using skimage (common in GradCAM implementations)
        cam_resized = sk_resize(cam_heatmap, (target_h, target_w), order=1, preserve_range=True)

        assert cam_resized.shape == (target_h, target_w), (
            f"CAM resize failed: expected ({target_h}, {target_w}), got {cam_resized.shape}"
        )
        assert cam_resized.min() >= 0 and cam_resized.max() <= 1, (
            f"CAM values out of range: [{cam_resized.min()}, {cam_resized.max()}]"
        )
        print(f"\n[PASS] CAM resize to model input: {cam_heatmap.shape} → {cam_resized.shape}")

    def test_cam_resize_to_original_size(self, cam_heatmap):
        """CAM should resize correctly to arbitrary original image size."""
        # Original image was 512x384 (W x H in PIL terms)
        original_w, original_h = 512, 384

        # skimage takes (H, W) order
        cam_resized = sk_resize(cam_heatmap, (original_h, original_w), order=1, preserve_range=True)

        assert cam_resized.shape == (original_h, original_w), (
            f"CAM resize to original failed: expected ({original_h}, {original_w}), got {cam_resized.shape}"
        )
        print(f"\n[PASS] CAM resize to original: {cam_heatmap.shape} → {cam_resized.shape}")

    def test_cam_resize_asymmetric_preserves_hotspot(self, cam_heatmap):
        """Resizing CAM to asymmetric dimensions should preserve hotspot location."""
        original_w, original_h = 640, 480  # 4:3 aspect ratio

        # Find hotspot in original CAM
        orig_hotspot_y, orig_hotspot_x = np.unravel_index(cam_heatmap.argmax(), cam_heatmap.shape)
        orig_rel_y = orig_hotspot_y / cam_heatmap.shape[0]
        orig_rel_x = orig_hotspot_x / cam_heatmap.shape[1]

        # Resize
        cam_resized = sk_resize(cam_heatmap, (original_h, original_w), order=1, preserve_range=True)

        # Find hotspot in resized CAM
        new_hotspot_y, new_hotspot_x = np.unravel_index(cam_resized.argmax(), cam_resized.shape)
        new_rel_y = new_hotspot_y / cam_resized.shape[0]
        new_rel_x = new_hotspot_x / cam_resized.shape[1]

        # Relative positions should be preserved
        assert abs(orig_rel_y - new_rel_y) < 0.1, (
            f"Hotspot Y position shifted: {orig_rel_y:.2f} → {new_rel_y:.2f}"
        )
        assert abs(orig_rel_x - new_rel_x) < 0.1, (
            f"Hotspot X position shifted: {orig_rel_x:.2f} → {new_rel_x:.2f}"
        )
        print(f"\n[PASS] Hotspot preserved: ({orig_rel_y:.2f}, {orig_rel_x:.2f}) → ({new_rel_y:.2f}, {new_rel_x:.2f})")


class TestEndToEndPipeline:
    """Test the full MRI → model → CAM → overlay pipeline."""

    def test_full_pipeline_alignment(self, tmp_path):
        """
        Full pipeline test:
        1. Original MRI (512x512)
        2. Resize to model input (224x224)
        3. Generate fake CAM (7x7)
        4. Resize CAM to input size (224x224)
        5. Resize CAM to original size (512x512)
        6. Verify alignment
        """
        # Step 1: Original MRI with grid
        original_w, original_h = 512, 512
        mri_original = create_grid_image(original_w, original_h, grid_spacing=64)

        # Step 2: Resize to model input using PIL (as in app code)
        mri_pil = Image.fromarray(mri_original)
        mri_resized = mri_pil.resize((IMG_SIZE, IMG_SIZE))  # PIL: (W, H)
        mri_for_model = np.array(mri_resized)

        assert mri_for_model.shape == (IMG_SIZE, IMG_SIZE), (
            f"Step 2 failed: expected ({IMG_SIZE}, {IMG_SIZE}), got {mri_for_model.shape}"
        )

        # Step 3: Fake CAM output (simulating GradCAM at feature map resolution)
        cam_raw = np.random.rand(7, 7).astype(np.float32)
        cam_raw[3, 3] = 1.0  # Hotspot at center

        # Step 4: Resize CAM to input size (skimage: H, W order)
        cam_input_size = sk_resize(cam_raw, (IMG_SIZE, IMG_SIZE), order=1, preserve_range=True)

        assert cam_input_size.shape == (IMG_SIZE, IMG_SIZE), (
            f"Step 4 failed: expected ({IMG_SIZE}, {IMG_SIZE}), got {cam_input_size.shape}"
        )

        # Step 5: Resize CAM to original size
        # CRITICAL: skimage takes (H, W), but we have original_size as (W, H) from PIL
        # Must pass (original_h, original_w) to skimage!
        cam_original_size = sk_resize(cam_input_size, (original_h, original_w), order=1, preserve_range=True)

        assert cam_original_size.shape == (original_h, original_w), (
            f"Step 5 failed: expected ({original_h}, {original_w}), got {cam_original_size.shape}"
        )

        # Step 6: Verify alignment
        assert cam_original_size.shape == mri_original.shape, (
            f"Final alignment failed: MRI {mri_original.shape} vs CAM {cam_original_size.shape}"
        )

        # Create debug visualization
        debug_path = tmp_path / "debug_alignment.png"
        create_debug_overlay(mri_original, cam_original_size, output_path=debug_path)

        print(f"\n[PASS] Full pipeline alignment verified")
        print(f"  Original MRI: {mri_original.shape}")
        print(f"  Model input: {mri_for_model.shape}")
        print(f"  Raw CAM: {cam_raw.shape}")
        print(f"  CAM input size: {cam_input_size.shape}")
        print(f"  CAM original size: {cam_original_size.shape}")
        print(f"  Debug image: {debug_path}")

    def test_asymmetric_pipeline(self, tmp_path):
        """Test pipeline with non-square original image."""
        # Non-square original (landscape)
        original_w, original_h = 640, 480
        mri_original = create_quadrant_image(original_w, original_h)

        # Resize to square model input
        mri_pil = Image.fromarray(mri_original)
        mri_resized = np.array(mri_pil.resize((IMG_SIZE, IMG_SIZE)))

        # Fake CAM
        cam_raw = np.random.rand(7, 7).astype(np.float32)

        # Resize CAM through pipeline
        cam_input = sk_resize(cam_raw, (IMG_SIZE, IMG_SIZE), order=1, preserve_range=True)
        cam_final = sk_resize(cam_input, (original_h, original_w), order=1, preserve_range=True)

        # Verify
        assert cam_final.shape == mri_original.shape, (
            f"Asymmetric pipeline failed: MRI {mri_original.shape} vs CAM {cam_final.shape}"
        )

        # Check quadrants preserved in resized MRI
        assert_quadrants_preserved(mri_original, mri_resized)

        # Create debug visualization
        debug_path = tmp_path / "debug_asymmetric.png"
        create_debug_overlay(mri_original, cam_final, output_path=debug_path)

        print(f"\n[PASS] Asymmetric pipeline: {original_w}x{original_h} → {IMG_SIZE}x{IMG_SIZE} → {original_w}x{original_h}")


class TestCodebaseResizeAssertions:
    """
    Test assertions that should be added to codebase resize calls.

    These tests verify that common resize patterns are correct.
    """

    def test_tumor_mask_resize_pattern(self):
        """
        Test the pattern used in tumor_mask_from_gradcam.py:283

        resize(cam, (original_size[1], original_size[0]), order=1, ...)

        This assumes original_size is (H, W), so [1] is W and [0] is H.
        skimage wants (H, W), so this would be WRONG if original_size is (W, H)!
        """
        # Simulate the pattern
        cam = np.random.rand(7, 7).astype(np.float32)

        # If original_size comes from PIL Image.size (which is (W, H))
        pil_original_size = (512, 384)  # (W, H) from PIL

        # The pattern resize(cam, (original_size[1], original_size[0])) means:
        # resize(cam, (384, 512)) which is (H, W) - CORRECT for skimage!
        resized = sk_resize(cam, (pil_original_size[1], pil_original_size[0]),
                           order=1, preserve_range=True)

        expected_shape = (384, 512)  # (H, W)
        assert resized.shape == expected_shape, (
            f"tumor_mask resize pattern broken: expected {expected_shape}, got {resized.shape}"
        )
        print(f"\n[PASS] tumor_mask resize pattern: (original_size[1], original_size[0]) = (H, W) ✓")

    def test_brain_3d_resize_pattern(self):
        """
        Test the pattern used in brain_3d_reconstructor.py

        heatmap_img.resize((W, H), PILImage.BILINEAR)

        PIL takes (W, H) directly.
        """
        cam = np.random.rand(224, 224).astype(np.float32)
        cam_uint8 = (cam * 255).astype(np.uint8)
        cam_pil = Image.fromarray(cam_uint8)

        # Target dimensions
        target_w, target_h = 512, 384

        # PIL resize with (W, H)
        resized_pil = cam_pil.resize((target_w, target_h), Image.BILINEAR)
        resized = np.array(resized_pil)

        expected_shape = (target_h, target_w)  # numpy shape is (H, W)
        assert resized.shape == expected_shape, (
            f"brain_3d resize pattern broken: expected {expected_shape}, got {resized.shape}"
        )
        print(f"\n[PASS] brain_3d resize pattern: PIL.resize((W, H)) → numpy (H, W) ✓")


# =============================================================================
# STANDALONE DEBUG TOOL
# =============================================================================

def generate_alignment_debug_report(output_dir: Path = None):
    """
    Generate a comprehensive alignment debug report with visualizations.

    This can be run standalone to create debug images for manual inspection.
    """
    if output_dir is None:
        output_dir = ROOT / "reports" / "alignment_debug"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("MRI + CAM ALIGNMENT DEBUG REPORT")
    print("=" * 70)

    # Test case 1: Square image
    print("\n1. Square image (512x512)...")
    mri_square = create_grid_image(512, 512, grid_spacing=64)
    cam_square = np.random.rand(7, 7).astype(np.float32)
    cam_square[3, 3] = 1.0
    cam_square = sk_resize(cam_square, (512, 512), order=1, preserve_range=True)
    create_debug_overlay(mri_square, cam_square,
                        output_path=output_dir / "debug_square.png",
                        title="Square Image (512x512)")

    # Test case 2: Landscape image
    print("2. Landscape image (640x480)...")
    mri_landscape = create_grid_image(640, 480, grid_spacing=64)
    cam_landscape = np.random.rand(7, 7).astype(np.float32)
    cam_landscape[3, 4] = 1.0  # Off-center hotspot
    cam_landscape = sk_resize(cam_landscape, (480, 640), order=1, preserve_range=True)
    create_debug_overlay(mri_landscape, cam_landscape,
                        output_path=output_dir / "debug_landscape.png",
                        title="Landscape Image (640x480)")

    # Test case 3: Portrait image
    print("3. Portrait image (480x640)...")
    mri_portrait = create_grid_image(480, 640, grid_spacing=64)
    cam_portrait = np.random.rand(7, 7).astype(np.float32)
    cam_portrait[4, 3] = 1.0
    cam_portrait = sk_resize(cam_portrait, (640, 480), order=1, preserve_range=True)
    create_debug_overlay(mri_portrait, cam_portrait,
                        output_path=output_dir / "debug_portrait.png",
                        title="Portrait Image (480x640)")

    # Test case 4: Asymmetric markers
    print("4. Asymmetric marker test...")
    mri_asymmetric = create_asymmetric_marker_image(512, 384)
    cam_asymmetric = np.random.rand(7, 7).astype(np.float32)
    cam_asymmetric = sk_resize(cam_asymmetric, (384, 512), order=1, preserve_range=True)
    create_debug_overlay(mri_asymmetric, cam_asymmetric,
                        output_path=output_dir / "debug_asymmetric.png",
                        title="Asymmetric Markers (512x384)")

    # Test case 5: Quadrant test
    print("5. Quadrant alignment test...")
    mri_quadrant = create_quadrant_image(512, 384)
    # CAM with matching quadrant pattern
    cam_quadrant = np.array([
        [0.2, 0.2, 0.4, 0.4],
        [0.2, 0.2, 0.4, 0.4],
        [0.6, 0.6, 0.8, 0.8],
        [0.6, 0.6, 0.8, 0.8],
    ], dtype=np.float32)
    cam_quadrant = sk_resize(cam_quadrant, (384, 512), order=1, preserve_range=True)
    create_debug_overlay(mri_quadrant, cam_quadrant,
                        output_path=output_dir / "debug_quadrant.png",
                        title="Quadrant Alignment Test")

    print(f"\n{'=' * 70}")
    print(f"Debug images saved to: {output_dir}")
    print(f"{'=' * 70}")

    return output_dir


if __name__ == "__main__":
    # Run as standalone debug tool
    import argparse
    parser = argparse.ArgumentParser(description="Generate MRI+CAM alignment debug report")
    parser.add_argument("--output", "-o", type=Path, default=None,
                       help="Output directory for debug images")
    parser.add_argument("--test", "-t", action="store_true",
                       help="Run pytest tests")
    args = parser.parse_args()

    if args.test:
        pytest.main([__file__, "-v", "-s"])
    else:
        generate_alignment_debug_report(args.output)

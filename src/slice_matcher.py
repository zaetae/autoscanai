"""
Slice Matcher Module

Provides functionality to find the best matching slice in a follow-up volume
given a baseline slice and ROI coordinates.

Uses NCC (Normalized Cross-Correlation) or SSIM for similarity measurement.
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass

# Optional imports - graceful degradation
try:
    import nibabel as nib
    HAS_NIBABEL = True
except ImportError:
    HAS_NIBABEL = False

try:
    from skimage.metrics import structural_similarity as ssim
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


@dataclass
class MatchResult:
    """Result of slice matching operation."""
    matched_slice_index: int
    similarity_score: float
    metric_used: str
    all_scores: List[float]
    roi_used: Dict[str, float]


def normalized_cross_correlation(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Compute Normalized Cross-Correlation (NCC) between two images.

    NCC = sum((A - mean(A)) * (B - mean(B))) / (std(A) * std(B) * N)

    Returns value in [-1, 1], where 1 is perfect match.
    """
    if img1.shape != img2.shape:
        raise ValueError(f"Image shapes must match: {img1.shape} vs {img2.shape}")

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    mean1, mean2 = img1.mean(), img2.mean()
    std1, std2 = img1.std(), img2.std()

    # Handle edge case of constant images
    if std1 < 1e-10 or std2 < 1e-10:
        return 0.0

    n = img1.size
    ncc = np.sum((img1 - mean1) * (img2 - mean2)) / (std1 * std2 * n)

    return float(ncc)


def compute_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Compute SSIM between two images.

    Returns value in [-1, 1], where 1 is perfect match.
    """
    if not HAS_SKIMAGE:
        raise ImportError("scikit-image required for SSIM. Install with: pip install scikit-image")

    if img1.shape != img2.shape:
        raise ValueError(f"Image shapes must match: {img1.shape} vs {img2.shape}")

    # Normalize to [0, 1] range for SSIM
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    if img1.max() > img1.min():
        img1 = (img1 - img1.min()) / (img1.max() - img1.min())
    if img2.max() > img2.min():
        img2 = (img2 - img2.min()) / (img2.max() - img2.min())

    # Determine appropriate win_size based on image dimensions
    min_dim = min(img1.shape)
    win_size = min(7, min_dim if min_dim % 2 == 1 else min_dim - 1)
    if win_size < 3:
        win_size = 3

    return float(ssim(img1, img2, data_range=1.0, win_size=win_size))


def extract_roi(image: np.ndarray, roi: Dict[str, float]) -> np.ndarray:
    """
    Extract ROI from image using normalized coordinates.

    Args:
        image: 2D numpy array (H, W) or (H, W, C)
        roi: Dict with keys 'x', 'y', 'width', 'height' (all normalized 0-1)

    Returns:
        Cropped image region
    """
    h, w = image.shape[:2]

    x1 = int(roi['x'] * w)
    y1 = int(roi['y'] * h)
    x2 = int((roi['x'] + roi['width']) * w)
    y2 = int((roi['y'] + roi['height']) * h)

    # Clamp to image bounds
    x1 = max(0, min(x1, w - 1))
    x2 = max(x1 + 1, min(x2, w))
    y1 = max(0, min(y1, h - 1))
    y2 = max(y1 + 1, min(y2, h))

    if len(image.shape) == 3:
        return image[y1:y2, x1:x2, :]
    return image[y1:y2, x1:x2]


def load_volume(volume_path: Union[str, Path]) -> np.ndarray:
    """
    Load a volume from file.

    Supports:
    - NIfTI files (.nii, .nii.gz)
    - NumPy files (.npy)
    - Directory of images (loads as stack)

    Returns:
        3D numpy array (slices, H, W) or (H, W, slices)
    """
    volume_path = Path(volume_path)

    if not volume_path.exists():
        raise FileNotFoundError(f"Volume not found: {volume_path}")

    # NIfTI file
    if volume_path.suffix in ['.nii', '.gz']:
        if not HAS_NIBABEL:
            raise ImportError("nibabel required for NIfTI files. Install with: pip install nibabel")
        nii = nib.load(str(volume_path))
        volume = nii.get_fdata()
        return volume

    # NumPy file
    if volume_path.suffix == '.npy':
        return np.load(str(volume_path))

    # Directory of images
    if volume_path.is_dir():
        return load_image_stack(volume_path)

    raise ValueError(f"Unsupported volume format: {volume_path}")


def load_image_stack(directory: Path) -> np.ndarray:
    """Load a stack of images from a directory."""
    if not HAS_PIL:
        raise ImportError("Pillow required for image stacks. Install with: pip install Pillow")

    # Find image files
    extensions = ['*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff']
    image_files = []
    for ext in extensions:
        image_files.extend(directory.glob(ext))
        image_files.extend(directory.glob(ext.upper()))

    if not image_files:
        raise ValueError(f"No images found in {directory}")

    # Sort naturally
    image_files = sorted(image_files, key=lambda x: x.name)

    # Load images
    slices = []
    for img_path in image_files:
        img = Image.open(img_path).convert('L')  # Grayscale
        slices.append(np.array(img))

    return np.stack(slices, axis=0)


def find_best_matching_slice(
    baseline_volume: np.ndarray,
    followup_volume: np.ndarray,
    baseline_slice_idx: int,
    roi: Dict[str, float],
    metric: str = 'ncc',
    search_range: Optional[Tuple[int, int]] = None
) -> MatchResult:
    """
    Find the best matching slice in followup volume.

    Args:
        baseline_volume: 3D array (slices, H, W) or (H, W, slices)
        followup_volume: 3D array (slices, H, W) or (H, W, slices)
        baseline_slice_idx: Index of baseline slice to match
        roi: Dict with 'x', 'y', 'width', 'height' (normalized 0-1)
        metric: 'ncc' or 'ssim'
        search_range: Optional (start, end) slice indices to search

    Returns:
        MatchResult with best matching slice index and scores
    """
    # Determine slice axis (assume first axis if ambiguous)
    # Common convention: (slices, H, W) for medical imaging
    baseline_slices = baseline_volume.shape[0]
    followup_slices = followup_volume.shape[0]

    if baseline_slice_idx < 0 or baseline_slice_idx >= baseline_slices:
        raise ValueError(f"baseline_slice_idx {baseline_slice_idx} out of range [0, {baseline_slices})")

    # Extract baseline slice and ROI
    baseline_slice = baseline_volume[baseline_slice_idx]
    if len(baseline_slice.shape) == 3:
        # If RGB, convert to grayscale
        baseline_slice = baseline_slice.mean(axis=-1)

    baseline_roi = extract_roi(baseline_slice, roi)

    # Determine search range
    if search_range is None:
        start_idx, end_idx = 0, followup_slices
    else:
        start_idx, end_idx = search_range
        start_idx = max(0, start_idx)
        end_idx = min(followup_slices, end_idx)

    # Select similarity function
    if metric.lower() == 'ssim':
        if not HAS_SKIMAGE:
            print("Warning: scikit-image not available, falling back to NCC")
            metric = 'ncc'
            similarity_func = normalized_cross_correlation
        else:
            similarity_func = compute_ssim
    else:
        metric = 'ncc'
        similarity_func = normalized_cross_correlation

    # Search for best match
    scores = []
    best_idx = start_idx
    best_score = -float('inf')

    for i in range(start_idx, end_idx):
        followup_slice = followup_volume[i]
        if len(followup_slice.shape) == 3:
            followup_slice = followup_slice.mean(axis=-1)

        # Extract ROI from followup slice
        followup_roi = extract_roi(followup_slice, roi)

        # Resize if needed (ROI might have different sizes due to volume dimensions)
        if baseline_roi.shape != followup_roi.shape:
            # Simple resize via interpolation
            from scipy.ndimage import zoom
            scale_y = baseline_roi.shape[0] / followup_roi.shape[0]
            scale_x = baseline_roi.shape[1] / followup_roi.shape[1]
            followup_roi = zoom(followup_roi, (scale_y, scale_x), order=1)

        # Compute similarity
        try:
            score = similarity_func(baseline_roi, followup_roi)
        except Exception as e:
            print(f"Warning: Failed to compute similarity for slice {i}: {e}")
            score = -float('inf')

        scores.append(score)

        if score > best_score:
            best_score = score
            best_idx = i

    return MatchResult(
        matched_slice_index=best_idx,
        similarity_score=best_score,
        metric_used=metric,
        all_scores=scores,
        roi_used=roi
    )


def match_slice_from_paths(
    baseline_path: Union[str, Path],
    followup_path: Union[str, Path],
    baseline_slice_idx: int,
    roi: Dict[str, float],
    metric: str = 'ncc'
) -> MatchResult:
    """
    Convenience function to match slices given file paths.

    Args:
        baseline_path: Path to baseline volume/stack
        followup_path: Path to followup volume/stack
        baseline_slice_idx: Index of baseline slice to match
        roi: Dict with 'x', 'y', 'width', 'height' (normalized 0-1)
        metric: 'ncc' or 'ssim'

    Returns:
        MatchResult
    """
    baseline_volume = load_volume(baseline_path)
    followup_volume = load_volume(followup_path)

    return find_best_matching_slice(
        baseline_volume=baseline_volume,
        followup_volume=followup_volume,
        baseline_slice_idx=baseline_slice_idx,
        roi=roi,
        metric=metric
    )


# For testing with 2D images (simulated volume as single slice)
def load_2d_as_volume(image_path: Union[str, Path]) -> np.ndarray:
    """Load a 2D image as a 1-slice volume for testing."""
    if not HAS_PIL:
        raise ImportError("Pillow required. Install with: pip install Pillow")

    img = Image.open(str(image_path)).convert('L')
    arr = np.array(img)
    return arr[np.newaxis, :, :]  # Shape: (1, H, W)

#!/usr/bin/env python3
"""
Domain Evaluation Script
========================

Evaluates the full AutoScanAI pipeline across 4 distinct data buckets:

  (A) Training-like JPG set   - Standard test images similar to training distribution
  (B) DICOM brain series      - Real medical DICOM files with proper metadata
  (C) Corruptions             - Images with synthetic corruptions (blur/motion/noise)
  (D) Stress tests            - Edge cases (skull-only, brain-masked, cropped)

Outputs:
  - JSON file with all metrics per bucket
  - Markdown report with accuracy/ECE/abstention/unflagged error per bucket
  - HTML files with top 30 failures per bucket (with images)

Usage:
    python scripts/eval_domains.py
    python scripts/eval_domains.py --output-dir results/domain_eval
    python scripts/eval_domains.py --buckets A,B,C,D
    python scripts/eval_domains.py --generate-corruptions  # Create synthetic test data

Author: AutoScanAI Team
"""

import argparse
import json
import sys
import os
from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple, Any
import shutil

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm
import cv2

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from inference_policy import (
    CLASS_NAMES, get_view_images, _softmax, DomainTemperatureScaler,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BUCKETS = {
    "A": "Training-like JPG",
    "B": "DICOM Brain Series",
    "C": "Corruptions (blur/motion/noise)",
    "D": "Stress Tests (skull-only/brain-masked/cropped)",
}

# Default paths for each bucket
DEFAULT_BUCKET_PATHS = {
    "A": ROOT / "data" / "Testing",
    "B": ROOT / "data" / "dicom_test",
    "C": ROOT / "data" / "corrupted_test",
    "D": ROOT / "data" / "stress_test",
}

# Abstention thresholds (loaded from baselines or defaults)
DEFAULT_THRESHOLDS = {
    "conf_thresh": 0.65,
    "preproc_thresh": 3,
    "cam_thresh": 0.3,
}


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclass
class FailureCase:
    """Single failure case for analysis."""
    filepath: str
    true_label: str
    predicted_label: str
    confidence: float
    probabilities: Dict[str, float]
    abstained: bool
    error_type: str  # 'misclassification', 'unflagged_error', 'false_abstention'
    corruption_type: Optional[str] = None
    image_base64: Optional[str] = None


@dataclass
class BucketMetrics:
    """Metrics for a single evaluation bucket."""
    bucket_id: str
    bucket_name: str
    sample_count: int
    accuracy: float
    confident_accuracy: float
    abstention_rate: float
    unflagged_error_rate: float
    ece: float
    per_class_accuracy: Dict[str, Optional[float]]
    per_class_counts: Dict[str, int]
    confusion_matrix: Dict[str, Dict[str, int]]
    failures: List[FailureCase] = field(default_factory=list)


@dataclass
class DomainEvalReport:
    """Full domain evaluation report."""
    timestamp: str
    model_path: str
    bucket_metrics: Dict[str, BucketMetrics]
    overall_metrics: Dict[str, float]
    config: Dict[str, Any]


# ---------------------------------------------------------------------------
# Model Definition
# ---------------------------------------------------------------------------

class DiverseModel(nn.Module):
    """Model architecture matching training."""
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


# ---------------------------------------------------------------------------
# GradCAM for CAM overlap computation
# ---------------------------------------------------------------------------

class GradCAM:
    """GradCAM implementation for reliability assessment."""
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(
            lambda m, i, o: setattr(self, "activations", o.detach()))
        target_layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "gradients", go[0].detach()))

    def generate(self, x, target_class=None):
        self.model.zero_grad()
        out = self.model(x)
        if target_class is None:
            target_class = out.argmax(dim=1)
        oh = torch.zeros_like(out)
        for i, tc in enumerate(target_class):
            oh[i, tc] = 1
        out.backward(gradient=oh, retain_graph=True)
        w = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear",
                            align_corners=False)
        cmin = cam.view(cam.size(0), -1).min(1)[0].view(-1, 1, 1, 1)
        cmax = cam.view(cam.size(0), -1).max(1)[0].view(-1, 1, 1, 1)
        cam = (cam - cmin) / (cmax - cmin + 1e-8)
        return cam.squeeze(1), out


def cam_iou(c1, c2, th=0.5):
    """Compute IoU between two CAM heatmaps."""
    m1 = (c1 > th).astype(np.float32)
    m2 = (c2 > th).astype(np.float32)
    inter = (m1 * m2).sum()
    union = ((m1 + m2) > 0).sum()
    return float(inter / union) if union > 0 else 1.0


# ---------------------------------------------------------------------------
# Corruption Functions (for bucket C)
# ---------------------------------------------------------------------------

def apply_gaussian_blur(img: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Apply Gaussian blur corruption."""
    ksize = int(6 * sigma) | 1  # Ensure odd kernel size
    return cv2.GaussianBlur(img, (ksize, ksize), sigma)


def apply_motion_blur(img: np.ndarray, kernel_size: int = 15, angle: float = 0) -> np.ndarray:
    """Apply motion blur corruption."""
    kernel = np.zeros((kernel_size, kernel_size))
    kernel[kernel_size // 2, :] = 1.0 / kernel_size

    # Rotate kernel for different motion directions
    if angle != 0:
        M = cv2.getRotationMatrix2D((kernel_size / 2, kernel_size / 2), angle, 1)
        kernel = cv2.warpAffine(kernel, M, (kernel_size, kernel_size))
        kernel = kernel / kernel.sum()

    return cv2.filter2D(img, -1, kernel)


def apply_gaussian_noise(img: np.ndarray, sigma: float = 25.0) -> np.ndarray:
    """Apply Gaussian noise corruption."""
    noise = np.random.randn(*img.shape) * sigma
    noisy = img.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def apply_salt_pepper_noise(img: np.ndarray, prob: float = 0.02) -> np.ndarray:
    """Apply salt and pepper noise corruption."""
    output = img.copy()
    salt = np.random.random(img.shape) < prob / 2
    pepper = np.random.random(img.shape) < prob / 2
    output[salt] = 255
    output[pepper] = 0
    return output


def apply_contrast_reduction(img: np.ndarray, factor: float = 0.5) -> np.ndarray:
    """Reduce image contrast."""
    mean = img.mean()
    return np.clip((img - mean) * factor + mean, 0, 255).astype(np.uint8)


def apply_brightness_shift(img: np.ndarray, shift: int = 50) -> np.ndarray:
    """Shift image brightness."""
    return np.clip(img.astype(np.int16) + shift, 0, 255).astype(np.uint8)


CORRUPTION_FUNCTIONS = {
    "blur_light": lambda x: apply_gaussian_blur(x, sigma=1.5),
    "blur_heavy": lambda x: apply_gaussian_blur(x, sigma=4.0),
    "motion_horizontal": lambda x: apply_motion_blur(x, kernel_size=15, angle=0),
    "motion_diagonal": lambda x: apply_motion_blur(x, kernel_size=15, angle=45),
    "noise_light": lambda x: apply_gaussian_noise(x, sigma=15),
    "noise_heavy": lambda x: apply_gaussian_noise(x, sigma=40),
    "salt_pepper": lambda x: apply_salt_pepper_noise(x, prob=0.03),
    "low_contrast": lambda x: apply_contrast_reduction(x, factor=0.4),
    "dark": lambda x: apply_brightness_shift(x, shift=-60),
    "bright": lambda x: apply_brightness_shift(x, shift=60),
}


# ---------------------------------------------------------------------------
# Stress Test Transformations (for bucket D)
# ---------------------------------------------------------------------------

def create_skull_only(img: np.ndarray) -> np.ndarray:
    """Create skull-only image by masking brain region."""
    # Use Otsu thresholding to find brain
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Find contours and create brain mask
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        # Get largest contour (brain)
        largest = max(contours, key=cv2.contourArea)
        mask = np.zeros_like(img)
        cv2.drawContours(mask, [largest], -1, 255, -1)

        # Erode to get inner brain region
        kernel = np.ones((20, 20), np.uint8)
        inner_mask = cv2.erode(mask, kernel, iterations=1)

        # Keep only skull (outer - inner)
        skull_mask = mask.astype(np.float32) - inner_mask.astype(np.float32)
        skull_mask = np.clip(skull_mask, 0, 1)

        return (img * skull_mask).astype(np.uint8)
    return img


def create_brain_masked(img: np.ndarray) -> np.ndarray:
    """Create brain-only image by removing skull."""
    # Use Otsu thresholding
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        mask = np.zeros_like(img)
        cv2.drawContours(mask, [largest], -1, 255, -1)

        # Erode to remove skull
        kernel = np.ones((15, 15), np.uint8)
        brain_mask = cv2.erode(mask, kernel, iterations=1)

        return cv2.bitwise_and(img, brain_mask)
    return img


def create_cropped_center(img: np.ndarray, crop_ratio: float = 0.5) -> np.ndarray:
    """Crop center region of image."""
    h, w = img.shape[:2]
    ch, cw = int(h * crop_ratio), int(w * crop_ratio)
    y1 = (h - ch) // 2
    x1 = (w - cw) // 2
    cropped = img[y1:y1+ch, x1:x1+cw]
    return cv2.resize(cropped, (w, h))


def create_cropped_corner(img: np.ndarray, crop_ratio: float = 0.6) -> np.ndarray:
    """Crop corner region of image."""
    h, w = img.shape[:2]
    ch, cw = int(h * crop_ratio), int(w * crop_ratio)
    cropped = img[:ch, :cw]
    return cv2.resize(cropped, (w, h))


def create_rotated(img: np.ndarray, angle: float = 45) -> np.ndarray:
    """Rotate image by angle."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
    return cv2.warpAffine(img, M, (w, h))


def create_flipped(img: np.ndarray) -> np.ndarray:
    """Flip image horizontally."""
    return cv2.flip(img, 1)


def create_scaled_small(img: np.ndarray, scale: float = 0.3) -> np.ndarray:
    """Scale image down then up (loss of detail)."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (int(w * scale), int(h * scale)))
    return cv2.resize(small, (w, h))


STRESS_TEST_FUNCTIONS = {
    "skull_only": create_skull_only,
    "brain_masked": create_brain_masked,
    "cropped_center": lambda x: create_cropped_center(x, 0.5),
    "cropped_corner": lambda x: create_cropped_corner(x, 0.6),
    "rotated_45": lambda x: create_rotated(x, 45),
    "rotated_90": lambda x: create_rotated(x, 90),
    "flipped": create_flipped,
    "scaled_small": lambda x: create_scaled_small(x, 0.3),
}


# ---------------------------------------------------------------------------
# DICOM Loading (for bucket B)
# ---------------------------------------------------------------------------

def load_dicom_image(dicom_path: Path) -> Optional[np.ndarray]:
    """Load DICOM file and convert to grayscale numpy array."""
    try:
        import pydicom
        ds = pydicom.dcmread(str(dicom_path))
        pixel_array = ds.pixel_array

        # Normalize to 8-bit
        if pixel_array.dtype != np.uint8:
            pixel_array = pixel_array.astype(np.float32)
            pixel_array = (pixel_array - pixel_array.min()) / (pixel_array.max() - pixel_array.min() + 1e-8)
            pixel_array = (pixel_array * 255).astype(np.uint8)

        # Handle color images
        if len(pixel_array.shape) == 3:
            pixel_array = cv2.cvtColor(pixel_array, cv2.COLOR_RGB2GRAY)

        return pixel_array
    except ImportError:
        print("Warning: pydicom not installed. Install with: pip install pydicom")
        return None
    except Exception as e:
        print(f"Warning: Failed to load DICOM {dicom_path}: {e}")
        return None


# ---------------------------------------------------------------------------
# Evaluation Functions
# ---------------------------------------------------------------------------

def compute_ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error."""
    confidences, predictions = probs.max(dim=1)
    accuracies = (predictions == labels).float()
    bin_boundaries = torch.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = ((confidences > bin_boundaries[i])
                & (confidences <= bin_boundaries[i + 1]))
        count = mask.sum().item()
        if count > 0:
            bin_conf = confidences[mask].mean().item()
            bin_acc = accuracies[mask].mean().item()
            bin_frac = count / len(labels)
            ece += bin_frac * abs(bin_acc - bin_conf)
    return ece


def image_to_base64(img: np.ndarray, max_size: int = 128) -> str:
    """Convert numpy image to base64 string for HTML embedding."""
    import base64
    from io import BytesIO

    # Resize for efficiency
    h, w = img.shape[:2]
    if max(h, w) > max_size:
        scale = max_size / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))

    # Convert to PIL and encode
    if len(img.shape) == 2:
        pil_img = Image.fromarray(img, mode='L')
    else:
        pil_img = Image.fromarray(img)

    buffer = BytesIO()
    pil_img.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode('utf-8')


def evaluate_bucket(
    model: nn.Module,
    device: torch.device,
    transform: transforms.Compose,
    temp_scaler: DomainTemperatureScaler,
    bucket_id: str,
    bucket_path: Path,
    thresholds: Dict[str, float],
    max_failures: int = 30,
    corruption_type: Optional[str] = None,
) -> BucketMetrics:
    """
    Evaluate model on a single bucket.

    Args:
        model: Trained model
        device: Torch device
        transform: Image transform
        temp_scaler: Temperature scaler
        bucket_id: Bucket identifier (A, B, C, D)
        bucket_path: Path to bucket data
        thresholds: Abstention thresholds
        max_failures: Maximum failures to track per bucket
        corruption_type: If set, apply this corruption to all images

    Returns:
        BucketMetrics with all computed metrics
    """
    target_layer = model.backbone.layer4[-1]

    def to_tensor(arr: np.ndarray) -> torch.Tensor:
        rgb = np.stack([arr] * 3, axis=-1).astype(np.uint8)
        pil = Image.fromarray(rgb)
        return transform(pil).unsqueeze(0).to(device)

    def predict(arr: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model(to_tensor(arr)).cpu().numpy()[0]

    all_probs = []
    all_labels = []
    all_correct = []
    failures = []

    conf_thresh = thresholds["conf_thresh"]
    preproc_thresh = thresholds["preproc_thresh"]
    cam_thresh = thresholds["cam_thresh"]

    abstained = 0
    unflagged_errors = 0
    unflagged_total = 0

    per_class_correct = {i: 0 for i in range(4)}
    per_class_total = {i: 0 for i in range(4)}
    confusion_matrix = {cn: {cn2: 0 for cn2 in CLASS_NAMES[:4]} for cn in CLASS_NAMES[:4]}

    # Handle DICOM bucket differently
    is_dicom = bucket_id == "B"

    # Collect all files
    all_files = []
    for ci, cn in enumerate(CLASS_NAMES[:4]):
        cd = bucket_path / cn
        if not cd.exists():
            continue

        if is_dicom:
            files = list(cd.glob("*.dcm")) + list(cd.glob("*.DCM"))
        else:
            files = list(cd.glob("*.jpg")) + list(cd.glob("*.png")) + list(cd.glob("*.jpeg"))

        for f in files:
            all_files.append((f, ci, cn))

    if not all_files:
        print(f"  Warning: No files found in {bucket_path}")
        return BucketMetrics(
            bucket_id=bucket_id,
            bucket_name=BUCKETS[bucket_id],
            sample_count=0,
            accuracy=0.0,
            confident_accuracy=0.0,
            abstention_rate=0.0,
            unflagged_error_rate=0.0,
            ece=0.0,
            per_class_accuracy={cn: None for cn in CLASS_NAMES[:4]},
            per_class_counts={cn: 0 for cn in CLASS_NAMES[:4]},
            confusion_matrix=confusion_matrix,
            failures=[],
        )

    for filepath, ci, cn in tqdm(all_files, desc=f"  Bucket {bucket_id}"):
        # Load image
        if is_dicom:
            img = load_dicom_image(filepath)
            if img is None:
                continue
        else:
            img = np.array(Image.open(filepath).convert("L"))

        img = cv2.resize(img, (224, 224))

        # Apply corruption if specified
        if corruption_type and corruption_type in CORRUPTION_FUNCTIONS:
            img = CORRUPTION_FUNCTIONS[corruption_type](img)
        elif corruption_type and corruption_type in STRESS_TEST_FUNCTIONS:
            img = STRESS_TEST_FUNCTIONS[corruption_type](img)

        img_eq = cv2.equalizeHist(img)

        logits = predict(img_eq)
        T = temp_scaler.get_temperature(img_eq)
        probs = _softmax(logits / T)
        primary_pred = int(probs.argmax())
        primary_conf = float(probs.max())

        all_probs.append(probs)
        all_labels.append(ci)
        correct = primary_pred == ci
        all_correct.append(correct)

        per_class_total[ci] += 1
        confusion_matrix[cn][CLASS_NAMES[primary_pred]] += 1
        if correct:
            per_class_correct[ci] += 1

        # 4-preproc check
        views = get_view_images(img_eq)
        preproc_preds = []
        for name in ["original", "histeq", "clahe", "blur0.5"]:
            vl = predict(views[name])
            preproc_preds.append(int(vl.argmax()))
        preproc_agree = Counter(preproc_preds).most_common(1)[0][1]

        # 3-slice simulation
        img_f = img.astype(np.float32)
        prev = np.clip(img_f * 0.95, 0, 255).astype(np.uint8)
        prev = cv2.warpAffine(prev, np.float32([[1, 0, -2], [0, 1, -1]]), (224, 224))
        prev = cv2.equalizeHist(prev)
        nxt = np.clip(img_f * 1.05, 0, 255).astype(np.uint8)
        nxt = cv2.warpAffine(nxt, np.float32([[1, 0, 2], [0, 1, 1]]), (224, 224))
        nxt = cv2.equalizeHist(nxt)

        # CAM overlap
        gradcam = GradCAM(model, target_layer)
        slices_t = torch.cat([to_tensor(prev), to_tensor(img_eq), to_tensor(nxt)])
        with torch.enable_grad():
            cams, _ = gradcam.generate(slices_t)
        cn_np = cams.detach().cpu().numpy()
        iou_01 = cam_iou(cn_np[0], cn_np[1])
        iou_12 = cam_iou(cn_np[1], cn_np[2])
        iou_02 = cam_iou(cn_np[0], cn_np[2])
        cam_overlap = (iou_01 + iou_12 + iou_02) / 3.0

        flag = (
            primary_conf < conf_thresh
            or preproc_agree < preproc_thresh
            or cam_overlap < cam_thresh
        )

        if flag:
            abstained += 1
        else:
            unflagged_total += 1
            if not correct:
                unflagged_errors += 1

        # Track failures
        if not correct and len(failures) < max_failures:
            error_type = "unflagged_error" if not flag else "misclassification"

            failures.append(FailureCase(
                filepath=str(filepath),
                true_label=cn,
                predicted_label=CLASS_NAMES[primary_pred],
                confidence=primary_conf,
                probabilities={CLASS_NAMES[i]: float(probs[i]) for i in range(4)},
                abstained=flag,
                error_type=error_type,
                corruption_type=corruption_type,
                image_base64=image_to_base64(img),
            ))

    n = len(all_labels)
    if n == 0:
        return BucketMetrics(
            bucket_id=bucket_id,
            bucket_name=BUCKETS[bucket_id],
            sample_count=0,
            accuracy=0.0,
            confident_accuracy=0.0,
            abstention_rate=0.0,
            unflagged_error_rate=0.0,
            ece=0.0,
            per_class_accuracy={cn: None for cn in CLASS_NAMES[:4]},
            per_class_counts={cn: 0 for cn in CLASS_NAMES[:4]},
            confusion_matrix=confusion_matrix,
            failures=failures,
        )

    accuracy = sum(all_correct) / n
    confident_acc = ((unflagged_total - unflagged_errors) / unflagged_total
                     if unflagged_total > 0 else 0.0)
    abstention_rate = abstained / n
    unflagged_err = (unflagged_errors / unflagged_total
                     if unflagged_total > 0 else 0.0)

    # ECE
    probs_t = torch.tensor(np.array(all_probs), dtype=torch.float32)
    labels_t = torch.tensor(all_labels, dtype=torch.long)
    ece = compute_ece(probs_t, labels_t, n_bins=15)

    per_class_acc = {}
    for i in range(4):
        if per_class_total[i] > 0:
            per_class_acc[CLASS_NAMES[i]] = round(per_class_correct[i] / per_class_total[i], 4)
        else:
            per_class_acc[CLASS_NAMES[i]] = None

    per_class_counts = {CLASS_NAMES[i]: per_class_total[i] for i in range(4)}

    return BucketMetrics(
        bucket_id=bucket_id,
        bucket_name=BUCKETS[bucket_id],
        sample_count=n,
        accuracy=round(accuracy, 4),
        confident_accuracy=round(confident_acc, 4),
        abstention_rate=round(abstention_rate, 4),
        unflagged_error_rate=round(unflagged_err, 4),
        ece=round(ece, 4),
        per_class_accuracy=per_class_acc,
        per_class_counts=per_class_counts,
        confusion_matrix=confusion_matrix,
        failures=failures,
    )


def evaluate_corruption_bucket(
    model: nn.Module,
    device: torch.device,
    transform: transforms.Compose,
    temp_scaler: DomainTemperatureScaler,
    source_path: Path,
    thresholds: Dict[str, float],
    max_failures: int = 30,
) -> BucketMetrics:
    """
    Evaluate model on corrupted versions of source images.

    Creates synthetic corruptions on-the-fly from source images.
    """
    all_sub_metrics = []
    all_failures = []

    for corruption_name, corruption_fn in CORRUPTION_FUNCTIONS.items():
        print(f"    Corruption: {corruption_name}")
        metrics = evaluate_bucket(
            model, device, transform, temp_scaler,
            "C", source_path, thresholds,
            max_failures=5,  # Fewer per corruption type
            corruption_type=corruption_name,
        )
        all_sub_metrics.append(metrics)
        all_failures.extend(metrics.failures[:3])  # Top 3 per corruption

    # Aggregate metrics
    if not all_sub_metrics:
        return BucketMetrics(
            bucket_id="C",
            bucket_name=BUCKETS["C"],
            sample_count=0,
            accuracy=0.0,
            confident_accuracy=0.0,
            abstention_rate=0.0,
            unflagged_error_rate=0.0,
            ece=0.0,
            per_class_accuracy={cn: None for cn in CLASS_NAMES[:4]},
            per_class_counts={cn: 0 for cn in CLASS_NAMES[:4]},
            confusion_matrix={cn: {cn2: 0 for cn2 in CLASS_NAMES[:4]} for cn in CLASS_NAMES[:4]},
            failures=[],
        )

    total_samples = sum(m.sample_count for m in all_sub_metrics)
    if total_samples == 0:
        total_samples = 1  # Avoid division by zero

    # Weighted averages
    accuracy = sum(m.accuracy * m.sample_count for m in all_sub_metrics) / total_samples
    confident_acc = sum(m.confident_accuracy * m.sample_count for m in all_sub_metrics) / total_samples
    abstention_rate = sum(m.abstention_rate * m.sample_count for m in all_sub_metrics) / total_samples
    unflagged_err = sum(m.unflagged_error_rate * m.sample_count for m in all_sub_metrics) / total_samples
    ece = sum(m.ece * m.sample_count for m in all_sub_metrics) / total_samples

    # Aggregate confusion matrix
    agg_confusion = {cn: {cn2: 0 for cn2 in CLASS_NAMES[:4]} for cn in CLASS_NAMES[:4]}
    for m in all_sub_metrics:
        for true_cn in CLASS_NAMES[:4]:
            for pred_cn in CLASS_NAMES[:4]:
                agg_confusion[true_cn][pred_cn] += m.confusion_matrix[true_cn][pred_cn]

    # Aggregate per-class counts
    agg_counts = {cn: 0 for cn in CLASS_NAMES[:4]}
    for m in all_sub_metrics:
        for cn in CLASS_NAMES[:4]:
            agg_counts[cn] += m.per_class_counts[cn]

    return BucketMetrics(
        bucket_id="C",
        bucket_name=BUCKETS["C"],
        sample_count=total_samples,
        accuracy=round(accuracy, 4),
        confident_accuracy=round(confident_acc, 4),
        abstention_rate=round(abstention_rate, 4),
        unflagged_error_rate=round(unflagged_err, 4),
        ece=round(ece, 4),
        per_class_accuracy={cn: None for cn in CLASS_NAMES[:4]},  # Complex to aggregate
        per_class_counts=agg_counts,
        confusion_matrix=agg_confusion,
        failures=all_failures[:max_failures],
    )


def evaluate_stress_bucket(
    model: nn.Module,
    device: torch.device,
    transform: transforms.Compose,
    temp_scaler: DomainTemperatureScaler,
    source_path: Path,
    thresholds: Dict[str, float],
    max_failures: int = 30,
) -> BucketMetrics:
    """
    Evaluate model on stress-tested versions of source images.
    """
    all_sub_metrics = []
    all_failures = []

    for stress_name, stress_fn in STRESS_TEST_FUNCTIONS.items():
        print(f"    Stress test: {stress_name}")
        metrics = evaluate_bucket(
            model, device, transform, temp_scaler,
            "D", source_path, thresholds,
            max_failures=5,
            corruption_type=stress_name,
        )
        all_sub_metrics.append(metrics)
        all_failures.extend(metrics.failures[:3])

    # Aggregate metrics (same as corruption bucket)
    if not all_sub_metrics:
        return BucketMetrics(
            bucket_id="D",
            bucket_name=BUCKETS["D"],
            sample_count=0,
            accuracy=0.0,
            confident_accuracy=0.0,
            abstention_rate=0.0,
            unflagged_error_rate=0.0,
            ece=0.0,
            per_class_accuracy={cn: None for cn in CLASS_NAMES[:4]},
            per_class_counts={cn: 0 for cn in CLASS_NAMES[:4]},
            confusion_matrix={cn: {cn2: 0 for cn2 in CLASS_NAMES[:4]} for cn in CLASS_NAMES[:4]},
            failures=[],
        )

    total_samples = sum(m.sample_count for m in all_sub_metrics)
    if total_samples == 0:
        total_samples = 1

    accuracy = sum(m.accuracy * m.sample_count for m in all_sub_metrics) / total_samples
    confident_acc = sum(m.confident_accuracy * m.sample_count for m in all_sub_metrics) / total_samples
    abstention_rate = sum(m.abstention_rate * m.sample_count for m in all_sub_metrics) / total_samples
    unflagged_err = sum(m.unflagged_error_rate * m.sample_count for m in all_sub_metrics) / total_samples
    ece = sum(m.ece * m.sample_count for m in all_sub_metrics) / total_samples

    agg_confusion = {cn: {cn2: 0 for cn2 in CLASS_NAMES[:4]} for cn in CLASS_NAMES[:4]}
    for m in all_sub_metrics:
        for true_cn in CLASS_NAMES[:4]:
            for pred_cn in CLASS_NAMES[:4]:
                agg_confusion[true_cn][pred_cn] += m.confusion_matrix[true_cn][pred_cn]

    agg_counts = {cn: 0 for cn in CLASS_NAMES[:4]}
    for m in all_sub_metrics:
        for cn in CLASS_NAMES[:4]:
            agg_counts[cn] += m.per_class_counts[cn]

    return BucketMetrics(
        bucket_id="D",
        bucket_name=BUCKETS["D"],
        sample_count=total_samples,
        accuracy=round(accuracy, 4),
        confident_accuracy=round(confident_acc, 4),
        abstention_rate=round(abstention_rate, 4),
        unflagged_error_rate=round(unflagged_err, 4),
        ece=round(ece, 4),
        per_class_accuracy={cn: None for cn in CLASS_NAMES[:4]},
        per_class_counts=agg_counts,
        confusion_matrix=agg_confusion,
        failures=all_failures[:max_failures],
    )


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------

def generate_markdown_report(report: DomainEvalReport, output_path: Path):
    """Generate markdown report from evaluation results."""
    lines = []

    lines.append("# AutoScanAI Domain Evaluation Report")
    lines.append("")
    lines.append(f"**Generated:** {report.timestamp}")
    lines.append(f"**Model:** `{report.model_path}`")
    lines.append("")

    # Summary table
    lines.append("## Summary")
    lines.append("")
    lines.append("| Bucket | Samples | Accuracy | Confident Acc | Abstention | Unflagged Error | ECE |")
    lines.append("|--------|---------|----------|---------------|------------|-----------------|-----|")

    for bucket_id in ["A", "B", "C", "D"]:
        if bucket_id in report.bucket_metrics:
            m = report.bucket_metrics[bucket_id]
            lines.append(
                f"| **{bucket_id}**: {m.bucket_name} | {m.sample_count} | "
                f"{m.accuracy:.2%} | {m.confident_accuracy:.2%} | "
                f"{m.abstention_rate:.2%} | {m.unflagged_error_rate:.2%} | {m.ece:.4f} |"
            )

    lines.append("")

    # Overall metrics
    lines.append("## Overall Metrics")
    lines.append("")
    for key, value in report.overall_metrics.items():
        if isinstance(value, float):
            lines.append(f"- **{key}:** {value:.4f}")
        else:
            lines.append(f"- **{key}:** {value}")
    lines.append("")

    # Per-bucket details
    for bucket_id in ["A", "B", "C", "D"]:
        if bucket_id not in report.bucket_metrics:
            continue
        m = report.bucket_metrics[bucket_id]

        lines.append(f"## Bucket {bucket_id}: {m.bucket_name}")
        lines.append("")

        # Per-class accuracy
        lines.append("### Per-Class Performance")
        lines.append("")
        lines.append("| Class | Samples | Accuracy |")
        lines.append("|-------|---------|----------|")
        for cn in CLASS_NAMES[:4]:
            count = m.per_class_counts.get(cn, 0)
            acc = m.per_class_accuracy.get(cn)
            acc_str = f"{acc:.2%}" if acc is not None else "N/A"
            lines.append(f"| {cn} | {count} | {acc_str} |")
        lines.append("")

        # Confusion matrix
        lines.append("### Confusion Matrix")
        lines.append("")
        header = "| True \\ Pred | " + " | ".join(CLASS_NAMES[:4]) + " |"
        lines.append(header)
        lines.append("|" + "---|" * 5)
        for true_cn in CLASS_NAMES[:4]:
            row = f"| **{true_cn}** |"
            for pred_cn in CLASS_NAMES[:4]:
                count = m.confusion_matrix[true_cn][pred_cn]
                row += f" {count} |"
            lines.append(row)
        lines.append("")

        # Failure count
        lines.append(f"### Top Failures")
        lines.append(f"See `failures_bucket_{bucket_id}.html` for detailed failure analysis ({len(m.failures)} cases).")
        lines.append("")

    # Write file
    output_path.write_text("\n".join(lines))
    print(f"  Markdown report: {output_path}")


def generate_failures_html(failures: List[FailureCase], bucket_id: str, bucket_name: str, output_path: Path):
    """Generate HTML page with failure cases including images."""
    html = f"""<!DOCTYPE html>
<html>
<head>
    <title>Failures - Bucket {bucket_id}: {bucket_name}</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 20px; background: #f5f5f5; }}
        h1 {{ color: #333; }}
        .summary {{ background: white; padding: 15px; border-radius: 8px; margin-bottom: 20px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .failure-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 20px; }}
        .failure-card {{ background: white; border-radius: 8px; padding: 15px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .failure-card.unflagged {{ border-left: 4px solid #dc3545; }}
        .failure-card.flagged {{ border-left: 4px solid #ffc107; }}
        .failure-image {{ width: 128px; height: 128px; object-fit: contain; background: #000; border-radius: 4px; }}
        .failure-header {{ display: flex; gap: 15px; margin-bottom: 10px; }}
        .failure-info {{ flex: 1; }}
        .failure-info h3 {{ margin: 0 0 5px 0; font-size: 14px; }}
        .badge {{ display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: 600; }}
        .badge-danger {{ background: #f8d7da; color: #721c24; }}
        .badge-warning {{ background: #fff3cd; color: #856404; }}
        .badge-info {{ background: #cce5ff; color: #004085; }}
        .probs {{ font-size: 12px; color: #666; }}
        .probs-bar {{ height: 4px; background: #e9ecef; border-radius: 2px; margin-top: 2px; }}
        .probs-fill {{ height: 100%; background: #667eea; border-radius: 2px; }}
        .filepath {{ font-size: 10px; color: #999; word-break: break-all; margin-top: 10px; }}
    </style>
</head>
<body>
    <h1>Failure Analysis - Bucket {bucket_id}: {bucket_name}</h1>

    <div class="summary">
        <strong>Total Failures:</strong> {len(failures)} |
        <strong>Unflagged Errors:</strong> {sum(1 for f in failures if f.error_type == 'unflagged_error')} |
        <strong>Flagged (Abstained) Errors:</strong> {sum(1 for f in failures if f.error_type == 'misclassification')}
    </div>

    <div class="failure-grid">
"""

    for i, f in enumerate(failures):
        card_class = "unflagged" if f.error_type == "unflagged_error" else "flagged"
        badge_class = "badge-danger" if f.error_type == "unflagged_error" else "badge-warning"

        probs_html = ""
        for cn, prob in sorted(f.probabilities.items(), key=lambda x: -x[1]):
            width = prob * 100
            probs_html += f"""
                <div class="probs">
                    {cn}: {prob:.1%}
                    <div class="probs-bar"><div class="probs-fill" style="width: {width}%"></div></div>
                </div>
            """

        corruption_badge = ""
        if f.corruption_type:
            corruption_badge = f'<span class="badge badge-info">{f.corruption_type}</span>'

        html += f"""
        <div class="failure-card {card_class}">
            <div class="failure-header">
                <img src="data:image/png;base64,{f.image_base64 or ''}" class="failure-image" alt="Case {i+1}">
                <div class="failure-info">
                    <h3>True: {f.true_label} → Pred: {f.predicted_label}</h3>
                    <span class="badge {badge_class}">{f.error_type.replace('_', ' ').title()}</span>
                    {corruption_badge}
                    <div style="margin-top: 8px;">
                        <strong>Confidence:</strong> {f.confidence:.1%}
                    </div>
                </div>
            </div>
            {probs_html}
            <div class="filepath">{f.filepath}</div>
        </div>
"""

    html += """
    </div>
</body>
</html>
"""

    output_path.write_text(html)
    print(f"  Failures HTML: {output_path}")


def generate_json_report(report: DomainEvalReport, output_path: Path):
    """Generate JSON report."""
    # Convert to dict, excluding image data from failures
    report_dict = {
        "timestamp": report.timestamp,
        "model_path": report.model_path,
        "overall_metrics": report.overall_metrics,
        "config": report.config,
        "bucket_metrics": {},
    }

    for bucket_id, metrics in report.bucket_metrics.items():
        metrics_dict = asdict(metrics)
        # Remove image data from failures
        for f in metrics_dict.get("failures", []):
            f.pop("image_base64", None)
        report_dict["bucket_metrics"][bucket_id] = metrics_dict

    output_path.write_text(json.dumps(report_dict, indent=2))
    print(f"  JSON report: {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate AutoScanAI pipeline across domain buckets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Buckets:
  A - Training-like JPG set (standard test images)
  B - DICOM brain series (real medical DICOM files)
  C - Corruptions (blur/motion/noise applied to bucket A)
  D - Stress tests (skull-only/brain-masked/cropped from bucket A)

Example:
  python scripts/eval_domains.py --buckets A,C,D
  python scripts/eval_domains.py --output-dir results/domain_eval_v2
        """
    )
    parser.add_argument("--model", type=str, default=None,
                        help="Model checkpoint path (default: from manifest)")
    parser.add_argument("--buckets", type=str, default="A,B,C,D",
                        help="Comma-separated list of buckets to evaluate (default: A,B,C,D)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for reports (default: results/domain_eval_YYYYMMDD_HHMMSS)")
    parser.add_argument("--bucket-a-path", type=str, default=None,
                        help="Path to bucket A data (default: data/Testing)")
    parser.add_argument("--bucket-b-path", type=str, default=None,
                        help="Path to bucket B DICOM data (default: data/dicom_test)")
    parser.add_argument("--max-failures", type=int, default=30,
                        help="Maximum failures to track per bucket (default: 30)")
    parser.add_argument("--generate-corruptions", action="store_true",
                        help="Generate corrupted test data from bucket A")
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 70)
    print("AUTOSCANAI DOMAIN EVALUATION")
    print("=" * 70)
    print(f"Timestamp: {timestamp}")
    print()

    # Setup output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = ROOT / "results" / f"domain_eval_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # Parse buckets
    buckets_to_eval = [b.strip().upper() for b in args.buckets.split(",")]
    print(f"Buckets to evaluate: {buckets_to_eval}")
    print()

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load model
    if args.model:
        ckpt_path = Path(args.model)
    else:
        manifest_path = ROOT / "baselines" / "v1" / "checkpoint_manifest.json"
        if manifest_path.exists():
            with open(manifest_path) as f:
                manifest = json.load(f)
            ckpt_path = ROOT / manifest["primary_model"]["path"]
        else:
            # Fallback to default
            ckpt_path = ROOT / "models" / "autoscanai_resnet18_best.pth"

    if not ckpt_path.exists():
        print(f"ERROR: Model checkpoint not found: {ckpt_path}")
        sys.exit(1)

    model = DiverseModel(4)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    model = model.to(device).eval()
    print(f"Model: {ckpt_path.name}")

    # Load thresholds
    thresholds_path = ROOT / "baselines" / "v1" / "thresholds.json"
    if thresholds_path.exists():
        with open(thresholds_path) as f:
            all_thresholds = json.load(f)
        thresholds = all_thresholds.get("abstention_rules", DEFAULT_THRESHOLDS)
    else:
        thresholds = DEFAULT_THRESHOLDS
    print(f"Thresholds: conf={thresholds['conf_thresh']}, preproc={thresholds['preproc_thresh']}, cam={thresholds['cam_thresh']}")
    print()

    # Setup transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    temp_scaler = DomainTemperatureScaler()

    # Setup bucket paths
    bucket_paths = {
        "A": Path(args.bucket_a_path) if args.bucket_a_path else DEFAULT_BUCKET_PATHS["A"],
        "B": Path(args.bucket_b_path) if args.bucket_b_path else DEFAULT_BUCKET_PATHS["B"],
        "C": Path(args.bucket_a_path) if args.bucket_a_path else DEFAULT_BUCKET_PATHS["A"],  # Uses A as source
        "D": Path(args.bucket_a_path) if args.bucket_a_path else DEFAULT_BUCKET_PATHS["A"],  # Uses A as source
    }

    # Evaluate each bucket
    bucket_metrics = {}

    for bucket_id in buckets_to_eval:
        if bucket_id not in BUCKETS:
            print(f"Warning: Unknown bucket {bucket_id}, skipping")
            continue

        print(f"\n{'='*60}")
        print(f"BUCKET {bucket_id}: {BUCKETS[bucket_id]}")
        print(f"{'='*60}")

        bucket_path = bucket_paths[bucket_id]
        print(f"Path: {bucket_path}")

        if not bucket_path.exists():
            print(f"  Warning: Bucket path does not exist, skipping")
            continue

        if bucket_id == "A":
            # Standard evaluation
            metrics = evaluate_bucket(
                model, device, transform, temp_scaler,
                bucket_id, bucket_path, thresholds,
                max_failures=args.max_failures,
            )
        elif bucket_id == "B":
            # DICOM evaluation
            metrics = evaluate_bucket(
                model, device, transform, temp_scaler,
                bucket_id, bucket_path, thresholds,
                max_failures=args.max_failures,
            )
        elif bucket_id == "C":
            # Corruption evaluation (synthetic from bucket A)
            print("  Generating synthetic corruptions from source data...")
            metrics = evaluate_corruption_bucket(
                model, device, transform, temp_scaler,
                bucket_path, thresholds,
                max_failures=args.max_failures,
            )
        elif bucket_id == "D":
            # Stress test evaluation (synthetic from bucket A)
            print("  Generating stress test variants from source data...")
            metrics = evaluate_stress_bucket(
                model, device, transform, temp_scaler,
                bucket_path, thresholds,
                max_failures=args.max_failures,
            )

        bucket_metrics[bucket_id] = metrics

        # Print summary
        print(f"\n  Results for Bucket {bucket_id}:")
        print(f"    Samples:           {metrics.sample_count}")
        print(f"    Accuracy:          {metrics.accuracy:.2%}")
        print(f"    Confident Acc:     {metrics.confident_accuracy:.2%}")
        print(f"    Abstention Rate:   {metrics.abstention_rate:.2%}")
        print(f"    Unflagged Error:   {metrics.unflagged_error_rate:.2%}")
        print(f"    ECE:               {metrics.ece:.4f}")
        print(f"    Failures tracked:  {len(metrics.failures)}")

    # Compute overall metrics
    total_samples = sum(m.sample_count for m in bucket_metrics.values())
    if total_samples > 0:
        overall_accuracy = sum(m.accuracy * m.sample_count for m in bucket_metrics.values()) / total_samples
        overall_abstention = sum(m.abstention_rate * m.sample_count for m in bucket_metrics.values()) / total_samples
        overall_unflagged_err = sum(m.unflagged_error_rate * m.sample_count for m in bucket_metrics.values()) / total_samples
        overall_ece = sum(m.ece * m.sample_count for m in bucket_metrics.values()) / total_samples
    else:
        overall_accuracy = overall_abstention = overall_unflagged_err = overall_ece = 0.0

    overall_metrics = {
        "total_samples": total_samples,
        "weighted_accuracy": round(overall_accuracy, 4),
        "weighted_abstention_rate": round(overall_abstention, 4),
        "weighted_unflagged_error_rate": round(overall_unflagged_err, 4),
        "weighted_ece": round(overall_ece, 4),
        "buckets_evaluated": list(bucket_metrics.keys()),
    }

    # Create report
    report = DomainEvalReport(
        timestamp=timestamp,
        model_path=str(ckpt_path),
        bucket_metrics=bucket_metrics,
        overall_metrics=overall_metrics,
        config={
            "thresholds": thresholds,
            "device": str(device),
            "max_failures": args.max_failures,
        },
    )

    # Generate outputs
    print(f"\n{'='*60}")
    print("GENERATING REPORTS")
    print(f"{'='*60}")

    # JSON report
    json_path = output_dir / "domain_eval_results.json"
    generate_json_report(report, json_path)

    # Markdown report
    md_path = output_dir / "domain_eval_report.md"
    generate_markdown_report(report, md_path)

    # HTML failure reports per bucket
    for bucket_id, metrics in bucket_metrics.items():
        if metrics.failures:
            html_path = output_dir / f"failures_bucket_{bucket_id}.html"
            generate_failures_html(metrics.failures, bucket_id, metrics.bucket_name, html_path)

    # Print final summary
    print(f"\n{'='*70}")
    print("DOMAIN EVALUATION COMPLETE")
    print(f"{'='*70}")
    print(f"\nOverall Results:")
    print(f"  Total Samples:         {total_samples}")
    print(f"  Weighted Accuracy:     {overall_accuracy:.2%}")
    print(f"  Weighted Abstention:   {overall_abstention:.2%}")
    print(f"  Weighted Unflagged Err:{overall_unflagged_err:.2%}")
    print(f"  Weighted ECE:          {overall_ece:.4f}")
    print(f"\nOutputs saved to: {output_dir}")
    print(f"  - domain_eval_results.json")
    print(f"  - domain_eval_report.md")
    for bucket_id in bucket_metrics:
        if bucket_metrics[bucket_id].failures:
            print(f"  - failures_bucket_{bucket_id}.html")


if __name__ == "__main__":
    main()

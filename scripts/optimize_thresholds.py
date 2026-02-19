#!/usr/bin/env python3
"""
Multi-Objective Threshold Optimization
======================================

Optimizes reliability thresholds using multi-objective search:
- Minimize: Unflagged error rate (errors that pass all checks)
- Subject to: Abstention rate ≤ 12%
- Subject to: False flag rate ≤ 40% on clean data

Thresholds optimized:
- conf_thresh: Confidence threshold for abstention
- preproc_thresh: Preprocessing agreement threshold (1-4)
- cam_thresh: CAM overlap threshold for spatial consistency

Methods:
1. Grid search with constraint satisfaction
2. Bayesian optimization (optional, requires scikit-optimize)
3. Pareto front analysis

Output:
- Recommended thresholds
- Updated baselines/v1/thresholds.json
- Optimization report

Usage:
    python scripts/optimize_thresholds.py
    python scripts/optimize_thresholds.py --method bayesian --n-calls 100
    python scripts/optimize_thresholds.py --abstention-limit 0.15 --false-flag-limit 0.35

Author: AutoScanAI Team
"""

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Callable
from collections import Counter
import itertools

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import cv2
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


# =============================================================================
# Constants
# =============================================================================

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
NUM_CLASSES = 4

# Default search ranges
CONF_THRESH_RANGE = (0.50, 0.85)
PREPROC_THRESH_RANGE = (2, 4)  # Integer: 2, 3, or 4
CAM_THRESH_RANGE = (0.15, 0.50)

# Constraints
DEFAULT_ABSTENTION_LIMIT = 0.12  # ≤ 12%
DEFAULT_FALSE_FLAG_LIMIT = 0.40  # ≤ 40%

# Grid search resolution
GRID_CONF_STEPS = 15
GRID_CAM_STEPS = 15


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class ThresholdConfig:
    """Threshold configuration."""
    conf_thresh: float = 0.65
    preproc_thresh: int = 3
    cam_thresh: float = 0.30

    def to_dict(self) -> Dict[str, Any]:
        return {
            "conf_thresh": round(self.conf_thresh, 4),
            "preproc_thresh": self.preproc_thresh,
            "cam_thresh": round(self.cam_thresh, 4),
        }


@dataclass
class EvaluationResult:
    """Result of threshold evaluation."""
    thresholds: ThresholdConfig

    # Primary metrics
    unflagged_error_rate: float = 0.0  # Errors that pass all checks (minimize)
    abstention_rate: float = 0.0       # Samples flagged for review
    false_flag_rate: float = 0.0       # Correct predictions flagged (on clean)

    # Secondary metrics
    accuracy: float = 0.0
    confident_accuracy: float = 0.0    # Accuracy on non-abstained samples
    flagged_error_rate: float = 0.0    # Errors that are flagged

    # Counts
    total_samples: int = 0
    total_errors: int = 0
    unflagged_errors: int = 0
    flagged_errors: int = 0
    false_flags: int = 0
    true_flags: int = 0

    # Constraint satisfaction
    satisfies_abstention: bool = False
    satisfies_false_flag: bool = False
    satisfies_all: bool = False

    # Score (lower is better)
    objective_score: float = float('inf')

    def to_dict(self) -> Dict[str, Any]:
        return {
            "thresholds": self.thresholds.to_dict(),
            "unflagged_error_rate": round(self.unflagged_error_rate, 4),
            "abstention_rate": round(self.abstention_rate, 4),
            "false_flag_rate": round(self.false_flag_rate, 4),
            "accuracy": round(self.accuracy, 4),
            "confident_accuracy": round(self.confident_accuracy, 4),
            "flagged_error_rate": round(self.flagged_error_rate, 4),
            "total_samples": self.total_samples,
            "total_errors": self.total_errors,
            "unflagged_errors": self.unflagged_errors,
            "flagged_errors": self.flagged_errors,
            "false_flags": self.false_flags,
            "true_flags": self.true_flags,
            "satisfies_abstention": self.satisfies_abstention,
            "satisfies_false_flag": self.satisfies_false_flag,
            "satisfies_all": self.satisfies_all,
            "objective_score": round(self.objective_score, 6),
        }


@dataclass
class OptimizationResult:
    """Full optimization result."""
    timestamp: str
    method: str
    constraints: Dict[str, float]

    # Best result
    best_thresholds: ThresholdConfig
    best_result: EvaluationResult

    # Pareto front (all non-dominated solutions)
    pareto_front: List[EvaluationResult] = field(default_factory=list)

    # All evaluated points (for analysis)
    all_results: List[EvaluationResult] = field(default_factory=list)

    # Search statistics
    n_evaluated: int = 0
    n_feasible: int = 0
    search_time_seconds: float = 0.0


# =============================================================================
# Model and Inference
# =============================================================================

class ReliabilityModel(nn.Module):
    """Model for reliability evaluation."""

    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


class GradCAM:
    """GradCAM for CAM overlap computation."""

    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(
            lambda m, i, o: setattr(self, "activations", o.detach())
        )
        target_layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "gradients", go[0].detach())
        )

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
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)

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


def get_view_images(img):
    """Get 4 preprocessing views of an image."""
    views = {
        "original": img.copy(),
        "histeq": cv2.equalizeHist(img),
        "clahe": cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img),
        "blur0.5": cv2.GaussianBlur(img, (3, 3), 0.5),
    }
    return views


# =============================================================================
# Sample Data Structure
# =============================================================================

@dataclass
class SampleData:
    """Precomputed data for a single sample."""
    filepath: str
    true_label: int
    predicted_label: int
    confidence: float
    preproc_agreement: int  # How many of 4 views agree
    cam_overlap: float      # Average CAM IoU across slices
    is_correct: bool


def precompute_sample_data(
    model: nn.Module,
    device: torch.device,
    transform: Callable,
    data_dir: Path,
) -> List[SampleData]:
    """
    Precompute all necessary data for threshold evaluation.

    This is done once, then thresholds are evaluated quickly on cached data.
    """
    samples = []
    target_layer = model.backbone.layer4[-1]

    def to_tensor(arr):
        rgb = np.stack([arr] * 3, axis=-1).astype(np.uint8)
        pil = Image.fromarray(rgb)
        return transform(pil).unsqueeze(0).to(device)

    def predict(arr):
        with torch.no_grad():
            return model(to_tensor(arr)).cpu().numpy()[0]

    # Collect all files
    all_files = []
    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = data_dir / class_name
        if not class_dir.exists():
            continue
        for img_path in class_dir.glob("*.[jJpP][pPnN][gG]"):
            all_files.append((img_path, class_idx))

    logger.info(f"Precomputing data for {len(all_files)} samples...")

    for filepath, true_label in tqdm(all_files, desc="Precomputing"):
        try:
            img = cv2.imread(str(filepath), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (224, 224))
            img_eq = cv2.equalizeHist(img)

            # Primary prediction
            logits = predict(img_eq)
            probs = np.exp(logits) / np.exp(logits).sum()
            pred_label = int(probs.argmax())
            confidence = float(probs.max())

            # 4-preprocessing check
            views = get_view_images(img_eq)
            preproc_preds = []
            for name in ["original", "histeq", "clahe", "blur0.5"]:
                vl = predict(views[name])
                preproc_preds.append(int(vl.argmax()))
            preproc_agreement = Counter(preproc_preds).most_common(1)[0][1]

            # 3-slice CAM overlap simulation
            img_f = img.astype(np.float32)
            prev = np.clip(img_f * 0.95, 0, 255).astype(np.uint8)
            prev = cv2.warpAffine(prev, np.float32([[1, 0, -2], [0, 1, -1]]), (224, 224))
            prev = cv2.equalizeHist(prev)

            nxt = np.clip(img_f * 1.05, 0, 255).astype(np.uint8)
            nxt = cv2.warpAffine(nxt, np.float32([[1, 0, 2], [0, 1, 1]]), (224, 224))
            nxt = cv2.equalizeHist(nxt)

            gradcam = GradCAM(model, target_layer)
            slices_t = torch.cat([to_tensor(prev), to_tensor(img_eq), to_tensor(nxt)])

            with torch.enable_grad():
                cams, _ = gradcam.generate(slices_t)
            cn_np = cams.detach().cpu().numpy()

            iou_01 = cam_iou(cn_np[0], cn_np[1])
            iou_12 = cam_iou(cn_np[1], cn_np[2])
            iou_02 = cam_iou(cn_np[0], cn_np[2])
            cam_overlap = (iou_01 + iou_12 + iou_02) / 3.0

            samples.append(SampleData(
                filepath=str(filepath),
                true_label=true_label,
                predicted_label=pred_label,
                confidence=confidence,
                preproc_agreement=preproc_agreement,
                cam_overlap=cam_overlap,
                is_correct=(pred_label == true_label),
            ))

        except Exception as e:
            logger.warning(f"Failed to process {filepath}: {e}")
            continue

    logger.info(f"Precomputed {len(samples)} samples")
    return samples


# =============================================================================
# Threshold Evaluation
# =============================================================================

def evaluate_thresholds(
    samples: List[SampleData],
    thresholds: ThresholdConfig,
    abstention_limit: float = DEFAULT_ABSTENTION_LIMIT,
    false_flag_limit: float = DEFAULT_FALSE_FLAG_LIMIT,
) -> EvaluationResult:
    """
    Evaluate a threshold configuration on precomputed sample data.

    Args:
        samples: List of precomputed sample data
        thresholds: Threshold configuration to evaluate
        abstention_limit: Maximum allowed abstention rate
        false_flag_limit: Maximum allowed false flag rate

    Returns:
        EvaluationResult with all metrics
    """
    total = len(samples)
    if total == 0:
        return EvaluationResult(thresholds=thresholds)

    # Counters
    n_correct = 0
    n_errors = 0
    n_flagged = 0
    n_unflagged = 0
    n_flagged_errors = 0
    n_unflagged_errors = 0
    n_false_flags = 0  # Correct but flagged
    n_true_flags = 0   # Errors that are flagged

    for sample in samples:
        is_correct = sample.is_correct
        if is_correct:
            n_correct += 1
        else:
            n_errors += 1

        # Check if flagged (abstained)
        is_flagged = (
            sample.confidence < thresholds.conf_thresh or
            sample.preproc_agreement < thresholds.preproc_thresh or
            sample.cam_overlap < thresholds.cam_thresh
        )

        if is_flagged:
            n_flagged += 1
            if is_correct:
                n_false_flags += 1
            else:
                n_flagged_errors += 1
                n_true_flags += 1
        else:
            n_unflagged += 1
            if not is_correct:
                n_unflagged_errors += 1

    # Compute rates
    abstention_rate = n_flagged / total
    unflagged_error_rate = n_unflagged_errors / total if total > 0 else 0
    false_flag_rate = n_false_flags / n_correct if n_correct > 0 else 0
    flagged_error_rate = n_flagged_errors / n_errors if n_errors > 0 else 0
    accuracy = n_correct / total if total > 0 else 0
    confident_accuracy = (n_unflagged - n_unflagged_errors) / n_unflagged if n_unflagged > 0 else 0

    # Check constraints
    satisfies_abstention = abstention_rate <= abstention_limit
    satisfies_false_flag = false_flag_rate <= false_flag_limit
    satisfies_all = satisfies_abstention and satisfies_false_flag

    # Compute objective score (minimize unflagged error, with penalty for constraint violation)
    if satisfies_all:
        objective_score = unflagged_error_rate
    else:
        # Add penalty for constraint violations
        penalty = 0.0
        if not satisfies_abstention:
            penalty += 10 * (abstention_rate - abstention_limit)
        if not satisfies_false_flag:
            penalty += 10 * (false_flag_rate - false_flag_limit)
        objective_score = unflagged_error_rate + penalty

    return EvaluationResult(
        thresholds=thresholds,
        unflagged_error_rate=unflagged_error_rate,
        abstention_rate=abstention_rate,
        false_flag_rate=false_flag_rate,
        accuracy=accuracy,
        confident_accuracy=confident_accuracy,
        flagged_error_rate=flagged_error_rate,
        total_samples=total,
        total_errors=n_errors,
        unflagged_errors=n_unflagged_errors,
        flagged_errors=n_flagged_errors,
        false_flags=n_false_flags,
        true_flags=n_true_flags,
        satisfies_abstention=satisfies_abstention,
        satisfies_false_flag=satisfies_false_flag,
        satisfies_all=satisfies_all,
        objective_score=objective_score,
    )


# =============================================================================
# Optimization Methods
# =============================================================================

def grid_search(
    samples: List[SampleData],
    abstention_limit: float = DEFAULT_ABSTENTION_LIMIT,
    false_flag_limit: float = DEFAULT_FALSE_FLAG_LIMIT,
    conf_range: Tuple[float, float] = CONF_THRESH_RANGE,
    preproc_range: Tuple[int, int] = PREPROC_THRESH_RANGE,
    cam_range: Tuple[float, float] = CAM_THRESH_RANGE,
    n_conf_steps: int = GRID_CONF_STEPS,
    n_cam_steps: int = GRID_CAM_STEPS,
) -> Tuple[EvaluationResult, List[EvaluationResult]]:
    """
    Grid search over threshold space.

    Returns:
        Tuple of (best_result, all_results)
    """
    conf_values = np.linspace(conf_range[0], conf_range[1], n_conf_steps)
    preproc_values = list(range(preproc_range[0], preproc_range[1] + 1))
    cam_values = np.linspace(cam_range[0], cam_range[1], n_cam_steps)

    all_results = []
    best_result = None

    total_combinations = len(conf_values) * len(preproc_values) * len(cam_values)
    logger.info(f"Grid search: {total_combinations} combinations")

    for conf_thresh in tqdm(conf_values, desc="Grid search"):
        for preproc_thresh in preproc_values:
            for cam_thresh in cam_values:
                thresholds = ThresholdConfig(
                    conf_thresh=float(conf_thresh),
                    preproc_thresh=int(preproc_thresh),
                    cam_thresh=float(cam_thresh),
                )

                result = evaluate_thresholds(
                    samples, thresholds, abstention_limit, false_flag_limit
                )
                all_results.append(result)

                if result.satisfies_all:
                    if best_result is None or result.objective_score < best_result.objective_score:
                        best_result = result

    # If no feasible solution, find best infeasible one
    if best_result is None:
        logger.warning("No feasible solution found, selecting least infeasible")
        best_result = min(all_results, key=lambda r: r.objective_score)

    return best_result, all_results


def bayesian_optimization(
    samples: List[SampleData],
    abstention_limit: float = DEFAULT_ABSTENTION_LIMIT,
    false_flag_limit: float = DEFAULT_FALSE_FLAG_LIMIT,
    conf_range: Tuple[float, float] = CONF_THRESH_RANGE,
    preproc_range: Tuple[int, int] = PREPROC_THRESH_RANGE,
    cam_range: Tuple[float, float] = CAM_THRESH_RANGE,
    n_calls: int = 100,
    n_initial: int = 20,
) -> Tuple[EvaluationResult, List[EvaluationResult]]:
    """
    Bayesian optimization using scikit-optimize.

    Returns:
        Tuple of (best_result, all_results)
    """
    try:
        from skopt import gp_minimize
        from skopt.space import Real, Integer
    except ImportError:
        logger.warning("scikit-optimize not installed, falling back to grid search")
        return grid_search(
            samples, abstention_limit, false_flag_limit,
            conf_range, preproc_range, cam_range
        )

    all_results = []

    def objective(params):
        conf_thresh, preproc_thresh, cam_thresh = params

        thresholds = ThresholdConfig(
            conf_thresh=float(conf_thresh),
            preproc_thresh=int(preproc_thresh),
            cam_thresh=float(cam_thresh),
        )

        result = evaluate_thresholds(
            samples, thresholds, abstention_limit, false_flag_limit
        )
        all_results.append(result)

        return result.objective_score

    space = [
        Real(conf_range[0], conf_range[1], name='conf_thresh'),
        Integer(preproc_range[0], preproc_range[1], name='preproc_thresh'),
        Real(cam_range[0], cam_range[1], name='cam_thresh'),
    ]

    logger.info(f"Bayesian optimization: {n_calls} iterations")

    result = gp_minimize(
        objective,
        space,
        n_calls=n_calls,
        n_initial_points=n_initial,
        random_state=42,
        verbose=False,
    )

    # Find best result
    best_result = min(
        [r for r in all_results if r.satisfies_all],
        key=lambda r: r.objective_score,
        default=min(all_results, key=lambda r: r.objective_score)
    )

    return best_result, all_results


def find_pareto_front(results: List[EvaluationResult]) -> List[EvaluationResult]:
    """
    Find Pareto-optimal solutions.

    Objectives (all to minimize):
    1. Unflagged error rate
    2. Abstention rate
    3. False flag rate
    """
    pareto_front = []

    for result in results:
        is_dominated = False

        for other in results:
            if result is other:
                continue

            # Check if 'other' dominates 'result'
            # (all objectives at least as good, and at least one strictly better)
            other_better_or_equal = (
                other.unflagged_error_rate <= result.unflagged_error_rate and
                other.abstention_rate <= result.abstention_rate and
                other.false_flag_rate <= result.false_flag_rate
            )
            other_strictly_better = (
                other.unflagged_error_rate < result.unflagged_error_rate or
                other.abstention_rate < result.abstention_rate or
                other.false_flag_rate < result.false_flag_rate
            )

            if other_better_or_equal and other_strictly_better:
                is_dominated = True
                break

        if not is_dominated:
            pareto_front.append(result)

    return pareto_front


# =============================================================================
# Main Optimization
# =============================================================================

def optimize_thresholds(
    model_path: Path,
    data_dir: Path,
    method: str = "grid",
    abstention_limit: float = DEFAULT_ABSTENTION_LIMIT,
    false_flag_limit: float = DEFAULT_FALSE_FLAG_LIMIT,
    n_calls: int = 100,
    device: str = "cuda",
) -> OptimizationResult:
    """
    Main optimization function.

    Args:
        model_path: Path to model checkpoint
        data_dir: Path to evaluation data
        method: Optimization method ('grid' or 'bayesian')
        abstention_limit: Maximum abstention rate constraint
        false_flag_limit: Maximum false flag rate constraint
        n_calls: Number of iterations for Bayesian optimization
        device: Torch device

    Returns:
        OptimizationResult with best thresholds and analysis
    """
    import time
    start_time = time.time()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    device = torch.device(device if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # Load model
    logger.info(f"Loading model: {model_path}")
    model = ReliabilityModel(NUM_CLASSES)

    if model_path.exists():
        ckpt = torch.load(str(model_path), map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)

    model = model.to(device)
    model.eval()

    # Setup transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    # Precompute sample data
    samples = precompute_sample_data(model, device, transform, data_dir)

    if not samples:
        raise ValueError(f"No samples found in {data_dir}")

    # Run optimization
    logger.info(f"Running {method} optimization...")
    logger.info(f"Constraints: abstention≤{abstention_limit:.1%}, false_flag≤{false_flag_limit:.1%}")

    if method == "bayesian":
        best_result, all_results = bayesian_optimization(
            samples, abstention_limit, false_flag_limit, n_calls=n_calls
        )
    else:
        best_result, all_results = grid_search(
            samples, abstention_limit, false_flag_limit
        )

    # Find Pareto front
    feasible_results = [r for r in all_results if r.satisfies_all]
    pareto_front = find_pareto_front(feasible_results) if feasible_results else []

    elapsed_time = time.time() - start_time

    return OptimizationResult(
        timestamp=timestamp,
        method=method,
        constraints={
            "abstention_limit": abstention_limit,
            "false_flag_limit": false_flag_limit,
        },
        best_thresholds=best_result.thresholds,
        best_result=best_result,
        pareto_front=pareto_front,
        all_results=all_results,
        n_evaluated=len(all_results),
        n_feasible=len(feasible_results),
        search_time_seconds=elapsed_time,
    )


def update_thresholds_file(
    opt_result: OptimizationResult,
    output_path: Path,
) -> None:
    """
    Update baselines/v1/thresholds.json with optimized thresholds.
    """
    # Load existing file if it exists
    if output_path.exists():
        with open(output_path) as f:
            existing = json.load(f)
    else:
        existing = {}

    # Update with new thresholds
    existing["abstention_rules"] = opt_result.best_thresholds.to_dict()

    # Add optimization metadata
    existing["optimization_metadata"] = {
        "timestamp": opt_result.timestamp,
        "method": opt_result.method,
        "constraints": opt_result.constraints,
        "metrics": {
            "unflagged_error_rate": opt_result.best_result.unflagged_error_rate,
            "abstention_rate": opt_result.best_result.abstention_rate,
            "false_flag_rate": opt_result.best_result.false_flag_rate,
            "confident_accuracy": opt_result.best_result.confident_accuracy,
        },
        "search_stats": {
            "n_evaluated": opt_result.n_evaluated,
            "n_feasible": opt_result.n_feasible,
            "search_time_seconds": round(opt_result.search_time_seconds, 2),
        },
    }

    # Ensure directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Write file
    with open(output_path, 'w') as f:
        json.dump(existing, f, indent=2)

    logger.info(f"Updated thresholds file: {output_path}")


def print_optimization_report(opt_result: OptimizationResult) -> None:
    """Print detailed optimization report."""
    print("\n" + "=" * 70)
    print("THRESHOLD OPTIMIZATION REPORT")
    print("=" * 70)

    print(f"\nTimestamp: {opt_result.timestamp}")
    print(f"Method: {opt_result.method}")
    print(f"Search time: {opt_result.search_time_seconds:.1f}s")
    print(f"Configurations evaluated: {opt_result.n_evaluated}")
    print(f"Feasible solutions: {opt_result.n_feasible}")

    print(f"\nConstraints:")
    print(f"  Abstention rate ≤ {opt_result.constraints['abstention_limit']:.1%}")
    print(f"  False flag rate ≤ {opt_result.constraints['false_flag_limit']:.1%}")

    print(f"\n{'='*70}")
    print("RECOMMENDED THRESHOLDS")
    print("=" * 70)

    best = opt_result.best_result
    print(f"\n  conf_thresh:    {best.thresholds.conf_thresh:.4f}")
    print(f"  preproc_thresh: {best.thresholds.preproc_thresh}")
    print(f"  cam_thresh:     {best.thresholds.cam_thresh:.4f}")

    print(f"\n{'='*70}")
    print("PERFORMANCE METRICS")
    print("=" * 70)

    print(f"\n  Primary Objective:")
    print(f"    Unflagged error rate: {best.unflagged_error_rate:.4f} ({best.unflagged_error_rate:.2%})")

    print(f"\n  Constraints:")
    status_abs = "✓ SATISFIED" if best.satisfies_abstention else "✗ VIOLATED"
    status_ff = "✓ SATISFIED" if best.satisfies_false_flag else "✗ VIOLATED"
    print(f"    Abstention rate:      {best.abstention_rate:.4f} ({best.abstention_rate:.2%}) {status_abs}")
    print(f"    False flag rate:      {best.false_flag_rate:.4f} ({best.false_flag_rate:.2%}) {status_ff}")

    print(f"\n  Additional Metrics:")
    print(f"    Overall accuracy:     {best.accuracy:.4f} ({best.accuracy:.2%})")
    print(f"    Confident accuracy:   {best.confident_accuracy:.4f} ({best.confident_accuracy:.2%})")
    print(f"    Flagged error rate:   {best.flagged_error_rate:.4f} ({best.flagged_error_rate:.2%})")

    print(f"\n  Counts (N={best.total_samples}):")
    print(f"    Total errors:         {best.total_errors}")
    print(f"    Unflagged errors:     {best.unflagged_errors}")
    print(f"    Flagged errors:       {best.flagged_errors}")
    print(f"    False flags:          {best.false_flags}")

    if opt_result.pareto_front:
        print(f"\n{'='*70}")
        print("PARETO FRONT (Top 5)")
        print("=" * 70)
        print(f"\n{'Conf':>6} {'Prep':>5} {'CAM':>6} | {'Unflag':>7} {'Abst':>7} {'FalseF':>7}")
        print("-" * 50)

        sorted_pareto = sorted(opt_result.pareto_front, key=lambda r: r.unflagged_error_rate)[:5]
        for r in sorted_pareto:
            print(f"{r.thresholds.conf_thresh:>6.3f} {r.thresholds.preproc_thresh:>5d} "
                  f"{r.thresholds.cam_thresh:>6.3f} | {r.unflagged_error_rate:>6.2%} "
                  f"{r.abstention_rate:>6.2%} {r.false_flag_rate:>6.2%}")

    print("\n" + "=" * 70)


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Multi-objective threshold optimization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Optimizes reliability thresholds to:
  - Minimize unflagged error rate
  - Subject to: abstention rate ≤ 12%
  - Subject to: false flag rate ≤ 40%

Examples:
    python scripts/optimize_thresholds.py
    python scripts/optimize_thresholds.py --method bayesian --n-calls 200
    python scripts/optimize_thresholds.py --abstention-limit 0.15 --false-flag-limit 0.35
        """
    )

    parser.add_argument("--model", type=Path, default=None,
                       help="Model checkpoint path")
    parser.add_argument("--data-dir", type=Path, default=None,
                       help="Evaluation data directory")
    parser.add_argument("--output", type=Path, default=None,
                       help="Output thresholds.json path")

    parser.add_argument("--method", choices=["grid", "bayesian"], default="grid",
                       help="Optimization method (default: grid)")
    parser.add_argument("--n-calls", type=int, default=100,
                       help="Iterations for Bayesian optimization (default: 100)")

    parser.add_argument("--abstention-limit", type=float, default=DEFAULT_ABSTENTION_LIMIT,
                       help=f"Max abstention rate (default: {DEFAULT_ABSTENTION_LIMIT})")
    parser.add_argument("--false-flag-limit", type=float, default=DEFAULT_FALSE_FLAG_LIMIT,
                       help=f"Max false flag rate (default: {DEFAULT_FALSE_FLAG_LIMIT})")

    parser.add_argument("--save-all-results", action="store_true",
                       help="Save all evaluated configurations")
    parser.add_argument("--dry-run", action="store_true",
                       help="Don't update thresholds.json")

    args = parser.parse_args()

    # Set defaults
    if args.model is None:
        manifest_path = ROOT / "baselines" / "v1" / "checkpoint_manifest.json"
        if manifest_path.exists():
            with open(manifest_path) as f:
                manifest = json.load(f)
            args.model = ROOT / manifest["primary_model"]["path"]
        else:
            args.model = ROOT / "models" / "autoscanai_resnet18_best.pth"

    if args.data_dir is None:
        args.data_dir = ROOT / "data" / "Testing"

    if args.output is None:
        args.output = ROOT / "baselines" / "v1" / "thresholds.json"

    # Validate paths
    if not args.model.exists():
        logger.error(f"Model not found: {args.model}")
        return 1

    if not args.data_dir.exists():
        logger.error(f"Data directory not found: {args.data_dir}")
        return 1

    # Run optimization
    try:
        opt_result = optimize_thresholds(
            model_path=args.model,
            data_dir=args.data_dir,
            method=args.method,
            abstention_limit=args.abstention_limit,
            false_flag_limit=args.false_flag_limit,
            n_calls=args.n_calls,
        )
    except Exception as e:
        logger.error(f"Optimization failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

    # Print report
    print_optimization_report(opt_result)

    # Save results
    if not args.dry_run:
        update_thresholds_file(opt_result, args.output)

        # Save full optimization report
        report_path = args.output.parent / f"optimization_report_{opt_result.timestamp}.json"
        report_data = {
            "timestamp": opt_result.timestamp,
            "method": opt_result.method,
            "constraints": opt_result.constraints,
            "best_result": opt_result.best_result.to_dict(),
            "pareto_front": [r.to_dict() for r in opt_result.pareto_front],
            "search_stats": {
                "n_evaluated": opt_result.n_evaluated,
                "n_feasible": opt_result.n_feasible,
                "search_time_seconds": opt_result.search_time_seconds,
            },
        }

        if args.save_all_results:
            report_data["all_results"] = [r.to_dict() for r in opt_result.all_results]

        with open(report_path, 'w') as f:
            json.dump(report_data, f, indent=2)
        logger.info(f"Saved optimization report: {report_path}")

    print(f"\nThresholds {'would be' if args.dry_run else 'have been'} updated in: {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

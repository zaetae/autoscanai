#!/usr/bin/env python3
"""
CAM Fusion Module - Enhanced Detection Precision

Provides intelligent CAM fusion and adaptive thresholding for improved
tumor localization precision.

Primary Features:
1. Consensus CAM Fusion - Combines ResNet18 + ResNet50 CAMs for higher precision
2. Adaptive Thresholding - Uses Otsu's method with fallback to percentile

Strategy:
- Use consensus CAM (AND mode) for high-precision localization
- Fall back to adaptive thresholding if consensus produces poor results
- Quality metrics determine which approach to use

Author: AutoScanAI Team
"""

import numpy as np
import logging
from pathlib import Path
from typing import Dict, Tuple, Optional, Literal, Union
from dataclasses import dataclass, field
from skimage import filters

logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class FusionConfig:
    """Configuration for CAM fusion and thresholding."""

    # Consensus settings
    consensus_mode: Literal['and', 'average', 'confidence_weighted'] = 'and'
    min_models_for_consensus: int = 2

    # Adaptive thresholding settings
    primary_threshold_method: Literal['otsu', 'adaptive_otsu', 'percentile'] = 'adaptive_otsu'
    fallback_threshold_method: Literal['percentile', 'fixed'] = 'percentile'
    percentile_value: int = 85  # For percentile method
    fixed_threshold: float = 0.3  # For fixed method

    # Quality thresholds for fallback
    min_coverage_percent: float = 0.5  # Below this triggers fallback
    max_coverage_percent: float = 40.0  # Above this triggers fallback
    min_peakiness: float = 1.5  # Below this triggers fallback

    # Brain mask
    apply_brain_mask: bool = True

    def __post_init__(self):
        if self.percentile_value < 50 or self.percentile_value > 99:
            raise ValueError(f"percentile_value must be 50-99, got {self.percentile_value}")


@dataclass
class FusionResult:
    """Result of CAM fusion with quality metrics."""

    # Core outputs
    heatmap: np.ndarray
    mask: np.ndarray
    threshold_used: float

    # Quality metrics
    coverage_percent: float
    peakiness: float
    entropy: float

    # Method info
    fusion_method: str  # 'consensus_and', 'consensus_average', 'single_model'
    threshold_method: str  # 'otsu', 'adaptive_otsu', 'percentile', 'fixed'
    used_fallback: bool
    fallback_reason: Optional[str] = None

    # Individual model info (if consensus)
    individual_heatmaps: Dict[str, np.ndarray] = field(default_factory=dict)
    model_predictions: Dict[str, Dict] = field(default_factory=dict)

    # Consensus prediction
    consensus_class: Optional[int] = None
    consensus_confidence: Optional[float] = None

    def to_dict(self) -> Dict:
        """Convert to JSON-serializable dict."""
        return {
            'threshold_used': float(self.threshold_used),
            'coverage_percent': float(self.coverage_percent),
            'peakiness': float(self.peakiness),
            'entropy': float(self.entropy),
            'fusion_method': self.fusion_method,
            'threshold_method': self.threshold_method,
            'used_fallback': self.used_fallback,
            'fallback_reason': self.fallback_reason,
            'consensus_class': self.consensus_class,
            'consensus_confidence': float(self.consensus_confidence) if self.consensus_confidence else None,
            'model_predictions': self.model_predictions,
        }


# =============================================================================
# ADAPTIVE THRESHOLDING
# =============================================================================

def compute_adaptive_otsu_threshold(
    heatmap: np.ndarray,
    brain_mask: Optional[np.ndarray] = None,
    min_threshold: float = 0.1,
    max_threshold: float = 0.9,
) -> Tuple[float, Dict]:
    """
    Compute adaptive Otsu threshold with quality checks.

    Uses Otsu's method on non-zero values within the brain region.
    Falls back to percentile if Otsu produces unreasonable results.

    Args:
        heatmap: Normalized CAM heatmap (0-1)
        brain_mask: Optional brain region mask
        min_threshold: Minimum acceptable threshold
        max_threshold: Maximum acceptable threshold

    Returns:
        (threshold, info_dict)
    """
    info = {
        'method': 'adaptive_otsu',
        'fallback_used': False,
    }

    # Apply brain mask if provided
    if brain_mask is not None:
        masked_values = heatmap[brain_mask > 0]
    else:
        masked_values = heatmap.flatten()

    # Get non-zero values
    nonzero = masked_values[masked_values > 0.01]

    if len(nonzero) < 100:
        # Not enough data for Otsu - use percentile
        info['fallback_used'] = True
        info['fallback_reason'] = 'insufficient_nonzero_values'
        threshold = np.percentile(heatmap, 85) if heatmap.max() > 0 else 0.3
        info['method'] = 'percentile_fallback'
        return max(min_threshold, threshold), info

    try:
        # Compute Otsu threshold
        threshold = filters.threshold_otsu(nonzero)
        info['raw_otsu'] = float(threshold)

        # Validate threshold is reasonable
        if threshold < min_threshold:
            info['fallback_used'] = True
            info['fallback_reason'] = f'otsu_too_low ({threshold:.3f} < {min_threshold})'
            threshold = min_threshold
        elif threshold > max_threshold:
            info['fallback_used'] = True
            info['fallback_reason'] = f'otsu_too_high ({threshold:.3f} > {max_threshold})'
            threshold = max_threshold

    except Exception as e:
        # Otsu failed - use percentile
        info['fallback_used'] = True
        info['fallback_reason'] = f'otsu_exception: {str(e)}'
        threshold = np.percentile(heatmap, 85) if heatmap.max() > 0 else 0.3
        info['method'] = 'percentile_fallback'

    return float(threshold), info


def compute_multi_otsu_threshold(
    heatmap: np.ndarray,
    n_classes: int = 3,
    select_class: int = -1,  # -1 = highest intensity class
) -> Tuple[float, Dict]:
    """
    Multi-level Otsu thresholding for better tumor/background separation.

    Segments into n_classes and selects threshold for high-intensity class.

    Args:
        heatmap: Normalized CAM heatmap (0-1)
        n_classes: Number of intensity classes (default: 3 = bg/tissue/tumor)
        select_class: Which class threshold to use (-1 = highest)

    Returns:
        (threshold, info_dict)
    """
    info = {'method': 'multi_otsu', 'n_classes': n_classes}

    nonzero = heatmap[heatmap > 0.01].flatten()

    if len(nonzero) < 100:
        return 0.3, {'method': 'multi_otsu_fallback', 'reason': 'insufficient_data'}

    try:
        thresholds = filters.threshold_multiotsu(nonzero, classes=n_classes)
        info['all_thresholds'] = [float(t) for t in thresholds]

        # Select threshold (default: highest = tumor region)
        if select_class == -1:
            threshold = thresholds[-1]  # Highest threshold
        else:
            threshold = thresholds[min(select_class, len(thresholds) - 1)]

        info['selected_threshold'] = float(threshold)
        return float(threshold), info

    except Exception as e:
        info['error'] = str(e)
        return 0.3, info


# =============================================================================
# CONSENSUS CAM FUSION
# =============================================================================

def fuse_cams_and(
    heatmaps: Dict[str, np.ndarray],
    normalize: bool = True,
) -> np.ndarray:
    """
    AND fusion: Multiply normalized heatmaps.

    Produces intersection - areas where ALL models show high attention.
    Good for high precision (reduces false positives).

    Args:
        heatmaps: Dict mapping model name to heatmap
        normalize: Normalize each heatmap before fusion

    Returns:
        Fused heatmap (H, W)
    """
    if not heatmaps:
        raise ValueError("No heatmaps provided for fusion")

    first_shape = next(iter(heatmaps.values())).shape
    fused = np.ones(first_shape, dtype=np.float32)

    for name, hmap in heatmaps.items():
        # Resize if needed
        if hmap.shape != first_shape:
            from skimage.transform import resize
            hmap = resize(hmap, first_shape, preserve_range=True)

        # Normalize to 0-1
        if normalize:
            hmap_min, hmap_max = hmap.min(), hmap.max()
            if hmap_max > hmap_min:
                hmap = (hmap - hmap_min) / (hmap_max - hmap_min)
            else:
                hmap = np.zeros_like(hmap)

        fused *= hmap

    # Re-normalize result
    if fused.max() > 0:
        fused = fused / fused.max()

    return fused.astype(np.float32)


def fuse_cams_average(
    heatmaps: Dict[str, np.ndarray],
    weights: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """
    AVERAGE fusion: Weighted average of heatmaps.

    Produces union-like behavior - areas where ANY model shows attention.
    Good for high recall (reduces false negatives).

    Args:
        heatmaps: Dict mapping model name to heatmap
        weights: Optional weights per model (default: equal weights)

    Returns:
        Fused heatmap (H, W)
    """
    if not heatmaps:
        raise ValueError("No heatmaps provided for fusion")

    first_shape = next(iter(heatmaps.values())).shape

    # Default weights
    if weights is None:
        weights = {name: 1.0 / len(heatmaps) for name in heatmaps}

    # Normalize weights
    total_weight = sum(weights.values())
    weights = {k: v / total_weight for k, v in weights.items()}

    fused = np.zeros(first_shape, dtype=np.float32)

    for name, hmap in heatmaps.items():
        # Resize if needed
        if hmap.shape != first_shape:
            from skimage.transform import resize
            hmap = resize(hmap, first_shape, preserve_range=True)

        # Normalize to 0-1
        hmap_min, hmap_max = hmap.min(), hmap.max()
        if hmap_max > hmap_min:
            hmap = (hmap - hmap_min) / (hmap_max - hmap_min)

        fused += weights.get(name, 1.0 / len(heatmaps)) * hmap

    # Re-normalize
    if fused.max() > 0:
        fused = (fused - fused.min()) / (fused.max() - fused.min())

    return fused.astype(np.float32)


def fuse_cams_confidence_weighted(
    heatmaps: Dict[str, np.ndarray],
    confidences: Dict[str, float],
    temperature: float = 1.0,
) -> np.ndarray:
    """
    Confidence-weighted fusion: Weight by model confidence scores.

    Models that are more confident get higher weight in the fusion.

    Args:
        heatmaps: Dict mapping model name to heatmap
        confidences: Dict mapping model name to confidence score (0-1)
        temperature: Temperature for softmax weighting (higher = more uniform)

    Returns:
        Fused heatmap (H, W)
    """
    # Compute softmax weights from confidences
    conf_array = np.array([confidences.get(name, 0.5) for name in heatmaps])
    exp_conf = np.exp(conf_array / temperature)
    softmax_weights = exp_conf / exp_conf.sum()

    weights = {name: float(softmax_weights[i]) for i, name in enumerate(heatmaps)}

    return fuse_cams_average(heatmaps, weights)


# =============================================================================
# QUALITY METRICS
# =============================================================================

def compute_heatmap_quality_metrics(
    heatmap: np.ndarray,
    threshold: float = 0.3,
) -> Dict[str, float]:
    """
    Compute quality metrics for a CAM heatmap.

    Args:
        heatmap: Normalized heatmap (0-1)
        threshold: Threshold for binary metrics

    Returns:
        Dict with quality metrics
    """
    # Coverage: % of pixels above threshold
    binary = heatmap >= threshold
    coverage = float(binary.sum() / binary.size) * 100

    # Peakiness: max / mean ratio (higher = more focused)
    mean_val = heatmap.mean()
    peakiness = float(heatmap.max() / mean_val) if mean_val > 1e-8 else 0.0

    # Entropy: spatial entropy (lower = more focused)
    flat = heatmap.flatten()
    flat_pos = flat[flat > 1e-8]
    if len(flat_pos) > 0:
        probs = flat_pos / flat_pos.sum()
        entropy = float(-np.sum(probs * np.log2(probs + 1e-10)))
    else:
        entropy = 0.0

    # Center of mass distance from image center
    if heatmap.sum() > 0:
        from scipy import ndimage
        h, w = heatmap.shape
        cy, cx = ndimage.center_of_mass(heatmap)
        center_y, center_x = h / 2, w / 2
        dist = np.sqrt((cy - center_y)**2 + (cx - center_x)**2)
        max_dist = np.sqrt(center_y**2 + center_x**2)
        center_distance = float(dist / max_dist)
    else:
        center_distance = 0.5

    return {
        'coverage_percent': coverage,
        'peakiness': peakiness,
        'entropy': entropy,
        'center_distance': center_distance,
    }


def should_use_fallback(
    metrics: Dict[str, float],
    config: FusionConfig,
) -> Tuple[bool, Optional[str]]:
    """
    Determine if fallback thresholding should be used based on quality metrics.

    Args:
        metrics: Quality metrics dict
        config: Fusion configuration

    Returns:
        (should_fallback, reason)
    """
    # Check coverage
    if metrics['coverage_percent'] < config.min_coverage_percent:
        return True, f"coverage_too_low ({metrics['coverage_percent']:.2f}% < {config.min_coverage_percent}%)"

    if metrics['coverage_percent'] > config.max_coverage_percent:
        return True, f"coverage_too_high ({metrics['coverage_percent']:.2f}% > {config.max_coverage_percent}%)"

    # Check peakiness
    if metrics['peakiness'] < config.min_peakiness:
        return True, f"peakiness_too_low ({metrics['peakiness']:.2f} < {config.min_peakiness})"

    return False, None


# =============================================================================
# MAIN FUSION FUNCTION
# =============================================================================

def generate_precise_mask(
    heatmaps: Dict[str, np.ndarray],
    confidences: Optional[Dict[str, float]] = None,
    config: Optional[FusionConfig] = None,
    brain_mask: Optional[np.ndarray] = None,
) -> FusionResult:
    """
    Generate high-precision tumor mask using consensus fusion + adaptive thresholding.

    Strategy:
    1. If multiple heatmaps available, use consensus fusion (AND mode by default)
    2. Apply adaptive Otsu thresholding
    3. Check quality metrics
    4. If quality is poor, fall back to percentile thresholding

    Args:
        heatmaps: Dict mapping model name to CAM heatmap
        confidences: Optional dict mapping model name to confidence score
        config: Fusion configuration (uses defaults if None)
        brain_mask: Optional brain region mask

    Returns:
        FusionResult with mask, heatmap, and quality info
    """
    if config is None:
        config = FusionConfig()

    if not heatmaps:
        raise ValueError("No heatmaps provided")

    # Step 1: Fuse CAMs if multiple available
    if len(heatmaps) >= config.min_models_for_consensus:
        # Use consensus fusion
        if config.consensus_mode == 'and':
            fused_heatmap = fuse_cams_and(heatmaps)
            fusion_method = 'consensus_and'
        elif config.consensus_mode == 'average':
            fused_heatmap = fuse_cams_average(heatmaps)
            fusion_method = 'consensus_average'
        elif config.consensus_mode == 'confidence_weighted':
            if confidences is None:
                confidences = {name: 0.5 for name in heatmaps}
            fused_heatmap = fuse_cams_confidence_weighted(heatmaps, confidences)
            fusion_method = 'consensus_confidence_weighted'
        else:
            raise ValueError(f"Unknown consensus mode: {config.consensus_mode}")

        logger.info(f"[FUSION] Using {fusion_method} with {len(heatmaps)} models")
    else:
        # Single model - use as-is
        fused_heatmap = next(iter(heatmaps.values())).copy()
        fusion_method = 'single_model'
        logger.info(f"[FUSION] Using single model (only {len(heatmaps)} available)")

    # Apply brain mask to heatmap if provided
    if brain_mask is not None and config.apply_brain_mask:
        fused_heatmap = fused_heatmap * brain_mask

    # Step 2: Compute adaptive threshold
    if config.primary_threshold_method == 'adaptive_otsu':
        threshold, thresh_info = compute_adaptive_otsu_threshold(
            fused_heatmap, brain_mask
        )
        threshold_method = 'adaptive_otsu'
    elif config.primary_threshold_method == 'otsu':
        nonzero = fused_heatmap[fused_heatmap > 0]
        threshold = filters.threshold_otsu(nonzero) if len(nonzero) > 0 else 0.3
        threshold_method = 'otsu'
        thresh_info = {}
    else:
        threshold = np.percentile(fused_heatmap, config.percentile_value)
        threshold_method = 'percentile'
        thresh_info = {}

    # Step 3: Generate initial mask
    mask = (fused_heatmap >= threshold).astype(np.uint8)

    # Step 4: Compute quality metrics
    metrics = compute_heatmap_quality_metrics(fused_heatmap, threshold)

    # Step 5: Check if fallback needed
    use_fallback, fallback_reason = should_use_fallback(metrics, config)

    if use_fallback:
        logger.info(f"[FUSION] Using fallback thresholding: {fallback_reason}")

        # Apply fallback threshold
        if config.fallback_threshold_method == 'percentile':
            threshold = np.percentile(fused_heatmap, config.percentile_value)
            threshold_method = 'percentile_fallback'
        else:
            threshold = config.fixed_threshold
            threshold_method = 'fixed_fallback'

        # Regenerate mask with fallback threshold
        mask = (fused_heatmap >= threshold).astype(np.uint8)

        # Recompute metrics
        metrics = compute_heatmap_quality_metrics(fused_heatmap, threshold)

    # Compute consensus prediction if multiple models
    consensus_class = None
    consensus_confidence = None
    model_predictions = {}

    if confidences:
        # Weighted vote
        total_conf = sum(confidences.values())
        if total_conf > 0:
            consensus_confidence = max(confidences.values())
            # Note: actual class would need to come from model predictions
            # This is a placeholder - in practice, this would be passed from CAM generation

    return FusionResult(
        heatmap=fused_heatmap,
        mask=mask,
        threshold_used=threshold,
        coverage_percent=metrics['coverage_percent'],
        peakiness=metrics['peakiness'],
        entropy=metrics['entropy'],
        fusion_method=fusion_method,
        threshold_method=threshold_method,
        used_fallback=use_fallback,
        fallback_reason=fallback_reason,
        individual_heatmaps=heatmaps,
        model_predictions=model_predictions,
        consensus_class=consensus_class,
        consensus_confidence=consensus_confidence,
    )


# =============================================================================
# HIGH-LEVEL API
# =============================================================================

class PrecisionCAMFusion:
    """
    High-level API for precise CAM-based tumor localization.

    Combines:
    - Consensus CAM fusion (ResNet18 + ResNet50)
    - Adaptive Otsu thresholding
    - Quality-based fallback to percentile thresholding

    Usage:
        fusion = PrecisionCAMFusion(device='cpu')
        result = fusion.generate_mask(image_path)

        # Access results
        mask = result.mask
        heatmap = result.heatmap
        print(f"Used: {result.fusion_method}, {result.threshold_method}")
        print(f"Coverage: {result.coverage_percent:.1f}%")
    """

    def __init__(
        self,
        device: str = 'cpu',
        config: Optional[FusionConfig] = None,
    ):
        """
        Initialize with models and configuration.

        Args:
            device: 'cuda', 'mps', or 'cpu'
            config: Fusion configuration (uses defaults if None)
        """
        self.device = device
        self.config = config or FusionConfig()
        self._consensus_cam = None
        self._initialized = False

    def _lazy_init(self):
        """Lazy initialization of CAM generators."""
        if self._initialized:
            return

        try:
            from src.tumor_mask_from_gradcam import ConsensusGradCAM
            self._consensus_cam = ConsensusGradCAM(device=self.device)
            self._initialized = True
            logger.info("[PrecisionCAMFusion] Initialized with ConsensusGradCAM")
        except Exception as e:
            logger.warning(f"[PrecisionCAMFusion] Could not initialize ConsensusGradCAM: {e}")
            # Fall back to single model
            from src.tumor_mask_from_gradcam import GradCAMTumorMask
            self._single_cam = GradCAMTumorMask(device=self.device)
            self._initialized = True
            logger.info("[PrecisionCAMFusion] Initialized with single GradCAMTumorMask")

    def generate_mask(
        self,
        image_path: Union[str, Path],
        return_visualization: bool = False,
    ) -> FusionResult:
        """
        Generate high-precision tumor mask from image.

        Args:
            image_path: Path to MRI image
            return_visualization: If True, add visualization to result

        Returns:
            FusionResult with mask and quality metrics
        """
        self._lazy_init()

        image_path = Path(image_path)
        logger.info(f"[PrecisionCAMFusion] Processing: {image_path.name}")

        # Generate CAMs from available models
        if hasattr(self, '_consensus_cam') and self._consensus_cam is not None:
            # Use consensus CAM
            cam_result = self._consensus_cam.generate_consensus_cam(
                image_path,
                mode='and',  # Will be overridden by config
                debug=False,
            )

            if cam_result['consensus_cam_status'] == 'failed':
                # All models failed - return empty result
                empty = np.zeros((224, 224), dtype=np.float32)
                return FusionResult(
                    heatmap=empty,
                    mask=np.zeros_like(empty, dtype=np.uint8),
                    threshold_used=0.0,
                    coverage_percent=0.0,
                    peakiness=0.0,
                    entropy=0.0,
                    fusion_method='failed',
                    threshold_method='none',
                    used_fallback=False,
                    fallback_reason='all_models_failed',
                )

            heatmaps = cam_result['individual_heatmaps']
            confidences = {
                name: pred['confidence']
                for name, pred in cam_result['predictions'].items()
            }
        else:
            # Single model fallback
            heatmap, cam_status = self._single_cam.generate_gradcam(
                image_path, debug=False
            )
            if cam_status['status'] != 'ok':
                empty = np.zeros((224, 224), dtype=np.float32)
                return FusionResult(
                    heatmap=empty,
                    mask=np.zeros_like(empty, dtype=np.uint8),
                    threshold_used=0.0,
                    coverage_percent=0.0,
                    peakiness=0.0,
                    entropy=0.0,
                    fusion_method='failed',
                    threshold_method='none',
                    used_fallback=False,
                    fallback_reason=cam_status.get('error', 'unknown'),
                )
            heatmaps = {'single': heatmap}
            confidences = {'single': cam_status['confidence']}

        # Generate precise mask using fusion
        result = generate_precise_mask(
            heatmaps=heatmaps,
            confidences=confidences,
            config=self.config,
        )

        # Add model predictions if available
        if hasattr(self, '_consensus_cam') and self._consensus_cam is not None:
            result.model_predictions = cam_result.get('predictions', {})
            if cam_result.get('consensus_prediction'):
                result.consensus_class = cam_result['consensus_prediction']['class']
                result.consensus_confidence = cam_result['consensus_prediction']['confidence']

        return result


# =============================================================================
# MODULE EXPORTS
# =============================================================================

__all__ = [
    'FusionConfig',
    'FusionResult',
    'compute_adaptive_otsu_threshold',
    'compute_multi_otsu_threshold',
    'fuse_cams_and',
    'fuse_cams_average',
    'fuse_cams_confidence_weighted',
    'compute_heatmap_quality_metrics',
    'generate_precise_mask',
    'PrecisionCAMFusion',
]


if __name__ == '__main__':
    # Test with synthetic data
    print("Testing CAM Fusion Module")
    print("=" * 60)

    # Create synthetic heatmaps
    np.random.seed(42)
    h, w = 224, 224

    # Simulate ResNet18 CAM (focused on center)
    y, x = np.ogrid[:h, :w]
    center = (h // 2, w // 2)
    heatmap1 = np.exp(-((y - center[0])**2 + (x - center[1])**2) / (2 * 50**2))
    heatmap1 = heatmap1 / heatmap1.max()

    # Simulate ResNet50 CAM (slightly offset)
    offset_center = (h // 2 + 20, w // 2 + 15)
    heatmap2 = np.exp(-((y - offset_center[0])**2 + (x - offset_center[1])**2) / (2 * 45**2))
    heatmap2 = heatmap2 / heatmap2.max()

    heatmaps = {'resnet18': heatmap1.astype(np.float32), 'resnet50': heatmap2.astype(np.float32)}
    confidences = {'resnet18': 0.85, 'resnet50': 0.78}

    # Test fusion
    print("\n1. Testing AND fusion:")
    result_and = generate_precise_mask(heatmaps, confidences, FusionConfig(consensus_mode='and'))
    print(f"   Fusion method: {result_and.fusion_method}")
    print(f"   Threshold method: {result_and.threshold_method}")
    print(f"   Threshold used: {result_and.threshold_used:.4f}")
    print(f"   Coverage: {result_and.coverage_percent:.2f}%")
    print(f"   Peakiness: {result_and.peakiness:.2f}")
    print(f"   Used fallback: {result_and.used_fallback}")

    print("\n2. Testing AVERAGE fusion:")
    result_avg = generate_precise_mask(heatmaps, confidences, FusionConfig(consensus_mode='average'))
    print(f"   Fusion method: {result_avg.fusion_method}")
    print(f"   Coverage: {result_avg.coverage_percent:.2f}%")

    print("\n3. Testing confidence-weighted fusion:")
    result_cw = generate_precise_mask(heatmaps, confidences, FusionConfig(consensus_mode='confidence_weighted'))
    print(f"   Fusion method: {result_cw.fusion_method}")
    print(f"   Coverage: {result_cw.coverage_percent:.2f}%")

    print("\n" + "=" * 60)
    print("CAM Fusion Module tests complete!")

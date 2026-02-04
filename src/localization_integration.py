#!/usr/bin/env python3
"""
Localization Integration Module

Integrates advanced_localization with the existing AutoScanAI pipeline.

Provides:
1. Hook into Stage-1 classification output
2. Generate enhanced CAM heatmaps
3. Pass localization results to Stage-2
4. Backward compatibility with existing GradCAM flow
5. Optional preprocessing enhancement (CLAHE, median filter)
6. Fallback segmentation when CAM fails

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, Literal
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import json
import warnings

# Add src to path
SRC_PATH = Path(__file__).parent
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from advanced_localization import (
    TumorLocalizer,
    LocalizationResult,
    CAMToMaskPipeline,
    LocalizationVisualizer,
    AdvancedCAM
)
from stage2_robustness import (
    RobustBrainMaskExtractor,
    RobustTumorHandler,
    RobustMeshExporter,
    determine_stage2_success,
    ensure_robust_stage2
)
from preprocessing_enhancement import (
    PreprocessingConfig,
    PreprocessingEnhancer,
    EnhancementResult
)
from fallback_segmentation import (
    FallbackConfig,
    FallbackSegmenter,
    FallbackResult
)


class LocalizationConfig:
    """
    Configuration for localization methods.

    Includes settings for:
    - CAM generation
    - Preprocessing enhancement (OFF by default)
    - Fallback segmentation (ON by default, triggers when needed)
    """

    # CAM method: 'gradcam', 'gradcam++', 'scorecam'
    cam_method: str = 'gradcam++'

    # Threshold strategy
    threshold_method: str = 'adaptive'  # 'otsu', 'percentile', 'adaptive'
    percentile_fallback: float = 90.0

    # Mask processing
    min_area_px: int = 100
    max_area_ratio: float = 0.5
    morphology_kernel_size: int = 5

    # Reliability thresholds
    min_reliability: float = 0.3

    # Output options
    save_overlays: bool = True
    save_json: bool = True

    # ============================================
    # PREPROCESSING ENHANCEMENT (OFF by default)
    # ============================================
    preprocess_enable_enhancement: bool = False
    preprocess_clahe_clip_limit: float = 2.0
    preprocess_clahe_tile_grid: Tuple[int, int] = (8, 8)
    preprocess_median_kernel: int = 0  # 0 = disabled

    # ============================================
    # FALLBACK SEGMENTATION (ON by default)
    # ============================================
    fallback_enable: bool = True
    fallback_min_reliability_threshold: float = 0.3
    fallback_min_area_threshold: int = 50
    fallback_method: str = 'otsu_morph'  # 'otsu_morph', 'intensity', 'fcm'

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'LocalizationConfig':
        """Create config from dictionary."""
        config = cls()
        for key, value in d.items():
            if hasattr(config, key):
                if key == 'preprocess_clahe_tile_grid' and isinstance(value, (list, tuple)):
                    setattr(config, key, tuple(value))
                else:
                    setattr(config, key, value)
        return config

    def get_preprocessing_config(self) -> PreprocessingConfig:
        """Extract preprocessing config."""
        return PreprocessingConfig(
            enable_enhancement=self.preprocess_enable_enhancement,
            clahe_clip_limit=self.preprocess_clahe_clip_limit,
            clahe_tile_grid=self.preprocess_clahe_tile_grid,
            median_kernel=self.preprocess_median_kernel
        )

    def get_fallback_config(self) -> FallbackConfig:
        """Extract fallback config."""
        return FallbackConfig(
            enable_fallback=self.fallback_enable,
            min_reliability_threshold=self.fallback_min_reliability_threshold,
            min_area_threshold=self.fallback_min_area_threshold,
            fallback_method=self.fallback_method
        )


class PipelineLocalizer:
    """
    Pipeline-integrated tumor localizer.

    Wraps advanced_localization for seamless integration with AutoScanAI pipeline.

    Features:
    - Optional preprocessing enhancement (CLAHE, median filter)
    - Fallback segmentation when CAM fails or is unreliable
    """

    def __init__(
        self,
        model: nn.Module,
        class_names: list,
        device: str = 'cpu',
        config: Optional[LocalizationConfig] = None,
        verbose: bool = True
    ):
        """
        Initialize pipeline localizer.

        Args:
            model: Stage-1 classification model (ResNet-50)
            class_names: List of class names ['glioma', 'meningioma', 'notumor', 'pituitary']
            device: 'cpu' or 'cuda'
            config: Localization configuration
            verbose: Print debug info
        """
        self.model = model
        self.class_names = class_names
        self.device = device
        self.config = config or LocalizationConfig()
        self.verbose = verbose

        # Initialize localizer
        self.localizer = TumorLocalizer(
            model=model,
            class_names=class_names,
            device=device,
            verbose=verbose
        )

        # Initialize robustness handlers
        self.tumor_handler = RobustTumorHandler(verbose=verbose)

        # Initialize preprocessing enhancer (optional)
        self.preprocessor = PreprocessingEnhancer(
            config=self.config.get_preprocessing_config(),
            verbose=verbose
        )

        # Initialize fallback segmenter
        self.fallback_segmenter = FallbackSegmenter(
            config=self.config.get_fallback_config(),
            verbose=verbose
        )

    def run(
        self,
        input_tensor: torch.Tensor,
        original_image: np.ndarray,
        output_dir: Optional[Path] = None,
        method: Optional[str] = None
    ) -> Tuple[LocalizationResult, np.ndarray, Dict[str, Any]]:
        """
        Run localization and return results for pipeline consumption.

        Args:
            input_tensor: (1, C, H, W) preprocessed tensor
            original_image: Original image array
            output_dir: Optional directory for outputs
            method: Override CAM method from config

        Returns:
            localization: LocalizationResult object
            tumor_mask: 2D tumor mask (H, W) ready for Stage-2
            metadata: Dictionary with all localization metadata
        """
        method = method or self.config.cam_method

        if self.verbose:
            print(f"\n[LOCALIZATION] Running {method} localization...")

        # ============================================
        # Step 1: Optional preprocessing enhancement
        # ============================================
        enhancement_result = None
        image_for_fallback = original_image  # Use for fallback if needed

        if self.config.preprocess_enable_enhancement:
            if self.verbose:
                print("[LOCALIZATION] Applying preprocessing enhancement...")

            enhancement_result = self.preprocessor.enhance(
                original_image,
                output_dir=output_dir
            )
            image_for_fallback = enhancement_result.enhanced_image

            if self.verbose:
                print(f"[LOCALIZATION] Enhancement: CLAHE={enhancement_result.clahe_applied}, "
                      f"Median={enhancement_result.median_applied}")

        # ============================================
        # Step 2: Run CAM-based localization
        # ============================================
        result = self.localizer.localize(
            input_tensor=input_tensor,
            original_image=original_image,
            method=method,
            output_dir=output_dir
        )

        # Extract tumor mask
        tumor_mask = result.mask.astype(bool)
        fallback_result = None

        # ============================================
        # Step 3: Check if fallback is needed
        # ============================================
        if self.config.fallback_enable:
            should_fallback, fallback_reason = self.fallback_segmenter.should_trigger(
                cam_mask=tumor_mask,
                cam_reliability=result.reliability
            )

            if should_fallback:
                if self.verbose:
                    print(f"[LOCALIZATION] Triggering fallback segmentation: {fallback_reason}")

                fallback_result = self.fallback_segmenter.segment(
                    image=image_for_fallback,
                    cam_mask=tumor_mask,
                    cam_reliability=result.reliability
                )

                if fallback_result.fallback_used and fallback_result.area_px > 0:
                    # Use fallback mask
                    tumor_mask = fallback_result.mask
                    if self.verbose:
                        print(f"[LOCALIZATION] Fallback successful: {fallback_result.area_px} px, "
                              f"reliability={fallback_result.reliability:.3f}")

        # Validate tumor presence based on predicted class
        is_notumor = (result.predicted_class == 'notumor')

        if is_notumor and tumor_mask.sum() > 0:
            if self.verbose:
                print(f"[LOCALIZATION] Warning: notumor predicted but mask non-empty ({tumor_mask.sum()} px)")

        # ============================================
        # Step 4: Build metadata
        # ============================================
        metadata = {
            'method': method,
            'predicted_class': result.predicted_class,
            'confidence': result.confidence,
            'bbox': result.bbox,
            'centroid': result.centroid,
            'area_px': int(tumor_mask.sum()),  # Use actual mask area
            'area_ratio': result.area_ratio,
            'reliability': result.reliability,
            'threshold_method': result.threshold_method,
            'threshold_value': result.threshold_value,
            'is_notumor_prediction': is_notumor,
            # Enhancement info
            'enhancement_applied': enhancement_result.enhancement_applied if enhancement_result else False,
            'enhancement_clahe': enhancement_result.clahe_applied if enhancement_result else False,
            'enhancement_median': enhancement_result.median_applied if enhancement_result else False,
            # Fallback info
            'fallback_used': fallback_result.fallback_used if fallback_result else False,
            'fallback_method': fallback_result.fallback_method if (fallback_result and fallback_result.fallback_used) else None,
            'fallback_trigger_reason': fallback_result.trigger_reason if fallback_result else None
        }

        if self.verbose:
            print(f"[LOCALIZATION] Class: {result.predicted_class} ({result.confidence:.3f})")
            print(f"[LOCALIZATION] BBox: {result.bbox}")
            print(f"[LOCALIZATION] Area: {metadata['area_px']} px")
            print(f"[LOCALIZATION] Reliability: {result.reliability:.3f}")
            if metadata['fallback_used']:
                print(f"[LOCALIZATION] Fallback: {metadata['fallback_method']} ({metadata['fallback_trigger_reason']})")

        # ============================================
        # Step 5: Save outputs
        # ============================================
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            if self.config.save_json:
                # Save extended localization JSON with fallback info
                json_data = result.to_dict()
                json_data['enhancement_applied'] = metadata['enhancement_applied']
                json_data['fallback_used'] = metadata['fallback_used']
                json_data['fallback_method'] = metadata['fallback_method']
                json_data['fallback_trigger_reason'] = metadata['fallback_trigger_reason']

                with open(output_dir / "localization.json", 'w') as f:
                    json.dump(json_data, f, indent=2)

            if self.config.save_overlays:
                LocalizationVisualizer.save_all_overlays(
                    original_image, result, output_dir
                )

        return result, tumor_mask, metadata


def integrate_localization_into_reconstruction(
    model: nn.Module,
    class_names: list,
    image_tensor: torch.Tensor,
    original_image: np.ndarray,
    device: str = 'cpu',
    cam_method: str = 'gradcam++',
    output_dir: Optional[Path] = None,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    High-level function to integrate localization into reconstruction pipeline.

    This replaces the simple GradCAM → threshold → mask flow with:
    1. Advanced CAM (GradCAM++/ScoreCAM)
    2. Deterministic mask extraction
    3. Reliability scoring
    4. Visualization outputs

    Args:
        model: Stage-1 classification model
        class_names: Class name list
        image_tensor: Preprocessed tensor
        original_image: Original image
        device: 'cpu' or 'cuda'
        cam_method: 'gradcam', 'gradcam++', or 'scorecam'
        output_dir: Output directory for artifacts
        verbose: Print debug info

    Returns:
        Dictionary with:
            - tumor_mask_2d: Binary mask for Stage-2
            - bbox: Bounding box (x1, y1, x2, y2)
            - centroid: Tumor centroid (x, y)
            - predicted_class: Predicted tumor class
            - confidence: Prediction confidence
            - reliability: Localization reliability score
            - heatmap: Raw CAM heatmap
            - localization_result: Full LocalizationResult object
    """
    localizer = PipelineLocalizer(
        model=model,
        class_names=class_names,
        device=device,
        verbose=verbose
    )

    localization_result, tumor_mask, metadata = localizer.run(
        input_tensor=image_tensor,
        original_image=original_image,
        output_dir=output_dir,
        method=cam_method
    )

    return {
        'tumor_mask_2d': tumor_mask,
        'bbox': localization_result.bbox,
        'centroid': localization_result.centroid,
        'predicted_class': localization_result.predicted_class,
        'confidence': localization_result.confidence,
        'reliability': localization_result.reliability,
        'heatmap': localization_result.heatmap,
        'localization_result': localization_result,
        'metadata': metadata
    }


class RobustStage2Pipeline:
    """
    Robust Stage-2 pipeline with integrated localization.

    Combines:
    1. Advanced localization for tumor detection
    2. Robust brain mask extraction
    3. Graceful empty mask handling
    4. Success criteria enforcement
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.brain_extractor = RobustBrainMaskExtractor(verbose=verbose)
        self.tumor_handler = RobustTumorHandler(verbose=verbose)
        self.mesh_exporter = RobustMeshExporter(verbose=verbose)

    def process(
        self,
        brain_volume: np.ndarray,
        tumor_mask_2d: np.ndarray,
        tumor_mask_3d: np.ndarray,
        brain_mesh_path: Optional[str] = None,
        tumor_mesh_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Process Stage-2 with robustness guarantees.

        Args:
            brain_volume: 3D brain volume
            tumor_mask_2d: 2D tumor mask from localization
            tumor_mask_3d: 3D extruded tumor mask
            brain_mesh_path: Path to brain mesh (if exported)
            tumor_mesh_path: Path to tumor mesh (if exported)

        Returns:
            Dictionary with:
                - brain_mask: Robust brain mask
                - tumor_mask_2d: Validated tumor mask
                - tumor_mask_3d: Validated tumor mask
                - status: Stage2Status object
                - should_export_brain_mesh: bool
                - should_export_tumor_mesh: bool
        """
        # Extract robust brain mask
        brain_mask, brain_method = self.brain_extractor.extract(brain_volume)

        # Handle tumor masks
        tumor_mask_2d, tumor_mask_3d, tumor_info = self.tumor_handler.validate_and_process(
            tumor_mask_2d, tumor_mask_3d
        )

        # Determine mesh export rules
        should_export_brain = self.mesh_exporter.should_export_brain_mesh(brain_mask)
        should_export_tumor = self.mesh_exporter.should_export_tumor_mesh(tumor_mask_3d)

        # Determine overall success
        status = determine_stage2_success(
            brain_volume=brain_volume,
            brain_mask=brain_mask,
            tumor_mask_3d=tumor_mask_3d,
            brain_mesh_path=brain_mesh_path if should_export_brain else None,
            tumor_mesh_path=tumor_mesh_path if should_export_tumor else None,
            visualizations_exist=True  # Assume visualizations will be generated
        )

        if self.verbose:
            print(f"\n[STAGE-2 STATUS]")
            print(f"  Success: {status.success}")
            print(f"  Brain mask: {status.brain_mask_valid} ({status.brain_coverage_pct:.1f}%)")
            print(f"  Tumor mask: {tumor_info['status']} ({status.tumor_coverage_pct:.2f}%)")
            if status.warnings:
                for w in status.warnings:
                    print(f"  Warning: {w}")
            if status.errors:
                for e in status.errors:
                    print(f"  Error: {e}")

        return {
            'brain_mask': brain_mask,
            'brain_mask_method': brain_method,
            'tumor_mask_2d': tumor_mask_2d,
            'tumor_mask_3d': tumor_mask_3d,
            'tumor_info': tumor_info,
            'status': status,
            'should_export_brain_mesh': should_export_brain,
            'should_export_tumor_mesh': should_export_tumor
        }


# Convenience function for backward compatibility
def get_localization_for_stage2(
    model: nn.Module,
    input_tensor: torch.Tensor,
    original_image: np.ndarray,
    class_names: list = None,
    device: str = 'cpu',
    method: str = 'gradcam++',
    output_dir: Optional[Path] = None
) -> Tuple[np.ndarray, Tuple[int, int, int, int], Dict[str, Any]]:
    """
    Get localization result formatted for Stage-2 consumption.

    Backward compatible with existing GradCAM flow.

    Args:
        model: Classification model
        input_tensor: Preprocessed tensor
        original_image: Original image
        class_names: Class names (default: standard 4-class)
        device: 'cpu' or 'cuda'
        method: CAM method
        output_dir: Output directory

    Returns:
        tumor_mask: 2D binary mask
        bbox: Bounding box (x1, y1, x2, y2)
        metadata: Full metadata dictionary
    """
    if class_names is None:
        class_names = ["glioma", "meningioma", "notumor", "pituitary"]

    result = integrate_localization_into_reconstruction(
        model=model,
        class_names=class_names,
        image_tensor=input_tensor,
        original_image=original_image,
        device=device,
        cam_method=method,
        output_dir=output_dir
    )

    return result['tumor_mask_2d'], result['bbox'], result['metadata']


if __name__ == "__main__":
    print("Localization Integration Module - Self Test")
    print("=" * 50)

    # Test CAMToMaskPipeline standalone
    print("\nTest 1: CAMToMaskPipeline with synthetic heatmap")

    # Create synthetic heatmap
    import cv2
    heatmap = np.zeros((224, 224), dtype=np.float32)
    cv2.circle(heatmap, (112, 100), 40, 1.0, -1)
    heatmap = cv2.GaussianBlur(heatmap, (31, 31), 10)
    heatmap = heatmap / heatmap.max()

    pipeline = CAMToMaskPipeline(verbose=True)
    result = pipeline.process(heatmap, method_name='synthetic_test')

    print(f"\nResults:")
    print(f"  BBox: {result.bbox}")
    print(f"  Centroid: {result.centroid}")
    print(f"  Area: {result.area_px} px")
    print(f"  Reliability: {result.reliability:.3f}")

    # Verify centroid is near expected
    cx, cy = result.centroid
    expected_cx, expected_cy = 112, 100
    tolerance = 20

    if abs(cx - expected_cx) < tolerance and abs(cy - expected_cy) < tolerance:
        print(f"  ✅ PASS: Centroid within tolerance")
    else:
        print(f"  ❌ FAIL: Centroid {(cx, cy)} not near expected {(expected_cx, expected_cy)}")

    print("\nTest 2: RobustStage2Pipeline")
    brain_volume = np.random.rand(64, 64, 32) * 0.5 + 0.3
    tumor_mask_2d = np.zeros((64, 64), dtype=bool)
    tumor_mask_2d[20:40, 25:45] = True
    tumor_mask_3d = np.zeros((64, 64, 32), dtype=bool)
    tumor_mask_3d[20:40, 25:45, 10:20] = True

    robust_pipeline = RobustStage2Pipeline(verbose=True)
    result = robust_pipeline.process(brain_volume, tumor_mask_2d, tumor_mask_3d)

    print(f"\nRobust Pipeline Results:")
    print(f"  Status: {'SUCCESS' if result['status'].success else 'FAILED'}")
    print(f"  Brain mask method: {result['brain_mask_method']}")
    print(f"  Tumor detected: {result['tumor_info']['tumor_detected']}")

    print("\n" + "=" * 50)
    print("Self-test complete!")

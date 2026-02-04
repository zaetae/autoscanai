#!/usr/bin/env python3
"""
AutoScanAI App Orchestrator

Single entry point for all app-facing functionality.
Provides clean interface, graceful fallbacks, and comprehensive error handling.

CRITICAL: Frontend applications should ONLY interact with this module.
Never access models or pipeline components directly.

Author: AutoScanAI Team
"""

import numpy as np
import torch
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import uuid
from dataclasses import dataclass, field
import time
import json
import warnings
from datetime import datetime
import tempfile

warnings.filterwarnings('ignore')

# Try to import medical imaging loaders
try:
    from dicom_loader import DICOMLoader, load_dicom_for_autoscanai, DICOMMetadata
    DICOM_AVAILABLE = True
except ImportError:
    DICOM_AVAILABLE = False

try:
    from multi_slice_loader import MultiSliceLoader, load_dicom_series
    from multimodal_loader import MultiModalLoader
    NIFTI_AVAILABLE = True
except ImportError:
    NIFTI_AVAILABLE = False

# Pipeline input mode detection
try:
    from pipeline_modes import InputMode, ReliabilityFlags, decide_input_mode
    PIPELINE_MODES_AVAILABLE = True
except ImportError:
    PIPELINE_MODES_AVAILABLE = False
    InputMode = None


@dataclass
class ScanResult:
    """
    Standardized output for all app interfaces.

    This is the ONLY data structure that should cross the app boundary.
    All frontend applications receive this format.
    """

    # Core outputs
    tumor_mask_2d: np.ndarray          # (H, W) binary mask
    brain_volume_3d: np.ndarray        # (H, W, D) float32 [0,1]
    tumor_volume_3d: np.ndarray        # (H, W, D) binary

    # Visualization
    gradcam_heatmap: Optional[np.ndarray] = None  # (H, W) attention map
    depth_map: Optional[np.ndarray] = None        # (H, W) depth estimation

    # Mesh exports (if requested)
    brain_mesh_path: Optional[Path] = None        # .obj/.stl/.ply
    tumor_mesh_path: Optional[Path] = None        # .obj/.stl/.ply

    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    status: str = 'success'  # 'success' | 'partial' | 'failed'

    # Explainability
    bbox_source: str = 'unknown'           # 'gradcam' | 'mask' | 'center'
    segmentation_source: str = 'resnet50'  # 'resnet50' | 'medsam'
    volume_source: str = 'heuristic'       # 'heuristic' | 'diffusion'

    # Medical LLM Explanation
    medical_explanation: Optional[str] = None     # AI-generated neuroradiology explanation
    predicted_class: Optional[str] = None         # Tumor type prediction
    prediction_confidence: float = 0.0            # Prediction confidence

    # Performance metrics
    inference_time_ms: float = 0.0
    device_used: str = 'cpu'  # 'cpu' | 'cuda'

    # Patient tracking fields (new)
    scan_id: Optional[str] = None         # Unique scan identifier for patient tracking
    patient_db_id: Optional[int] = None   # Database ID of linked patient (None for guest mode)
    output_dir: Optional[Path] = None     # Path to output directory for this scan

    # Volume metrics for longitudinal tracking
    # NOTE: These are Optional - set to None when:
    #   1. input_mode == TWO_D (metrics from extrusion are unreliable)
    #   2. Spacing is unknown (cannot compute physical measurements)
    tumor_volume_mm3: Optional[float] = None         # Tumor volume in cubic millimeters
    tumor_dimensions_mm: Optional[Tuple[float, float, float]] = None  # ABC dimensions in mm
    tumor_centroid: Optional[Tuple[float, float, float]] = None  # Centroid coordinates
    spacing_mm: Optional[Tuple[float, float, float]] = None  # Voxel spacing (x, y, z) in mm
    z_extent_slices: Optional[int] = None  # Number of slices tumor spans

    # Input mode and reliability
    input_mode: Optional[str] = None      # "2D" or "3D"
    projection_extrusion_blocked: bool = False  # True if tumor mesh was skipped due to 2D input
    volume_metrics_unavailable_reason: Optional[str] = None  # Reason if metrics are None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dictionary for API responses."""
        return {
            'status': self.status,
            'warnings': self.warnings,
            'metadata': self.metadata,
            'explainability': {
                'bbox_source': self.bbox_source,
                'segmentation_source': self.segmentation_source,
                'volume_source': self.volume_source
            },
            'prediction': {
                'predicted_class': self.predicted_class,
                'confidence': self.prediction_confidence,
                'medical_explanation': self.medical_explanation
            },
            'performance': {
                'inference_time_ms': self.inference_time_ms,
                'device_used': self.device_used
            },
            'outputs': {
                'tumor_mask_shape': list(self.tumor_mask_2d.shape),
                'volume_shape': list(self.brain_volume_3d.shape),
                'tumor_pixels': int(self.tumor_mask_2d.sum()),
                'tumor_percentage': float(self.tumor_mask_2d.mean() * 100),
                'has_gradcam': self.gradcam_heatmap is not None,
                'has_meshes': self.brain_mesh_path is not None
            },
            # Patient tracking fields
            'patient_tracking': {
                'scan_id': self.scan_id,
                'patient_db_id': self.patient_db_id,
                'output_dir': str(self.output_dir) if self.output_dir else None,
            },
            # Volume metrics (None if unavailable due to 2D input or unknown spacing)
            'volume_metrics': {
                'tumor_volume_mm3': self.tumor_volume_mm3,
                'tumor_dimensions_mm': list(self.tumor_dimensions_mm) if self.tumor_dimensions_mm else None,
                'tumor_centroid': list(self.tumor_centroid) if self.tumor_centroid else None,
                'spacing_mm': list(self.spacing_mm) if self.spacing_mm else None,
                'z_extent_slices': self.z_extent_slices,
                'unavailable_reason': self.volume_metrics_unavailable_reason,
            },
            # Input mode and reliability
            'input_mode': self.input_mode,
            'projection_extrusion_blocked': self.projection_extrusion_blocked,
        }


class AutoScanOrchestrator:
    """
    Single app-facing interface for all AutoScanAI functionality.
    
    Design Principles:
    1. ONE entry point for all processing
    2. Graceful fallbacks for all failures
    3. Never crash - always return a result
    4. Clear warnings for degraded modes
    5. Full explainability and logging
    
    Usage:
        orchestrator = AutoScanOrchestrator()
        result = orchestrator.process_mri_scan(
            image_path="scan.jpg",
            options={'use_medsam': True, 'volume_backend': 'heuristic'}
        )
    """
    
    def __init__(
        self,
        device: str = 'auto',
        cache_models: bool = True,
        verbose: bool = True,
        output_root: Optional[Path] = None
    ):
        """
        Initialize the orchestrator.
        
        Args:
            device: 'auto', 'cpu', or 'cuda'
            cache_models: Keep models in memory between calls
            verbose: Print progress messages
            output_root: Base directory for outputs (default: results/app_outputs)
        """
        self.verbose = verbose
        self.cache_models = cache_models
        self.output_root = Path(output_root) if output_root else Path("results/app_outputs")
        
        # Determine device
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        # Model cache
        self._pipeline = None
        self._medsam = None
        self._llm_explainer = None

        if self.verbose:
            print(f"[AutoScanOrchestrator] Initialized on device: {self.device}")
            print(f"[AutoScanOrchestrator] Output root: {self.output_root}")
    
    def process_mri_scan(
        self,
        image_path: str,
        options: Optional[Dict[str, Any]] = None,
        scan_id: Optional[str] = None,
        output_dir: Optional[Path] = None
    ) -> ScanResult:
        """
        Process a single MRI scan through the complete pipeline.
        
        This is the ONLY function frontend applications should call.
        
        Args:
            image_path: Path to uploaded MRI image
            options: Processing options:
                - use_medsam (bool): Enable MedSAM refinement (default: False)
                - medsam_model_id (str): HF model ID for MedSAM
                - medsam_ckpt (str): Local checkpoint path for MedSAM
                - volume_backend (str): 'heuristic' or 'diffusion' (default: 'heuristic')
                - diffusion_model_id (str): HF model ID for diffusion
                - num_slices (int): Number of slices for 3D volume (default: 16)
                - export_meshes (bool): Generate mesh files (default: True)
                - mesh_formats (list): ['obj', 'stl', 'ply'] (default: ['obj'])
                - generate_explanation (bool): Generate medical LLM explanation (default: False)
                - explanation_model_id (str): HF model ID for explanation (default: BioMistral-7B)
                - predicted_class (str): Tumor type for explanation (if not auto-detected)
                - prediction_confidence (float): Confidence for explanation (if not auto-detected)
            scan_id: Unique identifier for this scan (default: auto-generated from filename)
            output_dir: Explicit output directory (overrides output_root + scan_id)

        Returns:
            ScanResult with all outputs, metadata, warnings, and optional medical explanation
        """
        start_time = time.time()
        
        # Parse options
        if options is None:
            options = {}
        
        use_medsam = options.get('use_medsam', False)
        volume_backend = options.get('volume_backend', 'heuristic')
        num_slices = options.get('num_slices', 16)
        export_meshes = options.get('export_meshes', True)
        
        # Determine output directory with priority:
        # 1. Explicit output_dir parameter
        # 2. self.output_root + scan_id
        # 3. self.output_root + auto-generated scan_id from filename
        image_path = Path(image_path)
        if output_dir is not None:
            final_output_dir = Path(output_dir)
        else:
            if scan_id is None:
                scan_id = image_path.stem
            final_output_dir = self.output_root / scan_id
        
        # Create output directory
        final_output_dir.mkdir(parents=True, exist_ok=True)
        
        warnings_list = []
        
        # Validate inputs
        image_path = Path(image_path)
        if not image_path.exists():
            return self._create_error_result(
                f"Input image not found: {image_path}",
                inference_time_ms=(time.time() - start_time) * 1000
            )
        
        # Detect input mode (2D vs 3D) and apply guards
        input_mode = None
        input_mode_str = "unknown"
        reliability_flags = None
        projection_extrusion_blocked = False

        if PIPELINE_MODES_AVAILABLE:
            input_mode, reliability_flags = decide_input_mode(image_path)
            input_mode_str = str(input_mode)

            # Guard: Skip tumor mesh generation for 2D inputs
            if input_mode == InputMode.TWO_D:
                if self.verbose:
                    print(f"[Guard] 2D input detected - tumor mesh generation will be skipped")
                projection_extrusion_blocked = True
                reliability_flags.projection_extrusion_blocked = True
                # Override export_meshes to prevent tumor mesh generation
                # Note: We'll still generate brain mesh but skip tumor mesh in pipeline
                warnings_list.append("Tumor mesh skipped: 2D input would produce unreliable extruded mesh")

        if self.verbose:
            print(f"\n{'='*80}")
            print("AutoScanAI Processing Pipeline")
            print(f"{'='*80}")
            print(f"Input: {image_path}")
            print(f"Input Mode: {input_mode_str}")
            print(f"Output: {final_output_dir}")
            print(f"MedSAM: {'Enabled' if use_medsam else 'Disabled'}")
            print(f"Volume Backend: {volume_backend}")
            print(f"Device: {self.device}")
            if projection_extrusion_blocked:
                print(f"[!] Tumor mesh BLOCKED (2D projection)")
            print(f"{'-'*80}\n")

        try:
            # Initialize pipeline with output directory
            pipeline = self._get_or_create_pipeline(final_output_dir)
            
            # Prepare MedSAM parameters if requested
            medsam_model_id = None
            medsam_ckpt = None
            if use_medsam:
                # Get MedSAM configuration from options
                medsam_model_id = options.get('medsam_model_id', 'wanglab/medsam-vit-base')
                medsam_ckpt = options.get('medsam_ckpt')  # Optional checkpoint path
                
                if self.verbose:
                    print(f"[MedSAM] Enabled with model: {medsam_model_id or medsam_ckpt}")
            
            # Prepare volume backend kwargs
            volume_backend_kwargs = self._prepare_volume_backend_kwargs(
                volume_backend, options, warnings_list
            )
            
            # Run reconstruction pipeline
            if self.verbose:
                print("[1/3] Running 3D reconstruction pipeline...")
            
            # Get localization options
            use_advanced_localization = options.get('use_advanced_localization', False)
            localization_config = options.get('localization_config', None)

            results = pipeline.run_full_pipeline(
                image_path=image_path,
                num_slices=num_slices,
                create_visualizations=True,
                create_animations=False,  # Skip animations for app speed
                export_mesh=export_meshes,
                interactive=False,
                volume_backend=volume_backend,
                volume_backend_kwargs=volume_backend_kwargs,
                use_medsam=use_medsam,
                medsam_ckpt=medsam_ckpt,
                medsam_model_id=medsam_model_id,
                bbox_thresh=options.get('bbox_thresh', 0.30),
                bbox_padding=options.get('bbox_padding', 15),
                spacing=(1.0, 1.0, 2.0),
                brain_iso_threshold=0.3,  # Match heuristic backend output range (max ~0.5)
                mesh_smooth_iters=50,  # Reduced from 150 for less over-smoothing
                mesh_decimate=0.8,  # Changed from 0.5: keep 80% = only 20% reduction
                # New localization options
                use_advanced_localization=use_advanced_localization,
                localization_config=localization_config,
                # Guard: Skip tumor mesh for 2D inputs
                skip_tumor_mesh=projection_extrusion_blocked,
            )
            
            # Package results
            if self.verbose:
                print("[2/3] Packaging results...")
            
            # Determine if spacing is known (3D input with valid spacing)
            spacing_known = (
                input_mode_str == "3D" and
                reliability_flags is not None and
                reliability_flags.spacing_known
            ) if PIPELINE_MODES_AVAILABLE else False

            scan_result = self._package_results(
                results=results,
                warnings_list=warnings_list,
                volume_backend=volume_backend,
                use_medsam=use_medsam,
                inference_time_ms=(time.time() - start_time) * 1000,
                options=options,
                input_mode=input_mode_str if input_mode_str != "unknown" else None,
                projection_extrusion_blocked=projection_extrusion_blocked,
                spacing_known=spacing_known,
            )
            
            if self.verbose:
                print("[3/3] Processing complete!")
                print(f"\nStatus: {scan_result.status}")
                print(f"Inference Time: {scan_result.inference_time_ms:.1f}ms")
                print(f"Tumor Coverage: {scan_result.tumor_mask_2d.mean()*100:.2f}%")
                if scan_result.warnings:
                    print(f"\nWarnings:")
                    for w in scan_result.warnings:
                        print(f"  • {w}")
                print(f"\n{'='*80}\n")
            
            return scan_result
            
        except Exception as e:
            if self.verbose:
                print(f"\n[ERROR] Pipeline failed: {e}")
                import traceback
                traceback.print_exc()
            
            return self._create_error_result(
                str(e),
                inference_time_ms=(time.time() - start_time) * 1000
            )
    
    def _get_or_create_pipeline(self, output_base_dir: Path):
        """Get cached pipeline or create new one with specified output directory."""
        # Always create new pipeline with correct output directory
        # (caching would cause wrong output paths)
        from reconstruct_3d_pipeline import ReconstructionPipeline
        
        if self.verbose:
            print("[Init] Loading reconstruction pipeline...")
        
        pipeline = ReconstructionPipeline(
            device=self.device,
            use_pretrained=False,  # Use trained models
            output_base_dir=output_base_dir
        )
        
        return pipeline
    
    def _get_or_create_medsam(
        self,
        options: Dict[str, Any]
    ) -> Optional[Any]:
        """Get cached MedSAM or create new one with graceful fallback."""
        if self._medsam is None or not self.cache_models:
            try:
                from medsam_segmenter import MedSAMSegmenter
                
                model_id = options.get('medsam_model_id', 'wanglab/medsam-vit-base')
                ckpt_path = options.get('medsam_ckpt', None)
                
                if self.verbose:
                    print(f"[Init] Loading MedSAM: {model_id or ckpt_path}...")
                
                self._medsam = MedSAMSegmenter(
                    checkpoint_path=ckpt_path,
                    model_id=model_id,
                    device=self.device
                )
                
                return self._medsam
                
            except Exception as e:
                if self.verbose:
                    print(f"[Warning] MedSAM initialization failed: {e}")
                return None
        
        return self._medsam
    
    def _prepare_volume_backend_kwargs(
        self,
        backend: str,
        options: Dict[str, Any],
        warnings_list: List[str]
    ) -> Dict[str, Any]:
        """Prepare volume backend parameters with fallback."""
        kwargs = {}
        
        if backend == 'diffusion':
            # Check if diffusers is available
            try:
                import diffusers
                
                model_id = options.get('diffusion_model_id')
                if not model_id:
                    warnings_list.append(
                        "Diffusion model ID not provided - falling back to heuristic"
                    )
                    return {}
                
                kwargs['model_id'] = model_id
                kwargs['strength_min'] = options.get('diffusion_strength_min', 0.15)
                kwargs['strength_max'] = options.get('diffusion_strength_max', 0.65)
                kwargs['guidance'] = options.get('diffusion_guidance', 4.0)
                kwargs['steps'] = options.get('diffusion_steps', 20)
                kwargs['seed'] = options.get('diffusion_seed', 0)
                
                warnings_list.append(
                    "⚠️ SYNTHETIC VOLUME: Diffusion-generated slices are for "
                    "DEMO purposes only. NOT for clinical diagnosis."
                )
                
            except ImportError:
                warnings_list.append(
                    "Diffusers not installed - falling back to heuristic backend"
                )
                return {}
        
        return kwargs
    
    def _get_or_create_llm_explainer(
        self,
        model_id: Optional[str] = None,
        use_4bit: bool = True
    ):
        """Get cached LLM explainer or create new one."""
        if self._llm_explainer is None or not self.cache_models:
            try:
                from medical_llm_explainer import MedicalLLMExplainer

                if self.verbose:
                    print(f"[Init] Loading Medical LLM Explainer...")

                self._llm_explainer = MedicalLLMExplainer(
                    model_id=model_id,
                    use_4bit=use_4bit,
                    device=self.device,
                    verbose=self.verbose
                )

                return self._llm_explainer

            except Exception as e:
                if self.verbose:
                    print(f"[Warning] LLM Explainer initialization failed: {e}")
                return None

        return self._llm_explainer

    def _package_results(
        self,
        results: Dict[str, Any],
        warnings_list: List[str],
        volume_backend: str,
        use_medsam: bool,
        inference_time_ms: float,
        options: Optional[Dict[str, Any]] = None,
        input_mode: Optional[str] = None,
        projection_extrusion_blocked: bool = False,
        spacing_known: bool = False
    ) -> ScanResult:
        """Package pipeline results into ScanResult.

        Args:
            results: Pipeline results dictionary
            warnings_list: List of warnings
            volume_backend: Volume generation backend used
            use_medsam: Whether MedSAM was used
            inference_time_ms: Inference time
            options: Processing options
            input_mode: "2D" or "3D" input mode
            projection_extrusion_blocked: Whether tumor mesh was skipped
            spacing_known: Whether voxel spacing is known
        """

        if options is None:
            options = {}

        # Extract core outputs
        tumor_mask_2d = results.get('tumor_mask_2d', np.zeros((224, 224), dtype=bool))
        brain_volume_3d = results.get('brain_volume', np.zeros((224, 224, 16), dtype=np.float32))
        tumor_volume_3d = results.get('tumor_mask_3d', np.zeros((224, 224, 16), dtype=bool))

        # Extract visualization outputs
        gradcam_heatmap = results.get('gradcam_map', None)
        depth_map = results.get('depth_map', None)

        # Extract mesh paths
        brain_mesh_path = results.get('brain_mesh_path', None)
        tumor_mesh_path = results.get('tumor_mesh_path', None)

        # Calculate tumor percentage
        tumor_percentage = float(tumor_mask_2d.mean() * 100) if tumor_mask_2d is not None else 0.0

        # Get prediction info from options or results
        predicted_class = options.get('predicted_class', results.get('predicted_class', None))
        prediction_confidence = options.get('prediction_confidence', results.get('prediction_confidence', 0.0))
        motion_detected = options.get('motion_detected', False)
        noise_detected = options.get('noise_detected', False)

        # Generate medical explanation if requested
        medical_explanation = None
        generate_explanation = options.get('generate_explanation', False)

        if generate_explanation and predicted_class is not None:
            try:
                if self.verbose:
                    print("[Explanation] Generating medical LLM explanation...")

                explainer = self._get_or_create_llm_explainer(
                    model_id=options.get('explanation_model_id'),
                    use_4bit=options.get('explanation_use_4bit', True)
                )

                if explainer is not None:
                    # Build tumor_metrics dict with volumetric data
                    tumor_metrics = {
                        'tumor_percentage': tumor_percentage,
                        'volume_mm3': results.get('tumor_volume_mm3', 0),
                        'dimensions_mm': results.get('tumor_dimensions_mm', (0, 0, 0)),
                    }

                    # Add any additional metrics from results
                    if 'abc_volume_estimate' in results:
                        tumor_metrics['abc_volume_estimate'] = results['abc_volume_estimate']
                    if 'tumor_location' in results:
                        tumor_metrics['tumor_location'] = results['tumor_location']

                    medical_explanation = explainer.generate_explanation(
                        predicted_class=predicted_class,
                        confidence=prediction_confidence,
                        tumor_metrics=tumor_metrics,
                        tumor_percentage=tumor_percentage,
                        motion_detected=motion_detected,
                        noise_detected=noise_detected
                    )

                    if self.verbose:
                        print("[Explanation] Medical explanation generated successfully")
                else:
                    warnings_list.append("Medical LLM explanation unavailable - explainer failed to load")

            except Exception as e:
                if self.verbose:
                    print(f"[Warning] Medical explanation generation failed: {e}")
                warnings_list.append(f"Medical explanation generation failed: {str(e)}")

        # Build metadata
        metadata = {
            'timestamp': datetime.now().isoformat(),
            'models': {
                'primary': 'ResNet-50',
                'refinement': 'MedSAM' if use_medsam else None,
                'volume_backend': volume_backend,
                'explanation_model': options.get('explanation_model_id', 'BioMistral/BioMistral-7B') if generate_explanation else None
            },
            'parameters': {
                'num_slices': brain_volume_3d.shape[2] if len(brain_volume_3d.shape) == 3 else 0,
                'device': self.device
            }
        }

        # Determine explainability sources
        bbox_source = results.get('bbox_source', 'unknown')

        # Get segmentation source - prefer result from pipeline if available
        segmentation_source = results.get('segmentation_source', None)
        if segmentation_source is None:
            segmentation_source = 'medsam' if use_medsam else 'resnet50'

        # Add localization metadata to metadata dict
        localization_metadata = results.get('localization_metadata', {})
        if localization_metadata:
            metadata['localization_metadata'] = localization_metadata

        # Determine status
        status = 'success'
        if warnings_list:
            status = 'partial'

        # Extract volume metrics for patient tracking
        # Set to None if: 2D input (extruded metrics unreliable) OR spacing unknown
        volume_metrics_unavailable_reason = None

        if input_mode == "2D" or projection_extrusion_blocked:
            # 2D input - volume metrics from extrusion are unreliable
            tumor_volume_mm3 = None
            tumor_dimensions_mm = None
            tumor_centroid = None
            spacing_mm = None
            z_extent_slices = None
            volume_metrics_unavailable_reason = "2D input (extruded volume metrics unreliable)"
        elif not spacing_known:
            # Spacing unknown - cannot compute physical measurements
            tumor_volume_mm3 = None
            tumor_dimensions_mm = None
            tumor_centroid = None
            spacing_mm = None
            z_extent_slices = results.get('z_extent_slices')  # Can still report slice count
            volume_metrics_unavailable_reason = "Voxel spacing unknown"
        else:
            # 3D input with known spacing - metrics are reliable
            tumor_volume_mm3 = results.get('tumor_volume_mm3')
            tumor_dimensions_mm = results.get('tumor_dimensions_mm')
            tumor_centroid = results.get('tumor_centroid')
            spacing_mm = results.get('spacing_mm') or results.get('spacing')
            z_extent_slices = results.get('z_extent_slices')

            # Convert spacing to tuple if it's a list
            if spacing_mm and isinstance(spacing_mm, (list, np.ndarray)):
                spacing_mm = tuple(spacing_mm)

        # Generate scan_id for tracking
        scan_id = options.get('scan_id') or f"SCAN-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"

        # Get patient_db_id if provided (for patient mode)
        patient_db_id = options.get('patient_db_id')

        # Get output directory
        output_dir = options.get('output_dir')

        return ScanResult(
            tumor_mask_2d=tumor_mask_2d,
            brain_volume_3d=brain_volume_3d,
            tumor_volume_3d=tumor_volume_3d,
            gradcam_heatmap=gradcam_heatmap,
            depth_map=depth_map,
            brain_mesh_path=brain_mesh_path,
            tumor_mesh_path=tumor_mesh_path,
            metadata=metadata,
            warnings=warnings_list,
            status=status,
            bbox_source=bbox_source,
            segmentation_source=segmentation_source,
            volume_source=volume_backend,
            medical_explanation=medical_explanation,
            predicted_class=predicted_class,
            prediction_confidence=prediction_confidence,
            inference_time_ms=inference_time_ms,
            device_used=self.device,
            # Patient tracking fields
            scan_id=scan_id,
            patient_db_id=patient_db_id,
            output_dir=Path(output_dir) if output_dir else None,
            # Volume metrics (None if 2D input or spacing unknown)
            tumor_volume_mm3=tumor_volume_mm3,
            tumor_dimensions_mm=tumor_dimensions_mm,
            tumor_centroid=tumor_centroid,
            spacing_mm=spacing_mm,
            z_extent_slices=z_extent_slices,
            # Input mode and reliability
            input_mode=input_mode,
            projection_extrusion_blocked=projection_extrusion_blocked,
            volume_metrics_unavailable_reason=volume_metrics_unavailable_reason,
        )
    
    def _create_error_result(
        self,
        error_message: str,
        inference_time_ms: float
    ) -> ScanResult:
        """Create a failed result with error information."""
        return ScanResult(
            tumor_mask_2d=np.zeros((224, 224), dtype=bool),
            brain_volume_3d=np.zeros((224, 224, 16), dtype=np.float32),
            tumor_volume_3d=np.zeros((224, 224, 16), dtype=bool),
            warnings=[f"CRITICAL ERROR: {error_message}"],
            status='failed',
            inference_time_ms=inference_time_ms,
            device_used=self.device
        )
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about loaded models.
        Useful for app status displays.
        """
        llm_info = None
        if self._llm_explainer is not None:
            llm_info = self._llm_explainer.get_model_info()

        return {
            'device': self.device,
            'models_cached': {
                'pipeline': self._pipeline is not None,
                'medsam': self._medsam is not None,
                'llm_explainer': self._llm_explainer is not None
            },
            'llm_explainer_info': llm_info,
            'gpu_available': torch.cuda.is_available(),
            'cache_enabled': self.cache_models
        }

    def clear_cache(self):
        """Clear model cache to free memory."""
        self._pipeline = None
        self._medsam = None
        self._llm_explainer = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if self.verbose:
            print("[Cache] Models cleared from memory")

    # =====================================================================
    # DICOM AND NIFTI PROCESSING
    # =====================================================================

    def process_dicom(
        self,
        dicom_path: str,
        options: Optional[Dict[str, Any]] = None,
        scan_id: Optional[str] = None
    ) -> ScanResult:
        """
        Process DICOM file(s) through the complete pipeline.

        Supports:
        - Single DICOM file
        - Directory containing a DICOM series

        Args:
            dicom_path: Path to DICOM file or directory containing series
            options: Processing options (same as process_mri_scan)
            scan_id: Optional unique identifier for this scan

        Returns:
            ScanResult with all outputs, metadata, and warnings
        """
        start_time = time.time()

        if not DICOM_AVAILABLE:
            return self._create_error_result(
                "DICOM support requires pydicom. Install with: pip install pydicom",
                inference_time_ms=(time.time() - start_time) * 1000
            )

        dicom_path = Path(dicom_path)
        if not dicom_path.exists():
            return self._create_error_result(
                f"DICOM path not found: {dicom_path}",
                inference_time_ms=(time.time() - start_time) * 1000
            )

        if options is None:
            options = {}

        warnings_list = []

        try:
            loader = DICOMLoader(verbose=self.verbose)

            if dicom_path.is_file():
                # Single DICOM file
                if self.verbose:
                    print(f"[DICOM] Loading single file: {dicom_path}")
                image, dicom_metadata = loader.load_file(dicom_path)
                volume = None
            else:
                # DICOM series (directory)
                if self.verbose:
                    print(f"[DICOM] Loading series from directory: {dicom_path}")
                series = loader.load_series(dicom_path)

                # Extract middle slice for 2D processing
                image = loader.to_pipeline_format(series, target_size=(224, 224))
                volume = series.volume
                dicom_metadata = series.metadata

                if self.verbose:
                    print(f"[DICOM] Loaded volume: {series.shape}, spacing: {series.spacing}")

            # Save to temporary file for pipeline processing
            temp_dir = Path(tempfile.mkdtemp())
            temp_image_path = temp_dir / "dicom_slice.png"

            # Convert to uint8 and save
            from PIL import Image as PILImage
            img_uint8 = (image * 255).astype(np.uint8)
            PILImage.fromarray(img_uint8).save(temp_image_path)

            # Add DICOM metadata to options
            options['dicom_metadata'] = dicom_metadata.to_dict() if dicom_metadata else {}
            options['source_format'] = 'dicom'
            if volume is not None:
                options['source_volume_shape'] = volume.shape

            # Process through main pipeline
            result = self.process_mri_scan(
                str(temp_image_path),
                options=options,
                scan_id=scan_id or dicom_path.stem
            )

            # Add DICOM-specific metadata
            result.metadata['dicom'] = {
                'patient_id': dicom_metadata.patient_id if dicom_metadata else None,
                'modality': dicom_metadata.modality if dicom_metadata else None,
                'series_description': dicom_metadata.series_description if dicom_metadata else None,
            }

            # Clean up temp files
            temp_image_path.unlink(missing_ok=True)
            temp_dir.rmdir()

            return result

        except Exception as e:
            if self.verbose:
                print(f"[DICOM ERROR] {e}")
                import traceback
                traceback.print_exc()
            return self._create_error_result(
                f"DICOM processing failed: {e}",
                inference_time_ms=(time.time() - start_time) * 1000
            )

    def process_nifti(
        self,
        nifti_path: str,
        options: Optional[Dict[str, Any]] = None,
        scan_id: Optional[str] = None,
        slice_selection: str = 'center_weighted',
        num_key_slices: int = 5
    ) -> ScanResult:
        """
        Process NIfTI file through the complete pipeline.

        Args:
            nifti_path: Path to NIfTI file (.nii or .nii.gz)
            options: Processing options (same as process_mri_scan)
            scan_id: Optional unique identifier for this scan
            slice_selection: Method for selecting representative slices
                ('variance', 'entropy', 'uniform', 'center_weighted')
            num_key_slices: Number of slices to extract for processing

        Returns:
            ScanResult with all outputs, metadata, and warnings
        """
        start_time = time.time()

        if not NIFTI_AVAILABLE:
            return self._create_error_result(
                "NIfTI support requires nibabel. Install with: pip install nibabel",
                inference_time_ms=(time.time() - start_time) * 1000
            )

        nifti_path = Path(nifti_path)
        if not nifti_path.exists():
            return self._create_error_result(
                f"NIfTI file not found: {nifti_path}",
                inference_time_ms=(time.time() - start_time) * 1000
            )

        if options is None:
            options = {}

        try:
            loader = MultiSliceLoader(verbose=self.verbose)

            if self.verbose:
                print(f"[NIfTI] Loading volume: {nifti_path}")

            volume, nifti_metadata = loader.load_nifti_volume(
                nifti_path,
                normalize=True,
                canonicalize=True
            )

            if self.verbose:
                print(f"[NIfTI] Volume shape: {volume.shape}")
                print(f"[NIfTI] Orientation: {nifti_metadata.get('orientation', 'unknown')}")
                print(f"[NIfTI] Spacing: {nifti_metadata.get('spacing', (1, 1, 1))}")

            # Extract key slices for representative 2D processing
            slices, positions = loader.extract_key_slices(
                volume,
                n_slices=num_key_slices,
                method=slice_selection,
                axis=2  # Axial by default
            )

            # Use the central/best slice for primary inference
            best_slice_idx = len(slices) // 2
            image = slices[best_slice_idx]

            # Resize to pipeline format
            import cv2
            if image.shape != (224, 224):
                image = cv2.resize(image, (224, 224), interpolation=cv2.INTER_LINEAR)

            # Save to temporary file
            temp_dir = Path(tempfile.mkdtemp())
            temp_image_path = temp_dir / "nifti_slice.png"

            from PIL import Image as PILImage
            img_uint8 = (image * 255).astype(np.uint8)
            PILImage.fromarray(img_uint8).save(temp_image_path)

            # Add NIfTI metadata to options
            options['nifti_metadata'] = nifti_metadata
            options['source_format'] = 'nifti'
            options['source_volume_shape'] = volume.shape
            options['key_slices'] = positions
            options['slice_selection_method'] = slice_selection

            # Process through main pipeline
            result = self.process_mri_scan(
                str(temp_image_path),
                options=options,
                scan_id=scan_id or nifti_path.stem
            )

            # Add NIfTI-specific metadata
            result.metadata['nifti'] = {
                'shape': list(volume.shape),
                'spacing': list(nifti_metadata.get('spacing', (1, 1, 1))),
                'orientation': nifti_metadata.get('orientation', 'unknown'),
                'key_slice_positions': positions,
            }

            # Clean up
            temp_image_path.unlink(missing_ok=True)
            temp_dir.rmdir()

            return result

        except Exception as e:
            if self.verbose:
                print(f"[NIfTI ERROR] {e}")
                import traceback
                traceback.print_exc()
            return self._create_error_result(
                f"NIfTI processing failed: {e}",
                inference_time_ms=(time.time() - start_time) * 1000
            )

    def process_volume(
        self,
        input_path: str,
        options: Optional[Dict[str, Any]] = None,
        scan_id: Optional[str] = None
    ) -> ScanResult:
        """
        Auto-detect input format and process accordingly.

        Supports:
        - DICOM files (.dcm) or directories
        - NIfTI files (.nii, .nii.gz)
        - Standard images (PNG, JPG, etc.)

        Args:
            input_path: Path to input file or directory
            options: Processing options
            scan_id: Optional unique identifier

        Returns:
            ScanResult with all outputs
        """
        input_path = Path(input_path)

        if input_path.is_dir():
            # Check if it's a DICOM series
            dcm_files = list(input_path.glob('*.dcm')) + list(input_path.glob('*.DCM'))
            if dcm_files:
                return self.process_dicom(str(input_path), options, scan_id)
            # Check for extensionless DICOM files
            return self.process_dicom(str(input_path), options, scan_id)

        suffix = input_path.suffix.lower()

        if suffix == '.dcm':
            return self.process_dicom(str(input_path), options, scan_id)
        elif suffix in ['.nii', '.gz']:
            # Handle .nii.gz
            if str(input_path).endswith('.nii.gz') or suffix == '.nii':
                return self.process_nifti(str(input_path), options, scan_id)

        # Default: standard image
        return self.process_mri_scan(str(input_path), options, scan_id)

    # =====================================================================
    # PATIENT TRACKING INTEGRATION
    # =====================================================================

    def save_scan_to_patient_db(
        self,
        scan_result: ScanResult,
        patient_db_id: int,
        scan_date: Optional[datetime] = None
    ) -> Optional['Scan']:
        """
        Save a scan result to the patient tracking database.

        Args:
            scan_result: ScanResult from process_mri_scan
            patient_db_id: Database ID of the patient
            scan_date: Optional scan date (defaults to now)

        Returns:
            Scan object from database, or None if save fails
        """
        try:
            from patient_tracking import PatientDatabase, Scan

            db = PatientDatabase()

            # Create Scan object
            scan = Scan(
                patient_db_id=patient_db_id,
                scan_id=scan_result.scan_id,
                scan_date=scan_date or datetime.now(),
                predicted_class=scan_result.predicted_class,
                prediction_confidence=scan_result.prediction_confidence,
                tumor_volume_mm3=scan_result.tumor_volume_mm3,
                tumor_dimensions_a_mm=scan_result.tumor_dimensions_mm[0],
                tumor_dimensions_b_mm=scan_result.tumor_dimensions_mm[1],
                tumor_dimensions_c_mm=scan_result.tumor_dimensions_mm[2],
                centroid_x=scan_result.tumor_centroid[0],
                centroid_y=scan_result.tumor_centroid[1],
                centroid_z=scan_result.tumor_centroid[2],
                output_dir=str(scan_result.output_dir) if scan_result.output_dir else None,
                medical_explanation=scan_result.medical_explanation,
                raw_result=scan_result.to_dict()
            )

            # Save to database
            saved_scan = db.create_scan(scan)

            if self.verbose:
                print(f"[Patient Tracking] Scan saved to database: {saved_scan.scan_id}")

            return saved_scan

        except Exception as e:
            if self.verbose:
                print(f"[Warning] Failed to save scan to patient database: {e}")
            return None

    def process_mri_scan_for_patient(
        self,
        image_path: str,
        patient_db_id: int,
        scan_date: Optional[datetime] = None,
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[ScanResult, Optional['Scan']]:
        """
        Process an MRI scan and automatically save to patient database.

        This is a convenience method that combines process_mri_scan and
        save_scan_to_patient_db for patient mode operation.

        Args:
            image_path: Path to uploaded MRI image
            patient_db_id: Database ID of the patient
            scan_date: Optional scan date (defaults to now)
            options: Processing options (same as process_mri_scan)

        Returns:
            Tuple of (ScanResult, Scan) where Scan is the database record
        """
        # Add patient_db_id to options
        if options is None:
            options = {}
        options['patient_db_id'] = patient_db_id

        # Process scan
        scan_result = self.process_mri_scan(image_path, options=options)

        # Save to database if processing succeeded
        db_scan = None
        if scan_result.status != 'failed':
            db_scan = self.save_scan_to_patient_db(
                scan_result,
                patient_db_id,
                scan_date
            )

        return scan_result, db_scan


# ============================================================================
# EXAMPLE USAGE FOR APP DEVELOPERS
# ============================================================================

def example_basic_usage():
    """Example: Basic MRI processing."""
    orchestrator = AutoScanOrchestrator(device='auto', verbose=True)
    
    result = orchestrator.process_mri_scan(
        image_path="uploads/scan.jpg",
        options={
            'use_medsam': False,
            'volume_backend': 'heuristic',
            'num_slices': 16,
            'export_meshes': True
        }
    )
    
    print(f"Status: {result.status}")
    print(f"Tumor pixels: {result.tumor_mask_2d.sum()}")
    print(f"Volume shape: {result.brain_volume_3d.shape}")


def example_advanced_usage():
    """Example: Advanced processing with MedSAM and diffusion."""
    orchestrator = AutoScanOrchestrator(device='auto', verbose=True)
    
    result = orchestrator.process_mri_scan(
        image_path="uploads/scan.jpg",
        options={
            'use_medsam': True,
            'medsam_model_id': 'wanglab/medsam-vit-base',
            'volume_backend': 'diffusion',
            'diffusion_model_id': 'hf-internal-testing/tiny-stable-diffusion-pipe',
            'num_slices': 8,
            'export_meshes': True,
            'mesh_formats': ['obj', 'stl']
        }
    )
    
    # Check for warnings
    if result.warnings:
        print("Warnings:")
        for warning in result.warnings:
            print(f"  - {warning}")
    
    # Export to JSON for API
    json_output = result.to_dict()
    print(json.dumps(json_output, indent=2))


def example_batch_processing():
    """Example: Process multiple scans efficiently."""
    orchestrator = AutoScanOrchestrator(
        device='auto',      # Auto-detect: cuda > mps > cpu
        cache_models=True,  # Keep models in memory
        verbose=False       # Reduce output
    )
    
    scans = ['scan1.jpg', 'scan2.jpg', 'scan3.jpg']
    
    for scan_path in scans:
        result = orchestrator.process_mri_scan(
            image_path=f"uploads/{scan_path}",
            options={'use_medsam': True, 'num_slices': 16}
        )
        
        print(f"{scan_path}: {result.status} - {result.inference_time_ms:.1f}ms")
    
    # Clean up
    orchestrator.clear_cache()


if __name__ == "__main__":
    # Run examples
    print("Example 1: Basic Usage")
    print("="*80)
    # example_basic_usage()
    
    print("\n\nExample 2: Advanced Usage")
    print("="*80)
    # example_advanced_usage()
    
    print("\n\nExample 3: Batch Processing")
    print("="*80)
    # example_batch_processing()
    
    print("\n[INFO] Uncomment examples to run")

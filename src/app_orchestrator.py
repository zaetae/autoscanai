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
from dataclasses import dataclass, field
import time
import json
import warnings
from datetime import datetime

warnings.filterwarnings('ignore')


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
    
    # Performance metrics
    inference_time_ms: float = 0.0
    device_used: str = 'cpu'  # 'cpu' | 'cuda'
    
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
            }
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
        verbose: bool = True
    ):
        """
        Initialize the orchestrator.
        
        Args:
            device: 'auto', 'cpu', or 'cuda'
            cache_models: Keep models in memory between calls
            verbose: Print progress messages
        """
        self.verbose = verbose
        self.cache_models = cache_models
        
        # Determine device
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        # Model cache
        self._pipeline = None
        self._medsam = None
        
        if self.verbose:
            print(f"[AutoScanOrchestrator] Initialized on device: {self.device}")
    
    def process_mri_scan(
        self,
        image_path: str,
        options: Optional[Dict[str, Any]] = None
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
                - output_dir (str): Where to save outputs (default: auto)
        
        Returns:
            ScanResult with all outputs, metadata, and warnings
        """
        start_time = time.time()
        
        # Parse options
        if options is None:
            options = {}
        
        use_medsam = options.get('use_medsam', False)
        volume_backend = options.get('volume_backend', 'heuristic')
        num_slices = options.get('num_slices', 16)
        export_meshes = options.get('export_meshes', True)
        output_dir = options.get('output_dir', None)
        
        warnings_list = []
        
        # Validate inputs
        image_path = Path(image_path)
        if not image_path.exists():
            return self._create_error_result(
                f"Input image not found: {image_path}",
                inference_time_ms=(time.time() - start_time) * 1000
            )
        
        if self.verbose:
            print(f"\n{'='*80}")
            print("AutoScanAI Processing Pipeline")
            print(f"{'='*80}")
            print(f"Input: {image_path}")
            print(f"MedSAM: {'Enabled' if use_medsam else 'Disabled'}")
            print(f"Volume Backend: {volume_backend}")
            print(f"Device: {self.device}")
            print(f"{'-'*80}\n")
        
        try:
            # Initialize pipeline
            pipeline = self._get_or_create_pipeline()
            
            # Prepare MedSAM if requested
            medsam_segmenter = None
            if use_medsam:
                medsam_segmenter = self._get_or_create_medsam(options)
                if medsam_segmenter is None:
                    warnings_list.append(
                        "MedSAM unavailable - using ResNet-50 segmentation only"
                    )
            
            # Prepare volume backend kwargs
            volume_backend_kwargs = self._prepare_volume_backend_kwargs(
                volume_backend, options, warnings_list
            )
            
            # Run reconstruction pipeline
            if self.verbose:
                print("[1/3] Running 3D reconstruction pipeline...")
            
            results = pipeline.run_full_pipeline(
                image_path=image_path,
                num_slices=num_slices,
                create_visualizations=True,
                create_animations=False,  # Skip animations for app speed
                export_mesh=export_meshes,
                interactive=False,
                volume_backend=volume_backend,
                volume_backend_kwargs=volume_backend_kwargs,
                use_medsam=(medsam_segmenter is not None),
                medsam_segmenter=medsam_segmenter,
                medsam_ckpt=None,  # Handled in medsam_segmenter
                medsam_model_id=None,  # Handled in medsam_segmenter
                bbox_thresh=options.get('bbox_thresh', 0.30),
                bbox_padding=options.get('bbox_padding', 15),
                spacing=(1.0, 1.0, 2.0),
                brain_iso_threshold=0.3,
                mesh_smooth_iters=150,
                mesh_decimate=0.5
            )
            
            # Package results
            if self.verbose:
                print("[2/3] Packaging results...")
            
            scan_result = self._package_results(
                results=results,
                warnings_list=warnings_list,
                volume_backend=volume_backend,
                use_medsam=use_medsam,
                inference_time_ms=(time.time() - start_time) * 1000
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
    
    def _get_or_create_pipeline(self):
        """Get cached pipeline or create new one."""
        if self._pipeline is None or not self.cache_models:
            from reconstruct_3d_pipeline import ReconstructionPipeline
            
            if self.verbose:
                print("[Init] Loading reconstruction pipeline...")
            
            self._pipeline = ReconstructionPipeline(
                device=self.device,
                use_pretrained=False,  # Use trained models
                output_base_dir=Path("results/app_outputs")
            )
        
        return self._pipeline
    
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
    
    def _package_results(
        self,
        results: Dict[str, Any],
        warnings_list: List[str],
        volume_backend: str,
        use_medsam: bool,
        inference_time_ms: float
    ) -> ScanResult:
        """Package pipeline results into ScanResult."""
        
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
        
        # Build metadata
        metadata = {
            'timestamp': datetime.now().isoformat(),
            'models': {
                'primary': 'ResNet-50',
                'refinement': 'MedSAM' if use_medsam else None,
                'volume_backend': volume_backend
            },
            'parameters': {
                'num_slices': brain_volume_3d.shape[2] if len(brain_volume_3d.shape) == 3 else 0,
                'device': self.device
            }
        }
        
        # Determine explainability sources
        bbox_source = results.get('bbox_source', 'unknown')
        segmentation_source = 'medsam' if use_medsam else 'resnet50'
        
        # Determine status
        status = 'success'
        if warnings_list:
            status = 'partial'
        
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
            inference_time_ms=inference_time_ms,
            device_used=self.device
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
        return {
            'device': self.device,
            'models_cached': {
                'pipeline': self._pipeline is not None,
                'medsam': self._medsam is not None
            },
            'gpu_available': torch.cuda.is_available(),
            'cache_enabled': self.cache_models
        }
    
    def clear_cache(self):
        """Clear model cache to free memory."""
        self._pipeline = None
        self._medsam = None
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        if self.verbose:
            print("[Cache] Models cleared from memory")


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
    orchestrator = AutoScanOrchestrator(device='cuda', verbose=True)
    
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
        device='cuda',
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

#!/usr/bin/env python3
"""
Complete 3D Brain and Tumor Reconstruction Pipeline

This script provides a unified interface for:
1. Loading a single 2D MRI image
2. Performing advanced 3D reconstruction
3. Generating high-quality visualizations
4. Exporting results in multiple formats

Usage:
    python reconstruct_3d_pipeline.py path/to/mri_image.jpg --full-pipeline

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import argparse
import time
import json
from typing import Dict, Any, Optional, Tuple

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

try:
    from brain_3d_reconstructor import Brain3DReconstructor
    from advanced_3d_visualizer import Advanced3DVisualizer
    from geometry_metrics import compute_all_metrics, print_metrics_summary
except ImportError as e:
    print(f"[ERROR] Failed to import required modules: {e}")
    print("[INFO] Make sure brain_3d_reconstructor.py and advanced_3d_visualizer.py are in the same directory")
    sys.exit(1)


class ReconstructionPipeline:
    """
    Complete pipeline for 3D brain and tumor reconstruction from single MRI.
    """
    
    def __init__(
        self,
        device: str = 'cpu',
        use_pretrained: bool = False,
        output_base_dir: Path = None
    ):
        """
        Initialize the reconstruction pipeline.
        
        Args:
            device: 'cpu' or 'cuda'
            use_pretrained: Use pretrained model weights
            output_base_dir: Base directory for all outputs
        """
        if output_base_dir is None:
            output_base_dir = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI/results/3d_reconstruction")
        
        self.output_base_dir = Path(output_base_dir)
        self.output_base_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        
        # Initialize components
        print("[INIT] Initializing 3D reconstructor...")
        self.reconstructor = Brain3DReconstructor(
            device=device,
            use_pretrained=use_pretrained
        )
        
        print("[INIT] Initializing visualizer...")
        self.visualizer = Advanced3DVisualizer()
        
        print("[INIT] Pipeline ready!\n")
    
    def run_full_pipeline(
        self,
        image_path: Path,
        num_slices: int = 64,
        create_visualizations: bool = True,
        create_animations: bool = True,
        export_mesh: bool = True,
        interactive: bool = False,
        volume_backend: str = "atlas",
        volume_backend_kwargs: Dict[str, Any] = None,
        use_medsam: bool = False,
        medsam_ckpt: Optional[Path] = None,
        medsam_model_id: Optional[str] = None,
        bbox_thresh: float = 0.5,
        bbox_padding: int = 10,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        brain_iso_threshold: float = 0.3,
        mesh_smooth_iters: int = 100,
        mesh_decimate: Optional[float] = None,
        perpixel_depth: bool = False,
        regularize_tumor: bool = False,
        regularization_strength: str = "medium",
        enforce_containment: bool = False,
        compute_metrics: bool = True,
        use_nnunet: bool = False,
        nnunet_model: Optional[str] = None,
        use_nnunet_lite: bool = False,
        nifti_input: Optional[list] = None,
        multi_slice: bool = False,
        slice_folder: Optional[str] = None,
        key_slices: int = 5,
        slice_selection: str = "variance",
        fusion_method: str = "weighted_average",
        # New advanced localization options
        use_advanced_localization: bool = False,
        localization_config: Optional[Dict[str, Any]] = None,
        # 2D input guard
        skip_tumor_mesh: bool = False
    ) -> Dict[str, Any]:
        """
        Run complete reconstruction and visualization pipeline.

        Args:
            image_path: Path to input MRI image
            num_slices: Number of slices in 3D reconstruction
            create_visualizations: Generate visualization images
            create_animations: Create animated GIFs
            export_mesh: Export 3D mesh files
            interactive: Show interactive 3D viewer
            volume_backend: Volume generation backend
            volume_backend_kwargs: Additional kwargs for volume generator
            use_medsam: Use MedSAM for segmentation
            medsam_ckpt: Path to MedSAM checkpoint
            bbox_thresh: Threshold for bbox extraction
            bbox_padding: Padding around bbox
            use_nnunet: Use nnU-Net for SOTA 3D segmentation
            nnunet_model: Path to nnU-Net model folder
            use_nnunet_lite: Use lightweight 3D U-Net fallback
            nifti_input: List of NIfTI files for nnU-Net (T1, T1ce, T2, FLAIR)

        Returns:
            Dictionary with paths to all generated files
        """
        start_time = time.time()
        
        # Use output_base_dir directly (orchestrator already includes scan_id)
        # But keep image_stem for file naming
        image_stem = image_path.stem
        output_dir = self.output_base_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print("="*80)
        print("3D BRAIN RECONSTRUCTION - FULL PIPELINE")
        print("="*80)
        print(f"Input: {image_path}")
        print(f"Output: {output_dir}")
        print("="*80 + "\n")
        
        results = {}
        
        # Initialize MedSAM if requested
        medsam_segmenter = None
        if use_medsam:
            # Validate that at least one mode is specified
            if medsam_ckpt is None and medsam_model_id is None:
                raise ValueError(
                    "MedSAM requires either --medsam-ckpt or --medsam-model-id.\n"
                    "\n"
                    "Option A - Local checkpoint:\n"
                    "  --use-medsam --medsam-ckpt /path/to/medsam_vit_b.pth\n"
                    "\n"
                    "Option B - Hugging Face (recommended):\n"
                    "  --use-medsam --medsam-model-id wanglab/medsam-vit-base\n"
                )
            
            from medsam_segmenter import create_medsam_segmenter
            try:
                medsam_segmenter = create_medsam_segmenter(
                    checkpoint_path=medsam_ckpt,
                    model_id=medsam_model_id,
                    device=self.device
                )
            except RuntimeError as e:
                print(f"\n[WARNING] MedSAM initialization failed: {e}")
                print("[WARNING] Falling back to default segmentation\n")
                use_medsam = False

        # Initialize nnU-Net if requested (for 3D volume segmentation)
        nnunet_segmenter = None
        nnunet_segmentation = None
        if use_nnunet or use_nnunet_lite:
            print("\n[INIT] Initializing nnU-Net segmenter...")
            try:
                from nnunet_segmenter import NNUNetSegmenter, NNUNetLiteSegmenter

                if use_nnunet_lite:
                    nnunet_segmenter = NNUNetLiteSegmenter(device=self.device)
                else:
                    nnunet_segmenter = NNUNetSegmenter(
                        model_folder=nnunet_model or "models/nnunet_brats",
                        device=self.device
                    )

                # If NIfTI input provided, run nnU-Net segmentation
                if nifti_input:
                    print(f"[nnU-Net] Running SOTA 3D segmentation on {len(nifti_input)} modalities...")
                    nnunet_segmentation = nnunet_segmenter.segment_from_nifti(
                        nifti_paths=nifti_input,
                        output_path=str(output_dir / "volumes" / f"{image_stem}_nnunet_seg.nii.gz")
                    )
                    # Get tumor regions
                    if hasattr(nnunet_segmenter, 'get_tumor_regions'):
                        tumor_regions = nnunet_segmenter.get_tumor_regions(nnunet_segmentation)
                        results['nnunet_tumor_regions'] = tumor_regions
                        results['nnunet_segmentation'] = nnunet_segmentation
                        print(f"[nnU-Net] Segmentation complete. Tumor regions extracted.")

                        # Compute volume statistics
                        if hasattr(nnunet_segmenter, 'compute_volume_stats'):
                            stats = nnunet_segmenter.compute_volume_stats(nnunet_segmentation, spacing)
                            results['nnunet_volume_stats'] = stats
                            print(f"[nnU-Net] Volume stats: WT={stats['WT']['volume_cm3']:.2f}cm³, "
                                  f"TC={stats['TC']['volume_cm3']:.2f}cm³, "
                                  f"ET={stats['ET']['volume_cm3']:.2f}cm³")
                else:
                    print("[nnU-Net] No NIfTI input provided. Use --nifti-input for 3D segmentation.")
                    print("[nnU-Net] Falling back to 2D pipeline for reconstruction.")

            except ImportError as e:
                print(f"\n[WARNING] nnU-Net import failed: {e}")
                print("[WARNING] Install with: pip install nnunetv2")
                print("[WARNING] Falling back to default segmentation\n")
            except Exception as e:
                print(f"\n[WARNING] nnU-Net initialization failed: {e}")
                print("[WARNING] Falling back to default segmentation\n")

        # Initialize multi-slice processing if requested
        multi_slice_data = None
        if multi_slice:
            print("\n[INIT] Initializing multi-slice processing...")
            try:
                from multi_slice_loader import MultiSliceLoader, MultiSliceFusion

                loader = MultiSliceLoader(verbose=True)
                fusion = MultiSliceFusion(device=self.device)

                if slice_folder:
                    # Load from folder of slice images
                    print(f"[MultiSlice] Loading slices from {slice_folder}")
                    volume, z_positions = loader.load_slice_series(slice_folder)
                    multi_slice_data = {
                        'volume': volume,
                        'z_positions': z_positions,
                        'source': 'folder'
                    }
                elif nifti_input and len(nifti_input) > 0:
                    # Load from NIfTI and extract key slices
                    print(f"[MultiSlice] Loading NIfTI and extracting {key_slices} key slices")
                    volume, metadata = loader.load_nifti_volume(nifti_input[0])
                    slices, positions = loader.extract_key_slices(
                        volume,
                        n_slices=key_slices,
                        method=slice_selection
                    )
                    multi_slice_data = {
                        'volume': volume,
                        'slices': slices,
                        'positions': positions,
                        'metadata': metadata,
                        'source': 'nifti'
                    }
                else:
                    print("[MultiSlice] No slice folder or NIfTI provided.")
                    print("[MultiSlice] Use --slice-folder or --nifti-input with --multi-slice")

                if multi_slice_data:
                    results['multi_slice_data'] = multi_slice_data
                    print(f"[MultiSlice] Loaded {len(multi_slice_data.get('slices', multi_slice_data.get('z_positions', [])))} slices")

            except ImportError as e:
                print(f"\n[WARNING] Multi-slice import failed: {e}")
                print("[WARNING] Falling back to single-slice mode\n")
            except Exception as e:
                print(f"\n[WARNING] Multi-slice loading failed: {e}")
                print("[WARNING] Falling back to single-slice mode\n")

        # ====================================================================
        # PHASE 1: 3D RECONSTRUCTION
        # ====================================================================
        print("\n" + "="*80)
        print("PHASE 1: 3D RECONSTRUCTION")
        print("="*80)
        
        reconstruction_output = output_dir / "volumes"
        reconstruction_output.mkdir(exist_ok=True)
        
        recon_results = self.reconstructor.reconstruct_from_mri(
            image_path=image_path,
            output_dir=reconstruction_output,
            num_slices=num_slices,
            save_intermediate=True,
            volume_backend=volume_backend,
            volume_backend_kwargs=volume_backend_kwargs,
            use_medsam=use_medsam,
            medsam_segmenter=medsam_segmenter,
            bbox_thresh=bbox_thresh,
            bbox_padding=bbox_padding,
            perpixel_depth=perpixel_depth,
            regularize_tumor=regularize_tumor,
            regularization_strength=regularization_strength,
            enforce_containment=enforce_containment,
            brain_iso_threshold=brain_iso_threshold,
            spacing=spacing,
            use_advanced_localization=use_advanced_localization,
            localization_config=localization_config
        )

        # Store localization metadata in results
        results['segmentation_source'] = recon_results.get('segmentation_source', 'network')
        results['localization_metadata'] = recon_results.get('localization_metadata', {})

        results['brain_volume_path'] = reconstruction_output / f"{image_stem}_brain_3d.nii.gz"
        results['tumor_mask_path'] = reconstruction_output / f"{image_stem}_tumor_mask_3d.nii.gz"
        results['depth_map_path'] = reconstruction_output / f"{image_stem}_depth_map.png"
        results['tumor_2d_path'] = reconstruction_output / f"{image_stem}_tumor_mask_2d.png"

        # ====================================================================
        # GEOMETRY METRICS COMPUTATION (Phase 2)
        # ====================================================================
        if compute_metrics and recon_results['tumor_mask_3d'].any():
            print("\n" + "="*80)
            print("GEOMETRY METRICS COMPUTATION")
            print("="*80)

            metrics_output = output_dir / "metrics"
            metrics_output.mkdir(exist_ok=True)

            # Compute metrics
            print("\n[METRICS] Computing geometry metrics for tumor mask...")
            metrics = compute_all_metrics(
                recon_results['tumor_mask_3d'],
                spacing=spacing
            )

            # Add processing flags to metrics
            metrics['processing'] = {
                'perpixel_depth': perpixel_depth,
                'regularize_tumor': regularize_tumor,
                'regularization_strength': regularization_strength if regularize_tumor else None,
                'enforce_containment': enforce_containment
            }

            # Save JSON
            metrics_json_path = metrics_output / f"{image_stem}_geometry_metrics.json"
            with open(metrics_json_path, 'w') as f:
                json.dump(metrics, f, indent=2)
            print(f"  Saved: {metrics_json_path}")
            results['metrics_json_path'] = metrics_json_path

            # Print summary to stdout
            print_metrics_summary(metrics, prefix="  ")
        
        # ====================================================================
        # PHASE 2: VISUALIZATIONS
        # ====================================================================
        if create_visualizations:
            print("\n" + "="*80)
            print("PHASE 2: CREATING VISUALIZATIONS")
            print("="*80)
            
            viz_output = output_dir / "visualizations"
            viz_output.mkdir(exist_ok=True)
            self.visualizer.output_dir = viz_output
            
            # Multi-view slices
            print("\n[VIZ 1/5] Creating multi-view slices...")
            self.visualizer.create_multi_view_slices(
                recon_results['brain_volume'],
                recon_results['tumor_mask_3d'],
                output_path=viz_output / f"{image_stem}_multiview.png",
                title=f"3D Reconstruction: {image_stem}"
            )
            results['multiview_path'] = viz_output / f"{image_stem}_multiview.png"
            
            # Slice montage
            print("[VIZ 2/5] Creating slice montage...")
            self.visualizer.create_slice_montage(
                recon_results['brain_volume'],
                num_slices=16,
                output_path=viz_output / f"{image_stem}_montage.png",
                title=f"Volume Slices: {image_stem}"
            )
            results['montage_path'] = viz_output / f"{image_stem}_montage.png"
            
            # Complete pipeline visualization
            print("[VIZ 3/5] Creating pipeline overview...")
            self.visualizer.visualize_reconstruction_pipeline(
                recon_results['original_image'],
                recon_results['depth_map'],
                recon_results['tumor_mask_2d'],
                recon_results['brain_volume'],
                recon_results['tumor_mask_3d'],
                output_path=viz_output / f"{image_stem}_pipeline.png"
            )
            results['pipeline_path'] = viz_output / f"{image_stem}_pipeline.png"
            
            # 3D mesh rendering (skip for 2D inputs to avoid unreliable extruded meshes)
            if recon_results['tumor_mask_3d'].any() and not skip_tumor_mesh:
                print("[VIZ 4/5] Rendering 3D tumor mesh...")
                self.visualizer.render_3d_mesh(
                    recon_results['tumor_mask_3d'],
                    output_path=viz_output / f"{image_stem}_tumor_3d.png",
                    color='red',
                    opacity=0.8,
                    smooth=True,
                    show_interactive=interactive
                )
                results['mesh_render_path'] = viz_output / f"{image_stem}_tumor_3d.png"
            elif skip_tumor_mesh:
                print("[VIZ 4/5] Skipping tumor mesh (2D input - extrusion blocked)")

            # Brain + Tumor composite rendering (Phase 1, Commit 3)
            print("[VIZ 5/5] Rendering brain+tumor composite...")
            self.visualizer.render_brain_and_tumor(
                brain_volume=recon_results['brain_volume'],
                tumor_mask=recon_results['tumor_mask_3d'],
                output_path=viz_output / f"{image_stem}_brain_tumor_composite.png",
                brain_iso_threshold=brain_iso_threshold,
                brain_opacity=0.2,
                tumor_opacity=0.9,
                smooth=True,
                spacing=spacing,
                show_interactive=interactive
            )
            results['composite_render_path'] = viz_output / f"{image_stem}_brain_tumor_composite.png"
        
        # ====================================================================
        # PHASE 3: ANIMATIONS
        # ====================================================================
        if create_animations and recon_results['tumor_mask_3d'].any():
            print("\n" + "="*80)
            print("PHASE 3: CREATING ANIMATIONS")
            print("="*80)
            
            anim_output = output_dir / "animations"
            anim_output.mkdir(exist_ok=True)
            
            print("\n[ANIM] Creating rotating tumor GIF...")
            self.visualizer.create_rotating_gif(
                recon_results['tumor_mask_3d'],
                output_path=anim_output / f"{image_stem}_tumor_rotation.gif",
                color='red',
                opacity=0.8,
                n_frames=36,
                smooth=True
            )
            results['rotation_gif_path'] = anim_output / f"{image_stem}_tumor_rotation.gif"
        
        # ====================================================================
        # PHASE 4: MESH EXPORT
        # ====================================================================
        if export_mesh:
            print("\n" + "="*80)
            print("PHASE 4: EXPORTING 3D MESHES")
            print("="*80)
            
            mesh_output = output_dir / "meshes"
            mesh_output.mkdir(exist_ok=True)
            
            # Export both brain and tumor meshes (tumor may be skipped for 2D inputs)
            self.visualizer.export_brain_and_tumor_meshes(
                brain_volume=recon_results['brain_volume'],
                tumor_mask=recon_results['tumor_mask_3d'],
                output_dir=mesh_output,
                stem=image_stem,
                brain_iso_threshold=brain_iso_threshold,
                smooth_iters=mesh_smooth_iters,
                spacing=spacing,
                decimate_target=mesh_decimate,
                skip_tumor=skip_tumor_mesh
            )

            results['brain_mesh_path'] = mesh_output / f"{image_stem}_brain.obj"
            # Only set tumor_mesh_path if tumor mesh was actually exported
            if not skip_tumor_mesh:
                results['tumor_mesh_path'] = mesh_output / f"{image_stem}_tumor.obj"
            else:
                results['tumor_mesh_path'] = None
        
        # ====================================================================
        # SUMMARY
        # ====================================================================
        elapsed_time = time.time() - start_time
        
        print("\n" + "="*80)
        print("PIPELINE COMPLETE")
        print("="*80)
        print(f"\nTotal processing time: {elapsed_time:.2f} seconds")
        print(f"\nAll outputs saved to: {output_dir}")
        print("\nGenerated files:")
        print("-" * 80)
        
        for key, path in results.items():
            # Skip non-path entries (metadata, strings, etc.)
            if isinstance(path, (str, dict, list, int, float, bool, type(None))):
                continue
            if hasattr(path, 'exists') and path.exists():
                size_mb = path.stat().st_size / (1024 * 1024)
                print(f"  ✓ {key:25s} → {path.name:40s} ({size_mb:.2f} MB)")
            elif hasattr(path, 'name'):
                print(f"  ✗ {key:25s} → {path.name:40s} (NOT FOUND)")
        
        print("\n" + "="*80)
        print("NEXT STEPS:")
        print("="*80)
        print(f"  1. View multi-view slices: open {results.get('multiview_path', 'N/A')}")
        print(f"  2. View pipeline overview: open {results.get('pipeline_path', 'N/A')}")
        print(f"  3. View 3D mesh: open {results.get('mesh_render_path', 'N/A')}")
        if 'composite_render_path' in results:
            print(f"  4. View brain+tumor composite: open {results.get('composite_render_path')}")
        if 'rotation_gif_path' in results:
            print(f"  5. View animation: open {results.get('rotation_gif_path')}")
        if 'mesh_obj_path' in results:
            print(f"  6. Import mesh in 3D software: {results.get('mesh_obj_path')}")
        print("\n  7. View NIfTI volumes with:")
        print(f"     python src/view_3d_mri.py {results.get('brain_volume_path', 'N/A')}")
        print("="*80 + "\n")
        
        return results
    
    def run_quick_reconstruction(
        self,
        image_path: Path,
        num_slices: int = 32
    ) -> Dict[str, Any]:
        """
        Quick reconstruction without extensive visualizations.
        
        Args:
            image_path: Path to input MRI image
            num_slices: Number of slices (default: 32 for speed)
            
        Returns:
            Dictionary with reconstruction results
        """
        print("\n[QUICK MODE] Running fast reconstruction...\n")
        
        image_stem = image_path.stem
        output_dir = self.output_base_dir / image_stem / "volumes"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        results = self.reconstructor.reconstruct_from_mri(
            image_path=image_path,
            output_dir=output_dir,
            num_slices=num_slices,
            save_intermediate=True
        )
        
        print(f"\n✓ Quick reconstruction complete!")
        print(f"  Output: {output_dir}")
        
        return results


def main():
    """Command-line interface"""
    parser = argparse.ArgumentParser(
        description="Complete 3D Brain and Tumor Reconstruction Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full pipeline with all visualizations
  python reconstruct_3d_pipeline.py mri_image.jpg --full-pipeline
  
  # Quick reconstruction only
  python reconstruct_3d_pipeline.py mri_image.jpg --quick
  
  # Custom output directory
  python reconstruct_3d_pipeline.py mri_image.jpg --full-pipeline --output results/my_scan
  
  # High-resolution reconstruction
  python reconstruct_3d_pipeline.py mri_image.jpg --full-pipeline --num-slices 128
  
  # With interactive 3D viewer
  python reconstruct_3d_pipeline.py mri_image.jpg --full-pipeline --interactive
        """
    )
    
    parser.add_argument(
        "image_path",
        type=str,
        help="Path to input MRI image (JPG/PNG)"
    )
    
    # Pipeline modes
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--full-pipeline",
        action="store_true",
        help="Run complete pipeline with all visualizations"
    )
    mode_group.add_argument(
        "--quick",
        action="store_true",
        help="Quick reconstruction without visualizations"
    )
    
    # Reconstruction parameters
    parser.add_argument(
        "--num-slices",
        type=int,
        default=64,
        help="Number of slices in 3D reconstruction (default: 64)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device for neural networks (default: cpu)"
    )
    parser.add_argument(
        "--use-pretrained",
        action="store_true",
        help="Use pretrained model weights if available"
    )
    
    # Volume generation backend options
    parser.add_argument(
        "--volume-backend",
        type=str,
        default="heuristic",
        choices=["heuristic", "diffusion"],
        help="Volume generation backend (default: heuristic)"
    )
    parser.add_argument(
        "--diffusion-model-id",
        type=str,
        default=None,
        help="Diffusion model ID (required if --volume-backend diffusion)"
    )
    parser.add_argument(
        "--diffusion-strength-min",
        type=float,
        default=0.15,
        help="Minimum diffusion strength for center slices (default: 0.15)"
    )
    parser.add_argument(
        "--diffusion-strength-max",
        type=float,
        default=0.65,
        help="Maximum diffusion strength for edge slices (default: 0.65)"
    )
    parser.add_argument(
        "--diffusion-guidance",
        type=float,
        default=4.0,
        help="Classifier-free guidance scale (default: 4.0)"
    )
    parser.add_argument(
        "--diffusion-steps",
        type=int,
        default=20,
        help="Number of diffusion denoising steps (default: 20)"
    )
    parser.add_argument(
        "--diffusion-seed",
        type=int,
        default=0,
        help="Random seed for diffusion generation (default: 0)"
    )
    
    # nnU-Net segmentation options (SOTA - requires 3D volume input)
    parser.add_argument(
        "--use-nnunet",
        action="store_true",
        help="Use nnU-Net for SOTA 3D tumor segmentation (requires NIfTI input)"
    )
    parser.add_argument(
        "--nnunet-model",
        type=str,
        default="models/nnunet_brats",
        help="Path to nnU-Net model folder (default: models/nnunet_brats)"
    )
    parser.add_argument(
        "--use-nnunet-lite",
        action="store_true",
        help="Use lightweight 3D U-Net fallback (no nnunetv2 dependency)"
    )
    parser.add_argument(
        "--nifti-input",
        type=str,
        nargs='+',
        default=None,
        help="NIfTI input file(s) for nnU-Net (T1, T1ce, T2, FLAIR order)"
    )

    # Multi-slice input options
    parser.add_argument(
        "--multi-slice",
        action="store_true",
        help="Enable multi-slice input mode for better reconstruction"
    )
    parser.add_argument(
        "--slice-folder",
        type=str,
        default=None,
        help="Folder containing ordered 2D slice images"
    )
    parser.add_argument(
        "--key-slices",
        type=int,
        default=5,
        help="Number of key slices to extract from volume (default: 5)"
    )
    parser.add_argument(
        "--slice-selection",
        type=str,
        default="variance",
        choices=["variance", "entropy", "uniform", "center_weighted"],
        help="Method for selecting key slices (default: variance)"
    )
    parser.add_argument(
        "--fusion-method",
        type=str,
        default="weighted_average",
        choices=["weighted_average", "max", "median"],
        help="Method for fusing multi-slice predictions (default: weighted_average)"
    )

    # MedSAM segmentation options
    parser.add_argument(
        "--use-medsam",
        action="store_true",
        help="Use MedSAM for improved tumor segmentation"
    )
    parser.add_argument(
        "--medsam-ckpt",
        type=str,
        default=None,
        help="Path to local MedSAM checkpoint (medsam_vit_b.pth)"
    )
    parser.add_argument(
        "--medsam-model-id",
        type=str,
        default=None,
        help="Hugging Face model ID (e.g., wanglab/medsam-vit-base)"
    )
    parser.add_argument(
        "--bbox-thresh",
        type=float,
        default=0.5,
        help="Threshold for bbox extraction from initial mask (default: 0.5)"
    )
    parser.add_argument(
        "--bbox-padding",
        type=int,
        default=10,
        help="Padding around bbox in pixels (default: 10)"
    )
    
    # Output options
    parser.add_argument(
        "--output",
        type=str,
        default="/data/users/zaineb/projects/AutoScanAI2/AutoScanAI/results/3d_reconstruction",
        help="Base output directory"
    )
    
    # Visualization options (for full pipeline)
    parser.add_argument(
        "--no-visualizations",
        action="store_true",
        help="Skip visualization generation"
    )
    parser.add_argument(
        "--no-animations",
        action="store_true",
        help="Skip animation generation"
    )
    parser.add_argument(
        "--no-mesh-export",
        action="store_true",
        help="Skip mesh file export"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Show interactive 3D viewer"
    )
    
    # Mesh export options
    parser.add_argument(
        "--spacing",
        type=float,
        nargs=3,
        default=[1.0, 1.0, 1.0],
        metavar=("SX", "SY", "SZ"),
        help="Voxel spacing in mm (default: 1.0 1.0 1.0)"
    )
    parser.add_argument(
        "--brain-iso-threshold",
        type=float,
        default=0.3,
        help="Iso-surface threshold for brain mesh (default: 0.3)"
    )
    parser.add_argument(
        "--mesh-smooth-iters",
        type=int,
        default=100,
        help="Number of mesh smoothing iterations (default: 100)"
    )
    parser.add_argument(
        "--mesh-decimate",
        type=float,
        default=None,
        help="Mesh decimation target 0.0-1.0 (e.g., 0.5 for 50%% reduction)"
    )

    # Phase 2 tumor processing options
    parser.add_argument(
        "--perpixel-depth",
        action="store_true",
        help="Use per-pixel depth anchoring for tumor extrusion (Phase 2)"
    )
    parser.add_argument(
        "--regularize-tumor",
        action="store_true",
        help="Apply cross-slice regularization to smooth tumor mask (Phase 2)"
    )
    parser.add_argument(
        "--regularization-strength",
        type=str,
        default="medium",
        choices=["light", "medium", "strong"],
        help="Regularization strength (default: medium)"
    )
    parser.add_argument(
        "--enforce-containment",
        action="store_true",
        help="Enforce tumor containment within brain mask (Phase 2)"
    )
    parser.add_argument(
        "--no-metrics",
        action="store_true",
        help="Skip geometry metrics computation"
    )

    args = parser.parse_args()
    
    # Validate input
    image_path = Path(args.image_path)
    if not image_path.exists():
        print(f"[ERROR] Input image not found: {image_path}")
        sys.exit(1)
    
    # Initialize pipeline
    pipeline = ReconstructionPipeline(
        device=args.device,
        use_pretrained=args.use_pretrained,
        output_base_dir=Path(args.output)
    )
    
    # Prepare volume backend kwargs
    volume_backend_kwargs = {}
    if args.volume_backend == "diffusion":
        if args.diffusion_model_id:
            volume_backend_kwargs['model_id'] = args.diffusion_model_id
        volume_backend_kwargs['strength_min'] = args.diffusion_strength_min
        volume_backend_kwargs['strength_max'] = args.diffusion_strength_max
        volume_backend_kwargs['guidance'] = args.diffusion_guidance
        volume_backend_kwargs['steps'] = args.diffusion_steps
        volume_backend_kwargs['seed'] = args.diffusion_seed
    
    # Prepare MedSAM checkpoint path
    medsam_ckpt = Path(args.medsam_ckpt) if args.medsam_ckpt else None
    
    # Run pipeline
    try:
        if args.full_pipeline:
            results = pipeline.run_full_pipeline(
                image_path=image_path,
                num_slices=args.num_slices,
                create_visualizations=not args.no_visualizations,
                create_animations=not args.no_animations,
                export_mesh=not args.no_mesh_export,
                interactive=args.interactive,
                volume_backend=args.volume_backend,
                volume_backend_kwargs=volume_backend_kwargs,
                use_medsam=args.use_medsam,
                medsam_ckpt=medsam_ckpt,
                medsam_model_id=args.medsam_model_id,
                bbox_thresh=args.bbox_thresh,
                bbox_padding=args.bbox_padding,
                spacing=tuple(args.spacing),
                brain_iso_threshold=args.brain_iso_threshold,
                mesh_smooth_iters=args.mesh_smooth_iters,
                mesh_decimate=args.mesh_decimate,
                perpixel_depth=args.perpixel_depth,
                regularize_tumor=args.regularize_tumor,
                regularization_strength=args.regularization_strength,
                enforce_containment=args.enforce_containment,
                compute_metrics=not args.no_metrics,
                use_nnunet=args.use_nnunet,
                nnunet_model=args.nnunet_model,
                use_nnunet_lite=args.use_nnunet_lite,
                nifti_input=args.nifti_input,
                multi_slice=args.multi_slice,
                slice_folder=args.slice_folder,
                key_slices=args.key_slices,
                slice_selection=args.slice_selection,
                fusion_method=args.fusion_method
            )
        else:  # quick mode
            results = pipeline.run_quick_reconstruction(
                image_path=image_path,
                num_slices=args.num_slices
            )
        
        print("\n✓ Pipeline execution successful!")
        
    except Exception as e:
        print(f"\n[ERROR] Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

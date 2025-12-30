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
from typing import Dict, Any, Optional, Tuple

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

try:
    from brain_3d_reconstructor import Brain3DReconstructor
    from advanced_3d_visualizer import Advanced3DVisualizer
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
            output_base_dir = Path("/Users/zeinebturki/AutoScanAI/results/3d_reconstruction")
        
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
        volume_backend: str = "heuristic",
        volume_backend_kwargs: Dict[str, Any] = None,
        use_medsam: bool = False,
        medsam_ckpt: Optional[Path] = None,
        medsam_model_id: Optional[str] = None,
        bbox_thresh: float = 0.5,
        bbox_padding: int = 10,
        spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        brain_iso_threshold: float = 0.3,
        mesh_smooth_iters: int = 100,
        mesh_decimate: Optional[float] = None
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
            
        Returns:
            Dictionary with paths to all generated files
        """
        start_time = time.time()
        
        # Create output directory for this image
        image_stem = image_path.stem
        output_dir = self.output_base_dir / image_stem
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
            bbox_padding=bbox_padding
        )
        
        results['brain_volume_path'] = reconstruction_output / f"{image_stem}_brain_3d.nii.gz"
        results['tumor_mask_path'] = reconstruction_output / f"{image_stem}_tumor_mask_3d.nii.gz"
        results['depth_map_path'] = reconstruction_output / f"{image_stem}_depth_map.png"
        results['tumor_2d_path'] = reconstruction_output / f"{image_stem}_tumor_mask_2d.png"
        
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
            print("\n[VIZ 1/4] Creating multi-view slices...")
            self.visualizer.create_multi_view_slices(
                recon_results['brain_volume'],
                recon_results['tumor_mask_3d'],
                output_path=viz_output / f"{image_stem}_multiview.png",
                title=f"3D Reconstruction: {image_stem}"
            )
            results['multiview_path'] = viz_output / f"{image_stem}_multiview.png"
            
            # Slice montage
            print("[VIZ 2/4] Creating slice montage...")
            self.visualizer.create_slice_montage(
                recon_results['brain_volume'],
                num_slices=16,
                output_path=viz_output / f"{image_stem}_montage.png",
                title=f"Volume Slices: {image_stem}"
            )
            results['montage_path'] = viz_output / f"{image_stem}_montage.png"
            
            # Complete pipeline visualization
            print("[VIZ 3/4] Creating pipeline overview...")
            self.visualizer.visualize_reconstruction_pipeline(
                recon_results['original_image'],
                recon_results['depth_map'],
                recon_results['tumor_mask_2d'],
                recon_results['brain_volume'],
                recon_results['tumor_mask_3d'],
                output_path=viz_output / f"{image_stem}_pipeline.png"
            )
            results['pipeline_path'] = viz_output / f"{image_stem}_pipeline.png"
            
            # 3D mesh rendering
            if recon_results['tumor_mask_3d'].any():
                print("[VIZ 4/4] Rendering 3D tumor mesh...")
                self.visualizer.render_3d_mesh(
                    recon_results['tumor_mask_3d'],
                    output_path=viz_output / f"{image_stem}_tumor_3d.png",
                    color='red',
                    opacity=0.8,
                    smooth=True,
                    show_interactive=interactive
                )
                results['mesh_render_path'] = viz_output / f"{image_stem}_tumor_3d.png"
        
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
            
            # Export both brain and tumor meshes
            self.visualizer.export_brain_and_tumor_meshes(
                brain_volume=recon_results['brain_volume'],
                tumor_mask=recon_results['tumor_mask_3d'],
                output_dir=mesh_output,
                stem=image_stem,
                brain_iso_threshold=brain_iso_threshold,
                smooth_iters=mesh_smooth_iters,
                spacing=spacing,
                decimate_target=mesh_decimate
            )
            
            results['brain_mesh_path'] = mesh_output / f"{image_stem}_brain.obj"
            results['tumor_mesh_path'] = mesh_output / f"{image_stem}_tumor.obj"
        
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
            if path.exists():
                size_mb = path.stat().st_size / (1024 * 1024)
                print(f"  ✓ {key:25s} → {path.name:40s} ({size_mb:.2f} MB)")
            else:
                print(f"  ✗ {key:25s} → {path.name:40s} (NOT FOUND)")
        
        print("\n" + "="*80)
        print("NEXT STEPS:")
        print("="*80)
        print(f"  1. View multi-view slices: open {results.get('multiview_path', 'N/A')}")
        print(f"  2. View pipeline overview: open {results.get('pipeline_path', 'N/A')}")
        print(f"  3. View 3D mesh: open {results.get('mesh_render_path', 'N/A')}")
        if 'rotation_gif_path' in results:
            print(f"  4. View animation: open {results.get('rotation_gif_path')}")
        if 'mesh_obj_path' in results:
            print(f"  5. Import mesh in 3D software: {results.get('mesh_obj_path')}")
        print("\n  6. View NIfTI volumes with:")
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
        default="/Users/zeinebturki/AutoScanAI/results/3d_reconstruction",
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
                mesh_decimate=args.mesh_decimate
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

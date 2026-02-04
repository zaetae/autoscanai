#!/usr/bin/env python3
"""
Complete Pipeline: 2D MRI Slice → Reference 3D Brain + Tumor

Usage:
    python run_reference_3d_from_2d.py input.jpg --model path/to/model.pth
"""

import sys
import argparse
from pathlib import Path
import numpy as np
import glob
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from tumor_mask_from_gradcam import GradCAMTumorMask
from reference_3d_brain_tumor import Reference3DBrainTumor, derive_brain_mask_from_atlas
from render_brain_and_tumor_3d import BrainTumorRenderer


def run_complete_pipeline(image_path, model_path, output_dir,
                         atlas_path=None,
                         atlas_mask_path=None,
                         atlas_size=(256, 256, 256),
                         tumor_sigma=(8, 4, 4),
                         tumor_iso=0.45,
                         max_tumor_ratio=0.05,
                         generate_scenarios=True,
                         create_renders=True,
                         create_gif=True,
                         show_interactive=False):
    """
    Run complete 2D → 3D pipeline.
    
    Args:
        image_path: Path to input 2D MRI slice
        model_path: Path to trained classifier model
        output_dir: Base output directory
        atlas_size: (D, H, W) for 3D volumes
        generate_scenarios: Create growth/shrink scenarios
        create_renders: Generate 3D visualizations
        create_gif: Create rotating GIF
        show_interactive: Show interactive PyVista window
        
    Returns:
        dict with all generated file paths
    """
    image_path = Path(image_path)
    model_path = Path(model_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*70)
    print(" "*15 + "REFERENCE 3D BRAIN + TUMOR PIPELINE")
    print("="*70)
    print(f"\nInput: {image_path.name}")
    print(f"Model: {model_path.name}")
    print(f"Output: {output_dir}/")
    print(f"Atlas size: {atlas_size}")
    print("\n" + "="*70 + "\n")
    
    all_paths = {}
    
    # Step 1: Generate tumor mask from GradCAM
    print("STEP 1: TUMOR LOCALIZATION (GradCAM)")
    print("-" * 70)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    masker = GradCAMTumorMask(model_path, device=device)
    mask_result = masker.generate_tumor_mask(
        image_path,
        output_dir=output_dir / "tumor_mask",
        threshold_method='percentile',
        percentile=85,
        save_debug=True
    )
    
    all_paths['tumor_mask'] = mask_result['paths']
    all_paths['prediction'] = {
        'class': mask_result['class_name'],
        'confidence': mask_result['confidence']
    }
    
    # Step 2: Generate 3D volumes
    print("\nSTEP 2: 3D VOLUME GENERATION (Atlas + Tumor Projection)")
    print("-" * 70)
    
    generator = Reference3DBrainTumor(atlas_path=atlas_path, atlas_mask_path=atlas_mask_path)
    
    # Use predicted tumor type for realistic constraints
    tumor_type = mask_result['class_name'].lower() if mask_result['class_name'] else 'glioma'
    print(f"  Using tumor type: {tumor_type}")
    
    volume_paths = generator.generate_reference_3d(
        mask_result['mask_2d'],
        output_dir=output_dir / "volumes_3d",
        atlas_size=atlas_size,
        tumor_sigma=tumor_sigma,
        tumor_iso=tumor_iso,
        max_tumor_ratio=max_tumor_ratio,
        generate_scenarios=generate_scenarios,
        tumor_type=tumor_type
    )
    
    all_paths['volumes'] = volume_paths
    
    # Step 3: Render 3D visualizations
    if create_renders:
        print("\nSTEP 3: 3D RENDERING (Brain + Tumor Meshes)")
        print("-" * 70)
        
        renderer = BrainTumorRenderer(use_pyvista=True)
        
        # Get iso threshold from volume generation
        tumor_iso_threshold = volume_paths.get('tumor_iso_threshold', 0.5)
        
        # Render baseline - use brain_mask for mesh extraction
        render_paths_baseline = renderer.render_brain_tumor(
            volume_paths['brain_mask'],  # Use clean brain mask
            volume_paths['tumor_baseline'],
            output_dir=output_dir / "renders" / "baseline",
            brain_threshold=0.5,  # Binary mask threshold
            tumor_threshold=tumor_iso_threshold,
            brain_opacity=0.2,
            tumor_opacity=1.0,
            create_gif=create_gif,
            show_interactive=show_interactive
        )
        all_paths['renders_baseline'] = render_paths_baseline
        
        # Render scenarios if generated
        if generate_scenarios:
            # Growth scenario
            print("\nRendering growth scenario...")
            render_paths_growth = renderer.render_brain_tumor(
                volume_paths['brain_mask'],
                volume_paths['tumor_growth'],
                output_dir=output_dir / "renders" / "no_treatment",
                brain_threshold=0.5,
                tumor_threshold=tumor_iso_threshold,
                brain_opacity=0.2,
                tumor_opacity=1.0,
                create_gif=False,
                show_interactive=False
            )
            all_paths['renders_growth'] = render_paths_growth
            
            # Shrink scenario
            print("\nRendering treatment scenario...")
            render_paths_shrink = renderer.render_brain_tumor(
                volume_paths['brain_mask'],
                volume_paths['tumor_shrink'],
                output_dir=output_dir / "renders" / "treatment",
                brain_threshold=0.5,
                tumor_threshold=tumor_iso_threshold,
                brain_opacity=0.2,
                tumor_opacity=1.0,
                create_gif=False,
                show_interactive=False
            )
            all_paths['renders_shrink'] = render_paths_shrink
    
    # Summary
    print("\n" + "="*70)
    print(" "*25 + "PIPELINE COMPLETE!")
    print("="*70)
    print(f"\n✓ Prediction: {all_paths['prediction']['class']} "
          f"({all_paths['prediction']['confidence']*100:.1f}%)")
    print(f"✓ Output directory: {output_dir}/")
    print("\nGenerated files:")
    print(f"  Tumor mask: {output_dir / 'tumor_mask'}/")
    print(f"  3D volumes: {output_dir / 'volumes_3d'}/")
    if create_renders:
        print(f"  Renders: {output_dir / 'renders'}/")
    print("\n" + "="*70 + "\n")
    
    return all_paths


def main():
    parser = argparse.ArgumentParser(
        description="Generate reference 3D brain + tumor from 2D MRI slice",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python src/run_reference_3d_from_2d.py data/Testing/meningioma/Te-me_0304.jpg
  
  # Specify model and output
  python src/run_reference_3d_from_2d.py input.jpg --model models/best_model.pth --output results/case_001
  
  # Skip rendering (just generate volumes)
  python src/run_reference_3d_from_2d.py input.jpg --no-render
  
  # Show interactive 3D viewer
  python src/run_reference_3d_from_2d.py input.jpg --show
        """
    )
    
    parser.add_argument('image', type=str,
                       help='Path to input 2D MRI slice')
    parser.add_argument('--model', type=str,
                       default='models/resnet18_fold1_best.pth',
                       help='Path to trained model checkpoint')
    parser.add_argument('--output', type=str,
                       default=None,
                       help='Output directory (default: results/reference_3d/<image_name>)')
    parser.add_argument('--atlas', type=str,
                       default=None,
                       help='Path to real brain atlas NIfTI (e.g., MNI152)')
    parser.add_argument('--atlas-mask', type=str,
                       default=None,
                       help='Path to binary brain mask NIfTI (optional, auto-derived if missing)')
    parser.add_argument('--auto-atlas-mask', action='store_true',
                       default=True,
                       help='Automatically derive atlas mask if not provided (default: True)')
    parser.add_argument('--mask-method', type=str,
                       default='otsu',
                       choices=['otsu', 'percentile'],
                       help='Method for deriving brain mask (default: otsu)')
    parser.add_argument('--atlas-size', type=int, nargs=3,
                       default=[256, 256, 256],
                       metavar=('D', 'H', 'W'),
                       help='Atlas volume size (default: 256 256 256)')
    parser.add_argument('--tumor-sigma', type=float, nargs=3,
                       default=[8, 4, 4],
                       metavar=('SZ', 'SY', 'SX'),
                       help='Tumor Gaussian sigma (default: 8 4 4)')
    parser.add_argument('--tumor-iso', type=float,
                       default=0.45,
                       help='Tumor iso-surface threshold (default: 0.45)')
    parser.add_argument('--max-tumor-ratio', type=float,
                       default=0.05,
                       help='Max tumor/brain ratio (default: 0.05 = 5%%)')
    parser.add_argument('--no-scenarios', action='store_true',
                       help='Skip growth/shrink scenarios')
    parser.add_argument('--no-render', action='store_true',
                       help='Skip 3D rendering')
    parser.add_argument('--no-gif', action='store_true',
                       help='Skip GIF creation')
    parser.add_argument('--show', action='store_true',
                       help='Show interactive 3D viewer (PyVista)')
    
    args = parser.parse_args()
    
    # Validate inputs - handle glob patterns
    image_arg = args.image
    
    # Check if it's a glob pattern
    if '*' in image_arg or '?' in image_arg:
        matches = glob.glob(image_arg)
        if not matches:
            print(f"\n❌ Error: No files match pattern: {image_arg}")
            print("\nPlease check your path and try again.")
            sys.exit(1)
        image_path = Path(matches[0])
        if len(matches) > 1:
            print(f"\n[INFO] Found {len(matches)} matching files, using first: {image_path.name}")
    else:
        image_path = Path(image_arg)
    
    if not image_path.exists():
        print(f"\n❌ Error: Image not found: {image_path}")
        print("\nPlease check the path. Here are example commands with your dataset:\n")
        print('Example 1 (with quotes for paths with spaces):')
        print('  python src/run_reference_3d_from_2d.py \\')
        print('    "data/abouali_brain_tumor/BT-MRI Dataset/BT-MRI Dataset/Testing/Glioma/BT-MRI Test GL (1).jpg" \\')
        print('    --model models/autoscanai_resnet18_best.pth \\')
        print('    --atlas assets/atlases/MNI152_T1_1mm_brain.nii.gz\n')
        print('Example 2 (using glob pattern):')
        print('  python src/run_reference_3d_from_2d.py \\')
        print('    "data/Testing/glioma/*.jpg" \\')
        print('    --model models/autoscanai_resnet18_best.pth \\')
        print('    --atlas assets/atlases/MNI152_T1_1mm_brain.nii.gz\n')
        sys.exit(1)
    
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Error: Model not found: {model_path}")
        print("Please specify correct model path with --model")
        sys.exit(1)
    
    # Set output directory
    if args.output:
        output_dir = Path(args.output)
    else:
        output_dir = Path("results") / "reference_3d" / image_path.stem
    
    # Check atlas if provided
    atlas_path = None
    if args.atlas:
        atlas_path = Path(args.atlas)
        if not atlas_path.exists():
            print(f"Warning: Atlas not found: {atlas_path}")
            print("Will use synthetic atlas instead")
            atlas_path = None
        else:
            print(f"Using real atlas: {atlas_path.name}")
    
    # Check atlas mask - auto-derive if needed
    atlas_mask_path = None
    if args.atlas_mask:
        atlas_mask_path = Path(args.atlas_mask)
        if not atlas_mask_path.exists():
            if args.auto_atlas_mask and atlas_path:
                print(f"\n[INFO] Atlas mask not found: {atlas_mask_path.name}")
                print(f"[INFO] Auto-deriving mask from atlas...")
                # Derive and save mask next to atlas
                default_mask_path = atlas_path.parent / f"{atlas_path.stem}_mask.nii.gz"
                atlas_mask_path = derive_brain_mask_from_atlas(
                    atlas_path, 
                    default_mask_path,
                    method=args.mask_method
                )
                print(f"[INFO] ✓ Created atlas mask at: {atlas_mask_path}")
            else:
                print(f"Warning: Atlas mask not found: {atlas_mask_path}")
                print("Will derive mask from atlas during pipeline")
                atlas_mask_path = None
        else:
            print(f"Using brain mask: {atlas_mask_path.name}")
    elif args.auto_atlas_mask and atlas_path:
        # No mask specified, auto-derive
        print(f"\n[INFO] No atlas mask specified, auto-deriving from atlas...")
        default_mask_path = atlas_path.parent / f"{atlas_path.stem}_mask.nii.gz"
        
        # Check if mask already exists
        if default_mask_path.exists():
            print(f"[INFO] ✓ Using existing mask: {default_mask_path.name}")
            atlas_mask_path = default_mask_path
        else:
            atlas_mask_path = derive_brain_mask_from_atlas(
                atlas_path,
                default_mask_path,
                method=args.mask_method
            )
            print(f"[INFO] ✓ Created atlas mask at: {atlas_mask_path}")
    
    # Run pipeline
    try:
        results = run_complete_pipeline(
            image_path=image_path,
            model_path=model_path,
            output_dir=output_dir,
            atlas_path=atlas_path,
            atlas_mask_path=atlas_mask_path,
            atlas_size=tuple(args.atlas_size),
            tumor_sigma=tuple(args.tumor_sigma),
            tumor_iso=args.tumor_iso,
            max_tumor_ratio=args.max_tumor_ratio,
            generate_scenarios=not args.no_scenarios,
            create_renders=not args.no_render,
            create_gif=not args.no_gif,
            show_interactive=args.show
        )
        
        print("✓ Success!")
        return 0
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

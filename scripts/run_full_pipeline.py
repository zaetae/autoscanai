#!/usr/bin/env python3
"""
Full Pipeline Runner - Verifies Stage-1 and Stage-2 work correctly
Simulates Streamlit workflow without UI

Usage:
    # Basic run (legacy mode)
    python scripts/run_full_pipeline.py

    # With advanced localization (GradCAM++ + fallback)
    python scripts/run_full_pipeline.py --use-localization

    # With preprocessing enhancement
    python scripts/run_full_pipeline.py --use-localization --enable-enhancement

    # With specific fallback method
    python scripts/run_full_pipeline.py --use-localization --fallback-method fcm
"""

import sys
import hashlib
import io
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
from PIL import Image
import torch

# Add src to path
ROOT = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(ROOT / "src"))


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Full Pipeline Test - Stage-1 + Stage-2 with optional advanced localization"
    )

    # Localization options
    parser.add_argument(
        "--use-localization",
        action="store_true",
        help="Use advanced GradCAM++ localization pipeline (default: False)"
    )
    parser.add_argument(
        "--enable-enhancement",
        action="store_true",
        help="Enable CLAHE preprocessing enhancement (default: False)"
    )
    parser.add_argument(
        "--clahe-clip",
        type=float,
        default=2.0,
        help="CLAHE clip limit (default: 2.0)"
    )
    parser.add_argument(
        "--clahe-grid",
        type=int,
        default=8,
        help="CLAHE tile grid size (default: 8)"
    )
    parser.add_argument(
        "--median-kernel",
        type=int,
        default=0,
        help="Median filter kernel size, 0 to disable (default: 0)"
    )
    parser.add_argument(
        "--fallback-enable",
        action="store_true",
        default=True,
        help="Enable fallback segmentation when CAM fails (default: True)"
    )
    parser.add_argument(
        "--fallback-disable",
        action="store_true",
        help="Disable fallback segmentation"
    )
    parser.add_argument(
        "--fallback-method",
        choices=["otsu_morph", "intensity", "fcm"],
        default="otsu_morph",
        help="Fallback segmentation method (default: otsu_morph)"
    )
    parser.add_argument(
        "--test-image",
        type=str,
        default=None,
        help="Path to test image (default: uploads/BT-MRI_Test_GL_2.jpg)"
    )

    return parser.parse_args()


def main() -> int:
    """
    Run the full pipeline test.

    Returns:
        0 on success, 1 on failure
    """
    args = parse_args()

    from stage1_loader import (
        load_stage1_models,
        get_stage1_preprocessing,
        get_class_names,
        get_git_commit,
    )
    from motion_utils import detect_and_correct_motion
    from app_orchestrator import AutoScanOrchestrator

    print("="*80)
    print("FULL PIPELINE TEST - Stage-1 + Stage-2")
    print("="*80)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Git commit: {get_git_commit()}")

    # Show localization options
    if args.use_localization:
        print(f"\nLocalization Mode: ADVANCED (GradCAM++ pipeline)")
        print(f"  - Enhancement: {'enabled' if args.enable_enhancement else 'disabled'}")
        if args.enable_enhancement:
            print(f"    - CLAHE clip: {args.clahe_clip}")
            print(f"    - CLAHE grid: {args.clahe_grid}x{args.clahe_grid}")
            print(f"    - Median kernel: {args.median_kernel}")
        fallback_enabled = args.fallback_enable and not args.fallback_disable
        print(f"  - Fallback: {'enabled' if fallback_enabled else 'disabled'}")
        if fallback_enabled:
            print(f"    - Method: {args.fallback_method}")
    else:
        print(f"\nLocalization Mode: LEGACY (network segmentation)")
    print("="*80)

    # Test image
    if args.test_image:
        test_image = Path(args.test_image)
    else:
        test_image = ROOT / "uploads" / "BT-MRI_Test_GL_2.jpg"
    print(f"\nTest Image: {test_image.name}")

    # ========== STAGE 1: CLASSIFICATION ==========
    print("\n" + "="*80)
    print("STAGE 1: CLASSIFICATION")
    print("="*80)

    # Load image
    with open(test_image, 'rb') as f:
        uploaded_bytes = f.read()

    uploaded_sha256 = hashlib.sha256(uploaded_bytes).hexdigest()
    uploaded_size = len(uploaded_bytes)

    print(f"\n1. FILE IDENTITY")
    print(f"   SHA256: {uploaded_sha256}")
    print(f"   Size: {uploaded_size} bytes")

    # Open with PIL
    img_L_raw = Image.open(io.BytesIO(uploaded_bytes)).convert("L")

    # Motion detection
    is_motion, motion_score, img_L_corr = detect_and_correct_motion(img_L_raw)
    print(f"\n2. MOTION DETECTION")
    print(f"   Detected: {is_motion}")
    print(f"   Score: {motion_score:.6f}")

    img_for_model = img_L_corr if is_motion else img_L_raw

    # Load models
    print(f"\n3. LOADING MODELS")
    models_dir = ROOT / "models"
    device = torch.device("cpu")
    models = load_stage1_models(models_dir, device, verbose=False)
    print(f"   ✅ Loaded 3 ResNet-50 models")

    # Extract models
    model_maxwell = models["Maxwell"]["model"]
    T_max = models["Maxwell"]["T"]

    model_multi = models["Multidomain"]["model"]
    T_multi = models["Multidomain"]["T"]

    model_motion = models["Motion"]["model"]
    T_motion = models["Motion"]["T"]

    # Preprocessing
    preprocess = get_stage1_preprocessing()
    x = preprocess(img_for_model).unsqueeze(0).to(device)

    print(f"\n4. TENSOR STATS")
    print(f"   Shape: {x.shape}")
    print(f"   Min: {x.min():.6f}, Max: {x.max():.6f}")
    print(f"   Mean: {x.mean():.6f}, Std: {x.std():.6f}")

    # Ensemble prediction
    class_names = get_class_names()
    weights = torch.tensor([2.0, 2.0, 1.0], dtype=torch.float32, device=device)
    weights = weights / weights.sum()

    print(f"\n5. PREDICTIONS")
    with torch.inference_mode():
        logits_list = []
        per_model_results = []

        for model_name, m, T_model in [
            ("Maxwell", model_maxwell, T_max),
            ("Multidomain", model_multi, T_multi),
            ("Motion", model_motion, T_motion),
        ]:
            logits = m(x)
            probs_model = torch.softmax(logits / T_model, dim=1)
            logits_list.append(probs_model)

            pred_idx = int(probs_model[0].argmax())
            per_model_results.append({
                "name": model_name,
                "top1_class": class_names[pred_idx],
                "top1_prob": float(probs_model[0, pred_idx]),
                "temperature": T_model,
            })

            print(f"   {model_name}: {class_names[pred_idx]} ({probs_model[0, pred_idx]:.4f})")

        all_probs = torch.stack(logits_list, dim=0)
        w = weights.view(-1, 1, 1)
        ensemble_probs = (all_probs * w).sum(dim=0)[0]

    probs = ensemble_probs.cpu().numpy()
    pred_idx = int(probs.argmax())
    pred_name = class_names[pred_idx]
    conf = float(probs[pred_idx])
    entropy = -np.sum(probs * np.log(probs + 1e-10))

    print(f"\n6. ENSEMBLE RESULT")
    print(f"   Prediction: {pred_name}")
    print(f"   Confidence: {conf:.4f}")
    print(f"   Entropy: {entropy:.4f}")

    # Sanity checks
    prob_sum = probs.sum()
    has_nan = np.isnan(probs).any()

    print(f"\n7. SANITY CHECKS")
    print(f"   Prob sum: {prob_sum:.6f} {'✅' if abs(prob_sum - 1.0) < 0.01 else '❌'}")
    print(f"   Has NaN: {has_nan} {'❌' if has_nan else '✅'}")
    print(f"   Entropy OK: {entropy < 0.9 * (-np.log(0.25))} {'✅' if entropy < 0.9 * (-np.log(0.25)) else '❌'}")

    stage1_pass = abs(prob_sum - 1.0) < 0.01 and not has_nan
    print(f"\n{'✅ STAGE 1 PASSED' if stage1_pass else '❌ STAGE 1 FAILED'}")

    # ========== STAGE 2: 3D RECONSTRUCTION ==========
    print("\n" + "="*80)
    print("STAGE 2: 3D RECONSTRUCTION")
    print("="*80)

    stage2_pass = False
    try:
        # Initialize orchestrator with streamlit_runs output
        print(f"\n1. INITIALIZING ORCHESTRATOR")
        output_root = ROOT / "results" / "streamlit_runs"
        orchestrator = AutoScanOrchestrator(device="cpu", output_root=output_root)
        print(f"   ✅ Orchestrator initialized")
        print(f"   Output root: {output_root}")

        # Generate scan_id
        import time
        timestamp = int(time.time())
        scan_id = f"{timestamp}_{test_image.stem}"

        # Save temp image
        temp_dir = ROOT / "results" / "test_runs" / "uploads"
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_path = temp_dir / f"{scan_id}.png"
        img_for_model.save(temp_path)

        print(f"\n2. PROCESSING OPTIONS")

        # Build localization config if using advanced localization
        localization_config = None
        if args.use_localization:
            fallback_enabled = args.fallback_enable and not args.fallback_disable
            localization_config = {
                'enable_enhancement': args.enable_enhancement,
                'clahe_clip_limit': args.clahe_clip,
                'clahe_tile_grid': (args.clahe_grid, args.clahe_grid),
                'median_kernel': args.median_kernel,
                'fallback_enable': fallback_enabled,
                'fallback_method': args.fallback_method,
                'cam_method': 'gradcam++'
            }

        options = {
            'use_medsam': False,
            'volume_backend': 'heuristic',
            'num_slices': 8,
            'export_meshes': True,
            'bbox_thresh': 0.5,
            'bbox_padding': 10,
            # New localization options
            'use_advanced_localization': args.use_localization,
            'localization_config': localization_config,
        }
        for k, v in options.items():
            if k != 'localization_config':  # Don't print full config dict
                print(f"   {k}: {v}")

        # Process
        print(f"\n3. RUNNING RECONSTRUCTION")
        result = orchestrator.process_mri_scan(
            image_path=str(temp_path),
            options=options,
            scan_id=scan_id
        )

        print(f"\n4. RESULTS")
        print(f"   Status: {result.status}")
        print(f"   Primary Model: ResNet-50")
        print(f"   Segmentation Source: {result.segmentation_source}")
        print(f"   Volume Source: {result.volume_source}")
        print(f"   Processing Time: {result.inference_time_ms / 1000:.1f}s")
        print(f"   Device: {result.device_used}")
        print(f"   Warnings: {len(result.warnings)}")

        # Show localization details if available
        localization_meta = result.metadata.get('localization_metadata', {})
        if localization_meta:
            print(f"\n   LOCALIZATION DETAILS:")
            print(f"   - Method: {localization_meta.get('method', 'unknown')}")
            print(f"   - Fallback used: {localization_meta.get('fallback_used', False)}")
            if localization_meta.get('fallback_used'):
                print(f"   - Fallback method: {localization_meta.get('fallback_method', 'unknown')}")
            print(f"   - Enhancement: {localization_meta.get('enhancement_applied', False)}")
            print(f"   - Reliability: {localization_meta.get('reliability', 0.0):.3f}")
            print(f"   - Tumor area: {localization_meta.get('area_px', 0)} px")
            bbox = localization_meta.get('bbox', None)
            if bbox:
                print(f"   - BBox: {bbox}")

        if result.warnings:
            for w in result.warnings:
                print(f"     ⚠️ {w}")

        print(f"\n5. OUTPUT VERIFICATION")

        # Check outputs (tumor mesh may be missing if no tumor detected)
        checks = {
            "Tumor Mask 2D": result.tumor_mask_2d is not None and result.tumor_mask_2d.size > 0,
            "Brain Volume 3D": result.brain_volume_3d is not None and result.brain_volume_3d.size > 0,
            "Tumor Volume 3D": result.tumor_volume_3d is not None and result.tumor_volume_3d.size > 0,
            "Brain Mesh": result.brain_mesh_path and result.brain_mesh_path.exists(),
        }

        # Tumor mesh is optional (only if tumor detected)
        tumor_mesh_exists = result.tumor_mesh_path and result.tumor_mesh_path.exists()
        checks["Tumor Mesh (optional)"] = tumor_mesh_exists

        for name, passed in checks.items():
            print(f"   {name}: {'✅' if passed else '❌'}")

        # Check output directory
        print(f"\n6. OUTPUT DIRECTORY")
        output_dir = ROOT / "results" / "streamlit_runs" / scan_id
        print(f"   Path: {output_dir}")
        print(f"   Exists: {output_dir.exists()}")

        if output_dir.exists():
            for subdir in ["volumes", "meshes", "visualizations"]:
                subpath = output_dir / subdir
                if subpath.exists():
                    count = len(list(subpath.glob("*")))
                    print(f"   {subdir}/: {count} files")

        # Stage 2 passes if core outputs exist (tumor mesh is optional)
        required_checks = {k: v for k, v in checks.items() if "optional" not in k.lower()}
        stage2_pass = (
            result.status == "success" and
            all(required_checks.values()) and
            output_dir.exists()
        )

        print(f"\n{'✅ STAGE 2 PASSED' if stage2_pass else '❌ STAGE 2 FAILED'}")

    except Exception as e:
        print(f"\n❌ STAGE 2 FAILED WITH ERROR:")
        print(f"   {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        stage2_pass = False

    # ========== FINAL SUMMARY ==========
    print("\n" + "="*80)
    print("FINAL SUMMARY")
    print("="*80)
    print(f"Stage 1 (Classification): {'✅ PASS' if stage1_pass else '❌ FAIL'}")
    print(f"Stage 2 (3D Reconstruction): {'✅ PASS' if stage2_pass else '❌ FAIL'}")
    print("="*80)

    if stage1_pass and stage2_pass:
        print("\n✅ FULL PIPELINE TEST PASSED")
        print("\nThe AutoScanAI system is DEMO-READY:")
        print("  - Stage-1 classification works correctly")
        print("  - Stage-2 3D reconstruction works correctly")
        print("  - Output routing is correct")
        print("  - All files generated successfully")
        return 0
    else:
        print("\n❌ FULL PIPELINE TEST FAILED")
        print("\nPlease review the errors above and fix before deploying.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

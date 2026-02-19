#!/usr/bin/env python3
"""
WHO-Aware Layer CLI Tool

Standalone tool to run WHO-aware feature extraction and mapping on Stage-2 outputs.

Usage:
    python scripts/run_who_layer.py --output_dir results/streamlit_runs/<scan_id> --scan_id <scan_id>
    python scripts/run_who_layer.py --output_dir results/streamlit_runs/1234_scan --scan_id 1234_scan --stage1_label glioma --stage1_confidence 0.87
"""

import sys
import json
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from who_layer import extract_who_features, map_to_who
from who_layer.mapping import format_who_summary


def main():
    parser = argparse.ArgumentParser(
        description="WHO-Aware Layer: Extract features and map to WHO classification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage (features only)
  python scripts/run_who_layer.py --output_dir results/streamlit_runs/1234_scan --scan_id 1234_scan
  
  # With Stage-1 prediction
  python scripts/run_who_layer.py --output_dir results/streamlit_runs/1234_scan --scan_id 1234_scan --stage1_label glioma --stage1_confidence 0.87
  
  # With patient age (pediatric)
  python scripts/run_who_layer.py --output_dir results/streamlit_runs/1234_scan --scan_id 1234_scan --stage1_label glioma --stage1_confidence 0.87 --age 12
  
  # With patient age (adult)
  python scripts/run_who_layer.py --output_dir results/streamlit_runs/1234_scan --scan_id 1234_scan --stage1_label glioma --stage1_confidence 0.87 --age 45
  
  # Save to custom output file
  python scripts/run_who_layer.py --output_dir results/streamlit_runs/1234_scan --scan_id 1234_scan --output who_result.json
        """
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Path to Stage-2 output directory (e.g., results/streamlit_runs/<scan_id>)"
    )
    
    parser.add_argument(
        "--scan_id",
        type=str,
        required=True,
        help="Scan identifier"
    )
    
    parser.add_argument(
        "--stage1_label",
        type=str,
        default=None,
        help="Stage-1 predicted label (glioma, meningioma, pituitary, notumor)"
    )
    
    parser.add_argument(
        "--stage1_confidence",
        type=float,
        default=None,
        help="Stage-1 prediction confidence (0.0-1.0)"
    )
    
    parser.add_argument(
        "--age",
        type=int,
        default=None,
        help="Patient age in years (0-120). Determines WHO age domain: <18=pediatric, >=18=adult"
    )
    
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Dataset context for molecular support gating (TCGA, CPTAC, PBTA, BraTS, BT-MRI, Kaggle, etc.)"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file path (default: <output_dir>/who_aware.json)"
    )
    
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress console output (only write JSON file)"
    )
    
    args = parser.parse_args()
    
    # Convert paths
    output_dir = Path(args.output_dir)
    
    if not args.quiet:
        print("=" * 60)
        print("WHO-AWARE LAYER - Feature Extraction & Mapping")
        print("=" * 60)
        print(f"Output Dir: {output_dir}")
        print(f"Scan ID: {args.scan_id}")
        print()
    
    # Step 1: Extract features
    if not args.quiet:
        print("Step 1: Extracting WHO-relevant features...")
    
    features = extract_who_features(output_dir, args.scan_id)
    
    if not args.quiet:
        if features.get("available", False):
            print("✓ Features extracted successfully")
            print(f"  - Brain volume: {features.get('brain_volume_voxels', 0):,} voxels")
            print(f"  - Tumor volume: {features.get('tumor_volume_voxels', 0):,} voxels")
            print(f"  - Tumor/Brain ratio: {features.get('tumor_to_brain_ratio', 0.0):.4f}")
        else:
            print(f"✗ Feature extraction failed: {features.get('reason', 'unknown')}")
        print()
    
    # Step 2: Map to WHO classification
    if not args.quiet:
        print("Step 2: Mapping to WHO classification...")
    
    stage1_pred = None
    if args.stage1_label:
        stage1_pred = {
            "label": args.stage1_label,
            "confidence": args.stage1_confidence if args.stage1_confidence is not None else 0.0,
        }
        if not args.quiet:
            print(f"  Using Stage-1 prediction: {args.stage1_label} ({stage1_pred['confidence']:.2%})")
    
    # Age parameter
    if args.age is not None and not args.quiet:
        age_domain = "pediatric" if args.age < 18 else "adult"
        print(f"  Using patient age: {args.age} years ({age_domain} domain)")
    
    # Dataset parameter
    if args.dataset and not args.quiet:
        print(f"  Using dataset context: {args.dataset}")
    
    who_result = map_to_who(features, stage1_pred, age_years=args.age, dataset_name=args.dataset)
    
    if not args.quiet:
        print("✓ WHO mapping complete")
        print()
    
    # Step 3: Save JSON
    output_file = Path(args.output) if args.output else output_dir / "who_aware.json"
    
    try:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w') as f:
            json.dump(who_result, f, indent=2)
        
        if not args.quiet:
            print(f"✓ Saved WHO-aware result to: {output_file}")
            print()
    except Exception as e:
        print(f"✗ Failed to save JSON: {e}", file=sys.stderr)
        if not args.quiet:
            print()
    
    # Step 4: Display summary
    if not args.quiet:
        print(format_who_summary(who_result))
        print()
        print("JSON Output:")
        print(json.dumps(who_result, indent=2))
    
    # Exit with appropriate code
    if features.get("available", False):
        return 0
    else:
        return 1


if __name__ == "__main__":
    sys.exit(main())

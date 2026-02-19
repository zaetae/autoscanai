#!/usr/bin/env python3
"""
Run External Evaluation Suite

Runs evaluation on multiple external datasets defined in a config JSON.
Produces a summary CSV aggregating results across all datasets.

Usage:
    python scripts/run_external_suite.py --config configs/external_eval_suite.json
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Dict

import pandas as pd


def run_single_evaluation(dataset_config: Dict, base_args: Dict) -> Dict:
    """
    Run evaluation for a single dataset.
    
    Args:
        dataset_config: Dataset configuration dict
        base_args: Base arguments (ckpt, batch_size, etc.)
    
    Returns:
        Dict with evaluation results
    """
    tag = dataset_config["tag"]
    data_root = dataset_config["data_root"]
    format_type = dataset_config.get("format", "auto")
    csv_path = dataset_config.get("csv_path", None)
    label_map = dataset_config.get("label_map", None)
    
    print(f"\n{'='*60}")
    print(f"Evaluating: {tag}")
    print(f"{'='*60}")
    
    # Build command
    cmd = [
        sys.executable,
        "src/eval_external.py",
        "--data_root", data_root,
        "--tag", tag,
        "--format", format_type,
    ]
    
    # Add optional arguments
    if csv_path:
        cmd.extend(["--csv_path", csv_path])
    
    if label_map:
        # Save label map to temporary JSON
        label_map_path = Path(f"results/external/{tag}/label_map.json")
        label_map_path.parent.mkdir(parents=True, exist_ok=True)
        with open(label_map_path, "w") as f:
            json.dump(label_map, f, indent=2)
        cmd.extend(["--label_map_json", str(label_map_path)])
    
    # Add base arguments
    if "ckpt" in base_args:
        cmd.extend(["--ckpt", base_args["ckpt"]])
    if "batch_size" in base_args:
        cmd.extend(["--batch_size", str(base_args["batch_size"])])
    if "num_workers" in base_args:
        cmd.extend(["--num_workers", str(base_args["num_workers"])])
    
    # Run evaluation
    try:
        result = subprocess.run(cmd, check=True, capture_output=False, text=True)
        
        # Load metrics from output
        metrics_path = Path(f"results/external/{tag}/metrics.json")
        if metrics_path.exists():
            with open(metrics_path, "r") as f:
                metrics_data = json.load(f)
            
            return {
                "tag": tag,
                "status": "success",
                "metrics": metrics_data["metrics"],
            }
        else:
            return {
                "tag": tag,
                "status": "error",
                "error": "Metrics file not found",
            }
    
    except subprocess.CalledProcessError as e:
        print(f"Error evaluating {tag}: {e}")
        return {
            "tag": tag,
            "status": "error",
            "error": str(e),
        }


def create_summary_csv(results: List[Dict], output_path: Path):
    """
    Create summary CSV from all evaluation results.
    
    Args:
        results: List of result dicts from each evaluation
        output_path: Path to save summary CSV
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    rows = []
    class_names = ["glioma", "meningioma", "notumor", "pituitary"]
    
    for result in results:
        if result["status"] != "success":
            # Add error row
            rows.append({
                "tag": result["tag"],
                "status": "error",
                "error": result.get("error", "Unknown error"),
            })
            continue
        
        metrics = result["metrics"]
        
        row = {
            "tag": result["tag"],
            "status": "success",
            "accuracy": metrics["accuracy"],
            "ece": metrics["ece"],
            "n_samples": metrics["n_samples"],
            "skipped_samples": metrics["skipped_samples"],
            "mean_confidence": metrics["mean_confidence"],
            "mean_entropy": metrics["mean_entropy"],
        }
        
        # Add per-class accuracies
        for cls in class_names:
            acc = metrics["per_class_accuracy"][cls]
            total = metrics["per_class_total"][cls]
            row[f"{cls}_accuracy"] = acc if acc is not None else None
            row[f"{cls}_n_samples"] = total
        
        rows.append(row)
    
    # Create DataFrame
    df = pd.DataFrame(rows)
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    
    print(f"\n{'='*60}")
    print(f"Summary CSV saved to: {output_path}")
    print(f"{'='*60}\n")
    
    # Print summary table
    if len(df) > 0:
        print("\nSummary:")
        print(df[["tag", "status", "accuracy", "ece", "n_samples"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(
        description="Run evaluation suite on multiple external datasets"
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to config JSON file",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="models/autoscanai_resnet50_multidomain_aug_ft_calibrated.pth",
        help="Path to calibrated model checkpoint",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for evaluation",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of data loading workers",
    )
    parser.add_argument(
        "--summary_csv",
        type=str,
        default="results/external/summary.csv",
        help="Path to save summary CSV",
    )
    
    args = parser.parse_args()
    
    # Load config
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)
    
    with open(config_path, "r") as f:
        config = json.load(f)
    
    datasets = config.get("datasets", [])
    if len(datasets) == 0:
        print("Error: No datasets found in config")
        sys.exit(1)
    
    print(f"\n{'='*60}")
    print(f"External Evaluation Suite")
    print(f"{'='*60}")
    print(f"Config: {config_path}")
    print(f"Datasets: {len(datasets)}")
    print(f"Checkpoint: {args.ckpt}")
    print(f"{'='*60}\n")
    
    # Base arguments to pass to each evaluation
    base_args = {
        "ckpt": args.ckpt,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
    }
    
    # Run evaluation on each dataset
    results = []
    for i, dataset_config in enumerate(datasets, 1):
        print(f"\n[{i}/{len(datasets)}] Processing: {dataset_config['tag']}")
        result = run_single_evaluation(dataset_config, base_args)
        results.append(result)
    
    # Create summary CSV
    summary_path = Path(args.summary_csv)
    create_summary_csv(results, summary_path)
    
    # Print final summary
    success_count = sum(1 for r in results if r["status"] == "success")
    error_count = len(results) - success_count
    
    print(f"\n{'='*60}")
    print(f"✓ Suite Complete!")
    print(f"  Total datasets: {len(results)}")
    print(f"  Successful: {success_count}")
    print(f"  Errors: {error_count}")
    print(f"  Summary: {summary_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

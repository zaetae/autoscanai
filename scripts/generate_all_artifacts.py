#!/usr/bin/env python3
"""
Generate All Demo Artifacts
============================

Single-command script to generate all demo artifacts into demo_artifacts/latest/
and print the complete file listing.

Usage:
    python scripts/generate_all_artifacts.py
    python scripts/generate_all_artifacts.py --outdir custom/path

Output:
    demo_artifacts/latest/
    ├── arch/
    │   └── architecture_comparison.png
    ├── train/
    │   └── training_metrics.png
    ├── perf/
    │   ├── performance_summary.png
    │   └── uncertainty_card_*.png
    ├── gradcam/
    │   ├── *_panel.png
    │   └── before_after_fixed.png
    ├── logs/
    │   ├── tensor_stats.json
    │   ├── cam_stats.json
    │   └── debug_summary.png
    └── INDEX.md

Author: AutoScanAI Team
Date: February 2026
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "demo_artifacts" / "latest"


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate all demo artifacts into a single folder"
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output directory (default: {DEFAULT_OUTPUT})"
    )
    parser.add_argument(
        "--keep-existing",
        action="store_true",
        help="Don't remove existing output directory"
    )
    parser.add_argument(
        "--include-ui",
        action="store_true",
        help="Include UI screenshot capture (requires Playwright + running server)"
    )

    args = parser.parse_args()
    output_dir = args.outdir.resolve()

    print("=" * 60)
    print("AutoScanAI Demo Artifact Generator")
    print("=" * 60)
    print(f"Output: {output_dir}")
    print()

    # Clean existing output
    if output_dir.exists() and not args.keep_existing:
        print(f"Removing existing: {output_dir}")
        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Build command
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "make_demo_artifacts.py"),
        "--outdir", str(output_dir),
    ]

    if not args.include_ui:
        cmd.append("--skip-ui")

    print(f"Running: {' '.join(cmd)}")
    print()

    # Run the main artifact generator
    result = subprocess.run(
        cmd,
        cwd=str(ROOT),
        capture_output=False,  # Show output in real-time
    )

    if result.returncode != 0:
        print(f"\nWarning: Generator exited with code {result.returncode}")

    # Print file listing
    print()
    print("=" * 60)
    print("GENERATED FILES")
    print("=" * 60)
    print()

    all_files = sorted(output_dir.rglob("*"))
    files_only = [f for f in all_files if f.is_file()]

    # Print tree structure
    print(f"{output_dir.name}/")
    current_parent = None

    for f in files_only:
        rel_path = f.relative_to(output_dir)
        parent = rel_path.parent

        if parent != current_parent and str(parent) != ".":
            print(f"├── {parent}/")
            current_parent = parent

        if str(parent) != ".":
            print(f"│   └── {f.name}")
        else:
            print(f"├── {f.name}")

    print()
    print("-" * 60)
    print(f"Total: {len(files_only)} files")
    print(f"Location: {output_dir}")
    print()

    # Print INDEX.md location if it exists
    index_path = output_dir / "INDEX.md"
    if index_path.exists():
        print(f"Index: {index_path}")

    return 0 if result.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

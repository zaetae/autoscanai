#!/usr/bin/env python3
"""
Build Sendable Demo Bundle
===========================

Creates a complete, self-contained demo bundle with all visualizations
that can be shared with stakeholders.

Output structure:
    demo_artifacts/BUNDLE_<timestamp>/
    ├── arch/
    │   └── architecture_comparison.png
    ├── train/
    │   └── training_metrics.png
    ├── perf/
    │   ├── performance_summary.png
    │   └── uncertainty_card_{high,medium,low}.png
    ├── gradcam/
    │   └── *.png (panel images)
    ├── logs/
    │   ├── debug_summary.png
    │   └── gradcam_debug_viz.png
    ├── ui/
    │   └── *.png (UI screenshots)
    ├── INDEX.md
    └── BUNDLE_<timestamp>.zip

Usage:
    python scripts/build_sendable_demo_bundle.py
    python scripts/build_sendable_demo_bundle.py --skip-ui
    python scripts/build_sendable_demo_bundle.py --case Te-no_0010
"""

import argparse
import subprocess
import sys
import shutil
import zipfile
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Tuple
import json

ROOT = Path(__file__).resolve().parents[1]


def run_script(cmd: List[str], description: str, timeout: int = 300) -> Tuple[bool, str]:
    """Run a script and capture output."""
    print(f"\n  Running: {' '.join(cmd)}")
    try:
        result = subprocess.run(
            cmd,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if result.returncode == 0:
            return True, result.stdout
        else:
            return False, f"Exit code {result.returncode}: {result.stderr[:500]}"
    except subprocess.TimeoutExpired:
        return False, f"Timeout after {timeout}s"
    except Exception as e:
        return False, str(e)


def copy_files(src_pattern: Path, dest_dir: Path, glob_pattern: str = "*.png") -> List[Path]:
    """Copy files matching pattern to destination."""
    copied = []
    dest_dir.mkdir(parents=True, exist_ok=True)

    if src_pattern.is_dir():
        for f in src_pattern.glob(glob_pattern):
            if f.is_file():
                dest = dest_dir / f.name
                shutil.copy2(f, dest)
                copied.append(dest)
    elif src_pattern.is_file():
        dest = dest_dir / src_pattern.name
        shutil.copy2(src_pattern, dest)
        copied.append(dest)

    return copied


def generate_architecture(bundle_dir: Path) -> List[Path]:
    """Generate architecture comparison diagram."""
    print("\n[1/6] Generating architecture comparison...")

    # Create temp output dir for the script
    temp_dir = bundle_dir / '_temp_arch'
    temp_dir.mkdir(parents=True, exist_ok=True)

    success, output = run_script(
        [sys.executable, 'scripts/plot_resnet_arch_diagram.py', '--outdir', str(temp_dir)],
        "Architecture diagram"
    )

    files = []
    arch_dir = bundle_dir / 'arch'
    arch_dir.mkdir(parents=True, exist_ok=True)

    if success:
        # Script outputs to <outdir>/arch/resnet18_vs_resnet50_blocks.png
        src_arch = temp_dir / 'arch'
        for f in src_arch.glob('*.png'):
            dest = arch_dir / 'architecture_comparison.png'
            shutil.copy2(f, dest)
            files.append(dest)
            print(f"    -> {dest.relative_to(bundle_dir)}")
    else:
        print(f"    WARNING: {output[:200]}")

    # Cleanup temp
    shutil.rmtree(temp_dir, ignore_errors=True)
    return files


def generate_training_metrics(bundle_dir: Path) -> List[Path]:
    """Generate training metrics visualization."""
    print("\n[2/6] Generating training metrics...")

    temp_dir = bundle_dir / '_temp_train'
    temp_dir.mkdir(parents=True, exist_ok=True)

    success, output = run_script(
        [sys.executable, 'scripts/plot_training_metrics.py', '--outdir', str(temp_dir)],
        "Training metrics"
    )

    files = []
    train_dir = bundle_dir / 'train'
    train_dir.mkdir(parents=True, exist_ok=True)

    if success:
        # Script outputs to <outdir>/train/*.png
        src_train = temp_dir / 'train'
        if src_train.exists():
            for f in src_train.glob('*.png'):
                dest = train_dir / f.name
                shutil.copy2(f, dest)
                files.append(dest)
                print(f"    -> {dest.relative_to(bundle_dir)}")
    else:
        print(f"    WARNING: {output[:200]}")

    shutil.rmtree(temp_dir, ignore_errors=True)
    return files


def generate_uncertainty_cards(bundle_dir: Path) -> List[Path]:
    """Generate uncertainty cards."""
    print("\n[3/6] Generating uncertainty cards...")

    perf_dir = bundle_dir / 'perf'
    perf_dir.mkdir(parents=True, exist_ok=True)

    success, output = run_script(
        [sys.executable, 'scripts/generate_uncertainty_cards.py', '--output-dir', str(perf_dir)],
        "Uncertainty cards"
    )

    files = []
    if success:
        for f in perf_dir.glob('uncertainty_card_*.png'):
            files.append(f)
            print(f"    -> {f.relative_to(bundle_dir)}")
    else:
        print(f"    WARNING: {output[:200]}")

    return files


def generate_gradcam_panels(bundle_dir: Path) -> List[Path]:
    """Generate GradCAM panel images."""
    print("\n[4/6] Generating GradCAM panels...")

    gradcam_dir = bundle_dir / 'gradcam'
    gradcam_dir.mkdir(parents=True, exist_ok=True)

    # Check if cases.json exists
    cases_file = ROOT / 'demo_assets' / 'gradcam_cases' / 'cases.json'
    if not cases_file.exists():
        print(f"    WARNING: Cases file not found: {cases_file}")
        print("    Skipping GradCAM panels")
        return []

    success, output = run_script(
        [sys.executable, 'scripts/export_gradcam_panels.py', '--output-dir', str(gradcam_dir)],
        "GradCAM panels",
        timeout=600  # Longer timeout for model inference
    )

    files = []
    if success:
        for f in gradcam_dir.glob('*.png'):
            files.append(f)
            print(f"    -> {f.relative_to(bundle_dir)}")
    else:
        print(f"    WARNING: {output[:200]}")

    return files


def generate_debug_logs(bundle_dir: Path, case_id: str) -> List[Path]:
    """Generate debug summary and GradCAM mapping debug."""
    print("\n[5/6] Generating debug visualizations...")

    logs_dir = bundle_dir / 'logs'
    logs_dir.mkdir(parents=True, exist_ok=True)
    files = []

    # First, check if tensor_stats.json exists (needed for debug_summary)
    tensor_stats = ROOT / 'logs' / 'tensor_stats.json'
    cam_stats = ROOT / 'logs' / 'cam_stats.json'

    if tensor_stats.exists() and cam_stats.exists():
        debug_summary_path = logs_dir / 'debug_summary.png'
        success, output = run_script(
            [sys.executable, 'scripts/render_debug_summary_png.py',
             '--output', str(debug_summary_path)],
            "Debug summary"
        )
        if success and debug_summary_path.exists():
            files.append(debug_summary_path)
            print(f"    -> {debug_summary_path.relative_to(bundle_dir)}")
        else:
            print(f"    WARNING: Debug summary failed: {output[:100]}")
    else:
        print("    Skipping debug_summary.png (stats files not found)")

    # Generate GradCAM mapping debug
    gradcam_debug_path = logs_dir / 'gradcam_debug_viz.png'
    success, output = run_script(
        [sys.executable, 'scripts/render_gradcam_mapping_debug.py',
         '--case', case_id,
         '--output', str(gradcam_debug_path)],
        "GradCAM mapping debug",
        timeout=120
    )
    if success and gradcam_debug_path.exists():
        files.append(gradcam_debug_path)
        print(f"    -> {gradcam_debug_path.relative_to(bundle_dir)}")
    else:
        print(f"    WARNING: GradCAM debug failed: {output[:100]}")

    return files


def generate_ui_screenshots(bundle_dir: Path, case_id: str) -> List[Path]:
    """Generate UI screenshots using make_ui_demo_pack.py."""
    print("\n[6/6] Generating UI screenshots...")

    ui_dir = bundle_dir / 'ui'
    ui_dir.mkdir(parents=True, exist_ok=True)

    success, output = run_script(
        [sys.executable, 'scripts/make_ui_demo_pack.py',
         '--output-dir', str(ui_dir),
         '--case', case_id,
         '--headless', '1'],
        "UI screenshots",
        timeout=600  # UI capture can be slow
    )

    files = []
    if success:
        for f in ui_dir.glob('*.png'):
            files.append(f)
            print(f"    -> {f.relative_to(bundle_dir)}")
        # Also include the HTML gallery
        html_file = ui_dir / 'index.html'
        if html_file.exists():
            files.append(html_file)
    else:
        print(f"    WARNING: UI capture failed: {output[:200]}")

    return files


def generate_index_md(bundle_dir: Path, all_files: Dict[str, List[Path]], timestamp: str) -> Path:
    """Generate INDEX.md with embedded images."""
    index_path = bundle_dir / 'INDEX.md'

    content = f"""# AutoScanAI Demo Bundle

**Generated:** {timestamp}
**Bundle:** {bundle_dir.name}

---

## 1. Model Architecture

ResNet-18 vs ResNet-50 architecture comparison showing layer structure and parameter counts.

"""

    # Add architecture images
    for f in all_files.get('arch', []):
        content += f"![Architecture Comparison](arch/{f.name})\n\n"

    content += """---

## 2. Training Metrics

Training loss, validation accuracy, and learning rate curves across epochs.

"""
    for f in all_files.get('train', []):
        content += f"![{f.stem}](train/{f.name})\n\n"

    content += """---

## 3. Performance & Uncertainty

Uncertainty quantification cards showing how the model handles different confidence levels.

"""
    # Order: high, medium, low
    for level in ['high', 'medium', 'low']:
        for f in all_files.get('perf', []):
            if level in f.name:
                content += f"### {level.title()} Confidence\n\n"
                content += f"![Uncertainty Card - {level}](perf/{f.name})\n\n"

    content += """---

## 4. GradCAM Visualizations

Class activation mapping showing which regions the model focuses on for predictions.

"""
    for f in all_files.get('gradcam', []):
        content += f"### {f.stem}\n\n"
        content += f"![{f.stem}](gradcam/{f.name})\n\n"

    content += """---

## 5. Debug Visualizations

Internal pipeline debugging outputs showing tensor statistics and CAM mapping.

"""
    for f in all_files.get('logs', []):
        content += f"### {f.stem.replace('_', ' ').title()}\n\n"
        content += f"![{f.stem}](logs/{f.name})\n\n"

    content += """---

## 6. UI Screenshots

Web interface screenshots demonstrating different prediction scenarios.

"""
    for f in all_files.get('ui', []):
        if f.suffix == '.png':
            # Clean up the name for display
            display_name = f.stem.replace('ui_', '').replace('_', ' ').title()
            content += f"### {display_name}\n\n"
            content += f"![{display_name}](ui/{f.name})\n\n"

    # Check if HTML gallery exists
    html_exists = any(f.suffix == '.html' for f in all_files.get('ui', []))
    if html_exists:
        content += "\n> **Interactive Gallery:** Open `ui/index.html` in a browser for an interactive view.\n\n"

    content += f"""---

## Summary

| Category | Files |
|----------|-------|
| Architecture | {len(all_files.get('arch', []))} |
| Training | {len(all_files.get('train', []))} |
| Performance | {len(all_files.get('perf', []))} |
| GradCAM | {len(all_files.get('gradcam', []))} |
| Logs | {len(all_files.get('logs', []))} |
| UI | {len([f for f in all_files.get('ui', []) if f.suffix == '.png'])} |

**Total files:** {sum(len(v) for v in all_files.values())}

---

*Generated by AutoScanAI Demo Bundle Builder*
"""

    with open(index_path, 'w') as f:
        f.write(content)

    return index_path


def create_zip(bundle_dir: Path) -> Path:
    """Create a zip archive of the bundle."""
    zip_path = bundle_dir.parent / f"{bundle_dir.name}.zip"

    print(f"\nCreating zip archive: {zip_path.name}")

    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for file_path in bundle_dir.rglob('*'):
            if file_path.is_file() and not file_path.name.startswith('_'):
                arcname = file_path.relative_to(bundle_dir.parent)
                zf.write(file_path, arcname)

    return zip_path


def main():
    parser = argparse.ArgumentParser(
        description='Build a complete, sendable demo bundle',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/build_sendable_demo_bundle.py
    python scripts/build_sendable_demo_bundle.py --skip-ui
    python scripts/build_sendable_demo_bundle.py --case Tr-gl_0001
        """
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=ROOT / 'demo_artifacts',
        help='Parent directory for bundle (default: demo_artifacts)'
    )
    parser.add_argument(
        '--case',
        type=str,
        default='Te-no_0010',
        help='Case ID for debug/UI screenshots (default: Te-no_0010)'
    )
    parser.add_argument(
        '--skip-ui',
        action='store_true',
        help='Skip UI screenshot capture (faster, no Playwright needed)'
    )
    parser.add_argument(
        '--skip-gradcam',
        action='store_true',
        help='Skip GradCAM panel generation (faster, no model inference)'
    )
    parser.add_argument(
        '--no-zip',
        action='store_true',
        help='Do not create zip archive'
    )

    args = parser.parse_args()

    # Create timestamped bundle directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    bundle_dir = args.output_dir / f'BUNDLE_{timestamp}'
    bundle_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("AutoScanAI Demo Bundle Builder")
    print("=" * 70)
    print(f"\nTimestamp: {timestamp}")
    print(f"Bundle: {bundle_dir}")
    print(f"Case: {args.case}")
    print(f"Skip UI: {args.skip_ui}")
    print(f"Skip GradCAM: {args.skip_gradcam}")

    # Track all generated files by category
    all_files: Dict[str, List[Path]] = {
        'arch': [],
        'train': [],
        'perf': [],
        'gradcam': [],
        'logs': [],
        'ui': [],
    }

    # Generate each category
    try:
        all_files['arch'] = generate_architecture(bundle_dir)
        all_files['train'] = generate_training_metrics(bundle_dir)
        all_files['perf'] = generate_uncertainty_cards(bundle_dir)

        if not args.skip_gradcam:
            all_files['gradcam'] = generate_gradcam_panels(bundle_dir)
        else:
            print("\n[4/6] Skipping GradCAM panels (--skip-gradcam)")

        all_files['logs'] = generate_debug_logs(bundle_dir, args.case)

        if not args.skip_ui:
            all_files['ui'] = generate_ui_screenshots(bundle_dir, args.case)
        else:
            print("\n[6/6] Skipping UI screenshots (--skip-ui)")

    except KeyboardInterrupt:
        print("\n\nInterrupted! Partial bundle may exist.")
        return 1

    # Generate INDEX.md
    print("\n" + "=" * 70)
    print("Generating INDEX.md...")
    index_path = generate_index_md(bundle_dir, all_files, timestamp)
    print(f"  -> INDEX.md")

    # Create zip archive
    zip_path = None
    if not args.no_zip:
        zip_path = create_zip(bundle_dir)

    # Summary
    print("\n" + "=" * 70)
    print("BUNDLE COMPLETE")
    print("=" * 70)

    total_files = sum(len(v) for v in all_files.values())
    print(f"\nFiles generated: {total_files}")
    print(f"\nBy category:")
    for cat, files in all_files.items():
        count = len(files)
        status = "OK" if count > 0 else "EMPTY"
        print(f"  {cat:12} {count:3} files  [{status}]")

    print(f"\nBundle directory: {bundle_dir}")
    if zip_path:
        zip_size = zip_path.stat().st_size / (1024 * 1024)
        print(f"Zip archive: {zip_path}")
        print(f"Zip size: {zip_size:.1f} MB")

    print("\n" + "=" * 70)
    print("To view the bundle:")
    print(f"  open {bundle_dir}/INDEX.md")
    print(f"  open {bundle_dir}/ui/index.html  (if UI was generated)")
    if zip_path:
        print(f"\nTo share:")
        print(f"  {zip_path}")
    print("=" * 70)

    return 0


if __name__ == '__main__':
    sys.exit(main())

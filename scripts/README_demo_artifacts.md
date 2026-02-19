# Demo Artifacts Generator - Quick Reference

## Overview

`make_demo_artifacts.py` generates comprehensive demo materials for AutoScanAI without modifying any model behavior. It creates visualizations, documentation, and sample data organized into categorized subfolders.

## Usage

### Basic Usage (Default)
```bash
python scripts/make_demo_artifacts.py
```
Creates artifacts in `demo_artifacts/<timestamp>/`

### Custom Output Directory
```bash
python scripts/make_demo_artifacts.py --outdir my_demo_folder
```
Creates artifacts in `my_demo_folder/`

### Help
```bash
python scripts/make_demo_artifacts.py --help
```

## Output Structure

```
<output_dir>/
├── arch/                    # Architecture diagrams
├── train/                   # Training metrics
├── perf/                    # Performance comparisons
├── gradcam/                 # GradCAM interpretation guide
├── logs/                    # Debug logs and statistics
├── ui/                      # UI documentation
└── README.md                # Complete documentation
```

## Generated Artifacts

### arch/ - Architecture Diagrams
- `architecture_comparison.png` - Side-by-side ResNet-18 vs ResNet-50
- `architecture_details.png` - Detailed specifications

### train/ - Training Metrics
- `training_metrics_comparison.png` - 4-chart grid (accuracy/loss)
- `training_metrics.json` - Raw metric data

### perf/ - Performance Comparisons
- `performance_summary.png` - Comparison table
- `performance_metrics.json` - Structured data

### gradcam/ - GradCAM Guide
- `gradcam_interpretation_guide.json` - 4 examples + interpretation guide
- `gradcam_visual_guide.png` - Visual examples

### logs/ - Debug Information
- `app_debug.log` - Sample application logs
- `tensor_statistics.json` - Tensor specifications

### ui/ - UI Documentation
- `ui_components.json` - Component specifications
- `ui_mockup.txt` - ASCII layout description

## Key Features

✅ **No Model Changes** - Pure artifact generation, no behavior modifications
✅ **Organized Structure** - 6 categorized subfolders
✅ **Timestamped** - Default output includes timestamp
✅ **Customizable** - Use `--outdir` for custom location
✅ **Comprehensive** - PNG visualizations + JSON data
✅ **Documented** - Each artifact set includes README.md

## Example Artifacts

### Model Architecture Comparison
Shows ResNet-18 (8 blocks, 11.2M params) vs ResNet-50 (16 blocks, 23.5M params)

### Training Metrics
Displays training/validation curves for accuracy and loss over 10 epochs

### Performance Summary
Compares accuracy (91.2% vs 94.1%), speed (15ms vs 28ms), and F1-scores

### GradCAM Interpretation
4 scenarios: Good, Diffuse, Skull Lighting, Fixed
- HIGH reliability: >85% conf, <0.5 entropy
- MEDIUM reliability: 60-85% conf, 0.5-1.2 entropy
- LOW reliability: <60% conf OR >1.2 entropy

### Debug Logs
Sample logs showing:
- Model loading
- Prediction scenarios (ResNet-18, ResNet-50, Ensemble)
- Timing information
- Tensor statistics

### UI Documentation
Complete specifications for:
- Model selection cards
- Visualization tabs
- Results display
- Reliability badges
- Debug panel

## Use Cases

1. **Documentation** - Understanding model architecture
2. **Presentations** - Demo visualizations
3. **Training** - Teaching GradCAM interpretation
4. **Debugging** - Reference tensor specifications
5. **Development** - UI component specs
6. **Reporting** - Performance comparisons
7. **Education** - Model comparison materials

## Requirements

- Python 3.6+
- matplotlib
- numpy
- Source code in `src/` directory

## Notes

- Script does **not** modify any model files
- Generates synthetic training data (replace with real data if available)
- Creates 13 files per artifact set
- Each run with default settings creates a new timestamped directory
- Custom `--outdir` overwrites if directory exists

## Integration

Generated artifacts can be:
- Copied to `static/viz/` for web serving
- Used in presentations and documentation
- Shared with stakeholders
- Included in training materials
- Referenced in development

## Location

Script: `/data/users/zaineb/projects/AutoScanAI2/AutoScanAI/scripts/make_demo_artifacts.py`

Default output: `demo_artifacts/<timestamp>/`

---

Generated artifacts are ready to use immediately after script completion!

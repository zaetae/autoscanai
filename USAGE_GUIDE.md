# Reference 3D Brain + Tumor - Usage Guide

## Quick Start

### 1. Download Atlas (First Time Only)
```bash
python scripts/get_atlas.py
```

This downloads the MNI152 brain atlas (~53 MB) to `assets/atlases/`.

---

### 2. Run Pipeline

**Basic command:**
```bash
python src/run_reference_3d_from_2d.py INPUT_IMAGE.jpg \
    --model models/autoscanai_resnet18_best.pth \
    --atlas assets/atlases/MNI152_T1_1mm_brain.nii.gz
```

**Example:**
```bash
python src/run_reference_3d_from_2d.py data/Testing/glioma/Te-gl_0015.jpg \
    --model models/autoscanai_resnet18_best.pth \
    --atlas assets/atlases/MNI152_T1_1mm_brain.nii.gz
```

---

## Parameters

### Required
- `INPUT_IMAGE` - Path to 2D MRI slice (JPG/PNG)
- `--model` - Path to trained classifier model (.pth)
- `--atlas` - Path to brain atlas NIfTI file

### Optional - Atlas Configuration
- `--atlas-mask PATH` - Binary brain mask NIfTI (optional, derived if not provided)
- `--atlas-size D H W` - Atlas volume size (default: 256 256 256)

### Optional - Tumor Configuration
- `--tumor-sigma SZ SY SX` - Gaussian sigma for tumor blob (default: 8 4 4)
  - Larger = smoother, more rounded
  - Smaller = more compact
- `--tumor-iso FLOAT` - Iso-surface threshold (default: 0.45)
  - Range: 0.35-0.55
  - Lower = larger tumor
  - Higher = smaller tumor
- `--max-tumor-ratio FLOAT` - Max tumor/brain ratio (default: 0.05 = 5%)
  - Automatically adjusts if tumor too large

### Optional - Output Control
- `--output DIR` - Output directory (default: results/reference_3d/<image_name>)
- `--no-scenarios` - Skip growth/shrink scenarios
- `--no-render` - Skip 3D rendering (volumes only)
- `--no-gif` - Skip GIF creation (faster)
- `--show` - Show interactive 3D viewer (PyVista)

---

## Usage Examples

### 1. Default Settings (Recommended)
```bash
python src/run_reference_3d_from_2d.py input.jpg \
    --model models/autoscanai_resnet18_best.pth \
    --atlas assets/atlases/MNI152_T1_1mm_brain.nii.gz
```

### 2. Larger, Smoother Tumor
```bash
python src/run_reference_3d_from_2d.py input.jpg \
    --model models/autoscanai_resnet18_best.pth \
    --atlas assets/atlases/MNI152_T1_1mm_brain.nii.gz \
    --tumor-sigma 12 6 6 \
    --tumor-iso 0.35
```

### 3. Smaller, More Compact Tumor
```bash
python src/run_reference_3d_from_2d.py input.jpg \
    --model models/autoscanai_resnet18_best.pth \
    --atlas assets/atlases/MNI152_T1_1mm_brain.nii.gz \
    --tumor-sigma 6 3 3 \
    --tumor-iso 0.55
```

### 4. High Resolution (Slower, Better Quality)
```bash
python src/run_reference_3d_from_2d.py input.jpg \
    --model models/autoscanai_resnet18_best.pth \
    --atlas assets/atlases/MNI152_T1_1mm_brain.nii.gz \
    --atlas-size 256 256 256
```

### 5. Fast Mode (No GIF, No Scenarios)
```bash
python src/run_reference_3d_from_2d.py input.jpg \
    --model models/autoscanai_resnet18_best.pth \
    --atlas assets/atlases/MNI152_T1_1mm_brain.nii.gz \
    --no-gif \
    --no-scenarios
```

### 6. Interactive Viewer
```bash
python src/run_reference_3d_from_2d.py input.jpg \
    --model models/autoscanai_resnet18_best.pth \
    --atlas assets/atlases/MNI152_T1_1mm_brain.nii.gz \
    --show
```

### 7. With Custom Brain Mask
```bash
python src/run_reference_3d_from_2d.py input.jpg \
    --model models/autoscanai_resnet18_best.pth \
    --atlas assets/atlases/MNI152_T1_1mm_brain.nii.gz \
    --atlas-mask assets/atlases/MNI152_brain_mask.nii.gz
```

### 8. Strict Size Control (Max 3%)
```bash
python src/run_reference_3d_from_2d.py input.jpg \
    --model models/autoscanai_resnet18_best.pth \
    --atlas assets/atlases/MNI152_T1_1mm_brain.nii.gz \
    --max-tumor-ratio 0.03
```

---

## Output Structure

```
results/reference_3d/<image_name>/
├── tumor_mask/
│   ├── tumor_mask.npy                    # Binary tumor mask
│   ├── gradcam_heatmap.npy              # GradCAM attention map
│   └── tumor_mask_visualization.png     # 4-panel debug view
├── volumes_3d/
│   ├── atlas_brain_reference.nii.gz     # Real MNI152 atlas
│   ├── brain_mask_clean.nii.gz          # Clean binary brain mask
│   ├── tumor_prob_volume.nii.gz         # Smooth tumor probability
│   ├── tumor_mask_no_treatment.nii.gz   # Growth scenario
│   ├── tumor_mask_treatment.nii.gz      # Shrink scenario
│   ├── combined_brain_tumor_baseline.nii.gz
│   └── overview_3d_volumes.png          # 6-panel overview
└── renders/
    ├── baseline/
    │   ├── brain_tumor_3d.png           # High-quality render
    │   └── brain_tumor_rotating.gif     # 360° animation
    ├── no_treatment/
    │   └── brain_tumor_3d.png           # Growth scenario
    └── treatment/
        └── brain_tumor_3d.png           # Shrink scenario
```

---

## Viewing Outputs

### PNG Images
- Open directly in any image viewer
- Suitable for presentations, papers, reports

### GIF Animations
- Open in web browser or image viewer
- Shows 360° rotation of brain + tumor

### NIfTI Volumes
Open in medical imaging software:
- **3D Slicer** (recommended, free)
- **ITK-SNAP** (free)
- **FSLeyes** (free)
- **MRIcron** (free)

**3D Slicer Example:**
```bash
# Install 3D Slicer from https://www.slicer.org/
# Then open NIfTI files:
Slicer results/reference_3d/<name>/volumes_3d/brain_mask_clean.nii.gz
```

---

## Parameter Tuning Guide

### Tumor Size Control

**If tumor is too large:**
- Increase `--tumor-iso` (e.g., 0.45 → 0.55)
- Decrease `--max-tumor-ratio` (e.g., 0.05 → 0.03)
- Decrease `--tumor-sigma` (e.g., 8 4 4 → 6 3 3)

**If tumor is too small:**
- Decrease `--tumor-iso` (e.g., 0.45 → 0.35)
- Increase `--tumor-sigma` (e.g., 8 4 4 → 12 6 6)

### Tumor Shape

**More rounded/smooth:**
- Increase `--tumor-sigma` (e.g., 8 4 4 → 12 6 6)

**More compact:**
- Decrease `--tumor-sigma` (e.g., 8 4 4 → 6 3 3)

**Elongated in Z (depth):**
- Increase first sigma value (e.g., 8 4 4 → 12 4 4)

**Wider in XY (slice plane):**
- Increase second/third sigma (e.g., 8 4 4 → 8 6 6)

### Quality vs Speed

**Highest Quality (Slow):**
```bash
--atlas-size 256 256 256  # ~3 minutes
```

**Balanced (Recommended):**
```bash
--atlas-size 192 192 192  # ~90 seconds
```

**Fast Preview:**
```bash
--atlas-size 128 128 128 --no-gif --no-scenarios  # ~30 seconds
```

---

## Troubleshooting

### "Atlas not found"
```bash
# Download atlas first:
python scripts/get_atlas.py
```

### "Model not found"
```bash
# Check model path:
ls models/*.pth

# Use correct model:
--model models/autoscanai_resnet18_best.pth
```

### "Tumor too large" warning
This is normal! The system automatically adjusts the threshold.
If you want stricter control:
```bash
--max-tumor-ratio 0.03  # Max 3% instead of 5%
```

### Out of memory
```bash
# Reduce atlas size:
--atlas-size 128 128 128

# Or skip GIF:
--no-gif
```

### Slow rendering
```bash
# Skip GIF creation:
--no-gif

# Skip scenarios:
--no-scenarios

# Both:
--no-gif --no-scenarios
```

---

## Tips & Best Practices

1. **Always use real atlas** for best results
   - Download with `python scripts/get_atlas.py`

2. **Start with defaults** then tune
   - Default parameters work well for most cases

3. **Check GradCAM visualization** first
   - Verify tumor localization is correct
   - Located in `tumor_mask/tumor_mask_visualization.png`

4. **Use appropriate size control**
   - Brain tumors are typically 1-5% of brain volume
   - Adjust `--max-tumor-ratio` if needed

5. **Save important results**
   - Use `--output` to specify custom directory
   - Default overwrites previous results for same image

6. **View in 3D Slicer** for best experience
   - Can rotate, zoom, adjust opacity
   - Can measure volumes
   - Can export screenshots

---

## Performance

| Configuration | Time | Memory | Output Size |
|---------------|------|--------|-------------|
| 128³ no GIF | ~30s | 2 GB | ~15 MB |
| 192³ no GIF | ~60s | 3 GB | ~25 MB |
| 192³ with GIF | ~120s | 3 GB | ~30 MB |
| 256³ with GIF | ~180s | 4 GB | ~50 MB |

---

## Scientific Disclaimer

**This is a reference/visualization tool, NOT for clinical use.**

✅ **Appropriate for:**
- Educational demonstrations
- Research presentations
- Understanding AI model attention
- Visualization for non-clinical audiences

❌ **NOT appropriate for:**
- Clinical diagnosis
- Treatment planning
- Accurate volumetric measurements
- Patient-specific analysis

**Why?**
- Uses atlas brain (not patient's actual brain)
- Infers 3D tumor from single 2D slice
- Not validated for clinical accuracy

For true patient-specific 3D reconstruction, you need:
- Full 3D MRI scan (multiple slices)
- 3D segmentation model (e.g., nnU-Net)
- Clinical validation

See `docs/FUTURE_WORK_3D.md` for roadmap.

---

## Support

For issues or questions:
1. Check `TEST_RESULTS.md` for known issues
2. Review this guide for parameter tuning
3. Check `docs/FUTURE_WORK_3D.md` for planned features

---

**Last Updated:** December 18, 2025  
**Version:** 1.0 (Production Ready)

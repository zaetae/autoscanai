# Quick Start: 3D Brain Reconstruction

## 🚀 Get Started in 3 Steps

### Step 1: Install Dependencies

```bash
cd /Users/zeinebturki/AutoScanAI
pip install -r requirements.txt
```

### Step 2: Run Reconstruction

```bash
# Replace 'your_mri.jpg' with your actual MRI image path
python src/reconstruct_3d_pipeline.py your_mri.jpg --full-pipeline
```

### Step 3: View Results

Results will be saved in `results/3d_reconstruction/<image_name>/`

Open the visualizations:
```bash
# Multi-view slices
open results/3d_reconstruction/<image_name>/visualizations/<image_name>_multiview.png

# Complete pipeline overview
open results/3d_reconstruction/<image_name>/visualizations/<image_name>_pipeline.png

# 3D tumor rendering
open results/3d_reconstruction/<image_name>/visualizations/<image_name>_tumor_3d.png
```

---

## 📊 What You Get

### 1. 3D Volumes (NIfTI format)
- `brain_3d.nii.gz` - Full 3D brain reconstruction
- `tumor_mask_3d.nii.gz` - 3D tumor segmentation

### 2. Visualizations
- Multi-view slices (axial, sagittal, coronal)
- Slice montage showing depth progression
- Complete pipeline overview with statistics
- 3D mesh rendering

### 3. Animations
- Rotating tumor GIF for presentations

### 4. 3D Meshes
- OBJ format for import into Blender, MeshLab, etc.

---

## 🎯 Common Use Cases

### Quick Preview (Fastest)
```bash
python src/reconstruct_3d_pipeline.py mri.jpg --quick
```
⏱️ ~15 seconds | Outputs: 3D volumes only

### Standard Quality
```bash
python src/reconstruct_3d_pipeline.py mri.jpg --full-pipeline
```
⏱️ ~30 seconds | Outputs: Everything

### High Resolution
```bash
python src/reconstruct_3d_pipeline.py mri.jpg --full-pipeline --num-slices 128
```
⏱️ ~60 seconds | Outputs: High-detail 3D model

### With GPU Acceleration
```bash
python src/reconstruct_3d_pipeline.py mri.jpg --full-pipeline --device cuda
```
⏱️ ~10 seconds | Requires: NVIDIA GPU with CUDA

---

## 🔧 Troubleshooting

### "Module not found"
```bash
pip install -r requirements.txt
```

### "CUDA out of memory"
```bash
# Use CPU instead
python src/reconstruct_3d_pipeline.py mri.jpg --full-pipeline --device cpu
```

### "Empty tumor mask"
The tumor may not be visible in your slice. Try:
- A different MRI slice with visible tumor
- Adjusting contrast in your image
- Using a contrast-enhanced MRI

### "PyVista not available"
```bash
pip install pyvista
```

---

## 📖 Next Steps

### View 3D Volumes Interactively
```bash
python src/view_3d_mri.py results/3d_reconstruction/<name>/volumes/<name>_brain_3d.nii.gz
```

### Create Custom Visualizations
```python
from advanced_3d_visualizer import Advanced3DVisualizer
import nibabel as nib

viz = Advanced3DVisualizer()
brain = nib.load('brain_3d.nii.gz').get_fdata()
tumor = nib.load('tumor_mask_3d.nii.gz').get_fdata().astype(bool)

viz.create_multi_view_slices(brain, tumor)
viz.render_3d_mesh(tumor, color='blue', smooth=True)
```

### Run Examples
```bash
python examples/example_3d_reconstruction.py
```

### Read Full Documentation
See `docs/3D_RECONSTRUCTION_GUIDE.md` for:
- Detailed architecture explanation
- Advanced customization options
- API reference
- Performance tuning

---

## 💡 Tips

1. **Best Input Images**: Use axial MRI slices with good contrast
2. **Tumor Visibility**: Works best with contrast-enhanced tumors
3. **Resolution**: Higher input resolution = better reconstruction
4. **Speed vs Quality**: Use `--num-slices 32` for speed, `128` for quality
5. **GPU**: 3-5x faster with CUDA-enabled GPU

---

## ⚠️ Important Notes

- This is a **research tool** for visualization and education
- **NOT validated** for clinical diagnosis or treatment
- Always consult medical professionals for healthcare decisions
- Results are **approximations** from single 2D slice

---

## 🆘 Need Help?

- **Documentation**: `docs/3D_RECONSTRUCTION_GUIDE.md`
- **Examples**: `examples/example_3d_reconstruction.py`
- **Issues**: Check existing code or create new issue

---

**Happy Reconstructing! 🧠✨**

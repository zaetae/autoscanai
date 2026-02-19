# How to View 3D Reconstruction Results

## 📁 Quick Access - Open Results Folder

```bash
# Open the results folder in Finder
open results/demo_test
```

Then browse through each image folder and double-click the PNG files.

---

## 🎨 Method 1: View Static Visualizations (Easiest)

The system automatically creates PNG images that you can open with any image viewer.

### Multi-View Slices
Shows brain from 3 anatomical angles (axial, sagittal, coronal):
```bash
open results/demo_test/Te-me_0304/Te-me_0304_multiview.png
open results/demo_test/Te-me_0106/Te-me_0106_multiview.png
open results/demo_test/glioma\ \(2\)/glioma\ \(2\)_multiview.png
```

### Complete Pipeline Overview
Shows the entire reconstruction process with statistics:
```bash
open results/demo_test/Te-me_0304/Te-me_0304_pipeline.png
open results/demo_test/Te-me_0106/Te-me_0106_pipeline.png
open results/demo_test/glioma\ \(2\)/glioma\ \(2\)_pipeline.png
```

### Depth Maps
Shows the estimated depth information:
```bash
open results/demo_test/Te-me_0304/Te-me_0304_depth_map.png
```

---

## 🔍 Method 2: Interactive 3D Volume Viewer

Scroll through the 3D volume slice by slice using the built-in viewer:

### View Brain Volume
```bash
python src/view_3d_mri.py results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz
```

### View Tumor Mask
```bash
python src/view_3d_mri.py results/demo_test/Te-me_0304/Te-me_0304_tumor_mask_3d.nii.gz
```

**Controls:**
- Use mouse scroll wheel or arrow keys to navigate through slices
- Close the window when done

---

## 🎬 Method 3: Create Rotating 3D Animation

Generate a GIF animation of the 3D tumor rotating:

```bash
python src/advanced_3d_visualizer.py \
    --volume results/demo_test/Te-me_0304/Te-me_0304_tumor_mask_3d.nii.gz \
    --output results/demo_test/Te-me_0304/tumor_rotation.gif \
    --create-gif
```

Then view the GIF:
```bash
open results/demo_test/Te-me_0304/tumor_rotation.gif
```

---

## 🎯 Method 4: Professional 3D Software

The NIfTI files (.nii.gz) can be opened in professional medical imaging software:

### Free Software Options

#### 1. **ITK-SNAP** (Recommended)
- Download: http://www.itksnap.org/
- Features: 3D visualization, segmentation, measurements
- Usage: File → Open Image → Select .nii.gz file

#### 2. **3D Slicer**
- Download: https://www.slicer.org/
- Features: Advanced 3D rendering, volume rendering, measurements
- Usage: File → Add Data → Select .nii.gz file

#### 3. **MRIcroGL**
- Download: https://www.nitrc.org/projects/mricrogl
- Features: Fast 3D rendering, multiple views
- Usage: Drag and drop .nii.gz file

#### 4. **FSLeyes**
- Download: https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/FSLeyes
- Features: Medical imaging viewer, part of FSL toolkit
- Usage: File → Add from file → Select .nii.gz file

---

## 🖼️ Method 5: Export 3D Meshes

Export the tumor as a 3D mesh for use in Blender, MeshLab, or 3D printing:

### Export to OBJ (for Blender)
```bash
python src/advanced_3d_visualizer.py \
    --volume results/demo_test/Te-me_0304/Te-me_0304_tumor_mask_3d.nii.gz \
    --output results/demo_test/Te-me_0304/tumor.obj \
    --export-mesh obj
```

### Export to STL (for 3D printing)
```bash
python src/advanced_3d_visualizer.py \
    --volume results/demo_test/Te-me_0304/Te-me_0304_tumor_mask_3d.nii.gz \
    --output results/demo_test/Te-me_0304/tumor.stl \
    --export-mesh stl
```

### View in Blender
1. Open Blender
2. File → Import → Wavefront (.obj)
3. Select the exported .obj file
4. Use Blender's 3D viewport to rotate, zoom, and render

---

## 🚀 Quick Commands Reference

### Open Everything at Once
```bash
# Open all visualizations for one image
open results/demo_test/Te-me_0304/*.png
```

### View All Images in Folder
```bash
# Open the entire results folder
open results/demo_test
```

### Interactive Viewer
```bash
# View brain volume
python src/view_3d_mri.py results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz

# View tumor mask
python src/view_3d_mri.py results/demo_test/Te-me_0304/Te-me_0304_tumor_mask_3d.nii.gz
```

---

## 📊 What Each File Shows

### `*_multiview.png`
- **Top row**: Brain structure in 3 anatomical views
- **Bottom row**: Same views with tumor overlay (red)
- **Views**: Axial (top-down), Sagittal (side), Coronal (front)

### `*_pipeline.png`
- **Top row**: Input image, depth map, 2D segmentation
- **Middle row**: 3D brain in 3 views
- **Bottom row**: 3D tumor in 3 views
- **Right side**: Detailed statistics panel

### `*_brain_3d.nii.gz`
- Full 3D brain volume (32 slices)
- Can be opened in medical imaging software
- Grayscale intensity values

### `*_tumor_mask_3d.nii.gz`
- 3D tumor segmentation mask (32 slices)
- Binary values (0 = no tumor, 1 = tumor)
- Can be overlaid on brain volume

---

## 💡 Tips

### Best for Quick Preview
```bash
# Just open the PNG files - they're already rendered!
open results/demo_test/Te-me_0304/*.png
```

### Best for Detailed Analysis
```bash
# Use the interactive viewer to scroll through slices
python src/view_3d_mri.py results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz
```

### Best for Presentations
```bash
# The pipeline.png shows everything in one figure
open results/demo_test/Te-me_0304/Te-me_0304_pipeline.png
```

### Best for 3D Manipulation
- Export to OBJ and open in Blender
- Or use professional software like 3D Slicer

---

## 🎓 Understanding the Views

### Axial View (XY plane)
- Looking down from the top of the head
- Most common MRI view
- Shows left/right and front/back

### Sagittal View (XZ plane)
- Looking from the side
- Shows front/back and top/bottom
- Like a profile view

### Coronal View (YZ plane)
- Looking from the front
- Shows left/right and top/bottom
- Like looking at someone's face

---

## 🔥 Pro Tips

### Compare Multiple Images
```bash
# Open all multiview images side by side
open results/demo_test/*/\*multiview.png
```

### Create a Montage
```bash
# Use ImageMagick to combine multiple views
montage results/demo_test/*/\*multiview.png \
    -geometry 800x600+10+10 \
    -tile 2x2 \
    combined_results.png
open combined_results.png
```

### Batch Process
```bash
# View all brain volumes one by one
for file in results/demo_test/*/\*brain_3d.nii.gz; do
    python src/view_3d_mri.py "$file"
done
```

---

## ❓ Troubleshooting

### "No module named 'nibabel'"
```bash
pip install nibabel
```

### "Cannot open .nii.gz file"
The file is compressed. Use medical imaging software or the Python viewer.

### "Image viewer not opening"
Try specifying the application:
```bash
open -a Preview results/demo_test/Te-me_0304/Te-me_0304_multiview.png
```

---

## 📚 Summary

**Easiest**: Just open the PNG files in Finder  
**Interactive**: Use `python src/view_3d_mri.py <file.nii.gz>`  
**Professional**: Use ITK-SNAP or 3D Slicer  
**3D Manipulation**: Export to OBJ and use Blender  

**Start here**: `open results/demo_test`

---

Enjoy exploring your 3D brain reconstructions! 🧠✨

# 🧠 Interactive 3D Brain Viewer Guide

## 🚀 Quick Start

### View Brain in 3D (Recommended)
```bash
python view_brain_3d.py results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz
```

This will open an interactive window where you can:
- **Rotate** the brain 360° by dragging with left mouse button
- **Zoom** in/out with scroll wheel
- **Pan** by dragging with right mouse button
- See the brain from **every angle**

---

## 🖱️ Mouse Controls

| Action | Control |
|--------|---------|
| **Rotate 360°** | Left Click + Drag |
| **Pan/Move** | Right Click + Drag |
| **Zoom In/Out** | Scroll Wheel |
| **Reset View** | Middle Click |

---

## ⌨️ Keyboard Shortcuts

| Key | Action |
|-----|--------|
| **'r'** | Reset camera to default view |
| **'s'** | Save screenshot (PNG) |
| **'w'** | Toggle wireframe mode |
| **'u'** | Toggle surface/points |
| **'q'** | Quit viewer |

---

## 📋 View Different Images

### Image 1: Te-me_0304
```bash
python view_brain_3d.py results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz
```

### Image 2: Te-me_0106
```bash
python view_brain_3d.py results/demo_test/Te-me_0106/Te-me_0106_brain_3d.nii.gz
```

### Image 3: Glioma
```bash
python view_brain_3d.py "results/demo_test/glioma (2)/glioma (2)_brain_3d.nii.gz"
```

---

## 🎨 Customization Options

### Change Brain Detail Level
```bash
# More detail (lower threshold)
python view_brain_3d.py results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz --threshold 20

# Less detail (higher threshold)
python view_brain_3d.py results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz --threshold 40
```

### Change Brain Opacity
```bash
# Semi-transparent
python view_brain_3d.py results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz --brain-opacity 0.5

# Fully opaque
python view_brain_3d.py results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz --brain-opacity 1.0
```

### Change Brain Color
```bash
# Pink brain
python view_brain_3d.py results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz --brain-color pink

# Blue brain
python view_brain_3d.py results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz --brain-color lightblue

# Gray brain (realistic)
python view_brain_3d.py results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz --brain-color gray
```

---

## 🔴 View Brain + Tumor Together

```bash
python view_brain_3d.py \
    results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz \
    --tumor results/demo_test/Te-me_0304/Te-me_0304_tumor_mask_3d.nii.gz \
    --brain-opacity 0.3
```

This shows:
- **Beige brain** (semi-transparent)
- **Red tumor** (fully visible inside)

---

## 💡 Tips for Best Viewing

### 1. Start with Brain Only
```bash
python view_brain_3d.py results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz
```

### 2. Rotate Slowly
- Click and drag **slowly** with left mouse button
- Watch how the brain structure changes from different angles

### 3. Zoom In for Details
- Scroll wheel to zoom in
- Look at the brain surface details

### 4. Try Different Thresholds
```bash
# Try threshold 20, 25, 30, 35, 40
python view_brain_3d.py results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz --threshold 25
```

### 5. Save Screenshots
- Press **'s'** to save what you see
- Screenshots saved in current directory

---

## 🎬 What You'll See

The viewer will show:

1. **3D Brain Structure**
   - Realistic brain shape
   - Surface details
   - Proper depth and volume

2. **Interactive Controls**
   - Instructions on the left side
   - Coordinate axes (X, Y, Z)
   - Smooth rotation

3. **Professional Rendering**
   - Proper lighting
   - Smooth shading
   - Specular highlights

---

## ⚠️ About the Tumor Detection

**Note**: The tumor detection currently shows large areas because the neural networks are **not yet trained**. 

When you train the networks on real MRI data:
- Tumor detection will be **accurate**
- Only actual tumor regions will be highlighted
- 3D tumor will have **realistic shape and size**

For now, focus on viewing the **brain structure** which looks great!

---

## 🔧 Troubleshooting

### "No module named 'pyvista'"
```bash
pip install pyvista
```

### "Viewer window doesn't open"
Make sure you're running from terminal, not in background.

### "Brain looks flat"
Try adjusting the threshold:
```bash
python view_brain_3d.py <file> --threshold 25
```

### "Too much detail / Too slow"
Increase threshold for faster rendering:
```bash
python view_brain_3d.py <file> --threshold 40
```

---

## 📸 Save Your Views

1. Rotate to desired angle
2. Press **'s'** key
3. Screenshot saved as `screenshot.png`

---

## 🎯 Recommended Commands

### Best Overall View
```bash
python view_brain_3d.py results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz --threshold 25
```

### High Detail View
```bash
python view_brain_3d.py results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz --threshold 20
```

### Fast Preview
```bash
python view_brain_3d.py results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz --threshold 35
```

---

## 🌟 Pro Tips

1. **Rotate Continuously**: Hold left mouse button and drag in circles to see full 360° rotation

2. **Zoom to Specific Area**: Zoom in, then pan to explore specific brain regions

3. **Compare Views**: Open multiple viewers side-by-side for different images

4. **Save Multiple Angles**: Rotate to different angles and press 's' each time

5. **Wireframe Mode**: Press 'w' to see the mesh structure

---

## 📚 Summary

**To view your 3D brain that you can rotate:**

```bash
python view_brain_3d.py results/demo_test/Te-me_0304/Te-me_0304_brain_3d.nii.gz
```

Then:
- **Drag with left mouse** to rotate 360°
- **Scroll wheel** to zoom
- **Right drag** to pan
- **Press 's'** to screenshot
- **Press 'q'** to quit

**Enjoy exploring your 3D brain reconstruction!** 🧠✨

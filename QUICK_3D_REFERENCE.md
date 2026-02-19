# Quick 3D Visualization Reference

## 🚀 Commands

### Streamlit App
```bash
streamlit run notebooks/app.py
```

### CLI - Basic
```bash
python src/run_photorealistic_sim.py <image_path>
```

### CLI - Full
```bash
python src/run_photorealistic_sim.py <image_path> \
    --model models/autoscanai_resnet18_best.pth \
    --out results/3d/photorealistic_sim \
    --resolution 160
```

---

## 📊 Two Modes

### 1. Reference 3D
- **What:** Atlas + inferred tumor from 2D
- **Output:** `results/3d/reference_from_2d/`
- **Use:** Scientific reference

### 2. Photorealistic Simulation
- **What:** Synthetic educational simulation
- **Output:** `results/3d/photorealistic_sim/`
- **Use:** Education & demonstration

---

## 🎯 Confidence → Tumor Size

| Confidence | Size |
|------------|------|
| < 0.6 | Small |
| 0.6 - 0.8 | Medium |
| ≥ 0.8 | Large |

---

## ⚠️ Disclaimers

**Both modes:** NOT patient-specific reconstruction

**Photorealistic:** Synthetic simulation for education only

---

## 📁 Output Files

**Photorealistic:**
- `brain_tumor_photorealistic.png` (6 views)
- `brain_tumor_rotating.gif` (360° rotation)
- `simulation_metadata.txt` (metadata + disclaimer)

**Reference:**
- `tumor_mask/` (GradCAM masks)
- `volumes/` (NIfTI files)
- `renders/` (3D renders)

---

## ✅ Quick Test

```bash
# Test CLI
python src/run_photorealistic_sim.py uploads/BT-MRI_Test_GL_2.jpg

# Test Streamlit
streamlit run notebooks/app.py
# Upload image → Select mode → Generate
```

---

**Docs:** See `3D_INTEGRATION_GUIDE.md` for full details

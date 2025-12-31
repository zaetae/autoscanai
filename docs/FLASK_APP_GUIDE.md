# 🌐 AutoScanAI Flask Web Application Guide

Complete guide for running the AutoScanAI web application with the integrated AutoScanOrchestrator.

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Install Python dependencies
pip install -r requirements.txt

# Install diffusion backend (optional, for demo mode)
pip install diffusers transformers accelerate safetensors
```

### 2. Start the Flask Server

```bash
python app.py
```

The server will start on `http://localhost:5001`

### 3. Open in Browser

Navigate to: **http://localhost:5001**

You'll see the AutoScanAI upload interface.

---

## 📋 Features

### Core Capabilities

- **ResNet-50 Primary Segmentation** - Always used, proven CNN architecture
- **Optional MedSAM Refinement** - Improved tumor boundary detection
- **Dual Volume Backends**:
  - **Heuristic (Default)** - Fast, deterministic, depth-based
  - **Diffusion (Demo)** - Synthetic AI-generated slices (clearly labeled)
- **3D Mesh Export** - OBJ format for 3D visualization
- **NIfTI Export** - Medical imaging standard format
- **Explainability** - GradCAM attention maps, bbox provenance

### Safety Features

- ⚠️ **Prominent Disclaimers** - "Research/visualization only, not for diagnosis"
- 🔴 **Synthetic Volume Warnings** - Clear labeling when diffusion is used
- 🛡️ **Graceful Fallbacks**:
  - MedSAM fails → ResNet-50 segmentation
  - Diffusion unavailable → Heuristic backend
  - GPU unavailable → CPU processing
- 📊 **Full Transparency** - Model info, processing time, device used

---

## 🎨 Web Interface

### Upload Page

**Options Available:**

1. **File Upload** - JPG or PNG brain MRI image
2. **Use MedSAM** - Checkbox for better tumor boundaries (slower)
3. **3D Mode** - Dropdown:
   - Fast (Heuristic) - Recommended
   - Demo (Diffusion) - Synthetic, for visualization only
4. **Number of Slices** - 4-32 slices (default: 16)
5. **Export Meshes** - Checkbox to generate OBJ files

### Results Display

After processing, you'll see:

- **Status** - Success/Partial/Failed
- **Warnings** - Any degraded modes or issues
- **Model Information**:
  - Primary Model: ResNet-50
  - Segmentation Source: resnet50 or medsam
  - Volume Backend: heuristic or diffusion
  - Device Used: cpu or cuda
  - Processing Time
- **Visualizations**:
  - Original uploaded image
  - Tumor mask overlay
  - GradCAM attention map (shows where AI is looking)
  - Depth map
- **Download Links**:
  - Brain 3D volume (NIfTI)
  - Tumor 3D volume (NIfTI)
  - Brain mesh (OBJ)
  - Tumor mesh (OBJ)
  - Diffusion metadata (JSON, if diffusion used)

---

## 🔌 API Endpoint

### POST /api/analyze

Analyze an MRI scan and return structured results.

**Endpoint:** `http://localhost:5001/api/analyze`

**Method:** `POST`

**Content-Type:** `multipart/form-data`

**Parameters:**

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `file` | File | Yes | - | MRI image (JPG/PNG) |
| `use_medsam` | Boolean | No | false | Enable MedSAM refinement |
| `medsam_model_id` | String | No | wanglab/medsam-vit-base | HuggingFace model ID |
| `volume_backend` | String | No | heuristic | heuristic or diffusion |
| `diffusion_model_id` | String | No | hf-internal-testing/tiny-stable-diffusion-pipe | HuggingFace model ID |
| `num_slices` | Integer | No | 16 | Number of 3D slices (4-32) |
| `export_meshes` | Boolean | No | true | Generate OBJ mesh files |

**Response Format:**

```json
{
  "status": "success",
  "warnings": [],
  "disclaimer": "⚠️ RESEARCH/VISUALIZATION ONLY - NOT FOR CLINICAL DIAGNOSIS",
  "model_info": {
    "primary_model": "ResNet-50",
    "primary_checkpoint": "ResNet-50",
    "medsam_used": false,
    "diffusion_used": false,
    "refinement": null,
    "volume_backend": "heuristic"
  },
  "explainability": {
    "bbox_source": "gradcam",
    "segmentation_source": "resnet50",
    "volume_source": "heuristic"
  },
  "performance": {
    "inference_time_ms": 45230.5,
    "device_used": "cpu"
  },
  "outputs": {
    "uploaded_image": "/static/uploads/scan_1735639200.jpg",
    "tumor_mask_2d": "/static/results/scan_1735639200/tumor_mask_2d.png",
    "gradcam_heatmap": "/static/results/scan_1735639200/gradcam_heatmap.png",
    "depth_map": "/static/results/scan_1735639200/depth_map.png",
    "brain_nii": "/static/results/scan_1735639200/scan_brain_3d.nii.gz",
    "tumor_nii": "/static/results/scan_1735639200/scan_tumor_3d.nii.gz",
    "brain_mesh": "/static/results/scan_1735639200/scan_brain.obj",
    "tumor_mesh": "/static/results/scan_1735639200/scan_tumor.obj"
  },
  "scan_id": "scan_1735639200"
}
```

---

## 🧪 Testing the API

### Using the Test Script

```bash
# Run all tests
./scripts/test_api.sh

# Run with custom port
./scripts/test_api.sh 5001
```

### Manual cURL Examples

**Test 1: Basic Analysis (ResNet-50 + Heuristic)**

```bash
curl -X POST http://localhost:5001/api/analyze \
  -F "file=@uploads/BT-MRI_Test_GL_2.jpg" \
  -F "use_medsam=false" \
  -F "volume_backend=heuristic" \
  -F "num_slices=8" \
  -F "export_meshes=true" \
  | python3 -m json.tool
```

**Test 2: Advanced Analysis (ResNet-50 + MedSAM + Heuristic)**

```bash
curl -X POST http://localhost:5001/api/analyze \
  -F "file=@uploads/BT-MRI_Test_GL_2.jpg" \
  -F "use_medsam=true" \
  -F "medsam_model_id=wanglab/medsam-vit-base" \
  -F "volume_backend=heuristic" \
  -F "num_slices=16" \
  -F "export_meshes=true" \
  | python3 -m json.tool
```

**Test 3: Diffusion Demo (SYNTHETIC VOLUME)**

```bash
curl -X POST http://localhost:5001/api/analyze \
  -F "file=@uploads/BT-MRI_Test_GL_2.jpg" \
  -F "use_medsam=false" \
  -F "volume_backend=diffusion" \
  -F "diffusion_model_id=hf-internal-testing/tiny-stable-diffusion-pipe" \
  -F "num_slices=4" \
  -F "export_meshes=true" \
  | python3 -m json.tool
```

**Expected Output:**

All responses should include:
- `"primary_model": "ResNet-50"` - Confirms ResNet-50 is used
- `"status": "success"` or `"partial"` - Processing completed
- `warnings` array - Lists any degraded modes
- `outputs` object - URLs to all generated files

For diffusion test:
- `"synthetic_volume": true` - Clearly marked
- Warning about synthetic data in `warnings` array

---

## 📁 File Structure

```
AutoScanAI/
├── app.py                          # Flask application entry point
├── src/
│   ├── app_orchestrator.py         # Single entry point for all processing
│   ├── brain_3d_reconstructor.py   # Core reconstruction logic
│   ├── medsam_segmenter.py         # MedSAM integration
│   ├── diffusion_slice_generator.py # Diffusion backend
│   └── ...
├── templates/
│   ├── analyze.html                # Main upload interface
│   └── index.html                  # Legacy 3D viewer
├── static/
│   ├── uploads/                    # User uploaded images (gitignored)
│   └── results/                    # Generated outputs (gitignored)
├── scripts/
│   └── test_api.sh                 # API test script
└── docs/
    ├── FLASK_APP_GUIDE.md          # This file
    ├── RESNET50_VALIDATION_AND_APP_ARCHITECTURE.md
    └── USER_GUIDE_NON_TECHNICAL.md
```

---

## 🔒 Security & Privacy

### Data Handling

- **Local Processing** - All processing happens on your machine
- **No External Uploads** - Images are not sent to external servers
- **Temporary Storage** - Uploads saved to `static/uploads/`
- **Results Storage** - Outputs saved to `static/results/`
- **Gitignored** - All uploads and results are excluded from version control

### File Validation

- **Extension Check** - Only JPG, PNG allowed
- **Size Limit** - 16MB maximum file size
- **Secure Filenames** - Uses `secure_filename()` to prevent path traversal
- **Unique Names** - Timestamps prevent file collisions

---

## ⚠️ Important Disclaimers

### Medical Disclaimer

**AutoScanAI is NOT:**
- ❌ FDA-approved
- ❌ CE-marked
- ❌ Validated for clinical use
- ❌ A substitute for professional medical advice

**AutoScanAI IS:**
- ✅ A research and educational tool
- ✅ For visualization and demonstration purposes
- ✅ Useful for understanding AI in medical imaging
- ✅ Suitable for academic presentations

### Synthetic Volume Warning

When using **Diffusion Mode**:

🔴 **CRITICAL:** The 3D volume is **SYNTHETIC** (artificially generated by AI)

- The AI "imagines" what adjacent slices might look like
- It's based on patterns learned from other brain scans
- It's **NOT** a real MRI scan
- It's for **visualization and demonstration ONLY**

**DO NOT:**
- Use synthetic volumes for diagnosis
- Make treatment decisions based on them
- Share them as real medical data
- Rely on them for measurements

**DO:**
- Use them for educational purposes
- Understand they're approximations
- Always note they're synthetic in presentations
- Prefer heuristic mode for serious analysis

---

## 🐛 Troubleshooting

### Common Issues

**Issue: "Model failed to load"**

**Solution:**
- Check internet connection (first-time model download)
- Verify disk space available
- Check Python dependencies installed
- Try restarting the app

**Issue: "Processing takes too long"**

**Solution:**
- Reduce `num_slices` (try 8 instead of 16)
- Use heuristic instead of diffusion
- Disable MedSAM refinement
- Check if GPU is available (much faster)

**Issue: "File not found" error**

**Solution:**
- Ensure image file exists
- Use absolute path or correct relative path
- Check file permissions
- Verify file extension is .jpg or .png

**Issue: "Results look incorrect"**

**Solution:**
- Check input image quality
- Verify MRI is brain scan (not other body part)
- Try different preprocessing
- Consult documentation for supported formats

### Performance Tips

**For Faster Processing:**
- Use GPU if available (10x faster)
- Reduce number of slices
- Use heuristic backend (not diffusion)
- Disable mesh export if not needed
- Keep MedSAM disabled for quick tests

**For Better Quality:**
- Enable MedSAM for unclear boundaries
- Use more slices (16-32)
- Use heuristic backend (deterministic)
- Export meshes for 3D visualization

---

## 🔧 Configuration

### Environment Variables

```bash
# Optional: Set device explicitly
export AUTOSCAN_DEVICE=cuda  # or cpu

# Optional: Set model cache directory
export TRANSFORMERS_CACHE=/path/to/cache
```

### Flask Configuration

Edit `app.py` to customize:

```python
# Change port
app.run(debug=True, host='127.0.0.1', port=5001)

# Change upload size limit
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # 32MB

# Change upload/results directories
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULTS_FOLDER'] = 'static/results'
```

---

## 📊 Performance Benchmarks

### Typical Processing Times

| Configuration | Device | Time |
|---------------|--------|------|
| Basic (ResNet-50, 8 slices) | CPU | 30-60s |
| Basic (ResNet-50, 8 slices) | GPU | 5-10s |
| Advanced (+ MedSAM, 16 slices) | CPU | 1-2min |
| Advanced (+ MedSAM, 16 slices) | GPU | 15-30s |
| Diffusion (4 slices) | CPU | 20min |
| Diffusion (4 slices) | GPU | 2-3min |

### Memory Requirements

| Component | CPU RAM | GPU VRAM |
|-----------|---------|----------|
| ResNet-50 | ~100MB | ~200MB |
| MedSAM | ~300MB | ~500MB |
| Diffusion (tiny) | ~50MB | ~100MB |
| Total (Basic) | ~500MB | ~1GB |
| Total (Advanced) | ~1GB | ~2GB |

---

## 🎓 Educational Use

### For Students

**Learning Objectives:**
- Understand how AI analyzes medical images
- Learn about ResNet-50 CNN architecture
- Explore 3D reconstruction techniques
- Practice interpreting AI outputs

**Suggested Activities:**
1. Compare ResNet-50 vs MedSAM results
2. Test different MRI slices from same patient
3. Analyze how tumor size affects detection
4. Explore 3D models from multiple angles

### For Researchers

**Research Applications:**
- Rapid prototyping of segmentation algorithms
- Visualization for presentations
- Educational demonstrations
- Baseline comparisons

**Data Collection:**
- Export results in standard formats (NIfTI, OBJ)
- Save metadata for analysis
- Track processing parameters
- Compare different AI models

### For Educators

**Teaching Points:**
- AI in healthcare
- Medical image analysis
- 3D reconstruction techniques
- Limitations of AI systems

**Demo Scenarios:**
1. Show how AI detects tumors
2. Explain attention mechanisms (GradCAM)
3. Demonstrate 3D visualization benefits
4. Discuss AI limitations and ethics

---

## 📚 Additional Resources

### Documentation

- **Technical Architecture**: `docs/RESNET50_VALIDATION_AND_APP_ARCHITECTURE.md`
- **User Guide**: `docs/USER_GUIDE_NON_TECHNICAL.md`
- **3D Reconstruction**: `docs/3D_RECONSTRUCTION_GUIDE.md`
- **App Integration**: `docs/APP_INTEGRATION_SUMMARY.md`

### Code Examples

- **API Usage**: `scripts/test_api.sh`
- **Orchestrator Examples**: `src/app_orchestrator.py` (bottom of file)
- **Full Pipeline**: `src/reconstruct_3d_pipeline.py`

### Support

- **GitHub Issues**: Report bugs and request features
- **Discussions**: Ask questions and share experiences
- **Documentation**: Comprehensive guides in `docs/`

---

## ✅ Verification Checklist

Before deploying or presenting:

- [ ] Flask app starts without errors
- [ ] Can access http://localhost:5001
- [ ] Upload form displays correctly
- [ ] Can upload and analyze an image
- [ ] API returns JSON with ResNet-50 in model_info
- [ ] Output files are accessible via URLs
- [ ] Disclaimers are prominently displayed
- [ ] Warnings appear for degraded modes
- [ ] Diffusion mode shows synthetic volume warning
- [ ] Test script runs successfully
- [ ] No artifacts committed to git

---

## 🚀 Next Steps

1. **Start the app**: `python app.py`
2. **Open browser**: http://localhost:5001
3. **Upload an MRI**: Use test image or your own
4. **Choose options**: Try basic mode first
5. **View results**: Check outputs and download files
6. **Test API**: Run `./scripts/test_api.sh`
7. **Read docs**: Explore `docs/` for more details

---

**Version:** 1.0  
**Last Updated:** 2025-12-31  
**Status:** Production Ready  

**Remember: AutoScanAI is a research and educational tool. Always consult healthcare professionals for medical decisions.**

# 🌐 Flask Web App - Live Testing Guide

**Status:** ✅ Server is running!  
**URL:** http://localhost:5001  
**Started:** December 20, 2024, 9:43 PM

---

## 🚀 Quick Start

### The web app is now live and ready to use!

**Access the app:**
1. Click the browser preview link above, OR
2. Open your browser to: **http://localhost:5001**

---

## 🎯 How to Test the App

### Step 1: Upload an MRI Image

**Option A: Drag & Drop**
1. Open the web app in your browser
2. Drag an MRI image file onto the upload box
3. The file name will appear when selected

**Option B: Click to Browse**
1. Click on the upload box
2. Select an MRI image from your computer
3. Supported formats: JPG, PNG (max 16MB)

**Test Images Available:**
- `data/Testing_noisy/meningioma/Te-me_0094.jpg`
- `data/maxwell_brain_tumor/multi_class_dataset/glioma/Orvile_glioma_882.jpg`
- Any image from `data/Testing_noisy/meningioma/`

---

### Step 2: Click "Upload and Reconstruct 3D"

**What happens:**
1. ⏳ Loading screen appears (10-30 seconds)
2. 🧠 Server processes the image:
   - Creates synthetic brain atlas
   - Aligns to your MRI slice
   - Generates 3D volume
   - Extracts mesh data
3. ✅ Results appear automatically

---

### Step 3: Interact with the 3D Brain

**Mouse Controls:**
- **Rotate:** Left click + drag
- **Zoom:** Scroll wheel
- **Pan:** Right click + drag

**What you'll see:**
- 🧠 Interactive 3D brain mesh
- 📊 Vertex and face count statistics
- 🎨 Smooth lighting and shading
- 🖼️ Overview image showing multiple views

---

## 🎨 What the App Shows

### Main Interface

**Upload Section:**
- Large drag-and-drop area
- File selection button
- Upload button (enabled after file selection)

**Loading State:**
- Animated spinner
- "Creating 3D Brain..." message
- Estimated time: 10-30 seconds

**Results Section:**
- **3D Viewer:** Interactive WebGL canvas with Three.js
- **Controls Overlay:** Mouse control instructions
- **Stats Panel:** Mesh statistics (vertices, faces)
- **Overview Image:** Multi-view reconstruction visualization
- **Download Section:** Option to upload another image

---

## 🧪 Test Scenarios

### Test 1: Basic Upload (Meningioma)
```
1. Upload: data/Testing_noisy/meningioma/Te-me_0094.jpg
2. Wait: ~10 seconds
3. Expected: 3D brain with ~50k vertices
4. Interact: Rotate and zoom the brain
```

### Test 2: Larger Image (Glioma)
```
1. Upload: data/maxwell_brain_tumor/multi_class_dataset/glioma/Orvile_glioma_882.jpg
2. Wait: ~15 seconds (larger image)
3. Expected: Higher resolution 3D brain
4. Interact: Smooth rotation despite more vertices
```

### Test 3: Multiple Uploads
```
1. Upload first image
2. View 3D result
3. Click "Upload Another Image"
4. Upload different image
5. Verify: New 3D brain replaces old one
```

---

## 🔍 What to Check

### Visual Quality
- ✅ Brain should look smooth and realistic
- ✅ No jagged edges or artifacts
- ✅ Proper lighting (not too dark/bright)
- ✅ Tan/beige color (brain tissue)

### Interaction
- ✅ Rotation should be smooth
- ✅ Zoom should work in both directions
- ✅ Pan should move the brain
- ✅ No lag or stuttering

### UI/UX
- ✅ Upload box highlights on drag-over
- ✅ Loading spinner appears during processing
- ✅ Error messages clear if something fails
- ✅ Stats update with correct numbers
- ✅ Overview image loads properly

---

## 📊 Expected Performance

### Processing Times
- **Small images (224×224):** ~10 seconds
- **Large images (512×512):** ~15 seconds
- **Atlas creation:** ~5 seconds
- **Mesh extraction:** ~5 seconds

### Output Quality
- **Vertices:** 10k-50k (optimized for web)
- **Faces:** 20k-100k
- **Frame rate:** 60 FPS (smooth rotation)
- **File size:** ~5-20 MB (NIfTI + PNG)

---

## 🎯 Success Criteria

### ✅ Test Passes If:
1. Upload works (drag & drop or click)
2. Processing completes without errors
3. 3D brain appears in viewer
4. Mouse controls work smoothly
5. Stats show correct numbers
6. Overview image displays
7. Can upload another image

### ❌ Test Fails If:
- Upload button doesn't enable
- Processing hangs or times out
- 3D viewer shows black screen
- Mouse controls don't work
- Browser console shows errors
- Server crashes

---

## 🐛 Troubleshooting

### Issue: "No file uploaded" error
**Solution:** Make sure to select a file before clicking upload

### Issue: "Invalid file type" error
**Solution:** Use JPG or PNG files only (not DICOM or NIfTI)

### Issue: Black screen in 3D viewer
**Solution:** 
1. Check browser console (F12) for errors
2. Verify WebGL is supported (visit: https://get.webgl.org/)
3. Try a different browser (Chrome recommended)

### Issue: Processing takes too long
**Solution:**
1. Wait at least 30 seconds
2. Check server terminal for errors
3. Try a smaller image

### Issue: Server not responding
**Solution:**
1. Check if server is still running: `curl http://localhost:5001`
2. Restart server: `python app.py`
3. Check port 5001 is not in use

---

## 🔧 Technical Details

### Backend (Flask)
- **Route:** `/upload` (POST)
- **Processing:** Atlas-based 3D reconstruction
- **Atlas size:** 128×128×128 (faster for web)
- **Mesh extraction:** Marching cubes algorithm
- **Decimation:** Max 50k vertices for web performance

### Frontend (Three.js)
- **Renderer:** WebGL with antialiasing
- **Camera:** Perspective (75° FOV)
- **Controls:** OrbitControls
- **Lighting:** Ambient + 2 directional lights
- **Material:** Phong (shininess: 30)

### Data Flow
```
1. User uploads image
2. Flask receives file
3. Save to uploads/ folder
4. Run atlas_brain_3d.py
5. Extract mesh with marching_cubes
6. Decimate to 50k vertices
7. Normalize coordinates (-1 to 1)
8. Send JSON to browser
9. Three.js creates BufferGeometry
10. Render interactive 3D scene
```

---

## 📁 Files Generated

**Server-side:**
```
uploads/
└── <filename>.jpg          # Uploaded image

static/outputs/<filename>/
├── brain_3d_atlas.nii.gz   # 3D volume
└── reconstruction_overview.png  # Visualization
```

**Client-side:**
- Mesh data in browser memory (vertices, faces)
- No files downloaded automatically

---

## 🎨 Customization Options

### Change Brain Color
Edit `templates/index.html` line 424:
```javascript
color: 0xf5deb3,  // Current: tan/beige
// Try: 0xcccccc (gray), 0xffc0cb (pink), 0x87ceeb (blue)
```

### Change Background Color
Edit `templates/index.html` line 380:
```javascript
scene.background = new THREE.Color(0x1a1a1a);  // Current: dark gray
// Try: 0x000000 (black), 0xffffff (white), 0x87ceeb (sky blue)
```

### Adjust Atlas Size (Speed vs Quality)
Edit `app.py` line 129:
```python
atlas_size=128  # Current: fast
# Try: 64 (faster), 256 (higher quality)
```

---

## 📊 Browser Compatibility

### ✅ Fully Supported
- Chrome 90+
- Firefox 88+
- Safari 14+
- Edge 90+

### ⚠️ Partial Support
- Chrome 80-89 (may be slower)
- Firefox 78-87 (may be slower)
- Safari 13 (limited WebGL features)

### ❌ Not Supported
- Internet Explorer (no WebGL 2.0)
- Very old browsers (< 2019)

---

## 🚀 Performance Tips

### For Faster Processing
1. Use smaller images (224×224 recommended)
2. Reduce atlas size to 64 or 96
3. Disable debug mode in production

### For Better Quality
1. Use larger images (512×512)
2. Increase atlas size to 256
3. Reduce mesh decimation threshold

### For Smoother Interaction
1. Use Chrome (best WebGL performance)
2. Close other browser tabs
3. Enable hardware acceleration
4. Use dedicated GPU if available

---

## 📈 Monitoring

### Check Server Status
```bash
# Is server running?
curl http://localhost:5001

# Check server logs
tail -f nohup.out  # if running in background

# Check port usage
lsof -i :5001
```

### Check Browser Console
1. Open browser DevTools (F12)
2. Go to Console tab
3. Look for errors (red text)
4. Check Network tab for failed requests

---

## 🎉 Success Indicators

### You'll know it's working when:
1. ✅ Upload box responds to drag-over
2. ✅ File name appears after selection
3. ✅ Upload button becomes active
4. ✅ Loading spinner appears
5. ✅ Progress message shows
6. ✅ 3D brain appears smoothly
7. ✅ Mouse controls work immediately
8. ✅ Stats show realistic numbers
9. ✅ Overview image loads
10. ✅ No errors in console

---

## 📞 Quick Commands

### Start Server
```bash
python app.py
```

### Stop Server
```bash
# Press Ctrl+C in terminal
# Or find and kill process:
lsof -ti:5001 | xargs kill -9
```

### Test Upload Endpoint
```bash
curl -X POST -F "file=@data/Testing_noisy/meningioma/Te-me_0094.jpg" \
     http://localhost:5001/upload
```

### View Server Logs
```bash
# If running in foreground: see terminal
# If running in background:
tail -f nohup.out
```

---

## 🎯 Next Steps

### After Testing
1. ✅ Verify all features work
2. ✅ Test with multiple images
3. ✅ Check performance on different browsers
4. ✅ Note any issues or improvements
5. ✅ Share with others for feedback

### For Production
1. Disable debug mode (`debug=False`)
2. Use production WSGI server (gunicorn)
3. Add HTTPS support
4. Implement user authentication
5. Add rate limiting
6. Set up monitoring/logging
7. Deploy to cloud (Heroku, AWS, etc.)

---

**Happy Testing!** 🧠✨

**Server Status:** ✅ RUNNING  
**URL:** http://localhost:5001  
**Ready for:** Upload and 3D visualization

---

**Last Updated:** December 20, 2024, 9:45 PM  
**Test Status:** Ready to begin

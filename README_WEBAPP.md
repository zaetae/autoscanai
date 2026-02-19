# 🌐 3D Brain Reconstruction Web App

## 🚀 Quick Start (3 Steps)

### 1. Install Flask
```bash
pip install Flask
```

### 2. Start the Server
```bash
python app.py
```

### 3. Open in Browser
```
http://localhost:5000
```

---

## 🎯 What It Does

Upload an MRI image → Get interactive 3D brain in your browser!

### Features:
- ✅ **Drag & drop** MRI images
- ✅ **Automatic 3D reconstruction** (10-30 seconds)
- ✅ **Interactive viewer** - rotate, zoom, explore
- ✅ **Browser-based** - no software to install
- ✅ **Download results** - NIfTI files and images

---

## 📸 How to Use

1. **Start server:** `python app.py`
2. **Open browser:** http://localhost:5000
3. **Upload MRI:** Drag & drop or click to browse
4. **Wait:** 10-30 seconds for processing
5. **Explore:** Rotate 3D brain with mouse
6. **Download:** Get files if needed

---

## 🖱️ 3D Viewer Controls

| Action | How To |
|--------|--------|
| **Rotate** | Left Click + Drag |
| **Zoom** | Scroll Wheel |
| **Pan** | Right Click + Drag |

---

## 📁 File Structure

```
AutoScanAI/
├── app.py                  # Flask server
├── templates/
│   └── index.html         # Web interface
├── uploads/               # Uploaded images
├── static/outputs/        # Generated 3D brains
└── src/
    └── atlas_brain_3d.py  # 3D reconstruction
```

---

## 🔧 Configuration

### Change Processing Speed:
Edit `app.py`, line 86:
```python
atlas_size=128  # Lower = faster (64, 128, 256)
```

### Change Brain Color:
Edit `templates/index.html`, line 310:
```javascript
color: 0xf5deb3,  # Hex color code
```

### Change Port:
Edit `app.py`, last line:
```python
app.run(debug=True, host='0.0.0.0', port=5000)  # Change 5000
```

---

## 🌐 Access from Other Devices

### On Same Network:
1. Find your IP: `ifconfig | grep inet`
2. Share: `http://YOUR_IP:5000`
3. Others can access from their browsers

---

## 📊 Performance

- **Small images (256×256):** ~5 seconds
- **Medium images (512×512):** ~10 seconds  
- **Large images (1024×1024):** ~20 seconds

---

## 🐛 Troubleshooting

### Server won't start
```bash
# Check if port 5000 is free
lsof -i :5000

# Use different port
# Edit app.py, change port=5000 to port=8000
```

### Upload fails
- Check file size (max 16MB)
- Use JPG or PNG only
- Check terminal for errors

### 3D viewer blank
- Check browser console (F12)
- Ensure JavaScript enabled
- Try different browser

---

## ✅ Success Checklist

Web app working if:

- [x] Server starts: `python app.py`
- [x] Browser opens: http://localhost:5000
- [x] Upload interface appears
- [x] Can upload image
- [x] Processing completes
- [x] 3D brain appears
- [x] Can rotate with mouse

---

## 📚 Documentation

- **Full Guide:** `WEB_APP_GUIDE.md`
- **API Details:** See `WEB_APP_GUIDE.md`
- **Deployment:** See `WEB_APP_GUIDE.md`

---

## 🎉 You're Done!

**Start the server:**
```bash
python app.py
```

**Open browser:**
```
http://localhost:5000
```

**Upload an MRI and see it in 3D!** 🧠✨

---

## 💡 Tips

1. **Test with sample images:**
   ```
   data/Testing/meningioma/Te-me_0304.jpg
   ```

2. **Share with others:**
   - Get your IP address
   - Share http://YOUR_IP:5000

3. **Customize:**
   - Change colors
   - Adjust processing speed
   - Modify interface

---

**Perfect for:**
- Medical education
- Research presentations  
- Portfolio projects
- Demonstrations

**Enjoy your 3D brain web app!** 🚀

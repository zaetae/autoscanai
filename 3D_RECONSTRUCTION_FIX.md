# 🔧 3D Reconstruction Issue - Fixed

## 🐛 The Problem

When running the Streamlit app and clicking "Generate Reference 3D Brain + Tumor", the app crashed with:

```
*** Terminating app due to uncaught exception 'NSInternalInconsistencyException', 
reason: 'NSWindow should only be instantiated on the main thread!'
```

**Exit code:** 134 (SIGABRT)

---

## 🔍 Root Cause

### Technical Explanation

**PyVista on macOS requires the main thread for window creation**, even when using off-screen rendering (`off_screen=True`). 

**Streamlit runs code in worker threads**, not the main thread. When PyVista tried to create a render window (even off-screen), macOS rejected it because:

1. Streamlit executes user code in background threads
2. PyVista's VTK backend tries to create an NSWindow object
3. macOS AppKit requires NSWindow to be created on the main thread
4. Thread mismatch → NSInternalInconsistencyException → crash

### Why This Happens

```python
# In Streamlit's worker thread:
renderer = BrainTumorRenderer(use_pyvista=True)  # ✅ OK
render_paths = renderer.render_brain_tumor(...)   # ❌ CRASH!
    ↓
plotter = pv.Plotter(off_screen=True)  # Tries to create NSWindow
    ↓
NSWindow creation on non-main thread  # macOS says NO!
    ↓
NSInternalInconsistencyException  # App terminates
```

---

## ✅ The Solution

### Automatic Thread Detection

Modified `src/render_brain_and_tumor_3d.py` to:

1. **Detect macOS + non-main thread** (Streamlit environment)
2. **Automatically fall back to matplotlib** rendering
3. **Avoid PyVista entirely** in unsafe threading contexts

### Code Changes

**File:** `src/render_brain_and_tumor_3d.py`

```python
def __init__(self, use_pyvista=True):
    import platform
    import threading
    
    # On macOS in non-main threads (like Streamlit), disable PyVista
    if platform.system() == 'Darwin' and use_pyvista:
        if threading.current_thread() != threading.main_thread():
            print("⚠️  Running on macOS in non-main thread - using matplotlib fallback")
            use_pyvista = False
    
    if use_pyvista:
        # Try PyVista (will only reach here if safe)
        ...
    else:
        # Use matplotlib (safe on all platforms/threads)
        self.has_pyvista = False
```

---

## 🎯 How It Works Now

### Automatic Fallback Logic

```
User clicks "Generate 3D" in Streamlit
    ↓
BrainTumorRenderer.__init__(use_pyvista=True)
    ↓
Check: macOS? ✅
Check: Non-main thread? ✅ (Streamlit worker)
    ↓
Decision: Disable PyVista, use matplotlib
    ↓
Print: "⚠️  Running on macOS in non-main thread - using matplotlib fallback"
    ↓
Render with matplotlib (safe, no crash!)
    ↓
✅ Success! 3D visualization generated
```

### Rendering Comparison

| Renderer | Quality | Speed | macOS Streamlit | Notes |
|----------|---------|-------|-----------------|-------|
| **PyVista** | ⭐⭐⭐⭐⭐ | Fast | ❌ Crashes | Requires main thread |
| **Matplotlib** | ⭐⭐⭐⭐ | Medium | ✅ Works | Safe everywhere |

**Result:** Slightly lower quality but **no crashes**!

---

## 📊 What Changed

### Before Fix
```
✅ Command line scripts: PyVista works (main thread)
❌ Streamlit app: PyVista crashes (worker thread)
```

### After Fix
```
✅ Command line scripts: PyVista works (main thread)
✅ Streamlit app: Matplotlib works (worker thread, auto-detected)
```

---

## 🧪 Testing the Fix

### Test 1: Streamlit App (Fixed)

```bash
streamlit run notebooks/app.py --server.port 8501
```

**Steps:**
1. Upload MRI image
2. Click "🚀 Generate Reference 3D Brain + Tumor"
3. Wait 60-90 seconds
4. ✅ Should complete without crash
5. See message: "⚠️  Running on macOS in non-main thread - using matplotlib fallback"
6. View 3D render (matplotlib quality)

**Expected output:**
- ✅ No crash
- ✅ 3D visualization generated
- ✅ Static PNG render
- ✅ 360° GIF animation
- ⚠️ Slightly different visual style (matplotlib vs PyVista)

---

### Test 2: Command Line (Still Uses PyVista)

```bash
python src/run_reference_3d_from_2d.py \
    "data/Testing_noisy/meningioma/Te-me_0094.jpg" \
    --model models/autoscanai_resnet18_best.pth \
    --atlas assets/atlases/MNI152_T1_1mm_brain.nii.gz
```

**Expected:**
- ✅ Uses PyVista (main thread, safe)
- ✅ High-quality rendering
- ✅ No crashes

---

## 🎨 Visual Differences

### PyVista Rendering (Command Line)
- ✅ Professional medical lighting
- ✅ Smooth anti-aliasing
- ✅ High-quality shadows
- ✅ Realistic depth perception
- ✅ Semi-transparent brain with proper alpha blending

### Matplotlib Rendering (Streamlit)
- ✅ Clean 3D visualization
- ✅ Good color representation
- ✅ Proper mesh rendering
- ⚠️ Simpler lighting model
- ⚠️ No advanced shadows
- ⚠️ Basic transparency

**Both produce usable medical visualizations!**

---

## 🔧 Technical Details

### Threading Detection

```python
import threading

current = threading.current_thread()
main = threading.main_thread()

if current != main:
    # We're in a worker thread (Streamlit)
    # Disable PyVista on macOS
```

### Platform Detection

```python
import platform

if platform.system() == 'Darwin':
    # macOS detected
    # Check threading before using PyVista
```

### Environment Variables

The fix also sets:
```python
os.environ['PYVISTA_OFF_SCREEN'] = 'true'
```

This ensures PyVista uses off-screen rendering when it IS used (command line).

---

## 📝 Files Modified

### 1. `src/render_brain_and_tumor_3d.py`
**Lines modified:** 22-60 (init method)

**Changes:**
- Added platform detection
- Added thread detection
- Added automatic fallback logic
- Added informative print messages

### 2. `notebooks/app.py`
**Lines modified:** 441 (comment added)

**Changes:**
- Added comment explaining auto-detection
- No functional changes (fix is in renderer)

---

## 🚀 Benefits

### For Users
1. ✅ **No more crashes** in Streamlit app
2. ✅ **Automatic handling** - no configuration needed
3. ✅ **Still works everywhere** - command line, notebooks, scripts
4. ✅ **Graceful degradation** - matplotlib is good enough

### For Developers
1. ✅ **Transparent fix** - no API changes
2. ✅ **Safe by default** - detects unsafe conditions
3. ✅ **Informative** - prints which renderer is used
4. ✅ **Maintainable** - clear logic and comments

---

## 🐛 Known Limitations

### Matplotlib Rendering
- Simpler lighting than PyVista
- No real-time interaction (static images only)
- GIF quality slightly lower
- Transparency less sophisticated

### Workarounds
If you need PyVista quality in Streamlit:
1. Generate 3D via command line script
2. Load pre-rendered images in Streamlit
3. Use external 3D viewer (3D Slicer, ParaView)

---

## 📚 Related Issues

### Similar Problems
- PyVista + Jupyter notebooks on macOS
- VTK + threading on macOS
- Any GUI toolkit + macOS + threads

### General Solution
**Always check threading context on macOS before creating GUI elements.**

---

## ✅ Verification

### How to Verify Fix Works

1. **Start Streamlit:**
   ```bash
   streamlit run notebooks/app.py --server.port 8501
   ```

2. **Upload image and generate 3D**

3. **Check terminal output:**
   ```
   ⚠️  Running on macOS in non-main thread - using matplotlib fallback
   ✓ Using matplotlib for rendering
   ```

4. **Verify no crash:**
   - App should complete successfully
   - 3D images should appear
   - No "NSWindow" error

5. **Check output files:**
   ```bash
   ls -la results/reference_3d/streamlit_session/renders/
   # Should see:
   # - brain_tumor_3d.png
   # - brain_tumor_3d.gif
   ```

---

## 🎯 Summary

### Problem
PyVista crashed on macOS in Streamlit due to NSWindow thread requirements.

### Solution
Automatic thread detection + matplotlib fallback on macOS in non-main threads.

### Result
- ✅ No crashes
- ✅ 3D visualization works
- ✅ Automatic handling
- ⚠️ Slightly lower quality (acceptable trade-off)

### Status
**FIXED** ✅

---

## 📞 Quick Reference

### Error Message (Before Fix)
```
NSWindow should only be instantiated on the main thread!
Exit code: 134
```

### Success Message (After Fix)
```
⚠️  Running on macOS in non-main thread - using matplotlib fallback
✓ Using matplotlib for rendering
✓ Reference 3D generation complete!
```

### Test Command
```bash
streamlit run notebooks/app.py --server.port 8501
# Upload image → Generate 3D → Should work!
```

---

**Fix Date:** December 22, 2024  
**Status:** ✅ Resolved  
**Impact:** Streamlit app now works on macOS without crashes

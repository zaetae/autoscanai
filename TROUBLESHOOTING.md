# 🔧 Troubleshooting "Failed to fetch" Error

## ✅ Quick Fixes

### 1. Check Server is Running
```bash
# Make sure you see this:
python app_complete.py

# Output should show:
# ✓ Running on http://127.0.0.1:5001
```

### 2. Test Server Connection
```bash
# In a new terminal:
curl http://localhost:5001

# Should return HTML (not an error)
```

### 3. Check Browser Console
1. Open browser (http://localhost:5001)
2. Press F12 (open Developer Tools)
3. Go to "Console" tab
4. Try uploading an image
5. Look for error messages

---

## 🐛 Common Issues & Solutions

### Issue: "Failed to fetch"

**Cause:** Browser can't connect to server

**Solutions:**
1. **Server not running**
   ```bash
   # Start server
   python app_complete.py
   ```

2. **Wrong URL**
   - Make sure you're accessing: `http://localhost:5001`
   - NOT: `http://127.0.0.1:5001` (sometimes causes issues)

3. **Browser cache**
   ```
   Hard refresh: Ctrl+Shift+R (Windows/Linux) or Cmd+Shift+R (Mac)
   ```

4. **Firewall blocking**
   - Check if firewall is blocking port 5001
   - Try a different port (edit app_complete.py)

---

### Issue: Request Timeout

**Cause:** Processing takes too long (>2 minutes)

**Solutions:**
1. **Use smaller image**
   - Resize image to 512x512 or smaller
   - Use JPG instead of PNG

2. **Reduce atlas size**
   Edit `app_complete.py`, line ~330:
   ```python
   atlas_size=64  # Change from 128 to 64
   ```

3. **Increase timeout**
   Already set to 2 minutes in the updated code

---

### Issue: Server Error 500

**Cause:** Python error during processing

**Solutions:**
1. **Check server terminal**
   - Look for Python traceback
   - Read error message

2. **Common errors:**
   - **Model not found:** Check `models/` directory
   - **Out of memory:** Use smaller atlas_size
   - **Missing dependency:** Install with `pip install grad-cam`

---

## 🧪 Test Steps

### Step 1: Test Server
```bash
# Terminal 1: Start server
python app_complete.py

# Terminal 2: Test connection
curl -I http://localhost:5001

# Should see: HTTP/1.1 200 OK
```

### Step 2: Test Upload Endpoint
```bash
# Create test upload
curl -X POST -F "file=@data/Testing/meningioma/Te-me_0304.jpg" \
  http://localhost:5001/upload

# Should return JSON (not error)
```

### Step 3: Test in Browser
1. Open: http://localhost:5001
2. Open Developer Tools (F12)
3. Upload small test image
4. Watch Console and Network tabs

---

## 📊 Debugging Checklist

- [ ] Server is running (`python app_complete.py`)
- [ ] Can access http://localhost:5001 in browser
- [ ] Upload interface appears
- [ ] Browser console shows no errors (F12)
- [ ] Server terminal shows no errors
- [ ] Model file exists: `models/autoscanai_resnet18_maxwell_aug_ft_calibrated.pth`
- [ ] All dependencies installed: `pip install Flask grad-cam`

---

## 🔍 Detailed Error Messages

### Error: "Cannot connect to server"
```
Troubleshooting:
• Check that the server is running (python app_complete.py)
• Check browser console (F12) for details
• Try a smaller image
• Check server terminal for error messages
```

**Fix:**
1. Restart server
2. Clear browser cache
3. Try different browser

### Error: "Request timed out"
```
The server took too long to respond.
```

**Fix:**
1. Use smaller image
2. Reduce `atlas_size` in code
3. Check server isn't frozen

### Error: "Server error: 500"
```
Internal server error
```

**Fix:**
1. Check server terminal for Python traceback
2. Look for missing files or dependencies
3. Check model file exists

---

## 💡 Quick Test Script

Save as `test_server.py`:
```python
import requests

# Test server
try:
    response = requests.get('http://localhost:5001')
    print(f"✓ Server responding: {response.status_code}")
except Exception as e:
    print(f"✗ Server not responding: {e}")

# Test upload
try:
    files = {'file': open('data/Testing/meningioma/Te-me_0304.jpg', 'rb')}
    response = requests.post('http://localhost:5001/upload', files=files)
    print(f"✓ Upload endpoint: {response.status_code}")
    if response.status_code == 200:
        print(f"✓ Response: {response.json()['prediction']}")
except Exception as e:
    print(f"✗ Upload failed: {e}")
```

Run:
```bash
pip install requests
python test_server.py
```

---

## 🚀 If Nothing Works

### Nuclear Option: Fresh Start

1. **Stop all servers**
   ```bash
   pkill -f app_complete.py
   pkill -f app.py
   ```

2. **Clear everything**
   ```bash
   rm -rf uploads/* static/outputs/*
   ```

3. **Restart**
   ```bash
   python app_complete.py
   ```

4. **New browser tab**
   - Open incognito/private window
   - Go to http://localhost:5001
   - Try again

---

## 📞 Still Having Issues?

### Check These:

1. **Python version**
   ```bash
   python --version
   # Should be 3.8+
   ```

2. **Dependencies**
   ```bash
   pip list | grep -E "Flask|torch|grad-cam"
   ```

3. **Port availability**
   ```bash
   lsof -i :5001
   # Should show Python process
   ```

4. **File permissions**
   ```bash
   ls -la uploads/ static/outputs/
   # Should be writable
   ```

---

## ✅ Success Indicators

You know it's working when:

1. Server shows: `Running on http://127.0.0.1:5001`
2. Browser loads the page (purple header)
3. Can drag & drop image
4. Upload button is enabled
5. Clicking upload shows "Processing..." spinner
6. After 20-60 seconds, results appear

---

**If you're still getting "Failed to fetch", check the browser console (F12) and server terminal for specific error messages!**

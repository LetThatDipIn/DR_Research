# Quick Start Deployment Guide

## 5-Minute Setup

Get the DR enhancement system running in minutes.

---

## Option A: Gradio Web Interface (Easiest)

### Step 1: Navigate to Deployment Folder
```bash
cd /mnt/Storage/Projects/Major\ project\ current/DR_Managed_Research_Repo/deployment
```

### Step 2: Install Dependencies
```bash
pip install -q gradio torch torchvision torchvision pillow imquality brisque
```

### Step 3: Launch App
```bash
python app.py --port 7862
```

### Step 4: Open Browser
```
http://localhost:7862
```

**That's it!** You can now:
- Upload a dark image
- Select enhancement model
- Adjust gamma, saturation, illumination
- View enhanced image with metrics

---

## Option B: FastAPI Backend (Production)

### Step 1: Navigate to Folder
```bash
cd /mnt/Storage/Projects/Major\ project\ current/DR_Managed_Research_Repo/deployment
```

### Step 2: Install Dependencies
```bash
pip install -q fastapi uvicorn torch torchvision pillow imquality brisque
```

### Step 3: Launch Server
```bash
python server.py --port 7862
```

### Step 4: Test with Python
```python
import requests
import base64
from PIL import Image
import io

# Send image
with open("dark_image.jpg", "rb") as f:
    files = {"file": f}
    response = requests.post("http://localhost:7862/enhance", files=files)
    
# Get result
result = response.json()
img = Image.open(io.BytesIO(base64.b64decode(result["image"])))
img.save("enhanced.png")
print(f"Done! NIQE: {result['niqe']}")
```

---

## Option C: DR Classification Dashboard

### Step 1: Navigate to Folder
```bash
cd /mnt/Storage/Projects/Major\ project\ current/DR_Managed_Research_Repo/deployment
```

### Step 2: Install Dependencies
```bash
pip install -q gradio torch torchvision pillow pandas numpy imquality brisque scikit-image matplotlib
```

### Step 3: Launch Dashboard
```bash
python dr_classification_app.py --port 7863
```

### Step 4: Open Browser
```
http://localhost:7863
```

**Features**:
- Compare 7 preprocessing methods
- View accuracy across techniques
- Analyze color changes (RGB/HSV)
- Statistical significance tests
- Download results

---

## Option D: Run All Three (Complete Setup)

### Terminal 1: Gradio Enhancement UI
```bash
cd /mnt/Storage/Projects/Major\ project\ current/DR_Managed_Research_Repo/deployment
python app.py --port 7862 &
```
Access: **http://localhost:7862**

### Terminal 2: FastAPI Backend
```bash
cd /mnt/Storage/Projects/Major\ project\ current/DR_Managed_Research_Repo/deployment
python server.py --port 7863 &
```
Access: **http://localhost:7863/info** (check status)

### Terminal 3: DR Dashboard
```bash
cd /mnt/Storage/Projects/Major\ project\ current/DR_Managed_Research_Repo/deployment
python dr_classification_app.py --port 7864 &
```
Access: **http://localhost:7864**

### Terminal 4: Monitor GPU
```bash
watch -n 1 nvidia-smi
```
Watch real-time GPU usage

---

## Verify Installation

### Check GPU Access
```bash
python -c "import torch; print(f'GPU: {torch.cuda.is_available()}')"
```
**Output**: `GPU: True` (good) or `GPU: False` (will use CPU)

### Check Model Weights
```bash
ls -la ../weights/
```
**Output**: Should show `.pth` files (LOLv1/w_perc.pth, fivek.pth, etc.)

### Check Dependencies
```bash
python -c "import gradio, fastapi, torch, PIL; print('✅ All imports OK')"
```

---

## Troubleshooting Quick Fixes

### Issue: "Port already in use"
```bash
# Change port
python app.py --port 7865  # Use different port
```

### Issue: "CUDA Out of Memory"
```bash
# Use CPU
python app.py --cpu  # Force CPU mode

# Or use server.py (auto-handles large images)
python server.py --port 7862
```

### Issue: "Module not found"
```bash
# Install missing packages
pip install -r requirements.txt
```

### Issue: "Weights not found"
```bash
# Verify weights folder
ls ../weights/LOLv1/w_perc.pth

# If missing, check main project
ls ../../weights/
```

### Issue: Connection refused
```bash
# Check if server is running
curl http://localhost:7862/info

# Check if port in use
lsof -i :7862

# Kill if needed
kill -9 <PID>
```

---

## Test Each Component

### Test Gradio App
1. Upload any JPG/PNG image
2. Click "✨ Enhance"
3. Should see enhanced image in 2-5 seconds

### Test FastAPI Server
```bash
# GET /info
curl http://localhost:7862/info

# Should return:
# {"device":"cuda","weights_base":"...","timestamp":"2024-..."}
```

### Test Dashboard
1. Navigate to http://localhost:7863
2. Click "Accuracy Comparison" tab
3. Should see table with methods
4. Click "🔄 Refresh Data" to load predictions

---

## Next Steps

### For Enhancement Use
1. See: `01_APP_PY_DOCUMENTATION.md`
2. Read about parameters (gamma, alpha-s, alpha-i)
3. Try different models
4. Compare results

### For API Integration
1. See: `02_SERVER_PY_DOCUMENTATION.md`
2. Review endpoint documentation
3. Try Python/JavaScript client examples
4. Integrate into your app

### For Research Analysis
1. See: `03_DR_CLASSIFICATION_APP_DOCUMENTATION.md`
2. Explore accuracy comparisons
3. Analyze color changes
4. Export results

### For Production Deployment
1. Set up Docker container
2. Use Nginx reverse proxy
3. Set up SSL/HTTPS
4. Monitor with prometheus

---

## Command Reference

### Gradio App
```bash
# Default port 7862
python app.py

# Custom port
python app.py --port 7865

# Force CPU
python app.py --cpu

# With custom host
python app.py --server_name 0.0.0.0
```

### FastAPI Server
```bash
# Default port 7862
python server.py

# Custom port
python server.py --port 7865

# Force CPU
python server.py --cpu
```

### Dashboard
```bash
# Default port 7862
python dr_classification_app.py

# Custom port
python dr_classification_app.py --port 7864

# Create shareable link
python dr_classification_app.py --share
```

---

## Performance Tips

### For Speed
1. Use GPU (check: `nvidia-smi`)
2. Use app.py for single images
3. Use server.py for batch processing
4. Enable caching (models stay loaded)

### For Memory
1. Use --cpu if GPU memory < 2GB
2. Server.py auto-reduces tile size
3. Process smaller images first
4. Clear cache: `torch.cuda.empty_cache()`

### For Reliability
1. Monitor GPU: `nvidia-smi` in separate terminal
2. Check logs for errors
3. Test with sample image first
4. Verify weights exist

---

## FAQ

**Q: Which interface should I use?**  
A: 
- Research/exploration: Use `app.py` (Gradio)
- API/automation: Use `server.py` (FastAPI)
- Analysis/statistics: Use `dr_classification_app.py` (Dashboard)

**Q: Can I run multiple at once?**  
A: Yes! Use different ports (7862, 7863, 7864, etc.)

**Q: What if I only have CPU?**  
A: Use `--cpu` flag. Slower (~5-10x) but works fine.

**Q: Do I need to install PyTorch separately?**  
A: Usually it's in requirements.txt, but best practice: `pip install torch torchvision`

**Q: How do I stop a running server?**  
A: `Ctrl+C` in terminal, or `kill -9 <PID>` if background process

**Q: Can I use this from mobile/remote?**  
A: Yes! Use `--server_name 0.0.0.0` to listen on all interfaces

---

## Environment Setup (Optional)

### Create Virtual Environment
```bash
# Python 3.8+
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Install CUDA (for GPU)
```bash
# NVIDIA CUDA Toolkit
# Download from: https://developer.nvidia.com/cuda-downloads

# CUDNN (for deep learning)
# Download from: https://developer.nvidia.com/cudnn
```

### Verify CUDA Setup
```bash
# Check CUDA version
nvcc --version

# Check CUDNN
python -c "import torch; print(torch.cuda.is_available())"
```

---

## Docker Quick Start (Advanced)

### Build
```bash
cd /mnt/Storage/Projects/Major\ project\ current/DR_Managed_Research_Repo/deployment
docker build -t dr-enhancement:latest .
```

### Run
```bash
docker run --gpus all \
  -p 7862:7862 \
  -v /path/to/weights:/app/weights \
  dr-enhancement:latest \
  python server.py --port 7862
```

---

## Support

**Need help?**

1. Check troubleshooting above
2. Read `05_TROUBLESHOOTING.md` for detailed solutions
3. Check console output for specific errors
4. Verify all dependencies: `pip list | grep -E 'torch|gradio|fastapi'`

**Something still not working?**

Collect info:
```bash
# System info
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"

# Installed packages
pip list

# GPU status
nvidia-smi

# Create debug output
python app.py 2>&1 > debug.log
```

---

## Quick Summary

| Goal | Command | Access |
|------|---------|--------|
| **Enhance images (UI)** | `python app.py` | localhost:7862 |
| **API access** | `python server.py` | localhost:7862/enhance |
| **Analyze DR** | `python dr_classification_app.py` | localhost:7863 |
| **Run all** | Terminal 1-3 above | 7862, 7863, 7864 |
| **Force CPU** | Add `--cpu` flag | Same |
| **Custom port** | Add `--port 7865` | localhost:7865 |

---

**Ready to enhance?** 🚀

Pick an option above and start in under 2 minutes!

---

**Last Updated**: May 2026  
**Quick Start Version**: 1.0

# Deployment Overview

## Complete Deployment Architecture

This folder contains all files needed to deploy the DR classification web interfaces and REST API for the HVI-CIDNet enhancement + ResNet50 classification pipeline.

---

## Three Deployment Options

### Option 1: Gradio Web UI (app.py)
**Purpose**: Interactive interface for low-light image enhancement  
**Best for**: Quick prototyping, real-time parameter tuning  
**Technology**: Gradio web framework  
**Launch**: `python app.py --port 7862`

**Features**:
- ✅ Model weight auto-discovery
- ✅ Real-time sliders (gamma, saturation, illumination)
- ✅ Quality metrics (NIQE, BRISQUE)
- ✅ Dark theme UI
- ✅ No backend server required

**Screenshot**: Upload dark image → Select model → Adjust params → View enhanced output + metrics

---

### Option 2: FastAPI Backend (server.py)
**Purpose**: RESTful API for programmatic image enhancement  
**Best for**: Integration with other applications  
**Technology**: FastAPI + Uvicorn  
**Launch**: `python server.py --port 7862`

**Features**:
- ✅ Async HTTP endpoints
- ✅ Tiled inference (automatic OOM handling)
- ✅ Base64 PNG encoding
- ✅ CORS enabled
- ✅ Scalable architecture

**Endpoint**: `POST /enhance`
```json
{
  "image": "image_file.jpg",
  "model_path": "LOLv1/w_perc.pth",
  "gamma": 1.0,
  "alpha_s": 1.0,
  "alpha_i": 1.0,
  "score": "yes"
}
```

---

### Option 3: DR Classification Dashboard (dr_classification_app.py)
**Purpose**: Interactive dashboard for DR classification analysis  
**Best for**: Research & statistical analysis  
**Technology**: Gradio + Pandas + PyTorch  
**Launch**: `python dr_classification_app.py --port 7863`

**Features**:
- ✅ Accuracy comparison across 7 preprocessing methods
- ✅ Single image enhancement & analysis
- ✅ RGB/HSV color analysis
- ✅ McNemar statistical tests
- ✅ Data export (CSV, ZIP)

**Tabs**:
1. **Accuracy Comparison** - View metrics across all methods
2. **Single Image Analysis** - Test enhancement on samples
3. **Color Analysis** - Detailed RGB/HSV changes
4. **Statistical Analysis** - McNemar test results
5. **Export Results** - Download data

---

## Files in This Folder

| File | Purpose | Size | Type |
|------|---------|------|------|
| `app.py` | Gradio enhancement interface | ~15 KB | Python |
| `server.py` | FastAPI REST backend | ~12 KB | Python |
| `dr_classification_app.py` | DR dashboard | ~30 KB | Python |
| `index.html` | Darkroom web UI | ~8 KB | HTML |
| `launch_app.sh` | Shell launcher script | ~2 KB | Bash |
| `requirements.txt` | Python dependencies | ~1 KB | Text |
| Documentation files | Detailed guides | - | Markdown |

---

## Quick Start

### 1. Install Dependencies
```bash
cd /mnt/Storage/Projects/Major\ project\ current/DR_Managed_Research_Repo/deployment
pip install -r requirements.txt
```

### 2. Choose Your Interface

**For Enhancement (Gradio)**:
```bash
python app.py
# Open: http://localhost:7862
```

**For API (FastAPI)**:
```bash
python server.py
# POST to: http://localhost:7862/enhance
```

**For DR Analysis (Dashboard)**:
```bash
python dr_classification_app.py
# Open: http://localhost:7863
```

### 3. Open in Browser
Navigate to the displayed URL (usually `http://localhost:7862` or `http://localhost:7863`)

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                    CLIENT LAYER                             │
│  ┌──────────────┬──────────────┬──────────────┐             │
│  │   Browser   │   Browser    │   Browser    │             │
│  │  (app.py)   │ (server.py)  │  (dashboard) │             │
│  └──────────────┴──────────────┴──────────────┘             │
└────────────┬──────────────────────────┬────────────────────┘
             │ HTTP                     │ HTTP
             ↓                          ↓
┌────────────────────────┐  ┌──────────────────────────┐
│   Gradio Interface     │  │   FastAPI Backend        │
│   (app.py)             │  │   (server.py)            │
│ • Model selector       │  │ • Async endpoints        │
│ • Param sliders        │  │ • Tiled inference        │
│ • Quality metrics      │  │ • OOM handling           │
│ • Dark UI              │  │ • CORS enabled           │
└──────────┬─────────────┘  └──────────┬───────────────┘
           │ PyTorch                    │ PyTorch
           └────────────┬───────────────┘
                        ↓
        ┌──────────────────────────────┐
        │  GPU (CUDA) or CPU           │
        │  ┌──────────────────────┐    │
        │  │  CIDNet Model        │    │
        │  │  - Weight loader     │    │
        │  │  - Forward pass      │    │
        │  │  - Tensor ops        │    │
        │  └──────────────────────┘    │
        └──────────────────────────────┘
                        ↓
        ┌──────────────────────────────┐
        │  Post-processing             │
        │  - NIQE/BRISQUE scoring      │
        │  - PNG encoding              │
        │  - Base64 conversion         │
        └──────────────────────────────┘
                        ↓
        ┌──────────────────────────────┐
        │  Output                      │
        │  - PIL Image (Gradio)        │
        │  - Base64 PNG (FastAPI)      │
        │  - Metrics JSON              │
        └──────────────────────────────┘
```

---

## Performance Characteristics

### app.py (Gradio)
- **Startup**: ~5 seconds
- **Per-image latency**: 0.5-3 seconds (depends on model & size)
- **Memory**: ~2-4 GB (GPU) / 1-2 GB (CPU)
- **Throughput**: 1-3 images/second
- **Best for**: Single user, interactive use

### server.py (FastAPI)
- **Startup**: ~3 seconds
- **Per-image latency**: 0.3-2 seconds (with tiling)
- **Memory**: ~2-4 GB (GPU) / 1-2 GB (CPU)
- **Throughput**: 3-10 images/second (async)
- **Best for**: Multi-user API access, automation

### dr_classification_app.py (Dashboard)
- **Startup**: ~8 seconds (loads data + models)
- **Tab switch**: ~1 second
- **Analysis time**: 2-5 seconds per image
- **Memory**: ~3-5 GB (stores CSV data + models)
- **Best for**: Statistical analysis & comparison

---

## Configuration Guide

### Environment Variables

```bash
# GPU selection
export CUDA_VISIBLE_DEVICES=0    # Use first GPU
export CUDA_VISIBLE_DEVICES=0,1  # Use first two GPUs

# Memory management
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512  # Reduce fragmentation

# Port configuration
GRADIO_PORT=7862
FASTAPI_PORT=7863
```

### Model Weights Location

Models are auto-discovered from: `../weights/`

Expected structure:
```
weights/
├── LOLv1/
│   ├── w_perc.pth (with perceptual loss)
│   ├── wo_perc.pth (without perceptual loss)
│   └── test_finetuning.pth
├── fivek.pth (MIT-Adobe dataset)
├── SID.pth (See-in-the-Dark)
└── other_models.pth
```

---

## Deployment Scenarios

### Scenario 1: Single User Research
**Best Interface**: `app.py`

```bash
python app.py --port 7862
```

- Simple to use
- No server infrastructure needed
- Perfect for parameter exploration
- Easy visualization of results

---

### Scenario 2: Production API Server
**Best Interface**: `server.py`

```bash
# With Nginx reverse proxy
python server.py --port 8000 &
nginx -c nginx.conf
```

- Scalable async processing
- Easy to containerize (Docker)
- Can handle multiple concurrent requests
- Integrates with external systems

---

### Scenario 3: Research Dashboard
**Best Interface**: `dr_classification_app.py`

```bash
python dr_classification_app.py --port 7863
```

- Statistical analysis capabilities
- Data export and visualization
- Compare multiple preprocessing methods
- Publication-ready metrics

---

### Scenario 4: Multi-Interface Deployment
**Run All Three**:

```bash
# Terminal 1: Enhancement UI
python app.py --port 7862 &

# Terminal 2: API Backend
python server.py --port 7863 &

# Terminal 3: Dashboard
python dr_classification_app.py --port 7864 &

# Terminal 4: Monitor (optional)
watch -n 5 'nvidia-smi'
```

**Access**:
- Enhancement: http://localhost:7862
- API: http://localhost:7863 (POST /enhance)
- Dashboard: http://localhost:7864

---

## Docker Deployment

### Dockerfile Template

```dockerfile
FROM pytorch/pytorch:2.0-cuda11.8-cudnn8-runtime

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Expose ports
EXPOSE 7862 7863 7864

# Default command
CMD ["python", "server.py", "--port", "7862"]
```

### Build & Run

```bash
# Build
docker build -t dr-enhancement:latest .

# Run
docker run --gpus all \
  -p 7862:7862 \
  -v /path/to/weights:/app/weights \
  dr-enhancement:latest
```

---

## Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| Port already in use | Change `--port 7862` to different port |
| Out of memory (OOM) | Use `--cpu` flag or reduce image size |
| Models not found | Verify `weights/` folder exists in parent dir |
| Slow inference | Check GPU usage with `nvidia-smi` |
| CUDA errors | Run with `--cpu` to test CPU inference |

**See**: `05_TROUBLESHOOTING.md` for detailed solutions

---

## File Structure

```
deployment/
├── 00_DEPLOYMENT_OVERVIEW.md (this file)
├── 01_APP_PY_DOCUMENTATION.md
├── 02_SERVER_PY_DOCUMENTATION.md
├── 03_DR_CLASSIFICATION_APP_DOCUMENTATION.md
├── 04_QUICKSTART_DEPLOYMENT.md
├── 05_TROUBLESHOOTING.md
│
├── app.py (Gradio interface)
├── server.py (FastAPI backend)
├── dr_classification_app.py (DR dashboard)
├── index.html (Darkroom web UI)
├── launch_app.sh (Shell launcher)
└── requirements.txt
```

---

## Next Steps

1. **Read**: Start with `04_QUICKSTART_DEPLOYMENT.md`
2. **Choose**: Pick appropriate interface for your use case
3. **Install**: Follow installation instructions
4. **Launch**: Run the selected deployment
5. **Verify**: Test with sample image
6. **Integrate**: Embed in your workflow

---

## Support & Documentation

- **app.py details**: See `01_APP_PY_DOCUMENTATION.md`
- **server.py details**: See `02_SERVER_PY_DOCUMENTATION.md`
- **Dashboard details**: See `03_DR_CLASSIFICATION_APP_DOCUMENTATION.md`
- **Quick start**: See `04_QUICKSTART_DEPLOYMENT.md`
- **Issues**: See `05_TROUBLESHOOTING.md`

---

**Status**: Production Ready ✅  
**Last Updated**: May 2026  
**Maintainer**: DR Research Team

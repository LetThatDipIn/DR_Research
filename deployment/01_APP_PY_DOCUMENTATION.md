# app.py Documentation

## Gradio Low-Light Enhancement Interface

**File**: `app.py`  
**Purpose**: Interactive web UI for HVI-CIDNet low-light image enhancement  
**Framework**: Gradio (web UI) + PyTorch (inference)  
**Type**: Standalone application (no backend server required)

---

## What This File Does

### High-Level Overview

```
User uploads dark image
    ↓
[Weight Selection] → Load pre-trained CIDNet model
    ↓
[Parameter Tuning] → Adjust gamma, saturation, illumination via sliders
    ↓
[Inference] → Process image through neural network
    ↓
[Quality Scoring] → Compute NIQE & BRISQUE metrics (optional)
    ↓
Display enhanced image + metrics
```

### Core Functionality

1. **Model Weight Discovery**
   - Auto-scans `../weights/` folder
   - Discovers all `.pth` files
   - Provides friendly names for known models
   - Excludes training checkpoints

2. **Interactive Enhancement**
   - Real-time parameter adjustment
   - Instant visual feedback
   - Multiple model support
   - Quality metric computation

3. **User Interface**
   - Modern dark theme
   - Responsive layout
   - Organized sections
   - Mobile-friendly design

---

## Code Structure

### 1. Imports & Setup

```python
import sys, os, time, platform
import numpy as np, torch, gradio as gr
from PIL import Image
import torchvision.transforms as transforms
import torch.nn.functional as F

from net.CIDNet import CIDNet
import imquality.brisque as brisque
from loss.niqe_utils import calculate_niqe
```

**Explanation**:
- Standard ML libraries (torch, PIL, transforms)
- Quality metrics (BRISQUE, NIQE)
- CIDNet model import
- Gradio for UI

### 2. Device Detection

```python
DEVICE = "cpu" if opt.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
print(f"[HVI-CIDNet] Running on: {DEVICE.upper()}")
```

**Logic**:
- If `--cpu` flag: force CPU
- Else if CUDA available: use GPU
- Else: fallback to CPU

---

### 3. Weight Discovery

```python
def _discover_weights(base: str):
    """Return list of (rel_path, absolute_path) tuples, excluding unwanted files."""
    results = []
    for root, dirs, files in os.walk(base):
        # skip training checkpoints
        dirs[:] = [d for d in dirs if d.lower() != "train"]
        for f in files:
            if f.endswith(".pth"):
                abs_path = os.path.join(root, f)
                rel = os.path.relpath(abs_path, base).replace("\\", "/")
                if rel not in _EXCLUDED_WEIGHTS:
                    results.append((rel, abs_path))
    return sorted(results)
```

**What it does**:
1. Recursively scan `weights/` folder
2. Skip "train" subdirectories
3. Find all `.pth` files
4. Return sorted list of (relative_path, absolute_path) tuples

**Example Output**:
```
[
  ("LOLv1/w_perc.pth", "/full/path/to/LOLv1/w_perc.pth"),
  ("LOLv1/wo_perc.pth", "/full/path/to/LOLv1/wo_perc.pth"),
  ("fivek.pth", "/full/path/to/fivek.pth"),
  ...
]
```

---

### 4. Weight Metadata

```python
_WEIGHT_META = {
    "LOLv1/w_perc.pth": {
        "label": "LOLv1 · With Perceptual Loss",
        "desc":  "VGG perceptual loss — most natural, visually pleasing results.",
        "gamma": 1.0,
    },
    "fivek.pth": {
        "label": "FiveK · Expert Retouching",
        "desc":  "MIT-Adobe FiveK — works well on outdoor shots.",
        "gamma": 0.9,
    },
    ...
}
```

**Purpose**: Provide friendly labels and recommended gamma for each model

**Automatic Gamma**: When user selects a model, gamma automatically adjusts to recommended value

---

### 5. Model Loading

```python
eval_net = CIDNet().to(DEVICE)
eval_net.trans.gated  = True
eval_net.trans.gated2 = True
eval_net.eval()

def _load_weights(path: str):
    global _loaded_weight_path
    if _loaded_weight_path == path:
        return  # Already loaded
    state = torch.load(path, map_location=lambda storage, loc: storage)
    eval_net.load_state_dict(state)
    eval_net.eval()
    _loaded_weight_path = path
    print(f"[HVI-CIDNet] Loaded weights: {path}")
```

**Key Points**:
- Single model instance (`eval_net`)
- Weights swapped on demand
- Cache to avoid redundant loading
- `eval()` mode for inference

---

### 6. Core Inference Function

```python
def process_image(
    input_img,
    weight_label: str,
    gamma: float,
    alpha_s: float,
    alpha_i: float,
    compute_scores: bool,
):
    """Main inference function called by Gradio."""
```

**Process**:

```python
# 1. Validation
if input_img is None:
    return None, "—", "—", "⚠️  Please upload an image first."

# 2. Load weights
weight_path = WEIGHT_PATH_MAP[weight_label]
_load_weights(weight_path)

# 3. Image preprocessing
to_tensor = transforms.ToTensor()
inp = to_tensor(input_img)  # (C, H, W) → [0,1]

# 4. Pad to multiple of 8 (network requirement)
h, w = inp.shape[1], inp.shape[2]
factor = 8
H = ((h + factor - 1) // factor) * factor
W = ((w + factor - 1) // factor) * factor
inp = F.pad(inp.unsqueeze(0), (0, W - w, 0, H - h), "reflect")

# 5. Set enhancement parameters
eval_net.trans.alpha_s = alpha_s
eval_net.trans.alpha   = alpha_i

# 6. Forward pass with gamma correction
with torch.no_grad():
    output = eval_net(inp.to(DEVICE) ** gamma)

# 7. Post-process
output = torch.clamp(output, 0, 1)[:, :, :h, :w]
enhanced = transforms.ToPILImage()(output.squeeze(0).cpu())

# 8. Compute metrics (optional)
if compute_scores:
    niqe_str = calculate_niqe(np.array(enhanced.convert("RGB")))
    brisque_str = brisque.score(enhanced.convert("RGB"))

return enhanced, niqe_str, brisque_str, status
```

**Data Flow**:
```
Input PIL Image (any size)
    ↓ ToTensor
Tensor (C, H, W) ∈ [0,1]
    ↓ Pad to 8x multiple
Tensor (1, C, H', W') where H'=multiple of 8
    ↓ Apply gamma: input^gamma
Brightened input
    ↓ CIDNet inference
Output (1, 3, H', W')
    ↓ Clamp [0,1], unpad
Final (1, 3, H, W)
    ↓ ToPILImage
Output PIL Image
```

---

## Important Parameters

### Input Parameters

| Parameter | Type | Range | Default | Effect |
|-----------|------|-------|---------|--------|
| `gamma` | float | 0.1-5.0 | 1.0 (model-dependent) | Lower = brighter input |
| `alpha_s` | float | 0.0-2.0 | 1.0 | Saturation control (1.0 = neutral) |
| `alpha_i` | float | 0.1-2.0 | 1.0 | Illumination control (1.0 = neutral) |

### Model Parameters (in weights)

| Setting | Value | Meaning |
|---------|-------|---------|
| `eval_net.trans.gated` | True | Enable gate mechanism for LOL datasets |
| `eval_net.trans.gated2` | True | Enable second gate for advanced features |

---

## UI Organization

### Left Column: Controls
- **Model Selection** (Dropdown)
  - Friendly label display
  - Auto-suggested gamma
  - Model description

- **Parameter Adjustment** (Sliders)
  - Gamma: 0.1-5.0 (recommended 0.4-2.5)
  - Alpha-S: 0.0-2.0 (saturation)
  - Alpha-I: 0.1-2.0 (illumination)
  - Preset gamma buttons (0.4, 0.7, 1.0, 1.5, 2.0)

- **Quality Scores** (Checkbox + Display)
  - NIQE score (lower better)
  - BRISQUE score (lower better)
  - Computation adds 2-5 seconds

- **Action Buttons**
  - ✨ Enhance (primary)
  - 🗑 Clear (secondary)

- **Status Box**
  - Processing time
  - Metric values
  - Error messages

### Right Column: Images
- **Input Image** (left)
  - Upload or drag-drop
  - Auto-displays dimensions
  
- **Output Image** (right)
  - Enhanced result
  - Same aspect ratio as input
  - Read-only display

---

## CSS Styling

### Dark Theme

```css
/* Modern dark color scheme */
background: #0b0d12           /* Very dark blue */
color: #e2e4ec                /* Light gray text */
accent-color: #2563eb         /* Blue highlights */
border-color: #1e2230         /* Dark borders */
```

### Interactive Elements

- **Buttons**: Gradient (blue → purple)
- **Sliders**: Blue accent
- **Status text**: Green (#6ee7b7) on dark background
- **Score boxes**: Purple text on dark background
- **Model description**: Blue left border, monospace font

---

## Event Wiring (How UI Responds)

```python
# Event 1: User selects model
weight_dd.change(
    fn=on_weight_change,
    inputs=weight_dd,
    outputs=[gamma_sl, model_desc],
)
# Effect: Gamma slider updates, description appears

# Event 2: User clicks Enhance
enhance_btn.click(
    fn=process_image,
    inputs=[input_img, weight_dd, gamma_sl, alpha_s_sl, alpha_i_sl, compute_cb],
    outputs=[output_img, niqe_box, brisque_box, status_box],
)
# Effect: Image processed, results displayed

# Event 3: User uploads image
input_img.change(
    fn=on_image_load,
    inputs=input_img,
    outputs=status_box,
)
# Effect: Status updates with image dimensions

# Event 4: User clicks Clear
clear_btn.click(
    fn=lambda: (None, None, "—", "—", "Ready."),
    outputs=[input_img, output_img, niqe_box, brisque_box, status_box],
)
# Effect: All fields reset
```

---

## Quality Metrics Explained

### NIQE (Naturalness Image Quality Evaluator)
- **Range**: 0-100 (lower is better)
- **What it measures**: Naturalness without reference image
- **Typical values**:
  - Original: 28-35
  - Enhanced: 20-25 (improvement)
  - Excellent: < 20

### BRISQUE (Blind/Referenceless Image Spatial Quality Evaluator)
- **Range**: 0-100 (lower is better)
- **What it measures**: Perceptual quality (no reference needed)
- **Typical values**:
  - Original: 32-40
  - Enhanced: 24-30 (improvement)
  - Excellent: < 25

---

## Usage Examples

### Example 1: Standard Enhancement

```
1. Upload dark fundus image
2. Select: "LOLv1 · With Perceptual Loss"
3. Gamma auto-sets to 1.0
4. Click ✨ Enhance
5. View result + metrics
```

### Example 2: Custom Parameter Tuning

```
1. Upload image
2. Select model
3. Adjust sliders:
   - Gamma to 0.8 (slightly brighten input)
   - Alpha-S to 1.2 (increase saturation)
   - Alpha-I to 1.0 (keep illumination)
4. Enable quality scores
5. Click ✨ Enhance
```

### Example 3: Compare Models

```
1. Upload same image
2. Try LOLv1 with Perceptual Loss (tab 1)
3. Clear, re-upload
4. Try FiveK model (tab 2)
5. Visually compare results
```

---

## Performance Tips

### For Large Images
- Images > 2000×2000: Use FastAPI server with tiling instead
- Gradio may slow down with very large images

### For Multiple Images
- Use FastAPI server.py for batch processing
- app.py best for single-image editing

### For Production
- Deploy server.py as REST API
- Use app.py for research/prototyping only

### GPU Optimization
- First inference: ~2 seconds (model loading)
- Subsequent: ~0.5-1 second (cached weights)
- Large images: ~2-5 seconds (memory bandwidth)

### CPU Mode
- Much slower (~5-10x)
- Use for testing/compatibility only
- Sufficient for inference < 2 FPS

---

## Troubleshooting

### Issue: "No model weights found"
**Solution**: Check `../weights/` folder exists with `.pth` files

### Issue: CUDA Out of Memory
**Solution**: Use `--cpu` flag or switch to server.py with tiling

### Issue: Port already in use
**Solution**: Change with `--port 7863`

### Issue: Very slow inference
**Solution**: 
- Check GPU with `nvidia-smi`
- Verify model loaded (check console)
- Try with smaller image first

---

## Architecture Comparison

| Feature | app.py | server.py |
|---------|--------|-----------|
| Interface | Gradio GUI | REST API |
| Setup | Single command | Single command |
| Users | 1 (web) | Many (concurrent) |
| Tiling | No | Yes (automatic) |
| Scalability | Low | High |
| Best for | Research | Production |
| Learning curve | Easy | Easy |

---

## Next Steps

1. **Run it**: `python app.py --port 7862`
2. **Upload image**: Drag-drop or click to upload
3. **Explore**: Try different models and parameters
4. **Compare**: See visual differences in enhancement
5. **Export**: Save enhanced image (browser right-click)

---

**Status**: Production Ready ✅  
**Last Updated**: May 2026  
**Framework**: Gradio 4.0+, PyTorch 1.13+

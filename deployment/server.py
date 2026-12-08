"""
server.py  —  FastAPI backend for HVI-CIDNet Darkroom frontend

Run:
    pip install fastapi uvicorn python-multipart
    python server.py [--cpu] [--port 7862]

The HTML frontend talks to this at http://localhost:7862
"""
import sys
import os
import io
import time
import base64
import argparse

_parent = os.path.dirname(os.path.abspath(__file__))
# if server.py lives in a sub-folder, walk up until we find net/
for _ in range(3):
    if os.path.isdir(os.path.join(_parent, "net")):
        break
    _parent = os.path.dirname(_parent)
sys.path.insert(0, _parent)

import numpy as np
import torch
import torchvision.transforms as transforms
import torch.nn.functional as F
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from net.CIDNet import CIDNet
import imquality.brisque as brisque
from loss.niqe_utils import calculate_niqe

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="HVI-CIDNet Darkroom Server")
parser.add_argument("--cpu",  action="store_true")
parser.add_argument("--port", type=int, default=7862)
opt = parser.parse_args()

DEVICE = "cpu" if opt.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
print(f"[server] device={DEVICE}")

WEIGHTS_BASE = os.path.join(_parent, "weights")

# ---------------------------------------------------------------------------
# Tiled inference helpers
# ---------------------------------------------------------------------------
# Tile size is chosen to stay within ~1.2 GB VRAM on a 4 GB card.
# Each tile is processed independently with overlap so seams blend away.
DEFAULT_TILE  = 512   # pixels (must be multiple of 8)
DEFAULT_OVERLAP = 64  # pixels of overlap on each edge (blended out)

def _run_net(net, patch: torch.Tensor, device: str) -> torch.Tensor:
    """Run the network on a single already-padded batch tensor."""
    return net(patch.to(device))


def tiled_inference(
    net,
    inp: torch.Tensor,          # (1, C, H, W)  on CPU, already gamma-corrected
    device: str,
    tile: int   = DEFAULT_TILE,
    overlap: int = DEFAULT_OVERLAP,
) -> torch.Tensor:
    """
    Split `inp` into overlapping tiles, run `net` on each, and blend back.
    Returns a (1, C, H, W) float32 tensor on CPU, values in [0, 1].

    The overlap region is blended with a smooth cosine weight so tile
    boundaries are invisible.
    """
    _, C, H, W = inp.shape
    step = tile - 2 * overlap          # non-overlapping stride
    if step <= 0:
        raise ValueError(f"tile ({tile}) must be > 2 * overlap ({overlap})")

    out_acc    = torch.zeros((1, C, H, W), dtype=torch.float32)
    weight_acc = torch.zeros((1, 1, H, W), dtype=torch.float32)

    # 1-D cosine window that is 1 in the middle and tapers at the edges
    def cosine_window(size: int, overlap: int) -> torch.Tensor:
        w = torch.ones(size)
        ramp = torch.linspace(0, 1, overlap)
        w[:overlap]        = ramp
        w[size - overlap:] = ramp.flip(0)
        return w.clamp(0, 1)

    win_y = cosine_window(tile, overlap)
    win_x = cosine_window(tile, overlap)
    window = (win_y.unsqueeze(1) * win_x.unsqueeze(0)).unsqueeze(0).unsqueeze(0)  # (1,1,T,T)

    # Compute tile top-left corners
    ys = list(range(0, H - tile, step)) + [max(0, H - tile)]
    xs = list(range(0, W - tile, step)) + [max(0, W - tile)]
    # Deduplicate while preserving order
    ys = sorted(set(ys))
    xs = sorted(set(xs))

    with torch.no_grad():
        for y in ys:
            for x in xs:
                y2 = min(y + tile, H)
                x2 = min(x + tile, W)
                y1 = max(0, y2 - tile)
                x1 = max(0, x2 - tile)
                th = y2 - y1
                tw = x2 - x1

                patch = inp[:, :, y1:y2, x1:x2]

                # Pad to multiple of 8 if sub-tile at edges
                ph = ((th + 7) // 8) * 8 - th
                pw = ((tw + 7) // 8) * 8 - tw
                if ph or pw:
                    patch = F.pad(patch, (0, pw, 0, ph), "reflect")

                result = _run_net(net, patch, device)
                result = torch.clamp(result, 0, 1)[:, :, :th, :tw].cpu()

                # Trim window to actual tile size
                w_tile = window[:, :, :th, :tw]

                out_acc   [:, :, y1:y2, x1:x2] += result  * w_tile
                weight_acc[:, :, y1:y2, x1:x2] += w_tile

    return out_acc / weight_acc.clamp(min=1e-6)


def safe_inference(
    net,
    inp: torch.Tensor,   # (1, C, H, W) on CPU
    device: str,
    gamma: float,
) -> torch.Tensor:
    """
    Try whole-image inference first; fall back to progressively smaller tiles
    on CUDA OOM so we never crash on large images with limited VRAM.
    """
    inp_g = inp ** gamma   # apply gamma on CPU to avoid extra VRAM

    if device == "cpu":
        with torch.no_grad():
            return torch.clamp(net(inp_g.to(device)), 0, 1).cpu()

    # Try full image, then shrink tile size on OOM
    for tile in [None, 512, 384, 256]:
        try:
            if tile is None:
                # Whole image at once
                with torch.no_grad():
                    result = net(inp_g.to(device))
                torch.cuda.empty_cache()
                return torch.clamp(result, 0, 1).cpu()
            else:
                torch.cuda.empty_cache()
                print(f"[server] OOM – retrying with tile={tile}")
                return tiled_inference(net, inp_g, device, tile=tile, overlap=min(64, tile // 4))
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue

    raise RuntimeError("Ran out of GPU memory even at tile=256. Try --cpu.")


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
eval_net = CIDNet().to(DEVICE)
eval_net.trans.gated  = True
eval_net.trans.gated2 = True
eval_net.eval()

_loaded_path: str = ""

def load_weights(path: str):
    global _loaded_path
    if _loaded_path == path:
        return
    state = torch.load(path, map_location="cpu")
    eval_net.load_state_dict(state)
    eval_net.eval()
    _loaded_path = path
    print(f"[server] loaded {path}")

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(title="HVI-CIDNet")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/info")
def info():
    return {"device": DEVICE, "weights_base": WEIGHTS_BASE}

@app.post("/enhance")
async def enhance(
    file:       UploadFile = File(...),
    model_path: str        = Form("LOLv1/w_perc.pth"),
    gamma:      float      = Form(1.0),
    alpha_s:    float      = Form(1.0),
    alpha_i:    float      = Form(1.0),
    score:      str        = Form("No"),
):
    # ── Load image ──────────────────────────────────────────────────────────
    raw   = await file.read()
    pil   = Image.open(io.BytesIO(raw)).convert("RGB")
    to_t  = transforms.ToTensor()
    inp   = to_t(pil)

    # ── Pad to factor-of-8 ──────────────────────────────────────────────────
    h, w   = inp.shape[1], inp.shape[2]
    factor = 8
    H = ((h + factor - 1) // factor) * factor
    W = ((w + factor - 1) // factor) * factor
    inp = F.pad(inp.unsqueeze(0), (0, W - w, 0, H - h), "reflect")

    # ── Weights ─────────────────────────────────────────────────────────────
    # Sanitise path: strip any leading slashes / traversal
    safe = os.path.normpath(model_path).lstrip(os.sep)
    full = os.path.join(WEIGHTS_BASE, safe)
    if not os.path.isfile(full):
        return JSONResponse({"error": f"Weight not found: {safe}"}, status_code=404)

    t0 = time.time()
    load_weights(full)

    # ── Inference (OOM-safe: auto-tiles on large images) ─────────────────────
    eval_net.trans.alpha_s = alpha_s
    eval_net.trans.alpha   = alpha_i
    try:
        out = safe_inference(eval_net, inp, DEVICE, gamma)
    except RuntimeError as e:
        return JSONResponse({"error": str(e)}, status_code=500)

    out      = out[:, :, :h, :w]
    enhanced = transforms.ToPILImage()(out.squeeze(0))
    elapsed  = round(time.time() - t0, 3)

    # ── Quality scores ───────────────────────────────────────────────────────
    niqe_s = brisque_s = "N/A"
    if score.strip().lower() == "yes":
        arr    = np.array(enhanced.convert("RGB"))
        niqe_s = str(round(calculate_niqe(arr), 4))
        brisque_s = str(round(brisque.score(enhanced.convert("RGB")), 4))

    # ── Encode output as base64 PNG ──────────────────────────────────────────
    buf = io.BytesIO()
    enhanced.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()

    return {
        "image":   b64,
        "niqe":    niqe_s,
        "brisque": brisque_s,
        "elapsed": elapsed,
        "device":  DEVICE,
    }

# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    print(f"[server] listening on http://0.0.0.0:{opt.port}")
    uvicorn.run(app, host="0.0.0.0", port=opt.port, log_level="warning")
import sys
import os
import time
import platform

# Add parent directory so net/, loss/ etc. are importable when run from subdirs
_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _parent)

import numpy as np
import torch
import gradio as gr
from PIL import Image
import torchvision.transforms as transforms
import torch.nn.functional as F
import argparse

from net.CIDNet import CIDNet
import imquality.brisque as brisque
from loss.niqe_utils import calculate_niqe

# ---------------------------------------------------------------------------
# CLI args
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="HVI-CIDNet Low-Light Enhancement")
parser.add_argument("--cpu",  action="store_true", help="Force CPU inference")
parser.add_argument("--port", type=int, default=7862, help="Gradio server port")
opt = parser.parse_args()

DEVICE = "cpu" if opt.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
print(f"[HVI-CIDNet] Running on: {DEVICE.upper()}")

# ---------------------------------------------------------------------------
# Auto-discover all .pth files under weights/ (skip any 'train' sub-dirs)
# ---------------------------------------------------------------------------
WEIGHTS_BASE = os.path.join(_parent, "weights")


# Relative paths (forward-slash, relative to weights/) to exclude from the UI
_EXCLUDED_WEIGHTS = {
    # LOLv2 variants
    "LOLv2/w_perc.pth",
    "LOLv2/wo_perc.pth",
    "LOLv2/test_finetuning.pth",
    # Generalisation / blur / SICE
    "generalization.pth",
    "LOL_blur.pth",
    "SICE.pth",
}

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

_all_weights = _discover_weights(WEIGHTS_BASE)

# Friendly metadata for well-known weights
_WEIGHT_META = {
    "LOLv1/w_perc.pth": {
        "label": "LOLv1 · With Perceptual Loss",
        "desc":  "VGG perceptual loss — most natural, visually pleasing results. Best for general indoor low-light.",
        "gamma": 1.0,
    },
    "LOLv1/wo_perc.pth": {
        "label": "LOLv1 · Without Perceptual Loss",
        "desc":  "Pixel loss only — highest PSNR/SSIM scores. Slightly less saturated.",
        "gamma": 1.0,
    },
    "LOLv1/test_finetuning.pth": {
        "label": "LOLv1 · Test Finetuned",
        "desc":  "Fine-tuned on LOL-v1 test split — great for official benchmark evaluation.",
        "gamma": 1.0,
    },
    "fivek.pth": {
        "label": "FiveK · Expert Retouching",
        "desc":  "MIT-Adobe FiveK — mimics expert photographer tone/colour retouching. Works well on outdoor shots.",
        "gamma": 0.9,
    },
    "SID.pth": {
        "label": "SID · Extreme Darkness",
        "desc":  "See-in-the-Dark Sony dataset — built for near-black scenes. Use gamma 0.4–0.7.",
        "gamma": 0.5,
    },
}

# Build dropdown choices (friendly label if known, else raw rel path)
WEIGHT_CHOICES = []   # list of display strings shown in UI
WEIGHT_PATH_MAP = {}  # display string → absolute path
WEIGHT_META_MAP = {}  # display string → meta dict

for rel, abs_path in _all_weights:
    meta  = _WEIGHT_META.get(rel, {})
    label = meta.get("label", rel)
    WEIGHT_CHOICES.append(label)
    WEIGHT_PATH_MAP[label] = abs_path
    WEIGHT_META_MAP[label] = meta

DEFAULT_WEIGHT = WEIGHT_CHOICES[0] if WEIGHT_CHOICES else None

# ---------------------------------------------------------------------------
# Model — load once, swap weights on demand
# ---------------------------------------------------------------------------
eval_net = CIDNet().to(DEVICE)
eval_net.trans.gated  = True
eval_net.trans.gated2 = True
eval_net.eval()

_loaded_weight_path: str = ""

def _load_weights(path: str):
    global _loaded_weight_path
    if _loaded_weight_path == path:
        return
    state = torch.load(path, map_location=lambda storage, loc: storage)
    eval_net.load_state_dict(state)
    eval_net.eval()
    _loaded_weight_path = path
    print(f"[HVI-CIDNet] Loaded weights: {path}")

# ---------------------------------------------------------------------------
# Core inference
# ---------------------------------------------------------------------------
def process_image(
    input_img,
    weight_label: str,
    gamma: float,
    alpha_s: float,
    alpha_i: float,
    compute_scores: bool,
):
    if input_img is None:
        return None, "—", "—", "⚠️  Please upload an image first."

    if not weight_label or weight_label not in WEIGHT_PATH_MAP:
        return None, "—", "—", "⚠️  No model weights found. Check the weights/ directory."

    weight_path = WEIGHT_PATH_MAP[weight_label]
    if not os.path.isfile(weight_path):
        return None, "—", "—", f"❌  Weight file not found:\n{weight_path}"

    t0 = time.time()
    torch.set_grad_enabled(False)

    _load_weights(weight_path)

    to_tensor = transforms.ToTensor()
    inp = to_tensor(input_img)          # (C, H, W)

    h, w   = inp.shape[1], inp.shape[2]
    factor = 8
    H = ((h + factor - 1) // factor) * factor
    W = ((w + factor - 1) // factor) * factor
    inp = F.pad(inp.unsqueeze(0), (0, W - w, 0, H - h), "reflect")

    with torch.no_grad():
        eval_net.trans.alpha_s = alpha_s
        eval_net.trans.alpha   = alpha_i
        output = eval_net(inp.to(DEVICE) ** gamma)

    output   = torch.clamp(output, 0, 1)[:, :, :h, :w]
    enhanced = transforms.ToPILImage()(output.squeeze(0).cpu())

    elapsed     = time.time() - t0
    niqe_str    = "—"
    brisque_str = "—"

    if compute_scores:
        im_rgb      = np.array(enhanced.convert("RGB"))
        niqe_str    = str(round(calculate_niqe(im_rgb), 4))
        brisque_str = str(round(brisque.score(enhanced.convert("RGB")), 4))

    status = f"✅  Done in {elapsed:.2f}s"
    if compute_scores:
        status += f"   ·   NIQE {niqe_str}   ·   BRISQUE {brisque_str}"

    return enhanced, niqe_str, brisque_str, status


# ---------------------------------------------------------------------------
# UI callbacks
# ---------------------------------------------------------------------------
def on_weight_change(label: str):
    meta    = WEIGHT_META_MAP.get(label, {})
    gamma   = meta.get("gamma", 1.0)
    desc    = meta.get("desc", "")
    desc_md = f"ℹ️  {desc}" if desc else ""
    return gamma, desc_md

def on_image_load(img):
    if img is None:
        return "Ready."
    w, h = img.size
    return f"📷  Image loaded  ({w} × {h} px) — adjust settings and click ✨ Enhance."

# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------
css = """
/* ── Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;800&family=DM+Mono:wght@400;500&display=swap');

body, .gradio-container {
    font-family: 'Syne', sans-serif !important;
    background: #0b0d12 !important;
    color: #e2e4ec !important;
}

/* ── App frame ── */
.gradio-container {
    max-width: 1440px !important;
    margin: 0 auto !important;
    padding: 0 1rem 3rem !important;
}

/* ── Header ── */
#app-header {
    text-align: center;
    padding: 2.4rem 0 1.2rem;
    border-bottom: 1px solid #1e2230;
    margin-bottom: 1.8rem;
}
#app-header h1 {
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    background: linear-gradient(110deg, #7dd3fc 0%, #a78bfa 60%, #f472b6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 0.4rem;
}
#app-header p {
    color: #6b7280;
    font-size: 0.9rem;
    margin: 0;
}

/* ── Cards / panels ── */
.panel-card {
    background: #111420 !important;
    border: 1px solid #1e2230 !important;
    border-radius: 12px !important;
    padding: 1.2rem 1.4rem !important;
    margin-bottom: 1rem !important;
}

/* ── Section labels ── */
.section-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #4b5563;
    margin-bottom: 0.6rem;
}

/* ── Model description ── */
.model-desc {
    font-size: 0.82rem !important;
    color: #6b7280 !important;
    border-left: 2px solid #2563eb !important;
    padding: 0.5rem 0.8rem !important;
    margin-top: 0.3rem !important;
    background: #0f1219 !important;
    border-radius: 0 6px 6px 0 !important;
    font-family: 'DM Mono', monospace !important;
}

/* ── Enhance button ── */
#enhance-btn {
    background: linear-gradient(135deg, #2563eb, #7c3aed) !important;
    border: none !important;
    color: #fff !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    letter-spacing: 0.04em !important;
    border-radius: 8px !important;
    padding: 0.75rem !important;
    transition: opacity 0.15s !important;
    width: 100% !important;
}
#enhance-btn:hover { opacity: 0.88 !important; }

/* ── Gamma preset buttons ── */
.gamma-preset button {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.78rem !important;
    background: #1a1f2e !important;
    border: 1px solid #2a2f42 !important;
    color: #9ca3af !important;
    border-radius: 6px !important;
    padding: 4px 10px !important;
    cursor: pointer !important;
    transition: border-color 0.15s, color 0.15s !important;
}
.gamma-preset button:hover {
    border-color: #2563eb !important;
    color: #7dd3fc !important;
}

/* ── Status box ── */
#status-box textarea {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.82rem !important;
    color: #6ee7b7 !important;
    background: #0a0d14 !important;
    border: 1px solid #1e2230 !important;
    border-radius: 8px !important;
}

/* ── Score boxes ── */
.score-box textarea {
    font-family: 'DM Mono', monospace !important;
    font-size: 1rem !important;
    font-weight: 500 !important;
    text-align: center !important;
    color: #a78bfa !important;
    background: #0a0d14 !important;
    border: 1px solid #1e2230 !important;
}

/* ── Image panes ── */
#input-img, #output-img {
    border: 1px solid #1e2230 !important;
    border-radius: 10px !important;
    overflow: hidden !important;
    background: #0a0d14 !important;
}

/* ── Sliders ── */
input[type=range] { accent-color: #2563eb !important; }

/* ── Accordion ── */
.gr-accordion > .label-wrap {
    background: #111420 !important;
    border: 1px solid #1e2230 !important;
    border-radius: 8px !important;
    font-size: 0.85rem !important;
    color: #9ca3af !important;
}

/* ── Dropdown ── */
.gr-dropdown select, .gr-dropdown input {
    background: #0f1219 !important;
    color: #e2e4ec !important;
    border: 1px solid #2a2f42 !important;
    border-radius: 8px !important;
}

/* ── Checkbox ── */
input[type=checkbox] { accent-color: #7c3aed !important; }

/* ── Clear button ── */
#clear-btn {
    background: transparent !important;
    border: 1px solid #2a2f42 !important;
    color: #6b7280 !important;
    border-radius: 8px !important;
    font-size: 0.85rem !important;
    transition: border-color 0.15s, color 0.15s !important;
}
#clear-btn:hover {
    border-color: #ef4444 !important;
    color: #f87171 !important;
}
"""

with gr.Blocks(css=css, title="HVI-CIDNet · Low-Light Enhancement") as demo:

    # ── Header ──────────────────────────────────────────────────────────────
    gr.HTML("""
    <div id="app-header">
        <h1>🌙 HVI-CIDNet</h1>
        <p>Low-Light Image Enhancement &nbsp;·&nbsp; Upload a dark image, pick a model, enhance.</p>
    </div>
    """)

    with gr.Row(equal_height=False):

        # ── LEFT: Controls ─────────────────────────────────────────────────
        with gr.Column(scale=1, min_width=300):

            with gr.Group(elem_classes=["panel-card"]):
                gr.HTML('<div class="section-label">Model</div>')
                weight_dd = gr.Dropdown(
                    choices=WEIGHT_CHOICES,
                    value=DEFAULT_WEIGHT,
                    label="",
                    interactive=True,
                    container=False,
                )
                model_desc = gr.Markdown(
                    value=(
                        f"ℹ️  {WEIGHT_META_MAP.get(DEFAULT_WEIGHT, {}).get('desc', '')}"
                        if DEFAULT_WEIGHT else ""
                    ),
                    elem_classes=["model-desc"],
                )

            with gr.Group(elem_classes=["panel-card"]):
                gr.HTML('<div class="section-label">Parameters</div>')

                gamma_sl = gr.Slider(
                    0.1, 5.0, step=0.01,
                    value=WEIGHT_META_MAP.get(DEFAULT_WEIGHT, {}).get("gamma", 1.0),
                    label="Gamma  (lower → brighter input)",
                    info="Best range: 0.4 – 2.5",
                )
                with gr.Row(elem_classes=["gamma-preset"]):
                    for val in (0.4, 0.7, 1.0, 1.5, 2.0):
                        gr.Button(f"γ={val}").click(
                            fn=lambda v=val: v,
                            outputs=gamma_sl,
                        )

                alpha_s_sl = gr.Slider(
                    0.0, 2.0, step=0.01, value=1.0,
                    label="Alpha-s  (saturation)",
                    info="1.0 = neutral",
                )
                alpha_i_sl = gr.Slider(
                    0.1, 2.0, step=0.01, value=1.0,
                    label="Alpha-i  (illumination)",
                    info="1.0 = neutral",
                )

            with gr.Group(elem_classes=["panel-card"]):
                gr.HTML('<div class="section-label">Quality Scores</div>')
                compute_cb = gr.Checkbox(
                    value=False,
                    label="Compute NIQE & BRISQUE  (adds ~2–5 s)",
                )
                gr.HTML(
                    '<p style="font-size:0.78rem;color:#4b5563;margin:4px 0 0;">'
                    "No-reference metrics — lower is better.</p>"
                )
                with gr.Row():
                    niqe_box    = gr.Textbox(label="NIQE",    interactive=False,
                                             placeholder="—", elem_classes=["score-box"])
                    brisque_box = gr.Textbox(label="BRISQUE", interactive=False,
                                             placeholder="—", elem_classes=["score-box"])

            enhance_btn = gr.Button("✨  Enhance", elem_id="enhance-btn")
            clear_btn   = gr.Button("🗑  Clear",    elem_id="clear-btn")

            status_box = gr.Textbox(
                label="Status", interactive=False,
                placeholder="Ready.", lines=2,
                elem_id="status-box",
            )

        # ── RIGHT: Images ──────────────────────────────────────────────────
        with gr.Column(scale=3, min_width=640):
            with gr.Row():
                input_img = gr.Image(
                    label="Input — low-light",
                    type="pil",
                    elem_id="input-img",
                    height=700,
                )
                output_img = gr.Image(
                    label="Output — enhanced",
                    type="pil",
                    interactive=False,
                    elem_id="output-img",
                    height=700,
                )

    # ── Event wiring ────────────────────────────────────────────────────────
    weight_dd.change(
        fn=on_weight_change,
        inputs=weight_dd,
        outputs=[gamma_sl, model_desc],
    )

    enhance_btn.click(
        fn=process_image,
        inputs=[input_img, weight_dd, gamma_sl, alpha_s_sl, alpha_i_sl, compute_cb],
        outputs=[output_img, niqe_box, brisque_box, status_box],
    )

    input_img.change(
        fn=on_image_load,
        inputs=input_img,
        outputs=status_box,
    )

    clear_btn.click(
        fn=lambda: (None, None, "—", "—", "Ready."),
        outputs=[input_img, output_img, niqe_box, brisque_box, status_box],
    )

# ---------------------------------------------------------------------------
demo.launch(server_port=opt.port, show_error=True)
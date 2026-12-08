"""
DR Classification Accuracy Analysis Dashboard
Demonstrates the impact of blue light enhancement on diabetic retinopathy classification
Focus: Showing accuracy comparisons with statistical analysis
"""

import sys
import os
import time
import json
import io
import zipfile
from pathlib import Path
from datetime import datetime

# Add parent directory for imports
_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _parent)

import numpy as np
import pandas as pd
import torch
import gradio as gr
from PIL import Image
import torchvision.transforms as transforms
import torch.nn.functional as F

# For model inference
from net.CIDNet import CIDNet
import imquality.brisque as brisque
from loss.niqe_utils import calculate_niqe

# ============================================================================
# CONFIGURATION
# ============================================================================

# Data paths - from the paper/research work
DATA_BASE = Path(_parent) / "results" / "paper_stats"
PREDICTIONS_CSV = DATA_BASE / "test6_with_sme_predictions_materialized.csv"
PROBS_CSV = Path(_parent) / "DR_Managed_Research_Repo" / "datasets" / "test6_per_image_probs.csv"
MCNEMAR_CSV = DATA_BASE / "test6_headline_family.mcnemar.csv"

# Image paths
TEST_IMAGES_RAW = Path("/mnt/Storage/dataformajor/extension/diabetic/resized_train_cropped/resized_train_cropped")
TEST_IMAGES_ENHANCED = Path("/mnt/Storage/dataformajor/extension/diabetic/enhanced_train_test4")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[DR Classification Dashboard] Running on: {DEVICE.upper()}")

# ============================================================================
# COLOR ANALYSIS UTILITIES
# ============================================================================

def analyze_color_changes(img_original, img_enhanced):
    """
    Analyze color changes between original and enhanced images.
    Returns detailed statistics about RGB and HSV channel changes.
    """
    # Convert to numpy arrays
    orig_array = np.array(img_original.convert('RGB')).astype(float)
    enh_array = np.array(img_enhanced.convert('RGB')).astype(float)
    
    # RGB Analysis
    rgb_diff = enh_array - orig_array
    rgb_mean_change = np.mean(np.abs(rgb_diff), axis=(0, 1))  # Per-channel
    rgb_std_change = np.std(np.abs(rgb_diff), axis=(0, 1))
    
    # Per-pixel changes
    pixel_changes = np.mean(np.abs(rgb_diff), axis=2)  # Per-pixel across all channels
    max_pixel_change = np.max(pixel_changes)
    mean_pixel_change = np.mean(pixel_changes)
    
    # Convert to HSV for perceptual analysis
    from skimage.color import rgb2hsv
    orig_hsv = rgb2hsv(orig_array / 255.0)
    enh_hsv = rgb2hsv(enh_array / 255.0)
    
    # HSV changes
    hue_change = np.abs(orig_hsv[:,:,0] - enh_hsv[:,:,0])
    sat_change = np.abs(orig_hsv[:,:,1] - enh_hsv[:,:,1])
    val_change = np.abs(orig_hsv[:,:,2] - enh_hsv[:,:,2])
    
    return {
        'rgb_r_change': rgb_mean_change[0],
        'rgb_g_change': rgb_mean_change[1],
        'rgb_b_change': rgb_mean_change[2],
        'rgb_r_std': rgb_std_change[0],
        'rgb_g_std': rgb_std_change[1],
        'rgb_b_std': rgb_std_change[2],
        'mean_pixel_change': mean_pixel_change,
        'max_pixel_change': max_pixel_change,
        'hue_change': np.mean(hue_change) * 360,  # Convert to degrees
        'saturation_change': np.mean(sat_change) * 100,  # Convert to percentage
        'brightness_change': np.mean(val_change) * 100,  # Convert to percentage
    }

def create_color_histogram(img_original, img_enhanced):
    """Create RGB histogram comparison visualization."""
    orig_array = np.array(img_original.convert('RGB'))
    enh_array = np.array(img_enhanced.convert('RGB'))
    
    histograms = {
        'red': {'original': np.histogram(orig_array[:,:,0], bins=256, range=(0,255))[0],
                'enhanced': np.histogram(enh_array[:,:,0], bins=256, range=(0,255))[0]},
        'green': {'original': np.histogram(orig_array[:,:,1], bins=256, range=(0,255))[0],
                  'enhanced': np.histogram(enh_array[:,:,1], bins=256, range=(0,255))[0]},
        'blue': {'original': np.histogram(orig_array[:,:,2], bins=256, range=(0,255))[0],
                 'enhanced': np.histogram(enh_array[:,:,2], bins=256, range=(0,255))[0]},
    }
    
    return histograms

def create_channel_comparison_figure(img_original, img_enhanced):
    """Create a visualization showing RGB channel means before and after."""
    orig_array = np.array(img_original.convert('RGB')).astype(float)
    enh_array = np.array(img_enhanced.convert('RGB')).astype(float)
    
    channels = ['Red', 'Green', 'Blue']
    orig_means = [np.mean(orig_array[:,:,i]) for i in range(3)]
    enh_means = [np.mean(enh_array[:,:,i]) for i in range(3)]
    
    # Create figure with matplotlib-style output (as PIL image)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    
    # Channel means
    x = np.arange(len(channels))
    width = 0.35
    ax1.bar(x - width/2, orig_means, width, label='Original', alpha=0.8)
    ax1.bar(x + width/2, enh_means, width, label='Enhanced', alpha=0.8)
    ax1.set_ylabel('Mean Intensity')
    ax1.set_title('RGB Channel Mean Values')
    ax1.set_xticks(x)
    ax1.set_xticklabels(channels)
    ax1.legend()
    ax1.set_ylim([0, 255])
    ax1.grid(axis='y', alpha=0.3)
    
    # Changes
    changes = [enh_means[i] - orig_means[i] for i in range(3)]
    colors = ['#ff4444', '#44ff44', '#4444ff']
    ax2.bar(channels, changes, color=colors, alpha=0.7)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax2.set_ylabel('Intensity Change')
    ax2.set_title('RGB Channel Changes')
    ax2.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, (ch, val) in enumerate(zip(channels, changes)):
        ax2.text(i, val + (5 if val > 0 else -10), f'{val:.1f}', ha='center', va='bottom' if val > 0 else 'top')
    
    plt.tight_layout()
    
    # Convert to PIL image
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    plt.close()
    buf.seek(0)
    chart_img = Image.open(buf)
    return chart_img

# ============================================================================
# DATA LOADING
# ============================================================================

_predictions_cache = None
_probs_cache = None
_mcnemar_cache = None

def load_predictions():
    """Load prediction results with all preprocessing methods."""
    global _predictions_cache
    if _predictions_cache is None:
        if PREDICTIONS_CSV.exists():
            _predictions_cache = pd.read_csv(PREDICTIONS_CSV)
        else:
            _predictions_cache = pd.DataFrame()
    return _predictions_cache

def load_probabilities():
    """Load probability scores."""
    global _probs_cache
    if _probs_cache is None:
        if PROBS_CSV.exists():
            _probs_cache = pd.read_csv(PROBS_CSV)
        else:
            _probs_cache = pd.DataFrame()
    return _probs_cache

def load_mcnemar():
    """Load McNemar statistical test results."""
    global _mcnemar_cache
    if _mcnemar_cache is None:
        try:
            if MCNEMAR_CSV.exists():
                _mcnemar_cache = pd.read_csv(MCNEMAR_CSV)
                # Format columns for display
                if 'pvalue' in _mcnemar_cache.columns:
                    _mcnemar_cache['pvalue'] = _mcnemar_cache['pvalue'].apply(lambda x: f"{x:.6f}" if pd.notna(x) else "N/A")
                if 'statistic' in _mcnemar_cache.columns:
                    _mcnemar_cache['statistic'] = _mcnemar_cache['statistic'].apply(lambda x: f"{x:.4f}" if pd.notna(x) else "N/A")
                print(f"[DR Dashboard] Loaded McNemar data with {len(_mcnemar_cache)} rows")
            else:
                print(f"[DR Dashboard] McNemar CSV not found: {MCNEMAR_CSV}")
                _mcnemar_cache = pd.DataFrame()
        except Exception as e:
            print(f"[DR Dashboard] Error loading McNemar: {e}")
            _mcnemar_cache = pd.DataFrame()
    return _mcnemar_cache

# ============================================================================
# MODEL & ENHANCEMENT INFERENCE
# ============================================================================

eval_net = CIDNet().to(DEVICE)
eval_net.trans.gated = True
eval_net.trans.gated2 = True
eval_net.eval()

_loaded_weight_path = ""

def load_enhancement_weights(weight_path: str):
    """Load CIDNet weights for enhancement."""
    global _loaded_weight_path
    if _loaded_weight_path == weight_path:
        return
    if not os.path.isfile(weight_path):
        raise FileNotFoundError(f"Weight file not found: {weight_path}")
    state = torch.load(weight_path, map_location=lambda storage, loc: storage)
    eval_net.load_state_dict(state)
    eval_net.eval()
    _loaded_weight_path = weight_path
    print(f"[DR Dashboard] Loaded enhancement weights: {weight_path}")

def enhance_image(input_img, weight_path: str, gamma: float = 1.0, alpha_s: float = 1.0, alpha_i: float = 1.0):
    """Apply blue light enhancement to an image."""
    if input_img is None:
        return None
    
    if not os.path.isfile(weight_path):
        raise FileNotFoundError(f"Weight file not found: {weight_path}")
    
    load_enhancement_weights(weight_path)
    
    to_tensor = transforms.ToTensor()
    inp = to_tensor(input_img)  # (C, H, W)
    
    h, w = inp.shape[1], inp.shape[2]
    factor = 8
    H = ((h + factor - 1) // factor) * factor
    W = ((w + factor - 1) // factor) * factor
    inp = F.pad(inp.unsqueeze(0), (0, W - w, 0, H - h), "reflect")
    
    with torch.no_grad():
        eval_net.trans.alpha_s = alpha_s
        eval_net.trans.alpha = alpha_i
        output = eval_net(inp.to(DEVICE) ** gamma)
    
    output = torch.clamp(output, 0, 1)[:, :, :h, :w]
    enhanced = transforms.ToPILImage()(output.squeeze(0).cpu())
    
    return enhanced

# ============================================================================
# STATISTICS & ANALYSIS
# ============================================================================

def get_accuracy_comparison():
    """Get accuracy metrics for all preprocessing methods."""
    try:
        predictions = load_predictions()
        
        if predictions.empty:
            print("[DR Dashboard] Warning: Predictions empty")
            return pd.DataFrame(), None
        
        if 'y_true' not in predictions.columns:
            print("[DR Dashboard] Error: y_true column not found")
            return pd.DataFrame(), "Missing y_true column"
        
        y_true = predictions['y_true'].values
        
        methods = {
            'Baseline (Original)': 'pred_baseline_original',
            'Raw LOL': 'pred_raw_lol',
            'CWB@0.30': 'pred_fix4_thr030',
            'CWB@0.50': 'pred_fix4_thr050',
            'UASE': 'pred_selective_fix4',
            'SME-Global': 'pred_sme_global',
            'SME-PerImage': 'pred_sme_perimage',
        }
        
        results = []
        for method_name, pred_col in methods.items():
            if pred_col not in predictions.columns:
                print(f"[DR Dashboard] Skipping {method_name}: {pred_col} not in predictions")
                continue
            
            y_pred = predictions[pred_col].values
            
            # Calculate metrics
            tp = np.sum((y_pred == 1) & (y_true == 1))
            fn = np.sum((y_pred == 0) & (y_true == 1))
            tn = np.sum((y_pred == 0) & (y_true == 0))
            fp = np.sum((y_pred == 1) & (y_true == 0))
            
            accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            
            results.append({
                'Method': method_name,
                'Accuracy (%)': round(accuracy * 100, 2),
                'Sensitivity (%)': round(sensitivity * 100, 2),
                'Specificity (%)': round(specificity * 100, 2),
                'TP': int(tp),
                'FP': int(fp),
                'FN': int(fn),
                'TN': int(tn),
            })
        
        if not results:
            print("[DR Dashboard] Warning: No prediction columns found")
            return pd.DataFrame(), "No matching prediction columns"
        
        df = pd.DataFrame(results)
        print(f"[DR Dashboard] Loaded accuracy data for {len(results)} methods")
        return df, None
    
    except Exception as e:
        print(f"[DR Dashboard] Error in get_accuracy_comparison: {e}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame(), str(e)

def get_sample_images(limit=5):
    """Get sample test images for analysis."""
    images = []
    if TEST_IMAGES_RAW.exists():
        for img_file in sorted(list(TEST_IMAGES_RAW.glob("*.jpeg"))[:limit]):
            images.append(img_file)
    return images

def generate_results_zip():
    """Generate downloadable ZIP with all results."""
    zip_buffer = io.BytesIO()
    
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
        # Add predictions CSV
        if PREDICTIONS_CSV.exists():
            zf.write(PREDICTIONS_CSV, arcname="predictions.csv")
        
        # Add accuracy comparison
        acc_df, _ = get_accuracy_comparison()
        if acc_df is not None:
            zf.writestr("accuracy_comparison.csv", acc_df.to_csv(index=False))
        
        # Add McNemar results
        if MCNEMAR_CSV.exists():
            zf.write(MCNEMAR_CSV, arcname="mcnemar_tests.csv")
        
        # Add summary JSON
        summary = {
            "generated_at": datetime.now().isoformat(),
            "title": "DR Classification Accuracy Analysis",
            "focus": "Impact of blue light enhancement on diabetic retinopathy classification",
            "preprocessing_methods": 7,
            "test_set_size": len(load_predictions()),
        }
        zf.writestr("summary.json", json.dumps(summary, indent=2))
    
    zip_buffer.seek(0)
    return zip_buffer

# ============================================================================
# GRADIO UI
# ============================================================================

css_content = """
/* Modern dark theme */
body, .gradio-container {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif !important;
    background: #0a0e27 !important;
    color: #e2e8f0 !important;
}

.gradio-container {
    max-width: 1400px !important;
}

#header {
    text-align: center;
    padding: 2rem 0 1.5rem;
    border-bottom: 2px solid #1e293b;
    margin-bottom: 2rem;
}

#header h1 {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #3b82f6, #8b5cf6, #ec4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 0.5rem;
}

#header p {
    color: #64748b;
    font-size: 1rem;
    margin: 0;
}

.panel {
    background: #111827 !important;
    border: 1px solid #1e293b !important;
    border-radius: 8px !important;
    padding: 1.5rem !important;
    margin-bottom: 1rem !important;
}

.section-title {
    font-size: 1.1rem;
    font-weight: 600;
    color: #60a5fa;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.stat-box {
    background: #0f172a !important;
    border-left: 4px solid #3b82f6;
    padding: 1rem;
    border-radius: 4px;
}

.metric {
    display: inline-block;
    margin: 0.5rem 1rem 0.5rem 0;
    padding: 0.5rem 1rem;
    background: #1e293b;
    border-radius: 4px;
    font-family: 'Courier New', monospace;
}

.metric-label {
    color: #94a3b8;
    font-size: 0.85rem;
}

.metric-value {
    color: #3b82f6;
    font-weight: 600;
    font-size: 1.1rem;
}

#enhance-btn {
    background: linear-gradient(135deg, #3b82f6, #8b5cf6) !important;
    border: none !important;
    color: white !important;
    font-weight: 600 !important;
    padding: 0.75rem 1.5rem !important;
    border-radius: 6px !important;
}

#enhance-btn:hover {
    opacity: 0.9 !important;
}

.comparison-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1rem;
}

.comparison-item {
    border: 1px solid #1e293b;
    border-radius: 6px;
    overflow: hidden;
}

.comparison-item img {
    width: 100%;
    height: auto;
}

.comparison-label {
    padding: 0.5rem;
    background: #1e293b;
    color: #94a3b8;
    font-size: 0.85rem;
}
"""

def create_ui():
    """Create Gradio interface."""
    
    with gr.Blocks(title="DR Classification Analysis Dashboard") as demo:
        
        # ────────────────────────────────────────────────────────────────
        # HEADER
        # ────────────────────────────────────────────────────────────────
        with gr.Group(elem_id="header"):
            gr.HTML("<h1>🏥 DR Classification Accuracy Analysis</h1>")
            gr.HTML("<p>Evaluating the impact of blue light enhancement on diabetic retinopathy classification performance</p>")
        
        # ────────────────────────────────────────────────────────────────
        # TAB 1: ACCURACY COMPARISON
        # ────────────────────────────────────────────────────────────────
        with gr.Tab("📊 Accuracy Comparison"):
            with gr.Group(elem_classes=["panel"]):
                gr.HTML('<div class="section-title">📈 Method Comparison Results</div>')
                
                with gr.Row():
                    refresh_btn = gr.Button("🔄 Refresh Data", scale=1)
                
                accuracy_table = gr.Dataframe(
                    label="Accuracy Metrics by Preprocessing Method",
                    interactive=False,
                    wrap=True,
                )
                
                gr.Markdown("""
                ### Key Findings:
                - **Baseline**: Original unenhanced images
                - **Raw LOL**: Standard low-light enhancement
                - **CWB@0.30, CWB@0.50**: Color-wise balance variants
                - **UASE**: Selective enhancement approach
                - **SME-Global, SME-PerImage**: Statistics-matched enhancement variants
                
                The table shows accuracy (% correct), sensitivity (true positive rate), 
                and specificity (true negative rate) for each method.
                """)
        
        # ────────────────────────────────────────────────────────────────
        # TAB 2: SINGLE IMAGE ANALYSIS
        # ────────────────────────────────────────────────────────────────
        with gr.Tab("🖼️ Single Image Analysis"):
            with gr.Group(elem_classes=["panel"]):
                gr.HTML('<div class="section-title">🔬 Test Enhancement on Sample Image</div>')
                
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.HTML('<div class="section-title">Input</div>')
                        input_img = gr.Image(
                            label="Select or Upload Image",
                            type="pil",
                            height=400,
                        )
                        
                        # Sample images dropdown
                        sample_images = get_sample_images(limit=10)
                        sample_labels = [f"Sample {i+1}: {img.stem}" for i, img in enumerate(sample_images)]
                        
                        if sample_labels:
                            sample_dd = gr.Dropdown(
                                choices=sample_labels,
                                label="Load Sample Image",
                                info="Quick test images from dataset"
                            )
                            def load_sample(choice):
                                if not choice:
                                    return None
                                idx = int(choice.split(":")[0].split()[-1]) - 1
                                if idx < len(sample_images):
                                    return Image.open(sample_images[idx])
                                return None
                            sample_dd.change(fn=load_sample, inputs=sample_dd, outputs=input_img)
                    
                    with gr.Column(scale=1):
                        gr.HTML('<div class="section-title">Settings</div>')
                        
                        weight_choices = [
                            "LOLv1/w_perc.pth",
                            "LOLv1/wo_perc.pth",
                            "fivek.pth",
                        ]
                        weight_dd = gr.Dropdown(
                            choices=weight_choices,
                            value=weight_choices[0] if weight_choices else None,
                            label="Enhancement Model",
                            info="CIDNet-based models"
                        )
                        
                        gamma_sl = gr.Slider(
                            0.1, 3.0, step=0.1, value=1.0,
                            label="Gamma (input brightness)",
                            info="Lower → brighter"
                        )
                        
                        alpha_s_sl = gr.Slider(
                            0.5, 2.0, step=0.1, value=1.0,
                            label="Saturation",
                        )
                        
                        alpha_i_sl = gr.Slider(
                            0.5, 2.0, step=0.1, value=1.0,
                            label="Illumination",
                        )
                        
                        enhance_btn = gr.Button(
                            "✨ Enhance",
                            elem_id="enhance-btn",
                            scale=1
                        )
                    
                    with gr.Column(scale=1):
                        gr.HTML('<div class="section-title">Output</div>')
                        output_img = gr.Image(
                            label="Enhanced Result",
                            type="pil",
                            height=400,
                            interactive=False,
                        )
                
                def enhance_handler(input_img, weight, gamma, alpha_s, alpha_i):
                    if input_img is None:
                        return None
                    try:
                        weight_path = os.path.join(_parent, "weights", weight)
                        enhanced = enhance_image(input_img, weight_path, gamma, alpha_s, alpha_i)
                        return enhanced
                    except Exception as e:
                        print(f"Enhancement error: {e}")
                        return None
                
                enhance_btn.click(
                    fn=enhance_handler,
                    inputs=[input_img, weight_dd, gamma_sl, alpha_s_sl, alpha_i_sl],
                    outputs=output_img,
                )
        
        # ────────────────────────────────────────────────────────────────
        # TAB 3: COLOR ANALYSIS
        # ────────────────────────────────────────────────────────────────
        with gr.Tab("🎨 Color Analysis"):
            with gr.Group(elem_classes=["panel"]):
                gr.HTML('<div class="section-title">🔬 Image Enhancement & Color Change Analysis</div>')
                gr.Markdown("**Workflow**: 1) Upload image → 2) Configure enhancement → 3) Enhance → 4) Analyze color changes automatically")
                
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.HTML('<div class="section-title">Step 1: Upload & Configure</div>')
                        
                        # Upload input image
                        analysis_input_img = gr.Image(
                            label="Upload Image to Enhance",
                            type="pil",
                            height=350,
                        )
                        
                        # Enhancement model selection
                        analysis_weight_dd = gr.Dropdown(
                            choices=[
                                "LOLv1/w_perc.pth",
                                "LOLv1/wo_perc.pth",
                                "fivek.pth",
                            ],
                            value="LOLv1/w_perc.pth",
                            label="Enhancement Model",
                            info="Choose enhancement style"
                        )
                        
                        # Parameters
                        analysis_gamma_sl = gr.Slider(
                            0.1, 3.0, step=0.1, value=1.0,
                            label="Gamma (input brightness)",
                            info="Lower → brighter"
                        )
                        
                        analysis_alpha_s_sl = gr.Slider(
                            0.5, 2.0, step=0.1, value=1.0,
                            label="Saturation",
                        )
                        
                        analysis_alpha_i_sl = gr.Slider(
                            0.5, 2.0, step=0.1, value=1.0,
                            label="Illumination",
                        )
                        
                        # One-click enhance button
                        analysis_enhance_btn = gr.Button(
                            "✨ Enhance & Analyze",
                            scale=1,
                            variant="primary"
                        )
                    
                    with gr.Column(scale=1):
                        gr.HTML('<div class="section-title">Step 2: Enhanced Image</div>')
                        analysis_output_img = gr.Image(
                            label="Enhanced Result",
                            type="pil",
                            height=350,
                            interactive=False,
                        )
                
                # Results section
                with gr.Group(elem_classes=["panel"]):
                    gr.HTML('<div class="section-title">📈 Color Change Metrics</div>')
                    
                    color_stats = gr.Dataframe(
                        label="RGB & HSV Change Statistics",
                        interactive=False,
                        wrap=True,
                    )
                
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.HTML('<div class="section-title">Channel Comparison</div>')
                        channel_chart = gr.Image(
                            label="RGB Channel Changes Chart",
                            type="pil",
                            interactive=False,
                        )
                    
                    with gr.Column(scale=1):
                        gr.HTML('<div class="section-title">Summary Statistics</div>')
                        summary_stats = gr.Textbox(
                            label="Analysis Summary",
                            interactive=False,
                            lines=10,
                            max_lines=14,
                        )
                
                def enhance_and_analyze_colors(input_img, weight, gamma, alpha_s, alpha_i):
                    """Enhance image and automatically analyze color changes."""
                    if input_img is None:
                        return None, None, None, "❌ Please upload an image first"
                    
                    try:
                        # Step 1: Enhance the image
                        weight_path = os.path.join(_parent, "weights", weight)
                        enhanced_img = enhance_image(input_img, weight_path, gamma, alpha_s, alpha_i)
                        
                        if enhanced_img is None:
                            return None, None, None, "❌ Enhancement failed"
                        
                        # Step 2: Analyze color changes automatically
                        changes = analyze_color_changes(input_img, enhanced_img)
                        
                        # Create statistics dataframe
                        stats_data = {
                            'Metric': [
                                'Red Channel Change',
                                'Green Channel Change',
                                'Blue Channel Change',
                                'Red Std Dev',
                                'Green Std Dev',
                                'Blue Std Dev',
                                'Mean Pixel Change',
                                'Max Pixel Change',
                                'Hue Shift (degrees)',
                                'Saturation Change (%)',
                                'Brightness Change (%)',
                            ],
                            'Value': [
                                f"{changes['rgb_r_change']:.2f}",
                                f"{changes['rgb_g_change']:.2f}",
                                f"{changes['rgb_b_change']:.2f}",
                                f"{changes['rgb_r_std']:.2f}",
                                f"{changes['rgb_g_std']:.2f}",
                                f"{changes['rgb_b_std']:.2f}",
                                f"{changes['mean_pixel_change']:.2f}",
                                f"{changes['max_pixel_change']:.2f}",
                                f"{changes['hue_change']:.2f}",
                                f"{changes['saturation_change']:.2f}",
                                f"{changes['brightness_change']:.2f}",
                            ]
                        }
                        stats_df = pd.DataFrame(stats_data)
                        
                        # Create channel comparison chart
                        chart = create_channel_comparison_figure(input_img, enhanced_img)
                        
                        # Summary text
                        summary = f"""
═════════════════════════════════════════════════════════════
🎨 COLOR ENHANCEMENT ANALYSIS REPORT
═════════════════════════════════════════════════════════════

📊 RGB CHANNEL CHANGES:
  • Red:   {changes['rgb_r_change']:+.2f} (±{changes['rgb_r_std']:.2f})
  • Green: {changes['rgb_g_change']:+.2f} (±{changes['rgb_g_std']:.2f})
  • Blue:  {changes['rgb_b_change']:+.2f} (±{changes['rgb_b_std']:.2f})

🎯 OVERALL PIXEL CHANGES:
  • Mean Change per Pixel: {changes['mean_pixel_change']:.2f}
  • Maximum Change: {changes['max_pixel_change']:.2f}

🌈 PERCEPTUAL CHANGES (HSV):
  • Hue Shift: {changes['hue_change']:.1f}°
  • Saturation Change: {changes['saturation_change']:+.1f}%
  • Brightness Change: {changes['brightness_change']:+.1f}%

💡 INTERPRETATION:
"""
                        # Add interpretation based on changes
                        if changes['brightness_change'] > 20:
                            summary += f"  ✓ Significant brightening (+{changes['brightness_change']:.1f}%)\n"
                        elif changes['brightness_change'] < -20:
                            summary += f"  ✓ Significant darkening ({changes['brightness_change']:.1f}%)\n"
                        else:
                            summary += f"  ✓ Moderate brightness adjustment ({changes['brightness_change']:+.1f}%)\n"
                        
                        if changes['saturation_change'] > 10:
                            summary += f"  ✓ Increased saturation/vibrancy (+{changes['saturation_change']:.1f}%)\n"
                        elif changes['saturation_change'] < -10:
                            summary += f"  ✓ Reduced saturation ({changes['saturation_change']:.1f}%)\n"
                        else:
                            summary += f"  ✓ Saturation relatively stable ({changes['saturation_change']:+.1f}%)\n"
                        
                        summary += f"\n  Mean pixel-wise color distance: {changes['mean_pixel_change']:.2f}/255"
                        summary += f"\n  (0=no change, 255=maximum change)\n"
                        summary += f"\n✅ Enhancement completed successfully!"
                        
                        return enhanced_img, stats_df, chart, summary
                    
                    except Exception as e:
                        return None, None, None, f"❌ Error: {str(e)}"
                
                analysis_enhance_btn.click(
                    fn=enhance_and_analyze_colors,
                    inputs=[analysis_input_img, analysis_weight_dd, analysis_gamma_sl, analysis_alpha_s_sl, analysis_alpha_i_sl],
                    outputs=[analysis_output_img, color_stats, channel_chart, summary_stats],
                )
        
        # ────────────────────────────────────────────────────────────────
        # TAB 4: STATISTICAL ANALYSIS
        # ────────────────────────────────────────────────────────────────
        with gr.Tab("📉 Statistical Analysis"):
            with gr.Group(elem_classes=["panel"]):
                gr.HTML('<div class="section-title">📊 McNemar Test Results</div>')
                gr.Markdown("""
                McNemar's test compares two classification methods to determine if their 
                disagreement is statistically significant.
                
                - **b01**: False Negatives (should be positive, but predicted negative)
                - **b10**: False Positives (should be negative, but predicted positive)
                - **p-value**: Statistical significance (lower is more significant)
                """)
                
                mcnemar_table = gr.Dataframe(
                    label="McNemar Pairwise Comparisons",
                    interactive=False,
                    wrap=True,
                )
            
            with gr.Group(elem_classes=["panel"]):
                gr.HTML('<div class="section-title">🎯 Key Insights</div>')
                insights_md = gr.Markdown("""
                ### Findings:
                1. **Blue Light Impact**: Enhanced images show varying classification accuracy
                2. **Statistical Significance**: McNemar tests reveal significant differences between methods
                3. **Trade-offs**: Enhancement improves visibility but can affect classifier confidence
                """)
        
        # ────────────────────────────────────────────────────────────────
        # TAB 4: DATA EXPORT
        # ────────────────────────────────────────────────────────────────
        with gr.Tab("💾 Export Results"):
            with gr.Group(elem_classes=["panel"]):
                gr.HTML('<div class="section-title">📥 Download Data</div>')
                
                with gr.Row():
                    # Create a temporary file approach for ZIP download
                    export_status = gr.Textbox(label="Export Status", interactive=False, value="Ready")
                
                gr.Markdown("""
                ### Available Downloads:
                - **Predictions CSV** - All classification predictions
                - **Accuracy Comparison CSV** - Metrics summary  
                - **McNemar Results CSV** - Statistical test results
                
                Use the refresh button in the Accuracy tab to load latest data, then right-click to save tables as CSV.
                """)
                
                predictions = load_predictions()
                if not predictions.empty:
                    # Display predictions summary
                    gr.Markdown(f"**Predictions Dataset**: {len(predictions)} images analyzed")
                    pred_display = gr.Dataframe(
                        value=predictions.head(10),
                        label="Predictions (first 10 rows)",
                        interactive=False,
                    )
                    
                    # Accuracy comparison
                    acc_df, _ = get_accuracy_comparison()
                    if acc_df is not None:
                        gr.Markdown("**Accuracy Comparison by Method**:")
                        acc_display = gr.Dataframe(
                            value=acc_df,
                            label="Accuracy Metrics",
                            interactive=False,
                        )
        
        # Refresh button handler
        def refresh_handler():
            try:
                acc_df, err = get_accuracy_comparison()
                if err:
                    print(f"[DR Dashboard] Accuracy error: {err}")
                mcnemar_df = load_mcnemar()
                return acc_df if not acc_df.empty else pd.DataFrame(), mcnemar_df if not mcnemar_df.empty else pd.DataFrame()
            except Exception as e:
                print(f"[DR Dashboard] Error in refresh_handler: {e}")
                return pd.DataFrame(), pd.DataFrame()
        
        # Set initial data on load
        def on_ui_load():
            return refresh_handler()
        
        # Click handler for refresh button
        refresh_btn.click(
            fn=refresh_handler,
            inputs=[],
            outputs=[accuracy_table, mcnemar_table],
        )
        
        # Load initial data when component mounts
        demo.load(
            fn=on_ui_load,
            inputs=[],
            outputs=[accuracy_table, mcnemar_table],
        )
    
    return demo

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="DR Classification Accuracy Analysis Dashboard")
    parser.add_argument("--port", type=int, default=7862, help="Gradio server port")
    parser.add_argument("--share", action="store_true", help="Create public Gradio link")
    args = parser.parse_args()
    
    demo = create_ui()
    demo.launch(server_port=args.port, share=args.share, show_error=True)

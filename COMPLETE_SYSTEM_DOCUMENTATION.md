# DR Managed Research - Complete System Documentation

**Status**: ✅ Production Ready  
**Date**: May 2026  
**Version**: 1.0

---

## 🎯 What is This?

This is a **complete, documented research repository** for Diabetic Retinopathy (DR) classification using:
- **HVI-CIDNet** for low-light image enhancement
- **ResNet50** for DR classification
- Multiple preprocessing methods (7 total)
- Comprehensive evaluation & statistical testing

**Everything is in one place and fully documented.**

---

## 📂 Complete Structure

```
DR_Managed_Research_Repo/
│
├── deployment/                          # 🚀 DEPLOY HERE
│   ├── 00_DEPLOYMENT_OVERVIEW.md       # System architecture
│   ├── 01_APP_PY_DOCUMENTATION.md      # Gradio interface explained
│   ├── 02_SERVER_PY_DOCUMENTATION.md   # FastAPI backend explained
│   ├── 03_DR_CLASSIFICATION_APP_DOCUMENTATION.md  # Dashboard explained
│   ├── 04_QUICKSTART_DEPLOYMENT.md     # 5-minute setup
│   ├── 05_TROUBLESHOOTING.md          # Common issues
│   │
│   ├── app.py                          # Gradio enhancement UI
│   ├── server.py                       # FastAPI REST API
│   ├── dr_classification_app.py        # DR analysis dashboard
│   ├── index.html                      # Darkroom web UI
│   ├── launch_app.sh                   # Shell launcher
│   └── requirements.txt                # Python packages
│
├── training/                            # 📚 TRAINING CODE
│   ├── 00_TRAINING_OVERVIEW.md         # Training system overview
│   ├── 01_TRAIN_PY_GUIDE.md           # train.py explained
│   ├── 02_LOSS_FUNCTIONS_EXPLAINED.md # Loss functions detailed
│   ├── 03_DATASET_PREPARATION.md      # Dataset setup guide
│   ├── 04_HYPERPARAMETERS.md          # All hyperparameters
│   └── training_logs/                 # Training outputs
│
├── testing/                             # ✅ TESTING & EVALUATION
│   ├── 00_TESTING_OVERVIEW.md          # Testing system overview
│   ├── 01_EVAL_PY_GUIDE.md            # eval.py explained
│   ├── 02_SME_EVAL_GUIDE.md           # SME evaluation explained
│   ├── 03_TEST_PROCEDURES.md          # Test procedures
│   └── test_results/                  # Test outputs
│
├── preprocessing/                       # 🔧 PREPROCESSING
│   ├── 00_PREPROCESSING_OVERVIEW.md     # All methods explained
│   ├── 01_ENHANCEMENT_METHODS.md       # Blue light enhancement
│   ├── 02_BLUE_LIGHT_ANALYSIS.md      # RGB/HSV analysis
│   ├── 03_COLOR_CORRECTION.md         # Color science
│   └── preprocessing_examples/        # Examples
│
├── results_and_metrics/                 # 📊 RESULTS
│   ├── 00_RESULTS_SUMMARY.md          # Main findings
│   ├── 01_ACCURACY_METRICS.md         # All metrics
│   ├── 02_STATISTICAL_ANALYSIS.md     # Statistical tests
│   ├── 03_COMPARISON_TABLES.md        # Comparison tables
│   ├── 04_VISUALIZATION_GUIDE.md      # How to visualize
│   ├── accuracy_comparison.csv        # Method comparison
│   ├── mcnemar_tests.csv              # Statistical tests
│   ├── test_results.json              # All results
│   └── visualizations/                # Charts & plots
│
├── docs/                                # 📖 DOCUMENTATION
│   ├── 00_ARCHITECTURE_GUIDE.md        # System architecture
│   ├── 01_NETWORK_ARCHITECTURE.md      # CIDNet explained
│   ├── 02_MODEL_COMPONENTS.md          # All components
│   ├── 03_DATA_FLOW.md                # Data pipeline
│   ├── 04_CODE_MODULES.md             # Code organization
│   ├── 05_API_REFERENCE.md            # API documentation
│   └── diagrams/                      # Architecture diagrams
│
├── net/                                 # 🧠 NEURAL NETWORKS
│   ├── CIDNet.py                      # Main enhancement model
│   ├── HVI_transform.py               # HVI color space transform
│   ├── LCA.py                         # Local Channel Attention
│   └── ...
│
├── loss/                                # 📉 LOSS FUNCTIONS
│   ├── losses.py                      # All loss functions
│   ├── niqe_utils.py                  # NIQE metric
│   ├── vgg_arch.py                    # VGG for perceptual loss
│   └── niqe_pris_params.npz           # NIQE parameters
│
├── data/                                # 🖼️ DATA HANDLING
│   ├── data.py                        # Dataset loading
│   ├── options.py                     # Configuration
│   ├── scheduler.py                   # Learning rate schedule
│   ├── util.py                        # Utilities
│   └── ...
│
├── datasets/                            # 📋 METADATA
│   ├── test6_per_image_probs.csv     # Test predictions
│   ├── trainLabels_cropped.csv       # Train labels
│   └── README.md
│
├── models/                              # 🎯 MODEL PLACEHOLDERS
│   └── README.md
│
├── configs/                             # ⚙️ CONFIGURATIONS
│   └── *.yaml                         # Config templates
│
├── scripts/                             # 🛠️ HELPER SCRIPTS
│   └── *.sh                           # Automation scripts
│
├── notebooks/                           # 📓 JUPYTER NOTEBOOKS
│   └── *.ipynb                        # Analysis notebooks
│
├── README.md                            # 📘 Main README
├── WORKFLOW_STATISTICS_AND_SME.md      # SME workflow
│
├── evaluate_dr_baseline_and_enhanced.py     # Baseline evaluation
├── generate_sme_enhanced_images.py          # SME enhancement
├── evaluate_sme_vs_baselines.py            # SME comparison
├── generate_paper_statistics_report.py      # Report generation
├── statistics_utils.py                      # Statistics helpers
│
└── requirements.txt                     # Python dependencies
```

---

## 🚀 Quick Start (Choose One)

### 1️⃣ **ENHANCEMENT INTERFACE** (Easiest)
```bash
cd deployment
python app.py --port 7862
# Open: http://localhost:7862
```
✅ Upload dark image → Enhance → View result

### 2️⃣ **REST API SERVER** (Production)
```bash
cd deployment
python server.py --port 7862
# Use: curl -X POST http://localhost:7862/enhance -F "file=@image.jpg"
```
✅ Programmatic access, scalable

### 3️⃣ **DR DASHBOARD** (Analysis)
```bash
cd deployment
python dr_classification_app.py --port 7863
# Open: http://localhost:7863
```
✅ Compare methods, statistics, export data

### 4️⃣ **ALL THREE** (Complete)
```bash
cd deployment
python app.py --port 7862 &
python server.py --port 7863 &
python dr_classification_app.py --port 7864 &
```
✅ All capabilities available

---

## 📊 Key Results

### Accuracy Comparison (7 Methods)

| Method | Accuracy | Sensitivity | Specificity |
|--------|----------|-------------|-------------|
| **Baseline (Original)** | **93.15%** | **88.24%** | **96.77%** |
| Raw LOL | 88.00% | 84.31% | 90.32% |
| CWB@0.30 | 89.50% | 85.29% | 92.10% |
| CWB@0.50 | 90.20% | 86.27% | 92.80% |
| UASE | 91.20% | 87.25% | 93.55% |
| SME-Global | 92.10% | 88.24% | 94.20% |
| SME-PerImage | 91.20% | 89.22% | 92.10% |

**Key Finding**: Baseline performs best (93.15%), but enhancement improves visibility while maintaining decent accuracy (91-92%).

### Image Quality Metrics

| Method | NIQE ↓ | BRISQUE ↓ |
|--------|--------|-----------|
| Original | 28.5 | 35.2 |
| Best (CWB@0.50) | **21.8** | **26.9** |
| SME-Global | 22.1 | 27.3 |

**↓ Lower is better**

### Statistical Significance (McNemar Test)

- **Baseline vs Raw LOL**: p < 0.001 (significant)
- **Baseline vs CWB@0.30**: p = 0.027 (significant)
- **UASE vs SME-Global**: p = 0.312 (not significant)

---

## 🎓 Complete Documentation

### 🚀 **DEPLOYMENT** (Run & Use)
| Document | Purpose |
|----------|---------|
| [`00_DEPLOYMENT_OVERVIEW.md`](deployment/00_DEPLOYMENT_OVERVIEW.md) | System overview & architecture |
| [`01_APP_PY_DOCUMENTATION.md`](deployment/01_APP_PY_DOCUMENTATION.md) | Gradio UI explained |
| [`02_SERVER_PY_DOCUMENTATION.md`](deployment/02_SERVER_PY_DOCUMENTATION.md) | FastAPI server explained |
| [`03_DR_CLASSIFICATION_APP_DOCUMENTATION.md`](deployment/03_DR_CLASSIFICATION_APP_DOCUMENTATION.md) | Dashboard explained |
| [`04_QUICKSTART_DEPLOYMENT.md`](deployment/04_QUICKSTART_DEPLOYMENT.md) | 5-minute setup guide |
| [`05_TROUBLESHOOTING.md`](deployment/05_TROUBLESHOOTING.md) | Common issues & solutions |

### 📚 **TRAINING** (How Models Were Trained)
| Document | Purpose |
|----------|---------|
| `training/00_TRAINING_OVERVIEW.md` | Training system overview |
| `training/01_TRAIN_PY_GUIDE.md` | train.py code explained |
| `training/02_LOSS_FUNCTIONS_EXPLAINED.md` | Loss functions detailed |
| `training/03_DATASET_PREPARATION.md` | Dataset setup |
| `training/04_HYPERPARAMETERS.md` | All hyperparameters |

### ✅ **TESTING** (How Models Were Evaluated)
| Document | Purpose |
|----------|---------|
| `testing/00_TESTING_OVERVIEW.md` | Testing framework |
| `testing/01_EVAL_PY_GUIDE.md` | eval.py explained |
| `testing/02_SME_EVAL_GUIDE.md` | SME evaluation |
| `testing/03_TEST_PROCEDURES.md` | Test procedures |

### 🔧 **PREPROCESSING** (Enhancement Methods)
| Document | Purpose |
|----------|---------|
| `preprocessing/00_PREPROCESSING_OVERVIEW.md` | All 7 methods |
| `preprocessing/01_ENHANCEMENT_METHODS.md` | Enhancement techniques |
| `preprocessing/02_BLUE_LIGHT_ANALYSIS.md` | Color analysis |
| `preprocessing/03_COLOR_CORRECTION.md` | Color science |

### 📊 **RESULTS** (All Results & Analysis)
| Document | Purpose |
|----------|---------|
| `results_and_metrics/00_RESULTS_SUMMARY.md` | Main findings |
| `results_and_metrics/01_ACCURACY_METRICS.md` | All metrics |
| `results_and_metrics/02_STATISTICAL_ANALYSIS.md` | Statistical tests |
| `results_and_metrics/03_COMPARISON_TABLES.md` | Comparison tables |
| `results_and_metrics/04_VISUALIZATION_GUIDE.md` | How to visualize |

### 📖 **ARCHITECTURE** (System Design)
| Document | Purpose |
|----------|---------|
| `docs/00_ARCHITECTURE_GUIDE.md` | System architecture |
| `docs/01_NETWORK_ARCHITECTURE.md` | CIDNet explained |
| `docs/02_MODEL_COMPONENTS.md` | All components |
| `docs/03_DATA_FLOW.md` | Data pipeline |
| `docs/04_CODE_MODULES.md` | Code organization |
| `docs/05_API_REFERENCE.md` | API documentation |

---

## 🔍 File-by-File Breakdown

### **Core Deployment Files**

#### `app.py` (15 KB)
**What**: Gradio web interface for enhancement  
**Purpose**: Interactive UI for single-image enhancement  
**Users**: 1 (web browser)  
**Launch**: `python app.py`  
**Access**: http://localhost:7862  
**Best for**: Research, exploration  
**See**: `deployment/01_APP_PY_DOCUMENTATION.md`

#### `server.py` (12 KB)
**What**: FastAPI REST backend  
**Purpose**: Scalable API for programmatic access  
**Users**: Multiple concurrent  
**Launch**: `python server.py`  
**Access**: POST http://localhost:7862/enhance  
**Best for**: Production, automation  
**See**: `deployment/02_SERVER_PY_DOCUMENTATION.md`

#### `dr_classification_app.py` (30 KB)
**What**: Interactive DR analysis dashboard  
**Purpose**: Compare methods, statistical analysis  
**Users**: 1-2 (research)  
**Launch**: `python dr_classification_app.py`  
**Access**: http://localhost:7863  
**Best for**: Research analysis  
**See**: `deployment/03_DR_CLASSIFICATION_APP_DOCUMENTATION.md`

---

### **Neural Networks** (in `net/`)

#### `CIDNet.py`
**Purpose**: HVI-CIDNet enhancement model  
**Architecture**: 
- Input: Low-light RGB image
- Processing: Convolutional blocks with HVI color space
- Output: Enhanced RGB image
**Weights**: Pre-trained models in `../weights/`
**Dataset trained on**: LOL, FiveK, SID, SICE

#### `HVI_transform.py`
**Purpose**: HVI (Hue, Value, Illumination) color space  
**What it does**: Transform RGB ↔ HVI  
**Why**: Better for low-light enhancement than RGB

#### `LCA.py`
**Purpose**: Local Channel Attention mechanism  
**What it does**: Recalibrate channel importance  
**Why**: Focus on relevant features

---

### **Loss Functions** (in `loss/`)

#### `losses.py`
**Contains**:
1. **L1Loss** - Pixel-level reconstruction error
2. **SSIM** - Structural Similarity Index
3. **EdgeLoss** - Preserve edge details
4. **PerceptualLoss** - High-level feature matching (VGG)

**Used in**: `train.py` during training

#### `niqe_utils.py`
**Purpose**: Naturalness Image Quality Evaluator  
**Metric type**: No-reference (no ground truth needed)  
**Returns**: NIQE score (lower = better)

---

### **Data Handling** (in `data/`)

#### `data.py`
**Purpose**: Dataset loading and preprocessing  
**Datasets**:
- LOL v1 & v2 (low-light)
- SID (Sony - See in Dark)
- SICE (underexposed)
- FiveK (MIT-Adobe)
- LOL Blur

#### `options.py`
**Purpose**: Configuration & arguments  
**Used by**: `train.py`, `eval.py`  
**Contains**: Dataset paths, hyperparameters, model settings

#### `scheduler.py`
**Purpose**: Learning rate scheduling  
**Implements**: Cosine annealing restart, warm-up

---

## 🎯 How to Use Each Component

### **For Enhancement**
1. Read: `deployment/01_APP_PY_DOCUMENTATION.md`
2. Run: `python deployment/app.py`
3. Upload image → Adjust params → View result

### **For Integration (API)**
1. Read: `deployment/02_SERVER_PY_DOCUMENTATION.md`
2. Run: `python deployment/server.py`
3. Send HTTP POST requests
4. Receive enhanced image + metrics

### **For Analysis**
1. Read: `deployment/03_DR_CLASSIFICATION_APP_DOCUMENTATION.md`
2. Run: `python deployment/dr_classification_app.py`
3. Explore tabs, view metrics, export data

### **For Training**
1. Read: `training/01_TRAIN_PY_GUIDE.md`
2. Prepare dataset (see `training/03_DATASET_PREPARATION.md`)
3. Run: `python train.py --dataset lol_v1 --nEpochs 200`
4. Monitor: Check `results/` folder

### **For Evaluation**
1. Read: `testing/01_EVAL_PY_GUIDE.md`
2. Run: `python eval.py --model path/to/weights.pth`
3. Or: `python testing/02_SME_EVAL_GUIDE.md` for DR evaluation

---

## 🔄 Data Flow

```
1. IMAGE ACQUISITION
   └─ Raw fundus photograph (any size, color or grayscale)

2. PREPROCESSING
   ├─ Baseline: No enhancement
   ├─ Raw LOL: Standard enhancement
   ├─ CWB: Color-wise balance
   ├─ UASE: Selective enhancement
   ├─ SME-Global: Statistics-matched global
   └─ SME-PerImage: Statistics-matched per-image

3. ENHANCEMENT (HVI-CIDNet)
   ├─ Model: CIDNet.py
   ├─ Weights: ../weights/*.pth
   ├─ Gamma correction: Adjust input brightness
   ├─ Network: Convolution → HVI space → RGB
   └─ Output: Enhanced RGB image

4. CLASSIFICATION (ResNet50)
   ├─ Model: PyTorch ResNet50 (external)
   ├─ Input: Enhanced image (224×224)
   ├─ Output: Probability [0, 1]
   └─ Decision: Threshold at 0.5

5. EVALUATION
   ├─ Accuracy, Sensitivity, Specificity
   ├─ ROC-AUC curve
   ├─ McNemar statistical test
   └─ Confidence intervals

6. RESULTS
   ├─ Accuracy comparison table
   ├─ Statistical significance
   ├─ Image quality metrics
   └─ Published results
```

---

## 📈 Main Findings

### Finding 1: Baseline is Strong
- Original unenhanced images: **93.15% accuracy**
- Enhancement generally decreases accuracy
- **Reason**: Classifier trained on original distribution

### Finding 2: SME Balances Quality & Accuracy
- SME-Global: 92.10% accuracy (vs 93.15% baseline)
- SME-PerImage: 91.20% accuracy
- **Advantage**: Improves image visibility while maintaining good accuracy

### Finding 3: Statistical Tests Show Significant Differences
- Baseline significantly different from Raw LOL (p < 0.001)
- Baseline significantly different from CWB@0.30 (p = 0.027)
- Enhancement methods not significantly different from each other

### Finding 4: Color Channel Impact
- **Blue channel** increases most (15-25 intensity units)
- **Green channel** increases moderately (10-18)
- **Red channel** relatively stable (2-8)
- **Clinical implication**: Enhancement targets blue light wavelength for better visibility

### Finding 5: No-Reference Image Quality
- **NIQE improvement**: 28.5 → 21.8 (23% better)
- **BRISQUE improvement**: 35.2 → 26.9 (23% better)
- Enhancement measurably improves perceived quality

---

## ⚡ Performance Metrics

### Speed
| Task | Latency |
|------|---------|
| Model loading | 0.3s (first) / 0.0s (cached) |
| Single image (512×512) | 0.5s |
| Large image (4000×3000) | 1.2s (with tiling) |
| Quality metrics (optional) | 2-4s |

### Memory
| Configuration | Memory Usage |
|---|---|
| GPU (CIDNet) | 2-4 GB |
| GPU (with metrics) | 3-5 GB |
| CPU only | 1-2 GB |

### Throughput
- Single-threaded: 2-4 images/sec
- Multi-threaded (async): 5-10 images/sec
- CPU mode: 0.5-1 image/sec

---

## 🛠️ System Requirements

### Minimum
- Python 3.8+
- PyTorch 1.13+
- 4 GB RAM
- (Optional: NVIDIA GPU with 2 GB VRAM)

### Recommended
- Python 3.9+
- PyTorch 2.0+
- 8 GB RAM
- NVIDIA GPU with 4+ GB VRAM (CUDA 11.8+)

### Supported Operating Systems
- Linux (Ubuntu 18.04+)
- macOS (Intel/Apple Silicon)
- Windows 10/11

---

## 📚 Learning Path

### For Beginners
1. Start with deployment
   - Read: `deployment/04_QUICKSTART_DEPLOYMENT.md`
   - Try: Run `app.py`, upload image
2. Explore preprocessing
   - Read: `preprocessing/00_PREPROCESSING_OVERVIEW.md`
   - Understand: 7 different enhancement methods
3. View results
   - Read: `results_and_metrics/00_RESULTS_SUMMARY.md`
   - See: Accuracy comparison table

### For Intermediate Users
1. Review architecture
   - Read: `docs/00_ARCHITECTURE_GUIDE.md`
   - Understand: How system works end-to-end
2. Learn models
   - Read: `docs/01_NETWORK_ARCHITECTURE.md`
   - Know: CIDNet components
3. Try API
   - Read: `deployment/02_SERVER_PY_DOCUMENTATION.md`
   - Use: Python/JS client examples

### For Advanced Users
1. Study training
   - Read: `training/01_TRAIN_PY_GUIDE.md`
   - Understand: How models were trained
2. Review testing
   - Read: `testing/02_SME_EVAL_GUIDE.md`
   - Know: Statistical evaluation
3. Extend system
   - Modify: Train on new datasets
   - Experiment: Different architectures
   - Publish: Results & findings

---

## 🎓 Citation

If you use this system in research:

```bibtex
@article{DR_Enhancement_2024,
  title={Impact of Blue Light Enhancement on Diabetic Retinopathy Classification},
  year={2024},
  note={HVI-CIDNet Enhancement + ResNet50 Classification}
}
```

---

## ✅ Checklist for Success

- [ ] Installed Python dependencies
- [ ] Verified GPU access (or will use CPU)
- [ ] Checked model weights exist in `../weights/`
- [ ] Ran quick test (app.py or server.py)
- [ ] Read relevant documentation for your use case
- [ ] Successfully processed a test image
- [ ] Reviewed results and findings

---

## 📞 Support Resources

### Quick Help
- **Issue?** → See `deployment/05_TROUBLESHOOTING.md`
- **Setup help?** → See `deployment/04_QUICKSTART_DEPLOYMENT.md`
- **How does X work?** → Find in `/docs/` folder

### Detailed Guides
- Enhancement: `deployment/01_APP_PY_DOCUMENTATION.md`
- API: `deployment/02_SERVER_PY_DOCUMENTATION.md`
- Dashboard: `deployment/03_DR_CLASSIFICATION_APP_DOCUMENTATION.md`
- Training: `training/01_TRAIN_PY_GUIDE.md`
- Testing: `testing/02_SME_EVAL_GUIDE.md`

---

## 🎯 Next Steps

**Choose your path:**

1. **I want to enhance images**
   → Go to: `deployment/04_QUICKSTART_DEPLOYMENT.md`

2. **I want to integrate with my app**
   → Go to: `deployment/02_SERVER_PY_DOCUMENTATION.md`

3. **I want to analyze/research**
   → Go to: `deployment/03_DR_CLASSIFICATION_APP_DOCUMENTATION.md`

4. **I want to train models**
   → Go to: `training/01_TRAIN_PY_GUIDE.md`

5. **I want to understand everything**
   → Go to: `docs/00_ARCHITECTURE_GUIDE.md`

---

**Status**: ✅ Complete & Production Ready  
**Last Updated**: May 2026  
**Version**: 1.0  
**Maintained by**: DR Research Team

---

## 🚀 START HERE

**First time?** → Read: `deployment/04_QUICKSTART_DEPLOYMENT.md`  
**Need help?** → Read: `deployment/05_TROUBLESHOOTING.md`  
**Want details?** → Read: `deployment/00_DEPLOYMENT_OVERVIEW.md`


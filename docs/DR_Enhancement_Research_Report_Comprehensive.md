# Comprehensive Research Report: DR Classification Under Low-Light Enhancement Variants

## 1) Study Overview

This document consolidates all major work performed in the current workspace for research-paper usage, including:

- task framing,
- data sources and splits,
- modeling/enhancement methods,
- evaluation protocol,
- statistical testing,
- SME (Statistics-Matched Enhancement) implementation,
- result artifacts and integrity checks,
- conclusions and limitations.

The scope is diabetic retinopathy (DR) binary classification robustness under multiple enhancement strategies, with controlled per-image comparison and paired statistics.

---

## 2) Project and Runtime Context

### 2.1 Workspace Roots

- Main project code:
  - `/mnt/Storage/Projects/Major project current`
- DR dataset/experiment root:
  - `/mnt/Storage/dataformajor/extension/diabetic`

### 2.2 Key Scripts Used

- `evaluate_dr_baseline_and_enhanced.py`
- `generate_paper_statistics_report.py`
- `statistics_utils.py`
- `generate_sme_enhanced_images.py`
- `evaluate_sme_vs_baselines.py`
- `WORKFLOW_STATISTICS_AND_SME.md`

### 2.3 Dependency Stack (Observed)

From `requirements_stable.txt` and project requirements:

- Python ~3.8 (for DR eval stack)
- `fastai==1.0.61`
- `torch==1.13.1`
- `torchvision==0.14.1`
- `numpy==1.23.5`
- `pandas==1.5.3`
- `scikit-learn==1.1.3`
- `Pillow==9.5.0`
- `statsmodels` (for statistical routines in pipeline)

---

## 3) Dataset, Labels, and Splits

### 3.1 DR Labels and Images

- Labels CSV:
  - `/mnt/Storage/dataformajor/extension/diabetic/trainLabels_cropped.csv`
- Retinal image folder:
  - `/mnt/Storage/dataformajor/extension/diabetic/resized_train_cropped/resized_train_cropped`

### 3.2 Label Taxonomy

The DR grade field is `level` with observed full-data counts:

- `level=0`: 25,802
- `level=1`: 2,438
- `level=2`: 5,288
- `level=3`: 872
- `level=4`: 708
- Total: **35,108** images

### 3.3 Binary Mapping Used in Evaluation

In the evaluation script (`evaluate_dr_baseline_and_enhanced.py`), binary disease target is:

- `label_bin = (level > 1)`
  - class `1`: moderate-or-worse DR
  - class `0`: normal + mild

Corresponding global binary counts:

- negative (0): 28,240
- positive (1): 6,868

### 3.4 Canonical 2000-image Test Ordering

Primary fixed-order test file:

- `/mnt/Storage/dataformajor/extension/diabetic/test6_outputs/test6_per_image_probs.csv`

Observed test distribution:

- Total: **2,000**
- `y_true=0`: 1,609
- `y_true=1`: 391
- Positive rate: **0.1955**

The same class distribution appears in `test5_predictions_per_image.csv` (also 2,000 rows).

---

## 4) Methods Evaluated

## 4.1 Classification Backbone

- Baseline classifier loaded from:
  - `/mnt/Storage/dataformajor/extension/diabetic/export.pkl`
- API:
  - fastai v1 (`load_learner` + `learn.predict`)

### 4.2 Low-Light Enhancement Backbone

- Enhancer architecture:
  - `CIDNet` (from HVI-CIDNet)
- Inference enhancement path includes:
  - raw CIDNet output,
  - post-processed hybrid variants,
  - method-selective routing variants.

### 4.3 Main DR Method Family (Headline)

1. **Baseline (Original)**
   - Classifier on original retinal image.

2. **Raw LOL (Raw Enhanced)**
   - Classifier on direct CIDNet-enhanced image.

3. **Fix4**
   - Channel-wise blend between original and enhanced channels,
   - brightness-adaptive blending,
   - global brightness cap rescaling,
   - threshold variants (`thr=0.30` and `thr=0.50`) depending on report.

4. **Selective**
   - Dynamic per-image selection around uncertainty region,
   - available outputs include `pred_selective_fix4`, `pred_selective_clahe`, and `pred_selective_best`.

### 4.4 Additional Ablations Present

- CLAHE only (`clip_limit` and threshold sweeps)
- CLAHE TTA
- CLAHE then Fix4
- Green-only LOL
- Stack-threshold experiments
- Baseline and fine-tuned family comparisons (`test5_*` artifacts)

---

## 5) SME (Statistics-Matched Enhancement) Implementation

### 5.1 Script and Purpose

- Script:
  - `generate_sme_enhanced_images.py`
- Goal:
  - Correct enhanced image channel statistics toward a clean/healthy reference distribution before downstream DR classification.

### 5.2 Reference Statistics Construction

Reference pool settings:

- Images from:
  - `resized_train_cropped/resized_train_cropped`
- Label filter:
  - `level == 0` (healthy)
- Sample size used:
  - `n=1000`
- Mask rule:
  - fundus mask where `max(R,G,B) > 0.08`
- Robust aggregation:
  - median over per-image means/stds

Saved reference JSON:

- `results/reference_stats/sme_reference_rgb_statistics.json`

Key values:

- `mu_ref = [0.4983602, 0.3396293, 0.24618795]`
- `sigma_ref = [0.13284238, 0.09239384, 0.06454441]`

### 5.3 SME Transform

Per channel affine remapping:

\[
\mathbf{x}' = (\mathbf{x} - \mu_{enh}) \odot \frac{\sigma_{ref}}{\sigma_{enh}} + \mu_{ref}
\]

followed by clipping to `[0,1]`, while preserving outside-mask pixels from original enhanced input.

### 5.4 SME Variants

1. **SME-Global**
   - One global enhanced distribution (`mu_enh_global`, `sigma_enh_global`) computed over input enhanced set.

2. **SME-PerImage**
   - Uses per-image masked moments for each image.

### 5.5 SME Inputs/Outputs

Input enhanced directory:

- `/mnt/Storage/dataformajor/extension/diabetic/enhanced_train_test4`

Output directories:

- Global:
  - `results/reference_stats/sme_global_outputs`
- Per-image:
  - `results/reference_stats/sme_perimage_outputs`

Each processed:

- `n_input = 9188`

Channel-shift evidence from reports:

- Before mean-of-means ≈ `[0.6259, 0.4164, 0.2763]`
- After SME-Global ≈ `[0.5006, 0.3391, 0.2510]`
- After SME-PerImage ≈ `[0.4995, 0.3398, 0.2460]`

This confirms expected directional shift toward reference means.

---

## 6) Evaluation Protocol

### 6.1 Prediction Materialization

Core prediction tables:

- Original pipeline materialized:
  - `results/predictions/dr_predictions_test6_original_pipeline_materialized.csv`
- With SME columns appended:
  - `results/predictions/dr_predictions_test6_with_sme_materialized.csv`

Additional direct SME prediction exports:

- `results/predictions/dr_predictions_sme_global.csv`
- `results/predictions/dr_predictions_sme_perimage.csv`

Both SME prediction files were generated on exact 2000-image test ordering.

### 6.2 Metrics

Used metrics:

- Accuracy
- Sensitivity (recall of positive DR class)
- Specificity (recall of negative class)
- Macro-F1

### 6.3 Statistical Inference

Using `generate_paper_statistics_report.py` and `statistics_utils.py`:

- Bootstrap confidence intervals:
  - 95% CI (`alpha=0.05`), typically `n_boot=4000`
- Paired significance test:
  - McNemar vs reference method (Baseline)

Saved artifacts per run:

- `*.table.txt`
- `*.report.json`
- `*.mcnemar.csv`

---

## 7) Main Results (Headline + SME)

Source files:

- `results/final_reports/dr_headline_baseline_family.table.txt`
- `results/final_reports/dr_headline_plus_sme.table.txt`
- `results/final_reports/dr_headline_plus_sme.mcnemar.csv`
- `results/final_reports/dr_headline_plus_sme.report.json`

### 7.1 Performance Table (point estimates)

- **Baseline**: Acc 93.15, Sens 71.87, Spec 98.32, Macro-F1 88.13
- **Raw LOL**: Acc 88.00, Sens 51.41, Spec 96.89, Macro-F1 77.73
- **Fix4**: Acc 92.80, Sens 67.77, Spec 98.88, Macro-F1 87.15
- **Selective**: Acc 93.50, Sens 76.98, Spec 97.51, Macro-F1 89.13
- **SME-Global**: Acc 91.45, Sens 66.50, Spec 97.51, Macro-F1 85.04
- **SME-PerImage**: Acc 90.30, Sens 61.13, Spec 97.39, Macro-F1 82.65

### 7.2 McNemar vs Baseline

- Raw LOL: `p = 6.01e-16`
- Fix4: `p = 0.371`
- Selective: `p = 0.381`
- SME-Global: `p = 4.87e-05`
- SME-PerImage: `p = 8.15e-08`

Interpretation:

- Selective has strongest overall macro-F1 in this table.
- SME variants improve color-distribution alignment but do not outperform Baseline/Selective as classifier pre-processing in this run.

---

## 8) Ablation and Intermediate Experiment Artifacts

The workspace includes broad exploratory outputs:

- `test2_fix_comparison_full.csv`
- `test2_fix_predictions_per_image.csv`
- `test3_alpha_grid_results.csv`
- `test4_final_comparison.csv`
- `test4_threshold_sweep_all.csv`
- `test4_tta_weight_sweep.csv`
- `test5_accuracy_comparison.csv`
- `test5_predictions_per_image.csv`
- `test6_outputs/test6_summary.csv`
- `test6_outputs/test6_clahe_ablation.csv`
- `test6_outputs/test6_selective_results.csv`
- `test6_outputs/test6_stack_results.csv`

Examples from these files show:

- threshold sensitivity for CLAHE/Fix4/stacking,
- TTA weighting impacts,
- method trade-offs between sensitivity and specificity,
- baseline-vs-finetuned family divergence under enhancement.

---

## 9) Data Integrity and Sanity Checks Performed

### 9.1 SME Coverage Check

Confirmed that both directories:

- `sme_global_outputs`
- `sme_perimage_outputs`

contain all 2000 required test image names from `test6_per_image_probs.csv` (missing=0).

### 9.2 SME Inference File Generation

Confirmed outputs:

- `preds_sme_global.csv` with 2000 rows
- `preds_sme_perimage.csv` with 2000 rows

### 9.3 Fix4 Identity/Mislabel Investigation

- `pred_fix4_thr050` in run1 vs run2: **identical** (0 disagreements).
- Fix4 vs CLAHE-TTA: **not identical** (39 disagreements).

Conclusion: no Fix4↔CLAHE mislabel in checked materialized files.

### 9.4 Label and Ordering Consistency

Between:

- `test6_original_pipeline_predictions_materialized.csv`
- `test6_with_sme_predictions_materialized.csv`

verified:

- `y_true` equality: true (0 disagreements)
- image ordering equality: true
- positive rate equality: 0.1955 in both

Hence observed metric differences are method-driven, not row-order or label mismatch artifacts.

---

## 10) Reproducibility Checklist

To replicate final paper-level stats in this workspace:

1. Ensure environment with fastai v1 + torch 1.13.1 compatible stack.
2. Ensure required files exist:
   - `export.pkl`, `trainLabels_cropped.csv`, image root,
   - enhanced image directory,
   - test order CSV (`test6_per_image_probs.csv`).
3. Build SME reference stats:
  - `generate_sme_enhanced_images.py --compute-ref ...`
4. Generate SME outputs:
   - `--apply global` and `--apply perimage`
5. Run classifier predictions on fixed 2000-image order for each method.
6. Merge method predictions into one CSV with aligned rows.
7. Run:
  - `generate_paper_statistics_report.py` with method column mapping, baseline reference, and CI settings.
8. Archive:
   - `*.table.txt`, `*.report.json`, `*.mcnemar.csv`.

---

## 11) Limitations / Threats to Validity

1. **Binary target definition**: `level > 1` differs from settings that treat mild DR as positive.
2. **Threshold sensitivity**: multiple methods depend strongly on threshold choice.
3. **Single-model dependence**: findings are tied to current `export.pkl` classifier and enhancer setup.
4. **Subset dependence**: headline analysis centered on one 2000-image test ordering.
5. **Domain-specific augmentation effects**: TTA and enhancement post-processing can alter calibration in nontrivial ways.

---

## 12) High-Level Conclusions

1. The evaluation framework is internally consistent (labels/order/method columns verified).
2. Selective routing gives best trade-off among tested headline methods in current results.
3. SME successfully enforces channel-statistics alignment toward healthy reference moments.
4. Despite that alignment, SME variants underperform Baseline/Selective on DR classification metrics in this tested setup.
5. The full artifact chain (inputs, scripts, outputs, stats) is present and auditable for paper reporting.

---

## 13) Primary Result Files (Quick Index)

- `results/final_reports/dr_headline_baseline_family.table.txt`
- `results/final_reports/dr_headline_plus_sme.table.txt`
- `results/final_reports/dr_headline_plus_sme.report.json`
- `results/final_reports/dr_headline_plus_sme.mcnemar.csv`
- `results/reference_stats/sme_reference_rgb_statistics.json`
- `results/reference_stats/sme_global_transformation_report.json`
- `results/reference_stats/sme_perimage_transformation_report.json`
- `results/predictions/dr_predictions_test6_original_pipeline_materialized.csv`
- `results/predictions/dr_predictions_test6_with_sme_materialized.csv`
- `results/predictions/dr_predictions_sme_global.csv`
- `results/predictions/dr_predictions_sme_perimage.csv`
- `test6_outputs/test6_summary.csv`
- `test6_outputs/test6_clahe_ablation.csv`
- `test6_outputs/test6_selective_results.csv`
- `test6_outputs/test6_stack_results.csv`

---

Prepared as a consolidated technical record for manuscript drafting and appendix traceability.

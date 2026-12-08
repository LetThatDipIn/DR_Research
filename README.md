# DR Low-Light Enhancement Research Repository (Managed)

This repository is a cleaned, production-style research workspace for diabetic retinopathy (DR) evaluation under low-light enhancement pipelines, including SME (Statistics-Matched Enhancement), statistical reporting, and reproducibility assets.

## 1) Project Goals

- Compare DR classification performance across enhancement strategies.
- Preserve a fixed 2000-image evaluation order for paired comparisons.
- Produce paper-ready metrics with confidence intervals and McNemar significance tests.
- Keep code and results clearly named, structured, and auditable.

## 2) Naming Convention (Applied)

Top-level scripts are renamed to explicitly describe behavior:

- `evaluate_dr_baseline_and_enhanced.py`
- `generate_sme_enhanced_images.py`
- `evaluate_sme_vs_baselines.py`
- `generate_paper_statistics_report.py`
- `statistics_utils.py`
- `WORKFLOW_STATISTICS_AND_SME.md`

Result folders are also explicit:

- `results/final_reports/` → final table/report/McNemar outputs
- `results/predictions/` → materialized per-image predictions
- `results/reference_stats/` → SME reference and transformation diagnostics

## 3) Repository Structure

- `data/`, `loss/`, `net/` — CIDNet-support modules used by scripts
- `datasets/` — metadata CSVs and dataset notes
- `models/` — model placement notes
- `configs/` — environment/path templates
- `scripts/` — workflow shell helpers
- `docs/` — comprehensive reports and structure docs
- `results/` — curated outputs grouped by purpose

See `docs/PROJECT_STRUCTURE.md` for details.

## 4) Datasets and Labels

Default external dataset root (not duplicated here):

- `/mnt/Storage/dataformajor/extension/diabetic`

Important metadata copied into this repo:

- `datasets/trainLabels_cropped.csv`
- `datasets/test6_per_image_probs.csv`
- `datasets/test6_summary.csv`

Binary label protocol used in core eval script:

- `label_bin = (level > 1)`

## 5) Methods Covered

Main compared methods in current headline analyses:

- Baseline (original image)
- Raw LOL (raw enhanced image)
- Fix4
- Selective
- SME-Global
- SME-PerImage

Supporting ablations and artifacts (from source experiments): CLAHE variants, TTA variants, stack thresholds.

## 6) Important Included Results

### Final paper-style reports

- `results/final_reports/dr_headline_baseline_family.table.txt`
- `results/final_reports/dr_headline_plus_sme.table.txt`
- `results/final_reports/dr_headline_plus_sme.report.json`
- `results/final_reports/dr_headline_plus_sme.mcnemar.csv`

### Prediction materializations

- `results/predictions/dr_predictions_test6_original_pipeline_materialized.csv`
- `results/predictions/dr_predictions_test6_with_sme_materialized.csv`
- `results/predictions/dr_predictions_sme_global.csv`
- `results/predictions/dr_predictions_sme_perimage.csv`

### SME reference and diagnostics

- `results/reference_stats/sme_reference_rgb_statistics.json`
- `results/reference_stats/sme_global_transformation_report.json`
- `results/reference_stats/sme_perimage_transformation_report.json`

### Full narrative report

- `docs/DR_Enhancement_Research_Report_Comprehensive.md`

## 7) Setup Instructions

### 7.1 Python environment

Use one requirements file:

- `requirements_stable.txt` (recommended for DR pipeline reproducibility)
- or `requirements_major.txt` (copied base project requirements)

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements_stable.txt
```

### 7.2 Configure paths

```bash
cp configs/paths.env.example configs/paths.env
```

Edit `configs/paths.env` to match your machine paths.

## 8) How to Run

### 8.1 SME and stats scaffold

```bash
bash scripts/run_full_workflow.sh
```

### 8.2 Manual statistics generation (headline + SME)

```bash
python generate_paper_statistics_report.py \
   --csv results/predictions/dr_predictions_test6_with_sme_materialized.csv \
   --y-true-col y_true \
   --method "Baseline=pred_baseline_original" \
   --method "Raw LOL=pred_raw_lol" \
   --method "Fix4=pred_fix4_thr050" \
   --method "Selective=pred_selective_fix4" \
   --method "SME-Global=pred_sme_global" \
   --method "SME-PerImage=pred_sme_perimage" \
   --reference Baseline \
   --metrics accuracy sensitivity specificity macro_f1 \
   --n-boot 4000 \
   --out-prefix results/final_reports/dr_headline_plus_sme_recomputed
```

## 9) Findings Snapshot

From current included `dr_headline_plus_sme` results:

- Selective gives the strongest macro-F1 among compared headline methods.
- SME methods successfully perform color-statistics matching.
- SME-Global and SME-PerImage do not outperform Baseline/Selective in the current classifier setup.
- Paired tests (McNemar) are available in `results/final_reports/dr_headline_plus_sme.mcnemar.csv`.

## 10) Reproducibility Notes

- Keep the same 2000-image ordering for paired comparisons.
- Ensure model files (`export.pkl`, enhancer checkpoint) are available at configured paths.
- Prefer fixed random seed (`42`) for deterministic sampling in reference-stat generation.
- Use the renamed scripts above to avoid ambiguity.

## 11) Git Initialization

You can initialize version control yourself now:

```bash
git init
git add .
git commit -m "Initial managed DR enhancement research repository"
```

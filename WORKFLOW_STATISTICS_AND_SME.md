# Workflow: Statistics + SME (Renamed Managed Repository)

This file documents the end-to-end workflow using the renamed scripts and result folders in this managed repository.

## Scripts used

- `generate_sme_enhanced_images.py`
- `evaluate_sme_vs_baselines.py`
- `generate_paper_statistics_report.py`
- `statistics_utils.py`

## 1) Compute SME reference statistics

```bash
python generate_sme_enhanced_images.py \
  --compute-ref \
  --ref-image-dir "/mnt/Storage/dataformajor/extension/diabetic/resized_train_cropped/resized_train_cropped" \
  --ref-labels-csv "/mnt/Storage/dataformajor/extension/diabetic/trainLabels_cropped.csv" \
  --ref-label-col level \
  --ref-healthy-value 0 \
  --ref-sample-n 1000 \
  --ref-stats-json "results/reference_stats/sme_reference_rgb_statistics.json"
```

## 2) Apply SME variants

### SME-PerImage

```bash
python generate_sme_enhanced_images.py \
  --apply perimage \
  --ref-stats-json "results/reference_stats/sme_reference_rgb_statistics.json" \
  --enhanced-dir "/mnt/Storage/dataformajor/extension/diabetic/enhanced_train_test4" \
  --out-dir "results/reference_stats/sme_perimage_outputs"
```

### SME-Global

```bash
python generate_sme_enhanced_images.py \
  --apply global \
  --ref-stats-json "results/reference_stats/sme_reference_rgb_statistics.json" \
  --enhanced-dir "/mnt/Storage/dataformajor/extension/diabetic/enhanced_train_test4" \
  --out-dir "results/reference_stats/sme_global_outputs"
```

## 3) (Optional) Run direct SME evaluation script

```bash
python evaluate_sme_vs_baselines.py \
  --project-root "." \
  --dataset-root "/mnt/Storage/dataformajor/extension/diabetic" \
  --eval-order-csv "test6_outputs/test6_per_image_probs.csv" \
  --eval-limit 2000 \
  --output-prefix "results/predictions/sme_eval"
```

## 4) Compute paper statistics on merged predictions

```bash
python generate_paper_statistics_report.py \
  --csv "results/predictions/dr_predictions_test6_with_sme_materialized.csv" \
  --y-true-col y_true \
  --method "Baseline=pred_baseline_original" \
  --method "Raw LOL=pred_raw_lol" \
  --method "Fix4=pred_fix4_thr050" \
  --method "Selective=pred_selective_fix4" \
  --method "SME-Global=pred_sme_global" \
  --method "SME-PerImage=pred_sme_perimage" \
  --reference "Baseline" \
  --metrics accuracy sensitivity specificity macro_f1 \
  --n-boot 4000 \
  --out-prefix "results/final_reports/dr_headline_plus_sme_recomputed"
```

## Result folder conventions

- `results/final_reports/` → final tables / report JSON / McNemar CSV
- `results/predictions/` → per-image materialized predictions
- `results/reference_stats/` → SME reference and transformation diagnostics

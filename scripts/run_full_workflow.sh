#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   bash scripts/run_full_workflow.sh
# Optional:
#   cp configs/paths.env.example configs/paths.env && edit paths, then source it.

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -f "$ROOT_DIR/configs/paths.env" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT_DIR/configs/paths.env"
fi

PROJECT_ROOT="${PROJECT_ROOT:-$ROOT_DIR}"
DATASET_ROOT="${DATASET_ROOT:-/mnt/Storage/dataformajor/extension/diabetic}"
PAPER_STATS_OUT="${PAPER_STATS_OUT:-$ROOT_DIR/results/reference_stats}"

mkdir -p "$PAPER_STATS_OUT"

echo "[1/4] Compute SME reference stats"
python "$PROJECT_ROOT/generate_sme_enhanced_images.py" \
  --compute-ref \
  --ref-image-dir "$DATASET_ROOT/resized_train_cropped/resized_train_cropped" \
  --ref-labels-csv "$DATASET_ROOT/trainLabels_cropped.csv" \
  --ref-label-col level \
  --ref-healthy-value 0 \
  --ref-sample-n 1000 \
  --ref-stats-json "$PAPER_STATS_OUT/sme_reference_rgb_statistics.json"

echo "[2/4] Apply SME per-image"
python "$PROJECT_ROOT/generate_sme_enhanced_images.py" \
  --apply perimage \
  --ref-stats-json "$PAPER_STATS_OUT/sme_reference_rgb_statistics.json" \
  --enhanced-dir "$DATASET_ROOT/enhanced_train_test4" \
  --out-dir "$PAPER_STATS_OUT/sme_perimage_outputs"

echo "[3/4] Apply SME global"
python "$PROJECT_ROOT/generate_sme_enhanced_images.py" \
  --apply global \
  --ref-stats-json "$PAPER_STATS_OUT/sme_reference_rgb_statistics.json" \
  --enhanced-dir "$DATASET_ROOT/enhanced_train_test4" \
  --out-dir "$PAPER_STATS_OUT/sme_global_outputs"

echo "[4/4] Run paper stats on merged prediction CSV (example)"
cat <<'MSG'
Run the stats command matching your merged prediction table, for example:
python generate_paper_statistics_report.py --csv results/predictions/dr_predictions_test6_with_sme_materialized.csv \
  --y-true-col y_true \
  --method Baseline=pred_baseline_original \
  --method "Raw LOL=pred_raw_lol" \
  --method Fix4=pred_fix4_thr050 \
  --method Selective=pred_selective_fix4 \
  --method "SME-Global=pred_sme_global" \
  --method "SME-PerImage=pred_sme_perimage" \
  --reference Baseline \
  --metrics accuracy sensitivity specificity macro_f1 \
  --n-boot 4000 \
  --out-prefix results/final_reports/dr_headline_plus_sme_recomputed
MSG

echo "Workflow scaffold complete."

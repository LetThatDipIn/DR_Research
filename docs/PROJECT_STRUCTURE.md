# Project Structure (Managed)

## Top-level executable scripts

- `evaluate_dr_baseline_and_enhanced.py`
- `generate_sme_enhanced_images.py`
- `evaluate_sme_vs_baselines.py`
- `generate_paper_statistics_report.py`

## Support modules

- `statistics_utils.py`
- `data/`
- `loss/`
- `net/`

## Organized repository folders

- `configs/` — path/environment templates
- `datasets/` — metadata CSVs and dataset notes
- `models/` — model placement notes
- `results/final_reports/` — final paper-ready result tables and stats
- `results/predictions/` — materialized per-image prediction outputs
- `results/reference_stats/` — SME reference/transformation statistics
- `docs/` — reports and design notes
- `scripts/` — shell wrappers for reproducible runs
- `notebooks/` — optional notebooks

## Why this structure

- Keeps code separate from raw datasets and heavy binaries.
- Preserves reproducibility with explicit artifact paths and run scripts.
- Supports paper writing with saved analysis outputs in one place.

# Results index

This index maps the reported results to their canonical files. The archived tables and predictions are the reference for the manuscript numbers. Script paths are relative to the repository root.

## Main comparison (Table 1)

- Main model M4 on the constructed dataset: `E4/results/E4_main_table.csv`, with per-seed values and provenance in `E4/results/E4_per_seed.csv` and `E4/results/E4_provenance.json`.
- Frozen scoring baselines: `E2/results/E2_main_table.csv` and `E3/results/E3_main_table.csv`.
- ReviewCritique supervised adaptation: `E8/results/E8_main_metrics_summary.csv` and `E8/results/E8_main_fixed_per_seed.csv`.
- Trainable baselines: `E10/results/E10_main_metrics_summary.csv` (ReviewCritique) and `E10/original/results/E10_original_main_metrics_summary.csv` (constructed dataset).
- TF-IDF linear baselines: `E12/results/E12_main_metrics_summary.csv` and `E12/results/E12_test_per_seed.csv`.

## RQ2 component-removal ablation (Table 2)

- `E13/results/E13_confirmatory_12_reuseE4.csv` contains the 12 mean differences, 95% bootstrap intervals, raw and Holm-adjusted p-values, and the decision strings against the original E4 Full five-seed reference.
- `E13/results/E13_variants_per_seed.csv` contains the 20 current variant runs, five seeds for each of A1 to A4.
- `E13/results/E13_rq2_reuse_e4_recompute_audit.json` records the reference means, sample standard deviations, and the all-negative seed-level check.
- `E13/runs/` contains the run outputs and per-seed predictions for the four variants. `E13/reference/full_2t/` contains the original M4 reference predictions.
- `E13/code/recompute_rq2_reuse_e4.py` regenerates the table from the predictions and the shared bootstrap weights.

## Sensitivity analysis (Figure 2)

The three-axis hyperparameter results for the constructed dataset are in `E11/original/results/` and summarized by `E11/original/results/E11_original_sensitivity_summary.csv`. The ReviewCritique sensitivity results are in `E11/results/E11_sensitivity_summary.csv` and `E11/results/E11_sensitivity_per_seed.csv`. Figures are `E11/original/results/E11_original_sensitivity_metrics.svg` and `E11/results/E11_sensitivity_metrics.svg`.

## Appendix analyses

- Graph-structure replication: `E4/results/` graph-audit JSON files and `E4/results/E4_provenance.json`.
- Source-type analysis: `E6/results/E6_subtype_vs_real_summary.csv`, `E6/results/E6_symmetric_source_summary.csv`, and their per-seed tables.
- Zero-shot ReviewCritique analysis: `E7/results/E7_external_summary.csv`, `E7/results/E7_external_per_seed.csv`, and `E7/results/E7_analysis.json`.
- ReviewCritique auxiliary analyses: `E8/results/` and `E11/` target-domain results listed above.

## Audit and provenance

Each experiment directory includes its own summary JSON, audit files, run configurations, and lightweight per-seed artifacts. `E5/results/E5_evaluation_register.csv` is the cross-experiment evaluation register. The highest-level provenance files are `E4/results/E4_provenance.json`, `E8/results/E8_summary_fixed.csv`, `E10/results/E10_frozen_provenance.json`, and `E13/results/E13_source_manifest.json`.

For exact file-level checksums and the final feature snapshot, see `DATA_CARD.md`. For model revisions and checksums, see `MODEL_CARDS.md`.

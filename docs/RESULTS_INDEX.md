# Results index

This index maps the reported results to their canonical files. The archived tables and predictions are the reference for the manuscript numbers. Script paths are relative to the repository root.

## Main comparison (Table 1)

- Main model M4 on the constructed dataset: `src/trustreview/training/main_reference/results/E4_main_table.csv`, with per-seed values and provenance in `src/trustreview/training/main_reference/results/E4_per_seed.csv` and `src/trustreview/training/main_reference/results/E4_provenance.json`.
- Frozen scoring baselines: `src/trustreview/scoring_baselines/alignscore_dovescore/results/E2_main_table.csv` and `src/trustreview/scoring_baselines/cosine_nli/results/E3_main_table.csv`.
- ReviewCritique supervised adaptation: `src/trustreview/training/reviewcritique/results/E8_main_metrics_summary.csv` and `src/trustreview/training/reviewcritique/results/E8_main_fixed_per_seed.csv`.
- Trainable baselines: `src/trustreview/baselines/trainable/results/E10_main_metrics_summary.csv` (ReviewCritique) and `src/trustreview/baselines/trainable/original/results/E10_original_main_metrics_summary.csv` (constructed dataset).
- TF-IDF linear baselines: `src/trustreview/baselines/text_tfidf/results/E12_main_metrics_summary.csv` and `src/trustreview/baselines/text_tfidf/results/E12_test_per_seed.csv`.

## RQ2 component-removal ablation (Table 2)

- `src/trustreview/analysis/component_ablation/results/E13_confirmatory_12_reuseE4.csv` contains the 12 mean differences, 95% bootstrap intervals, raw and Holm-adjusted p-values, and the decision strings against the original main-model Full five-seed reference.
- `src/trustreview/analysis/component_ablation/results/E13_variants_per_seed.csv` contains the 20 current variant runs, five seeds for each of A1 to A4.
- `src/trustreview/analysis/component_ablation/results/E13_rq2_reuse_e4_recompute_audit.json` records the reference means, sample standard deviations, and the all-negative seed-level check.
- `src/trustreview/analysis/component_ablation/runs/` contains the run outputs and per-seed predictions for the four variants. `src/trustreview/analysis/component_ablation/reference/full_2t/` contains the original M4 reference predictions.
- `src/trustreview/analysis/component_ablation/code/recompute_rq2_reuse_e4.py` regenerates the table from the predictions and the shared bootstrap weights.

## Sensitivity analysis (Figure 2)

The three-axis hyperparameter results for the constructed dataset are in `src/trustreview/analysis/sensitivity/original/results/` and summarized by `src/trustreview/analysis/sensitivity/original/results/E11_original_sensitivity_summary.csv`. The ReviewCritique sensitivity results are in `src/trustreview/analysis/sensitivity/results/E11_sensitivity_summary.csv` and `src/trustreview/analysis/sensitivity/results/E11_sensitivity_per_seed.csv`. Figures are `src/trustreview/analysis/sensitivity/original/results/E11_original_sensitivity_metrics.svg` and `src/trustreview/analysis/sensitivity/results/E11_sensitivity_metrics.svg`.

## Appendix analyses

- Graph-structure replication: `src/trustreview/training/main_reference/results/` graph-audit JSON files and `src/trustreview/training/main_reference/results/E4_provenance.json`.
- Source-type analysis: `src/trustreview/analysis/source_type/results/E6_subtype_vs_real_summary.csv`, `src/trustreview/analysis/source_type/results/E6_symmetric_source_summary.csv`, and their per-seed tables.
- Zero-shot ReviewCritique analysis: `src/trustreview/analysis/zero_shot_reviewcritique/results/E7_external_summary.csv`, `src/trustreview/analysis/zero_shot_reviewcritique/results/E7_external_per_seed.csv`, and `src/trustreview/analysis/zero_shot_reviewcritique/results/E7_analysis.json`.
- ReviewCritique auxiliary analyses: `src/trustreview/training/reviewcritique/results/` and `src/trustreview/analysis/sensitivity/` target-domain results listed above.

## Audit and provenance

Each experiment directory includes its own summary JSON, audit files, run configurations, and lightweight per-seed artifacts. `src/trustreview/evaluation/registry/results/E5_evaluation_register.csv` is the cross-experiment evaluation register. The highest-level provenance files are `src/trustreview/training/main_reference/results/E4_provenance.json`, `src/trustreview/training/reviewcritique/results/E8_summary_fixed.csv`, `src/trustreview/baselines/trainable/results/E10_frozen_provenance.json`, and `src/trustreview/analysis/component_ablation/results/E13_source_manifest.json`.

For exact file-level checksums and the final feature snapshot, see `DATA_CARD.md`. For model revisions and checksums, see `MODEL_CARDS.md`.

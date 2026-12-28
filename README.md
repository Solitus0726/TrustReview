# TrustReview

This repository contains the data, code, configurations, per-seed outputs and evaluation files for the TrustReview manuscript. It covers the main comparison, the RQ2 component-removal ablation, the sensitivity analysis and the appendix analyses reported in the current paper. Earlier pilot experiments and superseded results are not included.

## Repository layout

| Path | Contents |
|---|---|
| `data/` | Constructed review data, fixed split, split provenance and final feature snapshot |
| `src/trustreview/core/` | Main M4 model, feature construction, graph construction and evaluation tools |
| `src/trustreview/scoring_baselines/alignscore_dovescore/`, `src/trustreview/scoring_baselines/cosine_nli/` | Frozen scoring baselines and their inputs and outputs |
| `src/trustreview/training/main_reference/`, `src/trustreview/evaluation/registry/` | Original M4 five-seed reference, graph-structure replication and summary evidence |
| `src/trustreview/analysis/source_type/`, `src/trustreview/analysis/zero_shot_reviewcritique/` | Source-type analysis and zero-shot ReviewCritique analysis |
| `src/trustreview/training/reviewcritique/` | Supervised adaptation to ReviewCritique |
| `src/trustreview/baselines/trainable/`, `src/trustreview/baselines/text_tfidf/` | Trainable and TF-IDF baselines |
| `src/trustreview/analysis/sensitivity/` | Hyperparameter sensitivity experiments |
| `src/trustreview/analysis/component_ablation/` | RQ2 component-removal ablation against the original M4 five-seed reference |
| `third_party/baseline_sources/` | Adapted baseline runners and the upstream files they import |
| `docs/` | Result index, reproduction guide and migration notes |
| `scripts/` | Standalone verification scripts |

The [results index](docs/RESULTS_INDEX.md) maps each manuscript table, figure and appendix result to its files.

## Quick start

The commit paths in recorded runs assume the repository is cloned at `/workspace/trustreview`:

```bash
git clone https://github.com/Solitus0726/TrustReview.git /workspace/trustreview
cd /workspace/trustreview
python3 scripts/verify_data.py
```

`scripts/verify_data.py` checks the data, split and feature snapshot against their recorded SHA256 digests. It uses only the Python standard library.

The experiments use two Python environments. The main graph model runs with Python 3.8, PyTorch 1.10.2 and DGL 0.7.2. The frozen scoring baselines and SBERT use a newer Python/torch/transformers stack. Version details and entry points are in the [reproduction guide](docs/REPRODUCIBILITY.md).

Repeated evaluations are kept as separate files where they serve as independent evidence, and each run keeps its configuration snapshot. Duplicate queue logs were removed. Copies of upstream licence texts appear only where their terms require them to accompany the source.

## Data and models

The [data card](DATA_CARD.md) describes the constructed review data, including fields, splits, counts, provenance and license. The [model cards](MODEL_CARDS.md) give model identifiers, revisions, checksums and download instructions. Model weights are not stored in Git.

DoveScore uses the DeepSeek API. Set your own credential before running it:

```bash
export DEEPSEEK_API_KEY="your-key"
```

The scoring code reads this environment variable. The repository contains no key file or default key path. The reproduction guide gives the API service version and explains how the archived scores relate to new calls.

## Verification

Archived predictions, metric tables, bootstrap arrays and audit files allow the reported numbers to be recomputed without retraining. The RQ2 table can be regenerated directly:

```bash
python src/trustreview/analysis/component_ablation/code/recompute_rq2_reuse_e4.py
```

This reads the original main-model five-seed predictions in `src/trustreview/analysis/component_ablation/reference/full_2t`, the four component-removal variants in `src/trustreview/analysis/component_ablation/runs`, and the shared bootstrap weights in `src/trustreview/scoring_baselines/alignscore_dovescore/results/bootstrap_test_weights.npz`.

## Licenses and attribution

Original project code and the constructed dataset are released under the Apache License 2.0. Third-party source code, models and external data retain their own terms. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`DATA_CARD.md`](DATA_CARD.md) for the relevant statements.

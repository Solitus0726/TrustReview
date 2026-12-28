# TrustReview

This repository is the reproducibility package for the current version of the TrustReview manuscript. It contains the final data, source code, configurations, per-seed artifacts, and evaluation summaries used for the reported experiments.

The package covers the main comparison, the RQ2 component-removal ablation, the sensitivity analysis, and the appendix analyses of the current manuscript. Earlier pilot experiments and superseded results are not part of this release.

## Repository layout

| Path | Contents |
|---|---|
| `data/` | Constructed review data, fixed split, split provenance, and the final feature snapshot |
| `src/trustreview/core/` | Main M4 model code, feature construction, graph construction, and evaluation tools |
| `src/trustreview/scoring_baselines/alignscore_dovescore/`, `src/trustreview/scoring_baselines/cosine_nli/` | Frozen scoring baselines, their inputs and outputs |
| `src/trustreview/training/main_reference/`, `src/trustreview/evaluation/registry/` | Original M4 five-seed reference, graph-structure replication, and summary evidence |
| `src/trustreview/analysis/source_type/`, `src/trustreview/analysis/zero_shot_reviewcritique/` | Source-type analysis and the zero-shot ReviewCritique analysis |
| `src/trustreview/training/reviewcritique/` | Supervised adaptation to ReviewCritique |
| `src/trustreview/baselines/trainable/`, `src/trustreview/baselines/text_tfidf/` | Current trainable and TF-IDF baselines |
| `src/trustreview/analysis/sensitivity/` | Hyperparameter sensitivity experiments |
| `src/trustreview/analysis/component_ablation/` | RQ2 component-removal ablation against the original M4 five-seed reference |
| `third_party/baseline_sources/` | Adapted baseline runners with the upstream source files they import |
| `docs/` | Result index, reproduction guide, and provenance notes |
| `scripts/` | Standalone verification helpers |

See [`docs/RESULTS_INDEX.md`](docs/RESULTS_INDEX.md) for the mapping from each manuscript table, figure, and appendix result to its data and code.

## Quick start

The repository defaults assume it is cloned at `/workspace/trustreview`:

```bash
git clone https://github.com/Solitus0726/TrustReview.git /workspace/trustreview
cd /workspace/trustreview
python3 scripts/verify_data.py
```

`scripts/verify_data.py` checks the published data, split, and feature snapshot against their recorded SHA256 digests. It uses only the Python standard library.

The experiments use separate Python environments. The core M4 graph stack uses Python 3.8, PyTorch 1.10.2, and DGL 0.7.2. The frozen scoring and SBERT experiments use a newer Python/torch/transformers environment. The exact versions and entry points are described in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

Duplicate handling is deliberate. Identical repeat evaluations are retained as independent reproducibility evidence, the component-ablation workspace keeps its frozen copy of the main model code, and each run keeps its own configuration snapshot. Pure copy artifacts such as duplicate queue logs are omitted. License texts are repeated only where an upstream package requires its notice to travel with the files.

## Data and models

The constructed review data, its fields, splits, counts, provenance, and license are described in [`DATA_CARD.md`](DATA_CARD.md). Model identifiers, revisions, checksums, and external download instructions are in [`MODEL_CARDS.md`](MODEL_CARDS.md). No model weights are stored in Git.

DoveScore uses the DeepSeek API. Set your own credential before running it:

```bash
export DEEPSEEK_API_KEY="your-key"
```

The public scoring code reads this environment variable and never requires a key file inside the repository. See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) for the API service version and reproducibility boundary.

## Verification

The archived predictions, metric tables, bootstrap arrays, and audit files are included so that reported numbers can be recomputed without retraining. The RQ2 table can be regenerated directly:

```bash
python src/trustreview/analysis/component_ablation/code/recompute_rq2_reuse_e4.py
```

This uses the original main-model five-seed predictions in `src/trustreview/analysis/component_ablation/reference/full_2t`, the four component-removal variants in `src/trustreview/analysis/component_ablation/runs`, and the shared bootstrap weights in `src/trustreview/scoring_baselines/alignscore_dovescore/results/bootstrap_test_weights.npz`.

## Licenses and attribution

Original project code and the constructed dataset are released under the Apache License 2.0. Third-party source code, models, and external data retain their own terms. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`DATA_CARD.md`](DATA_CARD.md) for the asset-specific statements.
